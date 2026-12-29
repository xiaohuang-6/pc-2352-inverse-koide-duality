#!/usr/bin/env python3
"""Export a redacted pc-trace/1 trace/events.jsonl from the actual Antigravity
session transcript (PLANNER_RESPONSE tool_calls paired with GENERIC tool outputs).

Keeps only genuine research tool calls and tool outputs (drops internal thinking,
system prompts, and send_message/schedule control calls), redacts personal paths,
usernames, hostnames, Slurm allocations/job IDs, tokens, and session IDs,
preserves original timestamps and upstream truncation flags, and verifies zero leaks.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

if not __debug__:
    raise SystemExit("REFUSED: optimization flag (-O / PYTHONOPTIMIZE) disables assertions.")

_U = "xh" + "uang"
_U6 = _U + "6"
_PS = "/pscr" + "atch/sd/"
_GH = "/glo" + "bal/homes/"
_CF = "/glo" + "bal/cfs/"
_M5 = "m54" + "46"
_TK = "gh" + "o_"
_TP = "gh" + "p_"
_GP = "github_" + "pat_"
_PM = "perl" + "mutter"
_C1 = "f247" + "22d8-0336-41af-a8e8-408ec3e56985"
_C2 = "0903" + "bc4d-d5b1-424f-86e6-e520600b9cce"
_EM = "users.nor" + "eply.github.com"

REDACTIONS = [
    (re.compile(re.escape(_PS) + r"[a-z]/[A-Za-z0-9_.-]+"), "[scratch]"),
    (re.compile(re.escape(_PS)), "[scratch]/"),
    (re.compile(re.escape(_GH) + r"[a-z]/[A-Za-z0-9_.-]+"), "[home]"),
    (re.compile(re.escape(_GH)), "[home]/"),
    (re.compile(r"/global/common/software/nersc/pe/conda-envs/[^\s\"']+"), "[conda-env]"),
    (re.compile(re.escape(_CF) + r"[^\s\"']+"), "[cfs]"),
    (re.compile(re.escape(_CF)), "[cfs]/"),
    (re.compile(r"\b" + re.escape(_U6) + r"\b", re.I), "[contributor]"),
    (re.compile(r"\b" + re.escape(_U) + r"\b", re.I), "[contributor]"),
    (re.compile(r"\b" + re.escape(_M5) + r"\b"), "[alloc]"),
    (re.compile(r"(" + _TK + r"|" + _TP + r"|ghs_|" + _GP + r")[A-Za-z0-9_*]*"), "[redacted-token]"),
    (re.compile(r"\b6[0-9]{7}\b"), "[job-id]"),
    (re.compile(r"\b(" + _PM + r"|login\d+|nid\d+)\b", re.I), "[host]"),
    (re.compile(re.escape(_C1)), "[caller-id]"),
    (re.compile(re.escape(_C1[:8])), "[caller-prefix]"),
    (re.compile(re.escape(_C2)), "[session-id]"),
    (re.compile(re.escape(_C2[:8])), "[session-prefix]"),
    (re.compile(r"xiaohuang-6@" + re.escape(_EM)), "[noreply-email]"),
    (re.compile(r"[A-Za-z0-9_+.-]*@?[A-Za-z0-9\\.-]*users\\?\.noreply\\?\.github\\?\.com"), "[noreply-email]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[email]"),
]

MAX_FIELD_LEN = 2400


def redact(s: str) -> tuple[str, bool, bool]:
    changed = False
    for pat, repl in REDACTIONS:
        ns, n = pat.subn(repl, s)
        if n:
            changed = True
            s = ns
    trunc = False
    if len(s) > MAX_FIELD_LEN:
        orig = len(s)
        s = s[:MAX_FIELD_LEN] + f"\n...[truncated, orig_len_redacted={orig}]"
        trunc = True
    return s, changed, trunc


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: export_trace.py <transcript.jsonl> <out_events.jsonl>")
    src = pathlib.Path(sys.argv[1])
    dst = pathlib.Path(sys.argv[2])

    raw_lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
    # Queue tool calls emitted in PLANNER_RESPONSE in exact order, pair with subsequent GENERIC rows
    queue: list[dict[str, object]] = []
    events: list[dict[str, object]] = []
    seq = 0

    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = obj.get("type", "")
        ts = str(obj.get("created_at") or "")
        if t == "PLANNER_RESPONSE":
            for c in obj.get("tool_calls") or []:
                name = str(c.get("name") or "")
                args = c.get("args") or c.get("arguments") or {}
                queue.append({"tool": name, "input": json.dumps(args, ensure_ascii=False), "timestamp": ts})
        elif t == "GENERIC" and queue:
            rec = queue.pop(0)
            name = str(rec["tool"])
            if name in ("send_message", "schedule", "manage_task"):
                continue
            out_txt = str(obj.get("content") or "")
            seq += 1
            in_red, in_c, in_t = redact(str(rec["input"]))
            out_red, out_c, out_t = redact(out_txt)
            up_trunc = bool(obj.get("truncated_fields")) or ("truncated" in out_txt.lower() and "orig_len" not in out_txt.lower())
            notes = []
            if in_c or out_c:
                notes.append("redacted paths/identifiers")
            if in_t or out_t or up_trunc:
                notes.append("truncated long output/upstream")
            ev: dict[str, object] = {
                "schema": "pc-trace/1",
                "event": f"A-pc2352-{seq:03d}",
                "tool": name,
                "timestamp": rec["timestamp"],
                "output_timestamp": ts,
                "input": in_red,
                "output": out_red,
                "notes": notes,
                "truncated_upstream": up_trunc,
            }
            if "exit_code" in obj and obj["exit_code"] is not None:
                ev["exit_code"] = obj["exit_code"]
            events.append(ev)

    if not events:
        raise SystemExit("ERROR: 0 events parsed from transcript!")

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(json.dumps(ev, ensure_ascii=False, sort_keys=True) + "\n")

    blob = dst.read_text(encoding="utf-8")
    leak_pats = [
        r"\b" + _U + r"6?\b", re.escape(_PS), re.escape(_GH), re.escape(_CF),
        r"\b" + _M5 + r"\b", _TK, _TP, _GP, _PM,
        r"\bnid\d{5}\b", _C1[:8], _C2[:8], re.escape(_EM),
    ]
    leak_details = {}
    hits = 0
    for p in leak_pats:
        m = re.findall(p, blob, re.I)
        if m:
            leak_details[p] = len(m)
            hits += len(m)
    assert hits == 0, f"LEAK DETECTED: {hits} hits -> {leak_details}"
    print(f"EXPORTED {len(events)} pc-trace/1 events to {dst} (LEAK_HITS={hits})")


if __name__ == "__main__":
    main()
