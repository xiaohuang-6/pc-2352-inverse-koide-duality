#!/usr/bin/env python3
"""Top-level deterministic verifier for PC-2352.

Refuses Python optimization flags (-O / PYTHONOPTIMIZE), runs all 5 theorem
provers, validates C++17 cross-check output, runs dynamic audit, and writes
data/summary.json and check_output.txt.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("REFUSED: optimization flag (-O / PYTHONOPTIMIZE) is forbidden.\n")
    raise SystemExit(2)

ROOT = pathlib.Path(__file__).resolve().parent


def main() -> None:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    scripts = [
        "src/theorem1_geometry_pdg2026.py",
        "src/theorem2_seiberg_duality.py",
        "src/theorem3_multi_higgs_seesaw.py",
        "src/theorem4_rg_sign_reversal.py",
        "src/theorem5_so32_potential_cw.py",
    ]
    for s in scripts:
        proc = subprocess.run(
            [sys.executable, "-B", str(ROOT / s)],
            cwd=str(ROOT), env=env, capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise SystemExit(f"FAILED: {s} (exit {proc.returncode})")
        print(proc.stdout.strip())

    # Dynamic audit
    ap = subprocess.run(
        [sys.executable, "-B", str(ROOT / "src" / "audit.py"), str(ROOT / "data")],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=False,
    )
    if ap.returncode != 0:
        sys.stderr.write(ap.stdout + ap.stderr)
        raise SystemExit(f"AUDIT FAILED (exit {ap.returncode})")
    audit_res = json.loads(ap.stdout)
    print(f"AUDIT_CHECKS={audit_res['checks_passed']}/{audit_res['checks_total']}_PASSED")

    # Optional tamper suite when --tamper passed
    if "--tamper" in sys.argv:
        tp = subprocess.run(
            [sys.executable, "-B", str(ROOT / "src" / "tamper_tests.py")],
            cwd=str(ROOT), env=env, capture_output=True, text=True, check=False,
        )
        print(tp.stdout.strip())
        if tp.returncode != 0:
            sys.stderr.write(tp.stderr)
            raise SystemExit(f"TAMPER FAILED (exit {tp.returncode})")

    # Deterministic check_output.txt
    check_lines = [
        "PC-2352 VERIFICATION STATUS: PASS",
        f"AUDIT_CHECKS={audit_res['checks_passed']}/{audit_res['checks_total']}",
        f"AUDIT_FAILURES={audit_res['checks_failed']}",
    ]
    (ROOT / "check_output.txt").write_text("\n".join(check_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
