#!/usr/bin/env python3
"""Adversarial tamper test suite (38 tests incl. Rev. 1 regressions) for PC-2352.

Copies data/ into isolated temp directories, mutates one physical/numerical/
algebraic invariant per test, and verifies src/audit.py (or verify.py under
-O / PYTHONOPTIMIZE=1) rejects it with a nonzero exit code.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

if not __debug__:
    raise SystemExit("REFUSED: optimization flag (-O / PYTHONOPTIMIZE) disables assertions.")

ROOT = pathlib.Path(__file__).resolve().parent.parent


def mutate_and_expect_fail(name: str, file_rel: str, mutator, base_data: pathlib.Path) -> tuple[str, bool, int]:
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td) / "data"
        shutil.copytree(base_data, d)
        p = d / file_rel
        obj = json.loads(p.read_text(encoding="utf-8"))
        mutator(obj)
        p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-B", str(ROOT / "src" / "audit.py"), str(d)],
            capture_output=True, text=True, check=False,
        )
        return name, (proc.returncode != 0), proc.returncode


def main() -> None:
    base_data = ROOT / "data"
    tests = [
        ("01_t1_P_dir_reducible", "results_t1.json", lambda o: o["symbolic"].__setitem__("P_dir_is_irreducible_QQ", False)),
        ("02_t1_P_inv_reducible", "results_t1.json", lambda o: o["symbolic"].__setitem__("P_inv_is_irreducible_QQ", False)),
        ("03_t1_P_dir_eq_P_inv", "results_t1.json", lambda o: o["symbolic"].__setitem__("P_dir_equals_P_inv", True)),
        ("04_t1_AM_GM_HM_corrupt", "results_t1.json", lambda o: o["symbolic"].__setitem__("self_dual_AM_GM_HM", ["1", "1/3", "1/4"])),
        ("05_t1_galois_pos_s_flipped", "results_t1.json", lambda o: o["symbolic"].__setitem__("galois_matches_mb_over_md_sigma", True)),
        ("06_t1_galois_neg_b_flipped", "results_t1.json", lambda o: o["symbolic"].__setitem__("galois_matches_mb_over_md_neg_b_sigma", False)),
        ("06b_t1_galois_neg_s_flipped", "results_t1.json", lambda o: o["symbolic"].__setitem__("galois_matches_mb_over_md_neg_s_sigma", True)),
        ("06c_t1_galois_kinv_neg_s_corrupt", "results_t1.json", lambda o: o["symbolic"]["galois_Kinv_at_151p28sqrt3"].__setitem__("(+d,-s,+b)", "0.6666666666666667")),
        ("06d_t1_cpp_kinv_neg_s_drift", "cpp_crosscheck.json", lambda o: o.__setitem__("t1_kinv_neg_s_at_151p", 0.6666666666666667)),
        ("06e_t1_prior_11212_missing", "results_t1.json", lambda o: o["symbolic"].__setitem__("prior_work_note", "omitted")),
        ("07_t1_Kinv_perturbed", "results_t1.json", lambda o: o["pdg2026_mixed"].__setitem__("K_inv", "0.666666")),
        ("08_t1_arb_not_monotone", "results_t1.json", lambda o: o["pdg2026_mixed"]["arb_box_1sigma"].__setitem__("monotone_certified", False)),
        ("09_t1_arb_box_misses_val", "results_t1.json", lambda o: o["pdg2026_mixed"]["arb_box_1sigma"].__setitem__("tight_upper", "0.660000")),
        ("10_t1_w_sum_nonzero", "results_t1.json", lambda o: o["pdg2026_mixed"].__setitem__("w_sum", "0.1")),
        ("11_t1_cpp_kinv_drift", "cpp_crosscheck.json", lambda o: o.__setitem__("t1_kinv_pdg26_mixed", 0.6650)),
        ("12_t1_cpp_sd_K_drift", "cpp_crosscheck.json", lambda o: o.__setitem__("t1_self_dual_K", 0.67)),
        ("13_t2_seiberg_anom_mismatch", "results_t2.json", lambda o: o["seiberg_thooft_anomalies_Nc3"][2]["magnetic"].__setitem__("SU(Nf)_L^3", "99")),
        ("14_t2_seiberg_abj_nonzero", "results_t2.json", lambda o: o["seiberg_thooft_anomalies_Nc3"][2].__setitem__("abj_zero", False)),
        ("15_t2_cs_global_anom_mismatch", "results_t2.json", lambda o: o["cacciapaglia_sannino_table2_audit"]["magnetic_global"].__setitem__("U(1)_AF^3", "1")),
        ("16_t2_cs_sm_anom_nonzero", "results_t2.json", lambda o: o["cacciapaglia_sannino_table2_audit"]["magnetic_sm_per_gen"].__setitem__("U(1)_Y^3", "1/3")),
        ("17_t2_kahler_cmax_corrupt", "results_t2.json", lambda o: o["kahler_obstruction"].__setitem__("c_max_linear_1sigma", "0.99")),
        ("18_t3_cs_hessian_not_pd", "results_t3.json", lambda o: o["cacciapaglia_sannino_decoupling"]["benchmark_M3_2TeV"].__setitem__("hessian_positive_definite", False)),
        ("19_t3_cpp_cs_hessian_neg", "cpp_crosscheck.json", lambda o: o.__setitem__("t3_cs_hessian_min_ev", -5.0)),
        ("20_t3_iss_2TeV_drift", "cpp_crosscheck.json", lambda o: o.__setitem__("t3_iss_kinv_2TeV", 0.666667)),
        ("21_t4_rk4_nonconv", "results_t4.json", lambda o: o.__setitem__("rk4_convergence_M_Pl_800_vs_1600", 1e-3)),
        ("22_t4_mu_cross_26_drift", "cpp_crosscheck.json", lambda o: o.__setitem__("t4_mu_cross_sm_pdg26_GeV", 50000.0)),
        ("23_t4_mssm_sign_reversed", "results_t4.json", lambda o: [r.__setitem__("Kinv_at_M_GUT", 0.650) for r in o["dual_threshold_grid_pdg2026"] if r["Lambda_S_GeV"] == 1e6 and r["tanb"] == 30.0]),
        ("24_t4_ahs_drift", "results_t4.json", lambda o: o["ahs_2025_mssm_pdg2024_comparison"][0].__setitem__("diff_3TeV", 0.05)),
        ("25_t5_so32_dim_corrupt", "results_t5.json", lambda o: o["so32_rivero_2024_audit"].__setitem__("branching_dim_sum", 495)),
        ("26_t5_diophantine_corrupt", "results_t5.json", lambda o: o["so32_rivero_2024_audit"].__setitem__("diophantine_unique_solution_N_ku_kd", [4, 2, 3])),
        ("27_t5_cw_ferm_not_global", "results_t5.json", lambda o: o["coleman_weinberg_phase"].__setitem__("fermion_10p86_is_global_min", False)),
        ("28_psa_non_200", "primary_sources_audit.json", lambda o: o["sources"][0].__setitem__("http_status", 404)),
        ("29_t2_scope_note_overclaim", "results_t2.json", lambda o: o.__setitem__("scope_note", "dynamical realization")),
        ("30_t3_scope_note_overclaim", "results_t3.json", lambda o: o.__setitem__("scope_note", "dynamical realization")),
        ("31_t4_prior_11212_missing", "results_t4.json", lambda o: o["prior_work_comparison_11212"].__setitem__("prior_work_note", "omitted")),
        ("32_t5_scope_note_overclaim", "results_t5.json", lambda o: o.__setitem__("scope_note", "dynamical realization")),
    ]

    passed = 0
    for name, rel, mut in tests:
        nm, rejected, rc = mutate_and_expect_fail(name, rel, mut, base_data)
        status = "REJECTED_OK" if rejected else "MISSED_BUG"
        print(f"  [{status}] {nm} (exit={rc})")
        if rejected:
            passed += 1

    # Also verify -O and PYTHONOPTIMIZE=1 are refused!
    p_opt1 = subprocess.run(
        [sys.executable, "-O", "-B", str(ROOT / "verify.py")],
        capture_output=True, text=True, check=False,
    )
    env_opt = dict(os.environ)
    env_opt["PYTHONOPTIMIZE"] = "1"
    p_opt2 = subprocess.run(
        [sys.executable, "-B", str(ROOT / "verify.py")],
        capture_output=True, text=True, check=False, env=env_opt,
    )
    opt_refused = (p_opt1.returncode == 2) and (p_opt2.returncode == 2)
    print(f"  [{'REFUSED_OK' if opt_refused else 'MISSED_BUG'}] 37_python_minus_O (exit={p_opt1.returncode})")
    print(f"  [{'REFUSED_OK' if opt_refused else 'MISSED_BUG'}] 38_PYTHONOPTIMIZE_1 (exit={p_opt2.returncode})")
    total = len(tests) + 2
    passed += (2 if opt_refused else 0)
    print(f"TAMPER_SUITE={passed}/{total}_REJECTED")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
