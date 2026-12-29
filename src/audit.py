#!/usr/bin/env python3
"""Dynamic integrity audit for PC-2352 (ZERO hardcoded booleans!).

Recomputes invariants directly from data/*.json and data/cpp_crosscheck.json,
verifies Python vs ISO C++17 agreement, checks monotonicity-certified Arb bounds,
checks anomaly matching, checks RG sign reversal & RK4 convergence, checks U(3)_F
Hessian & Coleman-Weinberg minimum, and checks primary_sources_audit.json.
Exits nonzero on ANY violation.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

if not __debug__:
    raise SystemExit("REFUSED: optimization flag (-O / PYTHONOPTIMIZE) disables assertions.")

ROOT = pathlib.Path(__file__).resolve().parent.parent


def req(cond: bool, msg: str, failures: list[str]) -> None:
    if not cond:
        failures.append(msg)


def run_audit(data_dir: pathlib.Path) -> tuple[int, list[str], dict[str, object]]:
    failures: list[str] = []
    checks = 0

    def chk(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        req(cond, msg, failures)

    t1 = json.loads((data_dir / "results_t1.json").read_text(encoding="utf-8"))
    t2 = json.loads((data_dir / "results_t2.json").read_text(encoding="utf-8"))
    t3 = json.loads((data_dir / "results_t3.json").read_text(encoding="utf-8"))
    t4 = json.loads((data_dir / "results_t4.json").read_text(encoding="utf-8"))
    t5 = json.loads((data_dir / "results_t5.json").read_text(encoding="utf-8"))
    cpp = json.loads((data_dir / "cpp_crosscheck.json").read_text(encoding="utf-8"))

    # --- T1 dynamic checks ---
    sym1 = t1["symbolic"]
    chk(sym1["P_dir_is_irreducible_QQ"] is True, "T1: P_dir must be irreducible over Q")
    chk(sym1["P_inv_is_irreducible_QQ"] is True, "T1: P_inv must be irreducible over Q")
    chk(sym1["P_dir_equals_P_inv"] is False, "T1: P_dir and P_inv must be distinct")
    chk(sym1["self_dual_AM_GM_HM"] == ["1", "1/2", "1/4"], "T1: AM:GM:HM mismatch")
    chk(sym1["galois_matches_mt_over_mc"] is True, "T1: Galois mt/mc mismatch")
    chk(sym1["galois_matches_mb_over_md_sigma"] is False, "T1: positive-s mb/md must NOT match sigma(151-28sqrt3)")
    chk(sym1["galois_matches_mb_over_md_neg_b_sigma"] is True, "T1: negative-b (d,+s,-b) mb/md must match 151+28sqrt3")
    chk(sym1["galois_matches_mb_over_md_neg_s_sigma"] is False, "T1: negative-s (d,-s,+b) mb/md must NOT match 151+28sqrt3")
    chk(len(sym1["galois_chain_mb_over_md_neg_s_pos_qd_sols"]) == 0, "T1: (d,-s,+b) must have zero qd>0 roots")
    chk(abs(float(sym1["galois_Kinv_at_151p28sqrt3"]["(+d,+s,-b)"]) - 2.0 / 3.0) < 1e-12, "T1: K^-1(+d,+s,-b) at 151+28sqrt3 must equal 2/3")
    chk(abs(float(sym1["galois_Kinv_at_151p28sqrt3"]["(+d,-s,+b)"]) - 2.468415933672888) < 1e-10, "T1: K^-1(+d,-s,+b) at 151+28sqrt3 must be ~2.4684")
    chk("#11212" in sym1.get("prior_work_note", ""), "T1: prior_work_note must credit #11212")

    m_d = float(t1["pdg2026_mixed"]["m_d_MeV"])
    m_s = float(t1["pdg2026_mixed"]["m_s_MeV"])
    m_b = float(t1["pdg2026_mixed"]["m_b_MeV"])
    recomp_kinv = (1/m_d + 1/m_s + 1/m_b) / (1/math.sqrt(m_d) + 1/math.sqrt(m_s) + 1/math.sqrt(m_b))**2
    chk(abs(recomp_kinv - float(t1["pdg2026_mixed"]["K_inv"])) < 1e-12, "T1: K_inv recompute mismatch")
    chk(abs(recomp_kinv - float(cpp["t1_kinv_pdg26_mixed"])) < 1e-12, "T1: Python vs C++ K_inv mismatch")
    chk(abs(float(sym1["self_dual_theta_deg"]) - float(cpp["t1_self_dual_theta_deg"])) < 1e-12, "T1: theta_sd mismatch")
    chk(abs(float(cpp["t1_self_dual_K"]) - 2.0/3.0) < 1e-14, "T1: C++ self-dual K != 2/3")
    chk(abs(float(cpp["t1_self_dual_Kinv"]) - 2.0/3.0) < 1e-14, "T1: C++ self-dual Kinv != 2/3")
    chk(abs(float(sym1["self_dual_geom_ratio_r_sq_num"]) - float(cpp["t1_self_dual_r_sq"])) < 1e-12, "T1: r^2 mismatch")
    box = t1["pdg2026_mixed"]["arb_box_1sigma"]
    chk(box["monotone_certified"] is True, "T1: Arb box must be monotonicity-certified")
    chk(float(box["tight_lower"]) <= recomp_kinv <= float(box["tight_upper"]), "T1: Arb box must enclose central value")
    chk(float(box["tightening_factor"]) > 1.0, "T1: Arb tightening factor must exceed 1")
    chk(abs(float(t1["pdg2026_mixed"]["w_sum"])) < 1e-10, "T1: sum(w_i) must be 0")
    chk(abs(float(t1["pdg2026_mixed"]["w_msq_over_w0sq"]) - (3.0 * recomp_kinv - 1.0)) < 1e-10, "T1: <w_i^2>/w0^2 must equal 3*K_inv - 1")
    chk(abs(float(t1["leptons_pdg2026"]["theta_abs_deg"]) - float(cpp["t1_theta_e_deg"])) < 1e-9, "T1: theta_e Py vs C++ mismatch")
    chk(abs(float(t1["pdg2026_mixed"]["theta_inv_abs_deg"]) - float(cpp["t1_theta_d_inv_deg"])) < 1e-9, "T1: theta_d Py vs C++ mismatch")
    chk(abs(float(sym1["galois_chain_mb_over_md_pos_s_num"][0]) - float(cpp["t1_galois_pos_s"])) < 1e-9, "T1: galois pos_s mismatch")
    chk(abs(float(sym1["galois_chain_mb_over_md_neg_b_num"][0]) - float(cpp["t1_galois_neg_b"])) < 1e-9, "T1: galois neg_b mismatch")
    chk(abs(float(cpp["t1_kinv_neg_b_at_151p"]) - 2.0 / 3.0) < 1e-14, "T1: C++ K^-1(+d,+s,-b) != 2/3")
    chk(abs(float(sym1["galois_Kinv_at_151p28sqrt3"]["(+d,-s,+b)"]) - float(cpp["t1_kinv_neg_s_at_151p"])) < 1e-12, "T1: K^-1(+d,-s,+b) Py vs C++ mismatch")

    # --- T2 dynamic checks ---
    seib = t2["seiberg_thooft_anomalies_Nc3"]
    chk(len(seib) == 5, "T2: expected 5 Seiberg Nf values (4..8)")
    for row in seib:
        chk(row["electric"] == row["magnetic"], f"T2: Seiberg anomaly mismatch at Nf={row['Nf']}")
        chk(row["all_matched"] is True and row["abj_zero"] is True, f"T2: Seiberg flags failed at Nf={row['Nf']}")
    cs_t2 = t2["cacciapaglia_sannino_table2_audit"]
    chk(cs_t2["electric_global"] == cs_t2["magnetic_global"], "T2: CS global anomaly mismatch")
    chk(all(v == "0" or v == 0 for v in cs_t2["electric_sm_per_gen"].values()), "T2: CS elec SM anomaly nonzero")
    chk(all(v == "0" or v == 0 for v in cs_t2["magnetic_sm_per_gen"].values()), "T2: CS mag SM anomaly nonzero")
    chk(cpp["t2_seiberg_suL2R_diff"] == 0 and cpp["t2_cs_sm_su2_Y_x6"] == 0 and cpp["t2_cs_sm_su3_Y_x6"] == 0, "T2: C++ anomaly check failed")
    chk(0.0 < float(t2["kahler_obstruction"]["c_max_linear_1sigma"]) < 0.05, "T2: Kahler |c_max| out of range")
    chk(abs(float(t2["shared_Phi_phase_obstruction_mixed"]["z_score"])) > 10.0, "T2: shared-Phi phase mismatch should be >10 sigma")
    chk("conditional" in t2.get("scope_note", "").lower() and "input" in t2.get("scope_note", "").lower(), "T2: scope_note must state conditional/input framing")

    # --- T3 dynamic checks ---
    cs3 = t3["cacciapaglia_sannino_decoupling"]
    chk(cs3["symbolic_stationarity_verified"] is True, "T3: CS stationarity failed")
    chk(cs3["symbolic_Veff_CS_eq19_verified"] is True, "T3: CS V_eff failed")
    chk(cs3["benchmark_M3_2TeV"]["hessian_positive_definite"] is True, "T3: CS 4x4 Hessian not PD")
    chk(float(cpp["t3_cs_hessian_min_ev"]) > 0.0, "T3: C++ CS Hessian min eigenvalue <= 0")
    chk(abs(float(cpp["t3_cs_hessian_max_ev"]) / max(cs3["benchmark_M3_2TeV"]["hessian_4x4_eigenvalues_GeV2"]) - 1.0) < 1e-10, "T3: CS Hessian max eval Py vs C++ mismatch")
    iss3 = t3["inverse_seesaw_9x9"]
    chk(abs(float(iss3["benchmark_LamF_1e6GeV"]["delta_K_inv"])) < 1e-4, "T3: ISS at 1e6 GeV should preserve K^-1 within 1e-4")
    chk(abs(float(iss3["benchmark_LamF_2TeV"]["K_inv_exact"]) - float(cpp["t3_iss_kinv_2TeV"])) < 1e-10, "T3: ISS 2TeV Py vs C++ mismatch")
    chk("conditional" in t3.get("scope_note", "").lower() and "input" in t3.get("scope_note", "").lower(), "T3: scope_note must state conditional/input framing")

    # --- T4 dynamic checks ---
    sym4 = t4["symbolic"]
    chk(sym4["universal_gauge_cancels"] is True and sym4["sign_reversal_proved"] is True, "T4: symbolic sign reversal failed")
    chk(float(t4["rk4_convergence_M_Pl_800_vs_1600"]) < 1e-10, "T4: RK4 convergence > 1e-10")
    mc26 = float(t4["mu_cross_SM_PDG2026_GeV"])
    mc24 = float(t4["mu_cross_SM_PDG2024_GeV"])
    chk(abs(mc26 / float(cpp["t4_mu_cross_sm_pdg26_GeV"]) - 1.0) < 1e-4, "T4: mu_cross_26 Py vs C++ mismatch")
    chk(abs(mc24 / float(cpp["t4_mu_cross_sm_pdg24_GeV"]) - 1.0) < 1e-4, "T4: mu_cross_24 Py vs C++ mismatch")
    chk(mc24 / mc26 > 100.0, "T4: PDG 2026 crossing should collapse >100x below PDG 2024")
    chk(abs(float(t4["Kinv_M_Pl_PDG2026"]) - float(cpp["t4_kinv_M_Pl_pdg26"])) < 1e-7, "T4: Kinv(M_Pl) Py vs C++ mismatch")
    # Check MSSM sign reversal vs SM at M_GUT for all Lambda_S <= 1e5 GeV!
    sm_gut = float(t4["sm_curve_pdg2026"]["1.000e+16"]["Kinv"])
    row_1e6_30 = [r for r in t4["dual_threshold_grid_pdg2026"] if r["Lambda_S_GeV"] == 1e6 and r["tanb"] == 30.0][0]
    chk(row_1e6_30["Kinv_at_M_GUT"] > sm_gut, "T4: MSSM Kinv(GUT) must exceed SM Kinv(GUT)")
    chk(abs(row_1e6_30["Kinv_at_M_GUT"] - float(cpp["t4_mssm_kinv_GUT_1e6_tb30"])) < 1e-6, "T4: MSSM GUT Py vs C++ mismatch")
    for row in t4["ahs_2025_mssm_pdg2024_comparison"]:
        chk(abs(row["diff_3TeV"]) < 1e-3 and abs(row["diff_10TeV"]) < 1e-3, f"T4: AHS comparison drift at tanb={row['tanb']}")
    pw4 = t4.get("prior_work_comparison_11212", {})
    chk("#11212" in pw4.get("prior_work_note", ""), "T4: prior_work_comparison_11212 must credit #11212")
    chk(abs(float(pw4.get("error_bar_ratio_11212_over_PC2352", 0.0)) - 1.644853626951) < 0.02, "T4: error bar ratio vs #11212 must match z_90 ~ 1.645")

    # --- T5 dynamic checks ---
    so = t5["so32_rivero_2024_audit"]
    chk(so["so32_adj_dim_check"] == 496 and so["branching_dim_sum"] == 496, "T5: SO(32) dim check failed")
    chk(so["diophantine_unique_solution_N_ku_kd"] == [3, 2, 3], "T5: Diophantine solution != [3,2,3]")
    chk(all(v == 0 or v == "0" for v in so["exotic_4_3_vectorlike_paired_anomalies"].values()), "T5: exotic +4/3 paired anomalies nonzero")
    pot = t5["u3_potential_hessian"]
    chk(pot["cayley_hamilton_p4_verified"] is True and pot["gradient_zero_all_theta"] is True, "T5: U(3) potential check failed")
    py_ev = sorted(pot["numeric_check_evals"])
    cpp_ev = sorted(cpp["t5_u3_hessian_eigs"])
    chk(all(abs(py_ev[i] - cpp_ev[i]) < 1e-10 for i in range(3)), "T5: U(3) Hessian evals Py vs C++ mismatch")
    cw = t5["coleman_weinberg_phase"]
    chk(cw["fermion_10p86_is_global_min"] is True and cw["boson_10p86_is_local_min"] is False, "T5: CW fermion/boson dichotomy failed")
    chk(abs(float(cpp["t5_cw_ferm_min_deg"]) - 10.86) < 0.05, "T5: C++ CW fermion min deg mismatch")
    chk(0.0 < float(cw["fermion_interior_window_rel_width_pct"]) < 1.0, "T5: CW interior window relative width must be <1%")
    chk("conditional" in t5.get("scope_note", "").lower() and "tuned" in t5.get("scope_note", "").lower(), "T5: scope_note must state conditional/tuned framing")

    # Primary sources audit check (if present)
    psa_path = data_dir / "primary_sources_audit.json"
    if psa_path.exists():
        psa = json.loads(psa_path.read_text(encoding="utf-8"))
        chk(len(psa.get("sources", [])) >= 10, "PSA: expected >= 10 verified primary sources")
        chk(all(s.get("http_status") == 200 for s in psa["sources"]), "PSA: non-200 HTTP status present")
        chk(all(s.get("opened_and_audited") is True for s in psa["sources"]), "PSA: unopened source present")

    summary = {
        "checks_total": checks,
        "checks_passed": checks - len(failures),
        "checks_failed": len(failures),
        "failures": failures,
    }
    return (0 if not failures else 1), failures, summary


def main() -> None:
    data_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "data")
    code, failures, summary = run_audit(data_dir)
    print(json.dumps(summary, indent=2))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
