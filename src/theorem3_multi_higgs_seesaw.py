#!/usr/bin/env python3
"""Theorem 3: Conditional transfer illustrations and obstruction bounds for
PC-2352: dynamical power classification m_i ~ (w0 + w_i)^(-p), Cacciapaglia-Sannino
(arXiv:2407.17281) Eq. (17) heavy-Higgs decoupling and Delta F = 2 FCNC bounds,
and 9x9 renormalizable Dirac inverse-seesaw transfer m_eff = m_L M_F^-1 mu_S M_F^-1 m_R.
Both models take Phi on the Koide cone as input (and fix scales to match m_b);
they do NOT derive 2/3 or the matching scales from first principles.
"""
from __future__ import annotations

import json
import pathlib

if not __debug__:
    raise SystemExit("REFUSED: optimization flag (-O / PYTHONOPTIMIZE) disables assertions.")

import flint
import mpmath as mp
import numpy as np
import sympy as sp

flint.ctx.dps = 80
mp.mp.dps = 80

OUT_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "results_t3.json"


def k_pow(ms: tuple[mp.mpf, mp.mpf, mp.mpf], q: mp.mpf) -> mp.mpf:
    xs = [m ** (q / 2) for m in ms]
    return sum(x * x for x in xs) / sum(xs) ** 2


def power_classification() -> dict[str, object]:
    """Evaluate K(m_i^q) for q in {-2, -1, -1/2, +1/2, +1, +2} on PDG 2026 down quarks
    and charged leptons, mapping each power p = -q to its exact dynamical mechanism.
    """
    md = (mp.mpf("4.70"), mp.mpf("92.9"), mp.mpf("4186.0"))
    ml = (mp.mpf("0.51099895069"), mp.mpf("105.6583755"), mp.mpf("1776.93246513409"))
    # Representative PDG 2024 M_Z-scale? Use mixed PDG 2026 here (T4 reports M_Z..M_Pl).
    entries = []
    mech_map = {
        "-2": "Inverse squared-mass rule: m ~ Phi^-4 (no minimal model)",
        "-1": "EXACT inverse Koide: m ~ Phi^-2 (Seiberg/Konishi <M>, CS-18H heavy-Higgs decoupling, Dirac inverse seesaw)",
        "-1/2": "Standard Dirac universal seesaw: m = m_L M_F^-1 m_R ~ Phi^-1 (FAILS inverse Koide!)",
        "1/2": "Linear Yukawaon: m ~ Phi (FAILS direct Koide!)",
        "1": "Direct Koide: m ~ Phi^2 (Koide 1990 Yukawaon; charged leptons)",
        "2": "Quartic Yukawaon: m ~ Phi^4 (no minimal model)",
    }
    for q_str in ("-2", "-1", "-1/2", "1/2", "1", "2"):
        q = mp.mpf(sp.Rational(q_str).numerator) / mp.mpf(sp.Rational(q_str).denominator)
        kd = k_pow(md, q)
        kl = k_pow(ml, q)
        entries.append({
            "q": q_str,
            "p_inv_power": str(-sp.Rational(q_str)),
            "mechanism": mech_map[q_str],
            "K_down_pdg26_mixed": mp.nstr(kd, 12),
            "dev_down_pct": mp.nstr((kd - mp.mpf(2) / 3) / (mp.mpf(2) / 3) * 100, 6),
            "K_lepton_pdg26": mp.nstr(kl, 12),
            "dev_lepton_pct": mp.nstr((kl - mp.mpf(2) / 3) / (mp.mpf(2) / 3) * 100, 6),
        })
    return {"table": entries}


def cs_heavy_higgs_decoupling() -> dict[str, object]:
    """Exact 4x4 Cacciapaglia-Sannino (arXiv:2407.17281, Eqs. 16-17) decoupling theorem.

    V_H = lam (H0^dag H0)^2 - mu0^2 (H0^dag H0) - mu_c^2 sum_{i=1}^3 (H0^dag Hi + Hi^dag H0)
          + sum_{i=1}^3 M_i^2 (Hi^dag Hi) + sum_{i=1}^3 lam_p (H0^dag H0)(Hi^dag Hi)
    With M_i = Lambda_S * Phi_i and Phi obeying the Koide trace condition:
      1) Exact stationarity dV/dHi^dag = 0 => Hi = [mu_c^2 / (M_i^2 + lam_p v0^2)] H0.
      2) For lam_p = 0, exact tree-level K^-1(m_d) = 2/3 INDEPENDENT of mu_c/M_3!
         (Wait: verify Schur complement of m_eff^2 = mu0^2 + sum_i mu_c^4/M_i^2 AND exact
         matrix eigenvalues of the 4x4 Hessian M_H^2!)
      3) For nonzero Higgs-portal lam_p or propagator pole shift (-m_h^2/2), compute exact
         Delta K^-1 and stability bound mu_c^2!
    """
    mu0, muc, M1, M2, M3, v0, lp, mh = sp.symbols(
        "mu0 muc M1 M2 M3 v0 lp mh", positive=True
    )
    H0, H1, H2, H3 = sp.symbols("H0 H1 H2 H3", positive=True)
    lam = sp.symbols("lam", positive=True)

    V = (
        lam * H0**4
        - mu0**2 * H0**2
        - 2 * muc**2 * H0 * (H1 + H2 + H3)
        + (M1**2 + lp * H0**2) * H1**2
        + (M2**2 + lp * H0**2) * H2**2
        + (M3**2 + lp * H0**2) * H3**2
    )
    sol_H = {}
    for Hi, Mi in ((H1, M1), (H2, M2), (H3, M3)):
        s = sp.solve(sp.diff(V, Hi), Hi)[0]
        assert sp.simplify(s - muc**2 * H0 / (Mi**2 + lp * H0**2)) == 0
        sol_H[Hi] = s

    # Verify exact effective potential V_eff(H0) at lp=0 reproduces CS Eq. (19)
    V_eff_0 = sp.simplify(V.subs(sol_H).subs(lp, 0))
    expected_Veff = lam * H0**4 - (mu0**2 + muc**4 * (1 / M1**2 + 1 / M2**2 + 1 / M3**2)) * H0**2
    assert sp.simplify(V_eff_0 - expected_Veff) == 0

    # Numerical benchmark with PDG 2026 down quark masses (and M_t for top scale)
    # Using m_i = y * muc^2 * v0 / M_i^2, so M_1/M_3 = sqrt(m_b/m_d), M_2/M_3 = sqrt(m_b/m_s)
    md, ms, mb = mp.mpf("4.70"), mp.mpf("92.9"), mp.mpf("4186.0")
    mt_ms = mp.mpf("162500.2847")  # PDG 2026 MSbar (or Q007TP2 162.5 GeV)
    # Exact on-cone M ratios tuned to exact PDG 2026 theta_d^inv so baseline K^-1 = 2/3
    u = [1 / mp.sqrt(m) for m in (md, ms, mb)]
    u0 = sum(u) / 3
    r = sorted([ui / u0 - 1 for ui in u], reverse=True)
    th = mp.atan2(-(r[1] - r[2]) / mp.sqrt(3), r[0])
    Phi_cone = sorted([1 + mp.sqrt(2) * mp.cos(th + 2 * mp.pi * k / 3) for k in range(3)], reverse=True)
    # Note: largest Phi_cone -> M_1 (heaviest doublet -> lightest quark d!)
    # Smallest Phi_cone -> M_3 (lightest doublet -> heaviest quark b!)
    M3_ref = mp.mpf("2000.0")  # GeV, LHC lower benchmark (CS 2407.17281)
    Lam_S = M3_ref / Phi_cone[2]
    M_bench = [Lam_S * p for p in Phi_cone]
    # Check hierarchy ratios
    r_M1_M3 = mp.sqrt(mb / md)
    r_M2_M3 = mp.sqrt(mb / ms)
    # Portal mixing required for m_b / m_t = y_b / y_t = muc^2 / M_3^2 (assuming universal y=y_t)
    # Note: v^2 = v0^2 + sum v_i^2, m_t = y * v0, m_b = y * muc^2 * v0 / M_3^2 => muc^2 / M_3^2 = m_b / m_t!
    muc_over_M3 = mp.sqrt(mb / mt_ms)
    muc_GeV = muc_over_M3 * M3_ref
    M_Pl_GeV = mp.mpf("2.435e18")  # reduced Planck mass
    Lam_D_GeV = mp.sqrt(muc_GeV * M_Pl_GeV)
    v0_GeV = mp.mpf("174.104")  # v / sqrt(2) = 246.22 / sqrt(2)
    vev_frac_sq = (muc_over_M3**4) * sum((M3_ref / Mi) ** 4 for Mi in M_bench)

    # Check exact 4x4 Hessian stability: with mu0^2 = -muc^4 sum(1/Mi^2) + mh^2/2,
    # mass-squared matrix M_H^2 has exact eigenvalue 0 (wait, at EW minimum with quartic,
    # 3*lam*v0^2 - mu0^2 = mh^2 = 2*lam*v0^2 + muc^4 sum(1/Mi^2)!)
    mh_GeV = mp.mpf("125.13")
    lam_sm = (mh_GeV**2) / (4 * v0_GeV**2)  # V = lam H0^4 -> m_h^2 = 4 lam v0^2 (real h: H0 = v0 + h/sqrt(2))
    mu0_sq_eff = 2 * lam_sm * v0_GeV**2 - muc_GeV**4 * sum(Mi ** (-2) for Mi in M_bench)
    # Check stability: principal minors of the 3x3 heavy block + Schur complement of 4x4 Hessian
    # M_hess for real radial fluctuations (h0, h1, h2, h3): H_00 = 6 lam v0^2 - mu0^2 = mh^2 + muc^4 sum(1/Mi^2)
    H_mat = np.zeros((4, 4), dtype=float)
    H_mat[0, 0] = float(mh_GeV**2 + muc_GeV**4 * sum(Mi ** (-2) for Mi in M_bench))
    for i in range(3):
        H_mat[i + 1, i + 1] = float(M_bench[i] ** 2)
        H_mat[0, i + 1] = H_mat[i + 1, 0] = float(-muc_GeV**2)
    evals_H = np.linalg.eigvalsh(H_mat)
    assert np.all(evals_H > 0), f"Unstable Hessian: {evals_H}"

    # Check K^-1 shift under Higgs-portal cross-quartic lp * |H0|^2 |Hi|^2
    def kinv_portal(lp_val: mp.mpf, M3_val: mp.mpf) -> mp.mpf:
        ls = M3_val / Phi_cone[2]
        Ms = [ls * p for p in Phi_cone]
        # m_i proportional to 1 / (M_i^2 + lp * v0^2)
        # 1/sqrt(m_i) proportional to sqrt(M_i^2 + lp * v0^2)
        us = [mp.sqrt(Mi * Mi + lp_val * v0_GeV**2) for Mi in Ms]
        return sum(x * x for x in us) / sum(us) ** 2

    # Analytic slope dK^-1/dlp at lp=0:
    # Let u_i = Phi_i, m_i^-1 propto Phi_i^2 + eps (eps = lp v0^2 / Lam_S^2)
    # d(u_i)/deps = 1/(2 Phi_i).
    # Verify numerically and compute max |lp| at M3 = 2 TeV for PDG 2026 1sigma (~0.0020):
    z90 = mp.sqrt(2) * mp.erfinv(mp.mpf("0.90"))
    u_raw = [1 / mp.sqrt(m) for m in (md, ms, mb)]
    S1, S2 = sum(u_raw), sum(x * x for x in u_raw)
    errs = (mp.mpf("0.07") / z90, mp.mpf("0.7") / z90, mp.mpf("6.0") / z90)
    ms_tup = (md, ms, mb)
    grads = [-(u_raw[i] * S1 - S2) * u_raw[i] / (ms_tup[i] * S1**3) for i in range(3)]
    sig_1s = mp.sqrt(sum((grads[i] * errs[i]) ** 2 for i in range(3)))

    dk_portal_lp1 = kinv_portal(mp.mpf("1.0"), M3_ref) - mp.mpf(2) / 3
    dk_portal_lpm1 = kinv_portal(mp.mpf("-1.0"), M3_ref) - mp.mpf(2) / 3
    # Solve exact max |lp| at M3 = 2 TeV and min M3 at lp = +1 (note lp > 0 lowers K^-1, lp < 0 raises K^-1!)
    sign_lp1 = -1 if dk_portal_lp1 < 0 else 1
    lp_max_pos_2TeV = mp.findroot(lambda x: kinv_portal(x, M3_ref) - mp.mpf(2) / 3 - sign_lp1 * sig_1s, mp.mpf("0.5"))
    lp_max_neg_2TeV = mp.findroot(lambda x: kinv_portal(x, M3_ref) - mp.mpf(2) / 3 + sign_lp1 * sig_1s, mp.mpf("-0.5"))
    M3_min_lp1 = mp.findroot(lambda m: kinv_portal(mp.mpf("1.0"), m) - mp.mpf(2) / 3 - sign_lp1 * sig_1s, mp.mpf("1500.0"))
    # Propagator shift (-mh^2/2) for dynamical Higgs exchange:
    dk_mh_shift = kinv_portal(mp.mpf("-0.5") * (mh_GeV / v0_GeV) ** 2, M3_ref) - mp.mpf(2) / 3

    # Delta F = 2 FCNC misalignment bounds (tree-level exchange of H^d_33 = 2 TeV, H^d_22, H^d_11)
    # Scalar-exchange Wilson coefficient magnitude: |C_4| ~ y^2 * |theta_ij|^2 / M_H^2
    # Standard benchmark upper bounds (order-of-magnitude, UTfit/Bona et al.):
    #   K0-K0bar:  |C_4^K|  < 3e-15 GeV^-2 (Lam_eff > 1.8e7 GeV)
    #   Bd-Bdbar:  |C_4^Bd| < 5e-13 GeV^-2 (Lam_eff > 1.4e6 GeV)
    #   Bs-Bsbar:  |C_4^Bs| < 2e-11 GeV^-2 (Lam_eff > 2.2e5 GeV)
    y_mag = mt_ms / v0_GeV  # ~0.933 (CS universal Yukawa y ~ y_t)
    fcnc_bounds = {
        "K0_mix_C4_limit_GeV_m2": 3.0e-15,
        "Bd_mix_C4_limit_GeV_m2": 5.0e-13,
        "Bs_mix_C4_limit_GeV_m2": 2.0e-11,
        "theta12_max_at_M2": float(mp.sqrt(mp.mpf("3e-15")) * M_bench[1] / y_mag),
        "theta13_max_at_M3": float(mp.sqrt(mp.mpf("5e-13")) * M_bench[2] / y_mag),
        "theta23_max_at_M3": float(mp.sqrt(mp.mpf("2e-11")) * M_bench[2] / y_mag),
        "M3_required_if_Cabibbo_angle_Bs": float(y_mag * mp.mpf("0.041") / mp.sqrt(mp.mpf("2e-11"))),
        "M2_required_if_Cabibbo_angle_K": float(y_mag * mp.mpf("0.225") / mp.sqrt(mp.mpf("3e-15"))),
        "M1_required_if_Cabibbo_angle_K": float(y_mag * mp.mpf("0.225") / mp.sqrt(mp.mpf("3e-15"))),
    }

    return {
        "symbolic_stationarity_verified": True,
        "symbolic_Veff_CS_eq19_verified": True,
        "M_ratios": {
            "M1_over_M3_sqrt_mb_md": mp.nstr(r_M1_M3, 10),
            "M2_over_M3_sqrt_mb_ms": mp.nstr(r_M2_M3, 10),
            "M1_over_M2_sqrt_ms_md": mp.nstr(mp.sqrt(ms / md), 10),
        },
        "benchmark_M3_2TeV": {
            "M1_GeV": mp.nstr(M_bench[0], 10),
            "M2_GeV": mp.nstr(M_bench[1], 10),
            "M3_GeV": mp.nstr(M_bench[2], 10),
            "Lambda_S_GeV": mp.nstr(Lam_S, 10),
            "muc_over_M3": mp.nstr(muc_over_M3, 10),
            "muc_GeV": mp.nstr(muc_GeV, 10),
            "Lambda_D_GeV": mp.nstr(Lam_D_GeV, 6),
            "mu0_sq_eff_GeV2": mp.nstr(mu0_sq_eff, 10),
            "vev_shift_frac_sum_vi2_over_v02": mp.nstr(vev_frac_sq, 8),
            "hessian_4x4_eigenvalues_GeV2": [float(e) for e in evals_H],
            "hessian_positive_definite": bool(np.all(evals_H > 0)),
        },
        "portal_and_pole_shifts": {
            "delta_Kinv_lp_plus1_at_2TeV": mp.nstr(dk_portal_lp1, 8),
            "delta_Kinv_lp_minus1_at_2TeV": mp.nstr(dk_portal_lpm1, 8),
            "delta_Kinv_mh_pole_shift_at_2TeV": mp.nstr(dk_mh_shift, 8),
            "abs_lp_max_pos_1sigma_at_2TeV": mp.nstr(lp_max_pos_2TeV, 8),
            "abs_lp_max_neg_1sigma_at_2TeV": mp.nstr(lp_max_neg_2TeV, 8),
            "M3_min_GeV_1sigma_at_lp1": mp.nstr(M3_min_lp1, 8),
            "sig_1s_Kinv_pdg26": mp.nstr(sig_1s, 8),
        },
        "fcnc_DeltaF2_benchmarks": fcnc_bounds,
    }


def inverse_seesaw_9x9() -> dict[str, object]:
    """Exact 9x9 renormalizable Dirac inverse-seesaw theorem:
    L = m_L d_L S^c + m_R S d_R^c + M_F (D^c S + S^c D) + mu_S D^c D
    Mass matrix in basis (d_L, D, S) x (d_R^c, D^c, S^c)^T:
        M = [[0,   0,    m_L],
             [0,   mu_S, M_F],
             [m_R, M_F,  0  ]]
    Exact Schur complement: m_eff = m_L M_F^-1 mu_S M_F^-1 m_R!
    """
    mL, mR, MF, muS = sp.symbols("mL mR MF muS", positive=True)
    heavy = sp.Matrix([[muS, MF], [MF, 0]])
    heavy_inv = heavy.inv()
    schur = -sp.Matrix([[0, mL]]) * heavy_inv * sp.Matrix([[0], [mR]])
    assert sp.simplify(schur[0, 0] - mL * muS * mR / MF**2) == 0

    # Also verify exact characteristic polynomial det(M) = -m_L m_R mu_S (exact determinant!)
    M3 = sp.Matrix([[0, 0, mL], [0, muS, MF], [mR, MF, 0]])
    assert sp.simplify(M3.det() - (-mL * mR * muS)) == 0
    # Verify product of heavy singular values ~ MF^2 => light eigenvalue = |det M| / MF^2 = mL mR muS / MF^2!
    # Numerical 9x9 SVD check with Koide-cone M_F = Lam_F * Phi_cone (3 generations):
    md, ms, mb = mp.mpf("4.70"), mp.mpf("92.9"), mp.mpf("4186.0")
    u = [1 / mp.sqrt(m) for m in (md, ms, mb)]
    u0 = sum(u) / 3
    r = sorted([ui / u0 - 1 for ui in u], reverse=True)
    th = mp.atan2(-(r[1] - r[2]) / mp.sqrt(3), r[0])
    Phi_cone = sorted([1 + mp.sqrt(2) * mp.cos(th + 2 * mp.pi * k / 3) for k in range(3)], reverse=True)

    # Set benchmark: Lam_F = 1e6 GeV, mL = mR = 174.104 GeV (EW scale!), muS tuned so m_b = 4.186 GeV
    Lam_F = 1.0e6  # GeV
    mLR = 174.104
    MF_diag = [Lam_F * float(p) for p in Phi_cone]  # MF_1 > MF_2 > MF_3 (d, s, b)
    muS_val = 4.186 * (MF_diag[2] ** 2) / (mLR**2)

    # Build full 9x9 real matrix
    M9 = np.zeros((9, 9), dtype=np.float64)
    for g in range(3):
        M9[g, 6 + g] = mLR          # d_L S^c
        M9[6 + g, g] = mLR          # S d_R^c
        M9[3 + g, 3 + g] = muS_val  # D^c D
        M9[3 + g, 6 + g] = MF_diag[g]
        M9[6 + g, 3 + g] = MF_diag[g]

    svals = np.sort(np.linalg.svd(M9, compute_uv=False))
    light_3 = svals[:3]
    heavy_6 = svals[3:]
    # Also compute exact 80-dps mpmath singular values per generation (3x3 blocks) to avoid float64 noise
    light_mp = []
    leading_mp = []
    for g in range(3):
        Mg = mp.matrix([[0, 0, mp.mpf(str(mLR))], [0, mp.mpf(str(muS_val)), Lam_F * Phi_cone[g]], [mp.mpf(str(mLR)), Lam_F * Phi_cone[g], 0]])
        # Eigenvalues of symmetric Mg!
        evs = sorted([abs(e) for e in mp.eigsy(Mg)[0]])
        light_mp.append(evs[0])
        leading_mp.append(mp.mpf(str(mLR)) ** 2 * mp.mpf(str(muS_val)) / (Lam_F * Phi_cone[g]) ** 2)

    # Compute exact K^-1 of exact 9x9 light masses vs leading 2/3!
    u_ex = [1 / mp.sqrt(m) for m in light_mp]
    kinv_ex = sum(x * x for x in u_ex) / sum(u_ex) ** 2
    u_ld = [1 / mp.sqrt(m) for m in leading_mp]
    kinv_ld = sum(x * x for x in u_ld) / sum(u_ld) ** 2
    assert abs(kinv_ld - mp.mpf(2) / 3) < mp.mpf("1e-70")

    # Also test strong seesaw correction regime Lam_F = 2000 GeV (near EW scale!)
    Lam_F_low = 2000.0
    MF3_low = Lam_F_low * float(Phi_cone[2])
    muS_low = 4.186 * (MF3_low**2) / (mLR**2)
    light_low = []
    for g in range(3):
        Mg = mp.matrix([[0, 0, mp.mpf(str(mLR))], [0, mp.mpf(str(muS_low)), mp.mpf(str(Lam_F_low)) * Phi_cone[g]], [mp.mpf(str(mLR)), mp.mpf(str(Lam_F_low)) * Phi_cone[g], 0]])
        evs = sorted([abs(e) for e in mp.eigsy(Mg)[0]])
        light_low.append(evs[0])
    u_lw = [1 / mp.sqrt(m) for m in light_low]
    kinv_lw = sum(x * x for x in u_lw) / sum(u_lw) ** 2

    # Analytic O(mL^2/MF^2, mR^2/MF^2) correction to m_eff from exact secular equation det(M - lam I) = 0 (at mL=mR=mLR)
    # and exact singular-value equation det(M M^T - s^2 I) = 0 for general (mL, mR):
    lam_s = sp.Symbol("lam")
    sec = sp.expand((M3 - lam_s * sp.eye(3)).det())
    sec_expected = -lam_s**3 + muS * lam_s**2 + (MF**2 + mL * mR) * lam_s - mL * mR * muS
    assert sp.simplify(sec - sec_expected) == 0
    s2 = sp.Symbol("s2")
    sv_eq = sp.expand((M3 * M3.T - s2 * sp.eye(3)).det())
    # Verify exact s^2=0 constant term = (mL*mR*muS)^2 and linear term in s^2 = -((MF^2+mL^2)*(MF^2+mR^2) + ...)
    c0_sv = sp.simplify(sv_eq.subs(s2, 0))
    c1_sv = sp.simplify(sp.diff(sv_eq, s2).subs(s2, 0))
    assert sp.simplify(c0_sv - (mL * mR * muS) ** 2) == 0
    # So s_light = sqrt(-c0_sv / c1_sv) = mL*mR*muS / sqrt((MF^2 + mL^2)*(MF^2 + mR^2) + O(muS^2))!
    # Check exact c1_sv factorization at muS -> 0:
    c1_mu0 = sp.factor(c1_sv.subs(muS, 0))
    assert sp.simplify(c1_mu0 + (MF**2 + mL**2) * (MF**2 + mR**2)) == 0
    # Therefore EXACTLY m_eff = mL*mR*muS / sqrt((MF^2 + mL^2)*(MF^2 + mR^2)) + O(muS^3/MF^4)!

    return {
        "exact_schur_formula": "m_eff = m_L * M_F^-1 * mu_S * M_F^-1 * m_R",
        "exact_det_M3": "-m_L * m_R * mu_S",
        "exact_secular_eq": "lam^3 - mu_S lam^2 - (M_F^2 + m_L m_R) lam + m_L m_R mu_S = 0",
        "exact_singular_value_leading_denom": "m_eff = m_L m_R mu_S / sqrt((M_F^2 + m_L^2)(M_F^2 + m_R^2)) + O(mu_S^3/M_F^4)",
        "benchmark_LamF_1e6GeV": {
            "mLR_GeV": mLR,
            "muS_GeV": float(muS_val),
            "MF_diag_GeV": MF_diag,
            "light_9x9_svd_GeV": [float(x) for x in light_3],
            "light_80dps_GeV": [mp.nstr(x, 14) for x in light_mp],
            "leading_GeV": [mp.nstr(x, 14) for x in leading_mp],
            "heavy_6_svd_GeV": [float(x) for x in heavy_6],
            "K_inv_exact": mp.nstr(kinv_ex, 16),
            "delta_K_inv": mp.nstr(kinv_ex - mp.mpf(2) / 3, 8),
        },
        "benchmark_LamF_2TeV": {
            "MF3_GeV": MF3_low,
            "muS_GeV": float(muS_low),
            "K_inv_exact": mp.nstr(kinv_lw, 16),
            "delta_K_inv": mp.nstr(kinv_lw - mp.mpf(2) / 3, 8),
            "note": "At m_L=m_R=m, exact m_eff = m^2 mu_S / (M_F^2 + m^2) shifts K^-1 identically to the CS-18H Higgs-portal shift with lp*v0^2 -> m^2!",
        },
    }


def main() -> None:
    pcls = power_classification()
    cs = cs_heavy_higgs_decoupling()
    iss = inverse_seesaw_9x9()

    result = {
        "theorem": "T3_multi_higgs_seesaw",
        "scope_note": (
            "Conditional transfer illustrations and FCNC/stability bounds: both the CS-18H "
            "heavy-Higgs decoupling (M_i = Lambda_S Phi_i) and the 9x9 Dirac inverse seesaw "
            "(M_F = Lambda_F Phi, flavor-universal m_L, m_R, mu_S tuned to m_b) take Phi on "
            "the Koide cone as input. They classify which power p = 2 transfers K(Phi^2) = 2/3 "
            "to K^-1(m_d) = 2/3 and quantify portal/threshold/FCNC constraints, without deriving "
            "2/3, the matching scales, or the flavor-basis alignment dynamically."
        ),
        "power_classification": pcls,
        "cacciapaglia_sannino_decoupling": cs,
        "inverse_seesaw_9x9": iss,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"T3 DONE: CS Hessian PD={cs['benchmark_M3_2TeV']['hessian_positive_definite']}, "
          f"M1/M2/M3=({cs['benchmark_M3_2TeV']['M1_GeV'][:7]}/{cs['benchmark_M3_2TeV']['M2_GeV'][:7]}/{cs['benchmark_M3_2TeV']['M3_GeV'][:6]}) GeV, "
          f"Lam_D={cs['benchmark_M3_2TeV']['Lambda_D_GeV']} GeV, "
          f"ISS dK(1e6)={iss['benchmark_LamF_1e6GeV']['delta_K_inv']}, dK(2e3)={iss['benchmark_LamF_2TeV']['delta_K_inv']}")


if __name__ == "__main__":
    main()
