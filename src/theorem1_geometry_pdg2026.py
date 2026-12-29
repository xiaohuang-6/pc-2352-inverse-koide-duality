#!/usr/bin/env python3
"""Theorem 1: Exact algebraic geometry, Cremona/Hodge involution, self-dual
geometric progression (prior: accepted #11212 / PC-163), PDG 2024/2026 inverse
Koide Arb enclosures, Brannen phases, best-fit power exponent q*, and Galois
Eq. (7) sign-branch audit (prior: #11212; Rev. 1 fixes (d,s,-b) vs (d,-s,b)
label and explicitly evaluates K^-1(d,-s,b) ~ 2.4684) for PC-2352.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

if not __debug__:
    raise SystemExit("REFUSED: optimization flag (-O / PYTHONOPTIMIZE) disables assertions.")

import flint
import mpmath as mp
import sympy as sp

flint.ctx.dps = 80
mp.mp.dps = 80

OUT_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "results_t1.json"


def arb_str(x: flint.arb, digits: int = 18) -> str:
    return x.str(digits, more=False)


def arb_bounds(x: flint.arb, digits: int = 18) -> dict[str, str]:
    lo = x.lower()
    hi = x.upper()
    return {
        "mid": mp.nstr(mp.mpf(str(x.mid())), digits),
        "lower": mp.nstr(mp.mpf(lo.str(digits + 6, radius=False)), digits),
        "upper": mp.nstr(mp.mpf(hi.str(digits + 6, radius=False)), digits),
        "rad": f"{float(x.rad()):.3e}",
    }


def k_ratio_mp(ms: tuple[mp.mpf, mp.mpf, mp.mpf]) -> mp.mpf:
    s = sum(mp.sqrt(m) for m in ms)
    return sum(ms) / (s * s)


def k_inv_mp(ms: tuple[mp.mpf, mp.mpf, mp.mpf]) -> mp.mpf:
    return k_ratio_mp((1 / ms[0], 1 / ms[1], 1 / ms[2]))


def k_inv_arb(m1: flint.arb, m2: flint.arb, m3: flint.arb) -> flint.arb:
    i1, i2, i3 = 1 / m1, 1 / m2, 1 / m3
    s = i1.sqrt() + i2.sqrt() + i3.sqrt()
    return (i1 + i2 + i3) / (s * s)


def k_inv_monotone_box(
    m1: tuple[str, str], m2: tuple[str, str], m3: tuple[str, str]
) -> dict[str, object]:
    """Rigorous enclosure of K^-1 over box [m1_lo, m1_hi] x [m2_lo, m2_hi] x [m3_lo, m3_hi].

    Evaluates all 8 box corners with 80-dps Arb and checks monotonicity of
    d(K^-1)/d(u_i) (u_i = 1/sqrt(m_i)) over the ENTIRE box via Arb interval
    signs! If all three partial derivatives have definite sign on the box, the
    corner extrema are certified exact bounds (zero dependency bloat!).
    Otherwise falls back to the direct Arb box evaluation.
    """
    a1, b1 = flint.arb(m1[0]), flint.arb(m1[1])
    a2, b2 = flint.arb(m2[0]), flint.arb(m2[1])
    a3, b3 = flint.arb(m3[0]), flint.arb(m3[1])

    def hull(lo: flint.arb, hi: flint.arb) -> flint.arb:
        return lo.union(hi)

    h1, h2, h3 = hull(a1, b1), hull(a2, b2), hull(a3, b3)
    naive = k_inv_arb(h1, h2, h3)

    # u_i = 1/sqrt(m_i); Kinv = S2 / S1^2 where S1 = sum u_i, S2 = sum u_i^2
    # dKinv/du_i = 2*(u_i*S1 - S2) / S1^3
    u1, u2, u3 = 1 / h1.sqrt(), 1 / h2.sqrt(), 1 / h3.sqrt()
    S1 = u1 + u2 + u3
    S2 = u1 * u1 + u2 * u2 + u3 * u3
    derivs = [2 * (u * S1 - S2) / (S1 * S1 * S1) for u in (u1, u2, u3)]
    definite_signs = all(d.lower() > 0 or d.upper() < 0 for d in derivs)

    corners = []
    for x1 in (a1, b1):
        for x2 in (a2, b2):
            for x3 in (a3, b3):
                corners.append(k_inv_arb(x1, x2, x3))
    tight_lo = min(c.lower() for c in corners)
    tight_hi = max(c.upper() for c in corners)
    tight = tight_lo.union(tight_hi) if definite_signs else naive

    naive_width = float(naive.rad()) * 2.0
    tight_width = float(tight.rad()) * 2.0
    return {
        "monotone_certified": bool(definite_signs),
        "deriv_signs": [
            "+" if d.lower() > 0 else ("-" if d.upper() < 0 else "0") for d in derivs
        ],
        "tight_lower": mp.nstr(mp.mpf(tight_lo.str(22, radius=False)), 16),
        "tight_upper": mp.nstr(mp.mpf(tight_hi.str(22, radius=False)), 16),
        "tight_width": tight_width,
        "naive_width": naive_width,
        "tightening_factor": (naive_width / tight_width) if tight_width > 0 else 1.0,
    }


def brannen_params(ms: tuple[mp.mpf, mp.mpf, mp.mpf], inverse: bool = False) -> dict[str, mp.mpf]:
    xs = [1 / mp.sqrt(m) if inverse else mp.sqrt(m) for m in ms]
    xs_sorted = sorted(xs, reverse=True)  # x0 >= x1 >= x2
    c = sum(xs_sorted) / 3
    u = [x / c - 1 for x in xs_sorted]
    # Fit u_k = A cos(theta + 2*pi*k/3)
    ct = u[0]
    st = -(u[1] - u[2]) / mp.sqrt(3)
    A = mp.sqrt(ct * ct + st * st)
    th = mp.atan2(st, ct)
    # Canonical positive angle in [0, pi/3] (cos is even, permutation shifts by 2pi/3)
    th_abs = abs(th)
    return {
        "c": c,
        "A": A,
        "theta_rad": th,
        "theta_abs_rad": th_abs,
        "theta_deg": th * 180 / mp.pi,
        "theta_abs_deg": th_abs * 180 / mp.pi,
    }


def sigma_k_inv_linear(
    md: float, sd: float, ms: float, ss: float, mb: float, sb: float
) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    """Propagate Gaussian uncertainties on K^-1(d,s,b) via exact analytic gradient."""
    m = (mp.mpf(str(md)), mp.mpf(str(ms)), mp.mpf(str(mb)))
    s = (mp.mpf(str(sd)), mp.mpf(str(ss)), mp.mpf(str(sb)))
    val = k_inv_mp(m)
    u = [1 / mp.sqrt(x) for x in m]
    S1 = sum(u)
    S2 = sum(ui * ui for ui in u)
    # dK/dm_i = (dK/du_i) * (-1/(2 m_i^{3/2})) = [2(u_i S1 - S2)/S1^3] * (-u_i / (2 m_i))
    grads = [-(u[i] * S1 - S2) * u[i] / (m[i] * S1 * S1 * S1) for i in range(3)]
    var = sum((grads[i] * s[i]) ** 2 for i in range(3))
    return val, mp.sqrt(var), (val - mp.mpf(2) / 3) / mp.sqrt(var)


def sigma_theta_inv(
    md: float, sd: float, ms: float, ss: float, mb: float, sb: float
) -> tuple[mp.mpf, mp.mpf]:
    """Propagate Gaussian uncertainties on |theta_d^inv| (rad) via central finite diff at 80 dps."""
    vals = [mp.mpf(str(md)), mp.mpf(str(ms)), mp.mpf(str(mb))]
    errs = [mp.mpf(str(sd)), mp.mpf(str(ss)), mp.mpf(str(sb))]
    th0 = brannen_params((vals[0], vals[1], vals[2]), inverse=True)["theta_abs_rad"]
    var = mp.mpf(0)
    for i in range(3):
        h = vals[i] * mp.mpf("1e-25")
        vp = list(vals)
        vm = list(vals)
        vp[i] += h
        vm[i] -= h
        tp = brannen_params((vp[0], vp[1], vp[2]), inverse=True)["theta_abs_rad"]
        tm = brannen_params((vm[0], vm[1], vm[2]), inverse=True)["theta_abs_rad"]
        g = (tp - tm) / (2 * h)
        var += (g * errs[i]) ** 2
    return th0, mp.sqrt(var)


def symbolic_algebra() -> dict[str, object]:
    m1, m2, m3, Lam = sp.symbols("m1 m2 m3 Lambda", positive=True)
    x1, x2, x3 = sp.symbols("x1 x2 x3", positive=True)

    # Direct Koide quadratic in sqrt(m): e1(m) - 4*(x1*x2 + x2*x3 + x3*x1) = 0
    # Wait: (x1^2+x2^2+x3^2)/(x1+x2+x3)^2 = 2/3 <=> 3(x1^2+x2^2+x3^2) = 2(x1^2+x2^2+x3^2+2(x1x2+x2x3+x3x1))
    # <=> x1^2 + x2^2 + x3^2 - 4(x1x2 + x2x3 + x3x1) = 0
    q_dir = x1**2 + x2**2 + x3**2 - 4 * (x1 * x2 + x2 * x3 + x3 * x1)
    q_inv = sp.together(q_dir.subs({x1: 1 / x1, x2: 1 / x2, x3: 1 / x3}))
    q_inv_num, q_inv_den = sp.fraction(q_inv)
    assert sp.expand(q_inv_den - x1**2 * x2**2 * x3**2) == 0
    # Check elementary symmetric form: e2(m) = 4 * sqrt(e3(m)) * (x1 + x2 + x3)
    target_inv = (m2 * m3 + m3 * m1 + m1 * m2) - 4 * sp.sqrt(m1 * m2 * m3) * (x1 + x2 + x3)
    assert sp.expand(q_inv_num - target_inv.subs({m1: x1**2, m2: x2**2, m3: x3**2})) == 0

    # Eliminate square roots for direct Koide: prod_{s2,s3 in {+-1}} q_dir(x1, s2*x2, s3*x3)
    prod_dir = sp.Integer(1)
    for s2 in (1, -1):
        for s3 in (1, -1):
            prod_dir *= q_dir.subs({x2: s2 * x2, x3: s3 * x3})
    prod_dir_exp = sp.expand(prod_dir)
    # Substitute x_i^2 = m_i
    P_dir = sp.expand(prod_dir_exp.subs({x1**2: m1, x2**2: m2, x3**2: m3}))
    assert P_dir.free_symbols == {m1, m2, m3}, f"Unexpected sqrt left: {P_dir.free_symbols}"
    P_dir_fact = sp.factor(P_dir)
    # Verify exact Cremona involution iota: m_i -> Lam^2 / m_i
    P_inv_raw = sp.together(P_dir.subs({m1: Lam**2 / m1, m2: Lam**2 / m2, m3: Lam**2 / m3}))
    P_inv_num, P_inv_den = sp.fraction(P_inv_raw)
    P_inv = sp.expand(P_inv_num / Lam**8)
    assert sp.expand(P_inv_den - m1**4 * m2**4 * m3**4) == 0
    # Check degree and symmetry and exact relation between P_dir and P_inv!
    # Wait: check if P_dir is itself palindromic/self-reciprocal or distinct!
    is_P_self_reciprocal = sp.expand(P_inv - P_dir) == 0
    # Check degree-4 symmetric polynomial explicit formula:
    # q_dir = e1 - 4(x1x2+x2x3+x3x1); verify P_dir in elementary symmetric polynomials e1, e2, e3
    e1, e2, e3 = sp.symbols("e1 e2 e3")
    P_dir_sym, rem = sp.symmetrize(P_dir, (m1, m2, m3), formal=False)
    assert rem == 0
    # Map s1,s2,s3 symbols explicitly
    P_dir_elem = sp.factor(
        sp.Poly(P_dir_sym, *sorted(P_dir_sym.free_symbols, key=str)).as_expr()
    )
    # Double-check numerically that P_dir_sym evaluated at e1,e2,e3 equals P_dir
    sub_e = {sp.Symbol("s1"): m1 + m2 + m3, sp.Symbol("s2"): m1 * m2 + m2 * m3 + m3 * m1, sp.Symbol("s3"): m1 * m2 * m3}
    assert sp.expand(P_dir_sym.subs(sub_e) - P_dir) == 0
    # Compute explicit P_dir in (e1, e2, e3) via e1=m1+m2+m3, e2=..., e3=...
    # Verify exact closed form: (e1^2 - 16 e2)^2 ... wait compute directly!
    s1, s2, s3 = sp.Symbol("s1"), sp.Symbol("s2"), sp.Symbol("s3")
    P_dir_e = sp.expand(P_dir_sym)
    P_inv_sym, rem_i = sp.symmetrize(P_inv, (m1, m2, m3), formal=False)
    assert rem_i == 0
    P_inv_e = sp.expand(P_inv_sym)
    # Check P_dir irreducible over Q
    P_dir_is_irred = sp.Poly(P_dir, m1, m2, m3, domain="QQ").is_irreducible
    P_inv_is_irred = sp.Poly(P_inv, m1, m2, m3, domain="QQ").is_irreducible

    # Self-dual simultaneous theorem: K(x^2) = 2/3 AND K(x^-2) = 2/3
    th = sp.Symbol("theta", real=True)
    xs = [1 + sp.sqrt(2) * sp.cos(th + 2 * sp.pi * k / 3) for k in range(3)]
    ee1 = sp.simplify(sp.trigsimp(sum(xs)))
    ee2 = sp.simplify(sp.trigsimp(xs[0] * xs[1] + xs[1] * xs[2] + xs[2] * xs[0]))
    ee3 = sp.simplify(sp.trigsimp(xs[0] * xs[1] * xs[2]))
    assert ee1 == 3 and ee2 == sp.Rational(3, 2)
    kinv_th = sp.simplify(1 - 2 * ee1 * ee3 / ee2**2)
    cos3th = sp.solve(kinv_th - sp.Rational(2, 3), sp.cos(3 * th))[0]
    assert sp.simplify(cos3th - 5 * sp.sqrt(2) / 8) == 0

    x = sp.Symbol("x")
    sd_poly = sp.expand(8 * (x**3 - ee1 * x**2 + ee2 * x - sp.Rational(1, 8)))
    sd_fact = sp.factor(sd_poly)
    assert sd_fact == (2 * x - 1) * (4 * x**2 - 10 * x + 1)
    roots = sorted(sp.solve(sd_poly, x), key=lambda r: float(r.evalf()))
    # Verify exact geometric progression r = (5 + sqrt(21))/2
    r_geom = (5 + sp.sqrt(21)) / 2
    assert sp.simplify(roots[1] / roots[0] - r_geom) == 0
    assert sp.simplify(roots[2] / roots[1] - r_geom) == 0
    assert sp.simplify(roots[0] * roots[2] - roots[1] ** 2) == 0
    # Verify AM:GM:HM = 4:2:1
    am = sp.simplify(sum(roots) / 3)
    gm = sp.simplify((roots[0] * roots[1] * roots[2]) ** sp.Rational(1, 3))
    hm = sp.simplify(3 / sum(1 / r for r in roots))
    assert am == 1 and gm == sp.Rational(1, 2) and hm == sp.Rational(1, 4)
    # Verify both K = 2/3 and K^-1 = 2/3 on m_sd = roots^2 AND P_dir(m_sd) = P_inv(m_sd) = 0
    m_sd = [sp.simplify(r**2) for r in roots]
    assert sp.simplify(P_dir.subs({m1: m_sd[0], m2: m_sd[1], m3: m_sd[2]})) == 0
    assert sp.simplify(P_inv.subs({m1: m_sd[0], m2: m_sd[1], m3: m_sd[2]})) == 0

    # Also verify exact algebraic closure for m_t / m_c = 151 - 28*sqrt(3) (Rivero 2606.10060 Eq. 7)
    # Seed (0, a, b) satisfies K(0, a, b) = 2/3 <=> a + b = 4 sqrt(ab) <=> sqrt(b/a) = 2 +- sqrt(3)
    # => b/a = 7 +- 4 sqrt(3). Chain again: sqrt(c/a) = 2*sqrt(b/a) + sqrt(3*(b/a) - ...):
    # Wait: solve K(0, 1, u) = 2/3, then K(1, u, v) = 2/3, then K(-1, u, v) = 2/3!
    u_val = (2 + sp.sqrt(3)) ** 2  # 7 + 4 sqrt(3)
    assert sp.simplify(u_val - (7 + 4 * sp.sqrt(3))) == 0
    # Solve (1 + u + v) = 4*(sqrt(u) + sqrt(v) + sqrt(u*v)) with sqrt(u) = 2+sqrt(3), sqrt(v)=t
    t = sp.Symbol("t", positive=True)
    su = 2 + sp.sqrt(3)
    sol_t_pos = sp.solve(1 + su**2 + t**2 - 4 * (su + t + su * t), t)
    # Negative-s branch: (-1, u, v) => (-sqrt(1) + su + t)^2 = (3/2)(1 + su^2 + t^2)
    sol_t_neg = sp.solve(1 + su**2 + t**2 - 4 * (-su + t - su * t), t)
    # Pick exact (s, c, t) chain: q_s = -1, q_c = 2+sqrt(3) -> solve (-1, c, t) or (0, s, c) -> (-s, c, b) -> (c, b, t)?
    # Check: (7 + 4sqrt(3))^2 = 97 + 56sqrt(3), and (151 - 28sqrt(3)): compute exact (2+sqrt(3))*...
    v_test = sp.simplify(sp.expand((151 - 28 * sp.sqrt(3))))
    # Check K(1, 7+4sqrt(3), v_test) with negative sqrt on 1: q = (-1, 2+sqrt(3), sqrt(v_test))
    sv_exact = sp.simplify(sp.sqrt(151 - 28 * sp.sqrt(3)))
    # Check inverse ratio: 1/(151 + 28sqrt(3))? Compute conjugate!
    sigma_v = 151 + 28 * sp.sqrt(3)
    # Exact chain (0, s, c) -> (-s, c, b) -> (c, b, t):
    # (0, 1, u): q_s = 1, q_c = 2 + sqrt(3) (satisfies q_c^2 - 4 q_c + 1 = 0)
    # (-s, c, b): solve (-1 + q_c + q_b)^2 = (3/2)(1 + q_c^2 + q_b^2) => q_b = 2 + 2*sqrt(3)!
    qb_sym = sp.Symbol("qb", positive=True)
    qb_sols = [sp.simplify(s) for s in sp.solve(1 + su**2 + qb_sym**2 - 4 * (-su - qb_sym + su * qb_sym), qb_sym)]
    qb = qb_sols[0]
    assert sp.simplify(qb - (2 + 2 * sp.sqrt(3))) == 0
    mb_chain = sp.expand(qb**2)  # 16 + 8*sqrt(3)
    K_neg_scb = sp.simplify((1 + su**2 + qb**2) / (-1 + su + qb) ** 2)
    assert K_neg_scb == sp.Rational(2, 3)
    # Now chain (c, b, t): solve q_t^2 + q_b^2 + q_c^2 = 4(q_b q_c + q_c q_t + q_b q_t)
    qt_eq = t**2 + qb**2 + su**2 - 4 * (qb * su + su * t + qb * t)
    qt_sols = [sp.simplify(s) for s in sp.solve(qt_eq, t)]
    mt_over_mc_sols = [sp.simplify(sp.expand((s / su) ** 2)) for s in qt_sols]
    # Inverse tuple K^-1(m_d, m_s=1, m_b=mb_chain) = 2/3 for m_b/m_d.
    # Multiply inverse square-root charges (1/sqrt(m_d), 1/sqrt(m_s), 1/sqrt(m_b))
    # by sqrt(m_b) = qb: the rescaled charges for (d, s, b) are (qd, qb, 1)!
    # Check all three relevant sign assignments carefully:
    qinv_d = sp.Symbol("qd", positive=True)
    # 1) Positive charges (d, +s, +b) <-> (qd, +qb, +1):
    eq_inv_d_pos = qinv_d**2 + mb_chain + 1 - 4 * (qinv_d * qb + qinv_d + qb)
    qd_sols_pos = [sp.simplify(s) for s in sp.solve(eq_inv_d_pos, qinv_d)]
    mb_over_md_sols = [sp.simplify(sp.expand(s**2)) for s in qd_sols_pos]
    # 2) Negative-s charges (d, -s, +b) <-> (qd, -qb, +1):
    #    qd^2 + 4*(qb - 1)*qd + (qb^2 + 4*qb + 1) = 0 has ZERO positive roots qd > 0!
    #    (Its two negative roots are equivalent up to overall sign to (d, +s, -b).)
    eq_inv_d_neg_s = qinv_d**2 + mb_chain + 1 - 4 * (-qinv_d * qb + qinv_d - qb)
    qd_sols_neg_s = [sp.simplify(s) for s in sp.solve(eq_inv_d_neg_s, qinv_d)]
    mb_over_md_neg_s_sols = [sp.simplify(sp.expand(s**2)) for s in qd_sols_neg_s]
    assert len(qd_sols_neg_s) == 0, f"Expected no positive root for (d,-s,+b), got {qd_sols_neg_s}"
    # 3) Negative-b charges (d, +s, -b) <-> (qd, +qb, -1):
    #    THIS branch yields the Galois conjugate 151 + 28*sqrt(3)!
    eq_inv_d_neg_b = qinv_d**2 + mb_chain + 1 - 4 * (qinv_d * qb - qinv_d - qb)
    qd_sols_neg_b = [sp.simplify(s) for s in sp.solve(eq_inv_d_neg_b, qinv_d)]
    mb_over_md_neg_b_sols = [sp.simplify(sp.expand(s**2)) for s in qd_sols_neg_b]
    assert any(sp.simplify(s - (151 + 28 * sp.sqrt(3))) == 0 for s in mb_over_md_neg_b_sols)
    # Direct evaluation of K^-1 at (m_b/m_s = 16 + 8*sqrt(3), m_b/m_d = 151 + 28*sqrt(3))
    # for all four sign assignments (m_s = 1, m_b = qb^2, m_d = qb^2 / (151 + 28*sqrt(3))):
    mb_mp = mp.mpf(16) + 8 * mp.sqrt(3)
    ms_mp = mp.mpf(1)
    md_mp_151p = mb_mp / (mp.mpf(151) + 28 * mp.sqrt(3))
    def kinv_signed(sd: int, ss: int, sb: int) -> mp.mpf:
        u_d_s = sd / mp.sqrt(md_mp_151p)
        u_s_s = ss / mp.sqrt(ms_mp)
        u_b_s = sb / mp.sqrt(mb_mp)
        return (1 / md_mp_151p + 1 / ms_mp + 1 / mb_mp) / (u_d_s + u_s_s + u_b_s) ** 2
    kinv_pos_sb_151p = kinv_signed(1, 1, 1)
    kinv_neg_b_151p = kinv_signed(1, 1, -1)
    kinv_neg_s_151p = kinv_signed(1, -1, 1)
    kinv_neg_d_151p = kinv_signed(-1, 1, 1)
    assert abs(kinv_neg_b_151p - mp.mpf(2) / 3) < mp.mpf("1e-70")
    assert abs(kinv_neg_s_151p - mp.mpf("2.468415933672888")) < mp.mpf("1e-12")
    # Exact symbolic confirmation that K^-1(d, +s, -b) == 2/3 at 151 + 28*sqrt(3)
    qd_151p = sp.sqrt(151 + 28 * sp.sqrt(3))
    assert sp.simplify((qd_151p**2 + qb**2 + 1) / (qd_151p + qb - 1)**2 - sp.Rational(2, 3)) == 0
    # And check K^-1(m_d, m_c, m_b) = 2/3 (different tuple!) gives 151 - 28*sqrt(3) = 102.502577:
    qc_inv = sp.simplify(qb / su)
    eq_inv_dcb = qinv_d**2 + qc_inv**2 + 1 - 4 * (qinv_d * qc_inv + qinv_d + qc_inv)
    mb_over_md_dcb = [float(sp.expand(s**2).evalf()) for s in sp.solve(eq_inv_dcb, qinv_d)]

    # Check K(m_c, m_b, m_t) directly on exact seed (c=1, b=mb_chain/u_val):
    return {
        "prior_work_note": (
            "Accepted #11212 (PC-163) already established the self-dual geometric progression "
            "(theta_sd=9.295189 deg, r^2=(23+5*sqrt(21))/2) and the Eq. (7) wrong-sign branch "
            "(151+/-28*sqrt(3), positive-branch 650.4292). New in Theorem 1 here: explicit irreducible "
            "degree-4 P_dir and Cremona-dual degree-8 P_inv polynomials over Q, 90% CL->1sigma rescaled "
            "PDG 2026 Arb enclosure and charges/q*/theta_d^inv, nested-radical closed form for 650.4292, "
            "and explicit (d,-s,+b) ~ 2.4684 sign-audit regression check (Rev. 1 fix for (d,+s,-b))."
        ),
        "P_dir_in_e1e2e3": str(P_dir_e),
        "P_inv_in_e1e2e3": str(P_inv_e),
        "P_dir_degree": 4,
        "P_inv_degree": 8,
        "P_dir_is_irreducible_QQ": bool(P_dir_is_irred),
        "P_inv_is_irreducible_QQ": bool(P_inv_is_irred),
        "P_dir_equals_P_inv": bool(is_P_self_reciprocal),
        "P_dir_factored_m": str(P_dir_fact),
        "self_dual_cubic": str(sd_poly),
        "self_dual_cubic_factored": str(sd_fact),
        "self_dual_cos3theta": str(cos3th),
        "self_dual_sin3theta": str(sp.simplify(sp.sqrt(1 - cos3th**2))),
        "self_dual_theta_deg": float(mp.acos(mp.mpf(5) * mp.sqrt(2) / 8) / 3 * 180 / mp.pi),
        "self_dual_x_roots_exact": [str(r) for r in roots],
        "self_dual_x_roots_num": [mp.nstr(mp.mpf(str(r.evalf(50))), 20) for r in roots],
        "self_dual_m_ratios_exact": [str(sp.simplify(m_sd[i] / m_sd[1])) for i in range(3)],
        "self_dual_geom_ratio_r_sq_exact": str(sp.simplify(r_geom**2)),
        "self_dual_geom_ratio_r_sq_num": mp.nstr(mp.mpf(str((r_geom**2).evalf(50))), 20),
        "self_dual_AM_GM_HM": ["1", "1/2", "1/4"],
        "galois_chain_mc_over_ms": str(u_val),
        "galois_chain_mb_over_ms": str(mb_chain),
        "galois_chain_mt_over_mc_sols": [str(s) for s in mt_over_mc_sols],
        "galois_chain_mb_over_md_sols": [str(s) for s in mb_over_md_sols],
        "galois_chain_mb_over_md_pos_s_num": [float(s.evalf()) for s in mb_over_md_sols],
        "galois_chain_mb_over_md_neg_b_sols": [str(s) for s in mb_over_md_neg_b_sols],
        "galois_chain_mb_over_md_neg_b_num": [float(s.evalf()) for s in mb_over_md_neg_b_sols],
        "galois_chain_mb_over_md_neg_s_pos_qd_sols": [str(s) for s in mb_over_md_neg_s_sols],
        "galois_chain_mb_over_md_dcb_num": mb_over_md_dcb,
        "galois_Kinv_at_151p28sqrt3": {
            "(+d,+s,+b)": mp.nstr(kinv_pos_sb_151p, 16),
            "(+d,+s,-b)": mp.nstr(kinv_neg_b_151p, 16),
            "(+d,-s,+b)": mp.nstr(kinv_neg_s_151p, 16),
            "(-d,+s,+b)": mp.nstr(kinv_neg_d_151p, 16),
        },
        "galois_rivero_eq7_151_minus_28sqrt3": mp.nstr(mp.mpf(151) - 28 * mp.sqrt(3), 15),
        "galois_rivero_eq7_sigma_151_plus_28sqrt3": mp.nstr(mp.mpf(151) + 28 * mp.sqrt(3), 15),
        "galois_matches_mt_over_mc": any(
            sp.simplify(s - (151 - 28 * sp.sqrt(3))) == 0 for s in mt_over_mc_sols
        ),
        "galois_matches_mb_over_md_sigma": any(
            sp.simplify(s - (151 + 28 * sp.sqrt(3))) == 0 for s in mb_over_md_sols
        ),
        "galois_matches_mb_over_md_neg_b_sigma": any(
            sp.simplify(s - (151 + 28 * sp.sqrt(3))) == 0 for s in mb_over_md_neg_b_sols
        ),
        "galois_matches_mb_over_md_neg_s_sigma": any(
            sp.simplify(s - (151 + 28 * sp.sqrt(3))) == 0 for s in mb_over_md_neg_s_sols
        ),
        "galois_matches_mb_over_md_unsigma": any(
            sp.simplify(s - (151 - 28 * sp.sqrt(3))) == 0 for s in mb_over_md_sols
        ),
    }


def main() -> None:
    sym = symbolic_algebra()

    # Exact PDG 2026 values from pdgapi.lbl.gov (edition 2026)
    # Note: Q001M, Q003M, Q005M are reported at 90% CL (1 sigma = err / 1.6448536269514722)
    z90 = float(mp.sqrt(2) * mp.erfinv(mp.mpf("0.90")))
    pdg26 = {
        "m_d_MeV": 4.70, "err90_d": 0.07,
        "m_s_MeV": 92.9, "err90_s": 0.7,
        "m_b_MeV": 4186.0, "err90_b": 6.0,
        "m_c_MeV": 1272.9, "err90_c": 4.5,
        "m_u_MeV": 2.16, "err90_u": 0.07,
        "M_t_GeV": 172.6035595874743, "err1s_t": 0.272,
        "mb_over_ms_Q005A00": 53.87683811928053, "err1s_mb_ms": 0.1172418913691991,
        "m_e_MeV": 0.51099895069, "err_e": 1.6e-10,
        "m_mu_MeV": 105.6583755, "err_mu": 2.3e-6,
        "m_tau_MeV": 1776.93246513409, "err_tau": 0.08625,
    }
    # PDG 2024 (from arXiv:2510.01312 Eq. 2024 and PDG 2024 summary: 90% CL -> 4.70+-0.07, 93.5+-0.8, 4183+-7)
    pdg24 = {
        "m_d_MeV": 4.70, "err90_d": 0.07,
        "m_s_MeV": 93.5, "err90_s": 0.8,
        "m_b_MeV": 4183.0, "err90_b": 7.0,
        "m_c_MeV": 1273.0, "err90_c": 4.6,
        "m_t_ms_GeV": 162.69,
    }

    # Mixed-scale evaluation (direct PDG inputs)
    d26_1s = pdg26["err90_d"] / z90
    s26_1s = pdg26["err90_s"] / z90
    b26_1s = pdg26["err90_b"] / z90

    kinv_26_mixed, sig_26_mixed, z_26_mixed = sigma_k_inv_linear(
        pdg26["m_d_MeV"], d26_1s, pdg26["m_s_MeV"], s26_1s, pdg26["m_b_MeV"], b26_1s
    )
    box_26_1s = k_inv_monotone_box(
        (str(pdg26["m_d_MeV"] - d26_1s), str(pdg26["m_d_MeV"] + d26_1s)),
        (str(pdg26["m_s_MeV"] - s26_1s), str(pdg26["m_s_MeV"] + s26_1s)),
        (str(pdg26["m_b_MeV"] - b26_1s), str(pdg26["m_b_MeV"] + b26_1s)),
    )
    box_26_90 = k_inv_monotone_box(
        ("4.63", "4.77"), ("92.2", "93.6"), ("4180", "4192")
    )

    # PDG 2024 mixed-scale
    d24_1s = pdg24["err90_d"] / z90
    s24_1s = pdg24["err90_s"] / z90
    b24_1s = pdg24["err90_b"] / z90
    kinv_24_mixed, sig_24_mixed, z_24_mixed = sigma_k_inv_linear(
        pdg24["m_d_MeV"], d24_1s, pdg24["m_s_MeV"], s24_1s, pdg24["m_b_MeV"], b24_1s
    )

    # Charged leptons PDG 2026
    ml = (mp.mpf(str(pdg26["m_e_MeV"])), mp.mpf(str(pdg26["m_mu_MeV"])), mp.mpf(str(pdg26["m_tau_MeV"])))
    kl_26 = k_ratio_mp(ml)
    kl_inv_26 = k_inv_mp(ml)
    br_l = brannen_params(ml, inverse=False)

    # Down quarks Brannen parameters (mixed scale PDG 2026)
    md26_tup = (mp.mpf("4.70"), mp.mpf("92.9"), mp.mpf("4186.0"))
    br_d_mixed = brannen_params(md26_tup, inverse=True)
    th_d_mixed, sig_th_d_mixed = sigma_theta_inv(4.70, d26_1s, 92.9, s26_1s, 4186.0, b26_1s)
    k_direct_d_mixed = k_ratio_mp(md26_tup)

    # Inverse Koide charges (w0, w1, w2, w3) normalized to w0 = 1/sqrt(6) (unit norm: sum w_i^2 = 1/2, w0^2 = 1/6)
    u_d = [1 / mp.sqrt(m) for m in md26_tup]
    u_mean = sum(u_d) / 3
    w0 = mp.mpf(1) / mp.sqrt(6)
    ws = [w0 * (u / u_mean - 1) for u in u_d]
    # M^(d) = (u_mean / w0)^-2 = 6 * (u_mean)^-2? Wait: m_i = M^(d) / (w0 + w_i)^2 = (M^(d) w0^-2) / (u_i / u_mean)^2
    # => M^(d) * w0^-2 = u_mean^-2, M^(d) = 6 * u_mean^-2! Wait check: M^(d) / (w0 + w_i)^2 = (u_mean^-2 * w0^2) / (w0^2 * u_i^2 / u_mean^2) = u_i^-2 = m_i!
    Md_w0_m2_MeV = u_mean ** (-2)
    Md_MeV = (w0 / u_mean) ** 2

    # Check best-fit exponent q* where K(m_i^q) = 2/3
    q_star_d_mixed = mp.findroot(
        lambda q: k_ratio_mp((md26_tup[0] ** q, md26_tup[1] ** q, md26_tup[2] ** q)) - mp.mpf(2) / 3,
        mp.mpf("-1.0"),
    )
    q_star_l = mp.findroot(
        lambda q: k_ratio_mp((ml[0] ** q, ml[1] ** q, ml[2] ** q)) - mp.mpf(2) / 3,
        mp.mpf("1.0"),
    )

    # Check m_d prediction from K^-1 = 2/3 at mixed scale vs PDG 2026
    # Given m_s, m_b, solve K^-1(m_d, m_s, m_b) = 2/3 for m_d (small mass branch -> large 1/sqrt(m_d))
    us = 1 / mp.sqrt(mp.mpf("92.9"))
    ub = 1 / mp.sqrt(mp.mpf("4186.0"))
    # u_d^2 + us^2 + ub^2 = 4*(u_d*us + u_d*ub + us*ub) => u_d^2 - 4(us+ub)u_d + (us^2+ub^2-4*us*ub) = 0
    B_c = 2 * (us + ub)
    disc_c = B_c * B_c - (us * us + ub * ub - 4 * us * ub)
    ud_pred = B_c + mp.sqrt(disc_c)
    md_pred_mixed = 1 / (ud_pred * ud_pred)

    # Check experimental m_t(m_t) / m_c(m_c) vs 151 - 28*sqrt(3)
    exp_mt_mc_24 = mp.mpf("162690") / mp.mpf("1273.0")
    # Also check Q007TP2: 162.50 GeV / 1.2729 GeV
    exp_mt_mc_26 = mp.mpf("162500.2847") / mp.mpf("1272.9")
    exp_mb_md_26 = mp.mpf("4186.0") / mp.mpf("4.70")
    val_151m = mp.mpf(151) - 28 * mp.sqrt(3)
    val_151p = mp.mpf(151) + 28 * mp.sqrt(3)

    # Phase comparison (mixed scale; Theorem 4 updates this at common scale mu = M_Z .. M_Pl)
    delta_theta_rad = br_d_mixed["theta_abs_rad"] - br_l["theta_abs_rad"]
    delta_theta_deg = delta_theta_rad * 180 / mp.pi
    delta_theta_sigma = delta_theta_rad / sig_th_d_mixed
    delta_theta_sd_deg = (br_d_mixed["theta_abs_rad"] - mp.acos(mp.mpf(5) * mp.sqrt(2) / 8) / 3) * 180 / mp.pi

    result = {
        "theorem": "T1_geometry_pdg2026",
        "symbolic": sym,
        "z_90_to_1sigma": round(z90, 12),
        "pdg2026_mixed": {
            "m_d_MeV": pdg26["m_d_MeV"],
            "m_d_1s_MeV": round(d26_1s, 6),
            "m_s_MeV": pdg26["m_s_MeV"],
            "m_s_1s_MeV": round(s26_1s, 6),
            "m_b_MeV": pdg26["m_b_MeV"],
            "m_b_1s_MeV": round(b26_1s, 6),
            "K_inv": mp.nstr(kinv_26_mixed, 16),
            "K_inv_1s": mp.nstr(sig_26_mixed, 10),
            "z_score_from_2_3": mp.nstr(z_26_mixed, 8),
            "K_direct": mp.nstr(k_direct_d_mixed, 16),
            "arb_box_1sigma": box_26_1s,
            "arb_box_90CL": box_26_90,
            "m_d_pred_MeV": mp.nstr(md_pred_mixed, 12),
            "q_star": mp.nstr(q_star_d_mixed, 12),
            "theta_inv_abs_rad": mp.nstr(br_d_mixed["theta_abs_rad"], 14),
            "theta_inv_abs_deg": mp.nstr(br_d_mixed["theta_abs_deg"], 12),
            "theta_inv_1s_rad": mp.nstr(sig_th_d_mixed, 10),
            "theta_inv_1s_deg": mp.nstr(sig_th_d_mixed * 180 / mp.pi, 10),
            "amplitude_A": mp.nstr(br_d_mixed["A"], 14),
            "w_charges_unit_w0": [mp.nstr(w, 12) for w in ws],
            "w_sum": mp.nstr(sum(ws), 6),
            "w_msq_over_w0sq": mp.nstr((sum(w * w for w in ws) / 3) / (w0 * w0), 12),
            "Md_MeV": mp.nstr(Md_MeV, 12),
            "Md_w0_m2_MeV": mp.nstr(Md_w0_m2_MeV, 12),
        },
        "pdg2024_mixed": {
            "K_inv": mp.nstr(kinv_24_mixed, 16),
            "K_inv_1s": mp.nstr(sig_24_mixed, 10),
            "z_score_from_2_3": mp.nstr(z_24_mixed, 8),
        },
        "leptons_pdg2026": {
            "K_direct": mp.nstr(kl_26, 16),
            "K_inv": mp.nstr(kl_inv_26, 16),
            "q_star": mp.nstr(q_star_l, 12),
            "theta_abs_rad": mp.nstr(br_l["theta_abs_rad"], 14),
            "theta_abs_deg": mp.nstr(br_l["theta_abs_deg"], 12),
            "minus_two_ninths_deg": mp.nstr(mp.mpf(2) / 9 * 180 / mp.pi, 12),
        },
        "phase_comparison_mixed": {
            "delta_theta_d_minus_l_deg": mp.nstr(delta_theta_deg, 10),
            "delta_theta_d_minus_l_sigma": mp.nstr(delta_theta_sigma, 8),
            "delta_theta_d_minus_sd_deg": mp.nstr(delta_theta_sd_deg, 10),
        },
        "galois_numerical": {
            "151_minus_28sqrt3": mp.nstr(val_151m, 12),
            "151_plus_28sqrt3": mp.nstr(val_151p, 12),
            "exp_mt_mc_pdg24_ms": mp.nstr(exp_mt_mc_24, 10),
            "exp_mt_mc_pdg26_ms": mp.nstr(exp_mt_mc_26, 10),
            "exp_mb_md_pdg26_mixed": mp.nstr(exp_mb_md_26, 10),
            "rel_err_eq7_mt_mc_24_pct": mp.nstr((val_151m / exp_mt_mc_24 - 1) * 100, 6),
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"T1 DONE: Kinv_26_mixed={result['pdg2026_mixed']['K_inv']} ({result['pdg2026_mixed']['z_score_from_2_3']} sigma), "
          f"theta_sd={sym['self_dual_theta_deg']:.6f} deg, "
          f"galois_neg_b_sigma={sym['galois_matches_mb_over_md_neg_b_sigma']}, "
          f"galois_neg_s_sigma={sym['galois_matches_mb_over_md_neg_s_sigma']}, "
          f"Kinv(d,-s,b)={sym['galois_Kinv_at_151p28sqrt3']['(+d,-s,+b)'][:6]}, "
          f"arb_monotone={box_26_1s['monotone_certified']} (tighten {box_26_1s['tightening_factor']:.2f}x)")


if __name__ == "__main__":
    main()
