// Zero-dependency ISO C++17 independent cross-check for PC-2352.
// Compiles cleanly with: g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror
// Emits JSON to the output path passed as argv[1] (or stdout if omitted).
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {
constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kZeta3 = 1.20205690315959428539973816151144999;
constexpr double kZeta4 = 1.08232323371113819151600369654116790;
constexpr double kZeta5 = 1.03692775514336992633136548645703417;
constexpr double kFourPi2 = 16.0 * kPi * kPi;

double k_ratio(double a, double b, double c) {
    double s = std::sqrt(a) + std::sqrt(b) + std::sqrt(c);
    return (a + b + c) / (s * s);
}

double k_inv(double a, double b, double c) {
    return k_ratio(1.0 / a, 1.0 / b, 1.0 / c);
}

double brannen_abs_deg(double a, double b, double c, bool inv) {
    std::array<double, 3> x = {
        inv ? 1.0 / std::sqrt(a) : std::sqrt(a),
        inv ? 1.0 / std::sqrt(b) : std::sqrt(b),
        inv ? 1.0 / std::sqrt(c) : std::sqrt(c),
    };
    // Sort descending
    if (x[0] < x[1]) std::swap(x[0], x[1]);
    if (x[1] < x[2]) std::swap(x[1], x[2]);
    if (x[0] < x[1]) std::swap(x[0], x[1]);
    double mu = (x[0] + x[1] + x[2]) / 3.0;
    double u0 = x[0] / mu - 1.0;
    double u1 = x[1] / mu - 1.0;
    double u2 = x[2] / mu - 1.0;
    double st = -(u1 - u2) / std::sqrt(3.0);
    return std::abs(std::atan2(st, u0) * 180.0 / kPi);
}

// Classical Jacobi eigensolver for small symmetric real matrices (zero deps!)
template <size_t N>
std::array<double, N> jacobi_eigs(std::array<std::array<double, N>, N> A) {
    for (int iter = 0; iter < 200; ++iter) {
        size_t p = 0, q = 1;
        double mx = 0.0;
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = i + 1; j < N; ++j) {
                double v = std::abs(A[i][j]);
                if (v > mx) { mx = v; p = i; q = j; }
            }
        }
        if (mx < 1e-15 * (1.0 + std::abs(A[p][p]) + std::abs(A[q][q]))) break;
        double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        for (size_t i = 0; i < N; ++i) {
            if (i != p && i != q) {
                double aip = A[i][p], aiq = A[i][q];
                A[i][p] = A[p][i] = c * aip - s * aiq;
                A[i][q] = A[q][i] = s * aip + c * aiq;
            }
        }
        A[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        A[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        A[p][q] = A[q][p] = 0.0;
    }
    std::array<double, N> ev{};
    for (size_t i = 0; i < N; ++i) ev[i] = A[i][i];
    for (size_t i = 0; i < N; ++i)
        for (size_t j = i + 1; j < N; ++j)
            if (ev[j] < ev[i]) std::swap(ev[i], ev[j]);
    return ev;
}

// 4-loop QCD beta_as = d(a_s)/d(ln mu^2), a_s = alpha_s / (4*pi)
double qcd_beta_as(double a, int nf) {
    double b0 = 11.0 - (2.0 / 3.0) * nf;
    double b1 = 102.0 - (38.0 / 3.0) * nf;
    double b2 = 2857.0 / 2.0 - (5033.0 / 18.0) * nf + (325.0 / 54.0) * nf * nf;
    double b3 = (149753.0 / 6.0 + 3564.0 * kZeta3)
        - (1078361.0 / 162.0 + (6508.0 / 27.0) * kZeta3) * nf
        + (50065.0 / 162.0 + (6472.0 / 81.0) * kZeta3) * nf * nf
        + (1093.0 / 729.0) * nf * nf * nf;
    return -(b0 * a * a + b1 * a * a * a + b2 * std::pow(a, 4) + b3 * std::pow(a, 5));
}

double qcd_gamma_m(double a_s, int nf) {
    double a = 4.0 * a_s;
    double g0 = 1.0;
    double g1 = (1.0 / 16.0) * (202.0 / 3.0 - (20.0 / 9.0) * nf);
    double g2 = (1.0 / 64.0) * (1249.0 + (-2216.0 / 27.0 - (160.0 / 3.0) * kZeta3) * nf - (140.0 / 81.0) * nf * nf);
    double g3 = (1.0 / 256.0) * (
        4603055.0 / 162.0 + (135680.0 / 27.0) * kZeta3 - 8800.0 * kZeta5
        + (-91723.0 / 27.0 - (34192.0 / 9.0) * kZeta3 + 880.0 * kZeta4 + (18400.0 / 9.0) * kZeta5) * nf
        + (5242.0 / 243.0 + (800.0 / 9.0) * kZeta3 - (160.0 / 3.0) * kZeta4) * nf * nf
        + (-332.0 / 243.0 + (64.0 / 27.0) * kZeta3) * nf * nf * nf);
    return -2.0 * (g0 * a + g1 * a * a + g2 * a * a * a + g3 * std::pow(a, 4));
}

std::pair<double, double> rk4_qcd(double a0, double mu0, double mu1, int nf, int n) {
    double h = (std::log(mu1) - std::log(mu0)) / n;
    double a = a0, lm = 0.0;
    for (int i = 0; i < n; ++i) {
        double k1a = 2.0 * qcd_beta_as(a, nf), k1m = qcd_gamma_m(a, nf);
        double k2a = 2.0 * qcd_beta_as(a + 0.5 * h * k1a, nf), k2m = qcd_gamma_m(a + 0.5 * h * k1a, nf);
        double k3a = 2.0 * qcd_beta_as(a + 0.5 * h * k2a, nf), k3m = qcd_gamma_m(a + 0.5 * h * k2a, nf);
        double k4a = 2.0 * qcd_beta_as(a + h * k3a, nf), k4m = qcd_gamma_m(a + h * k3a, nf);
        a += (h / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a);
        lm += (h / 6.0) * (k1m + 2.0 * k2m + 2.0 * k3m + k4m);
    }
    return {a, std::exp(lm)};
}

using SMState = std::array<double, 9>;
SMState sm_rhs(const SMState& s) {
    double g1 = s[0], g2 = s[1], g3 = s[2], yt = s[3], yb = s[4], ys = s[5], yd = s[6], ytau = s[7], lam = s[8];
    double g12 = g1 * g1, g22 = g2 * g2, g32 = g3 * g3;
    double yt2 = yt * yt, yb2 = yb * yb, ytau2 = ytau * ytau;
    double l1 = 1.0 / kFourPi2, l2 = l1 * l1, l3 = l2 * l1, l4 = l3 * l1;
    double fg1 = l1 * 4.1 * g12 + l2 * g12 * (8.8 * g32 + 2.7 * g22 + 3.98 * g12 - 1.7 * yt2 - 0.5 * yb2 - 1.5 * ytau2);
    double fg2 = l1 * (-19.0 / 6.0) * g22 + l2 * g22 * (12.0 * g32 + (35.0 / 6.0) * g22 + 0.9 * g12 - 1.5 * yt2 - 1.5 * yb2 - 0.5 * ytau2);
    double fg3 = l1 * (-7.0) * g32 + l2 * g32 * (-26.0 * g32 + 4.5 * g22 + 1.1 * g12 - 2.0 * yt2 - 2.0 * yb2)
        + l3 * g32 * (32.5 * g32 * g32 - 40.0 * g32 * yt2) + l4 * (-2472.28) * std::pow(g32, 4);
    double fyt = l1 * (4.5 * yt2 + 1.5 * yb2 + ytau2 - 8.0 * g32 - 2.25 * g22 - 0.85 * g12)
        + l2 * (yt2 * (-12.0 * yt2 - 2.75 * yb2 - 2.25 * ytau2 - 12.0 * lam + 36.0 * g32 + (225.0 / 16.0) * g22 + (393.0 / 80.0) * g12)
            + yb2 * (-0.25 * yb2 + 1.25 * ytau2 + 4.0 * g32 + (99.0 / 16.0) * g22 + (7.0 / 80.0) * g12)
            + ytau2 * (-2.25 * ytau2 + 1.875 * g22 + 1.875 * g12)
            + 6.0 * lam * lam - 108.0 * g32 * g32 - 5.75 * g22 * g22 + (1187.0 / 600.0) * g12 * g12
            + 9.0 * g32 * g22 + (19.0 / 15.0) * g32 * g12 - 0.45 * g22 * g12);
    double fyb = l1 * (1.5 * yt2 + 4.5 * yb2 + ytau2 - 8.0 * g32 - 2.25 * g22 - 0.25 * g12)
        + l2 * (yt2 * (-0.25 * yt2 - 2.75 * yb2 + 1.25 * ytau2 + 4.0 * g32 + (99.0 / 16.0) * g22 + (91.0 / 80.0) * g12)
            + yb2 * (-12.0 * yb2 - 2.25 * ytau2 - 12.0 * lam + 36.0 * g32 + (225.0 / 16.0) * g22 + (237.0 / 80.0) * g12)
            + ytau2 * (-2.25 * ytau2 + 1.875 * g22 + 1.875 * g12)
            + 6.0 * lam * lam - 108.0 * g32 * g32 - 5.75 * g22 * g22 - (127.0 / 600.0) * g12 * g12
            + 9.0 * g32 * g22 + (31.0 / 15.0) * g32 * g12 - 1.35 * g22 * g12);
    double fyd = l1 * (3.0 * yt2 + 3.0 * yb2 + ytau2 - 8.0 * g32 - 2.25 * g22 - 0.25 * g12)
        + l2 * (yt2 * (-6.75 * yt2 + 1.5 * yb2 + 20.0 * g32 + 5.625 * g22 + 2.125 * g12)
            + yb2 * (-6.75 * yb2 + 20.0 * g32 + 5.625 * g22 + 0.625 * g12)
            + ytau2 * (-2.25 * ytau2 + 1.875 * g22 + 1.875 * g12)
            + 6.0 * lam * lam - 108.0 * g32 * g32 - 5.75 * g22 * g22 - (127.0 / 600.0) * g12 * g12
            + 9.0 * g32 * g22 + (31.0 / 15.0) * g32 * g12 - 1.35 * g22 * g12);
    double fytau = l1 * (3.0 * yt2 + 3.0 * yb2 + 2.5 * ytau2 - 2.25 * g22 - 2.25 * g12)
        + l2 * (6.0 * lam * lam - 5.75 * g22 * g22 + (1371.0 / 200.0) * g12 * g12 + 1.35 * g22 * g12
            + yt2 * (-6.75 * yt2 + 1.5 * yb2 - 6.75 * ytau2 + 20.0 * g32 + 5.625 * g22 + 2.125 * g12)
            + yb2 * (-6.75 * yb2 - 6.75 * ytau2 + 20.0 * g32 + 5.625 * g22 + 0.625 * g12)
            + ytau2 * (-3.0 * ytau2 - 12.0 * lam + (165.0 / 16.0) * g22 + (537.0 / 80.0) * g12));
    double flam = 2.0 * (l1 * (lam * (12.0 * lam + 6.0 * yt2 + 6.0 * yb2 + 2.0 * ytau2 - 4.5 * g22 - 0.9 * g12)
            - 3.0 * yt2 * yt2 - 3.0 * yb2 * yb2 - ytau2 * ytau2
            + (9.0 / 16.0) * g22 * g22 + (27.0 / 400.0) * g12 * g12 + 0.225 * g22 * g12)
        + l2 * (lam * lam * (-156.0 * lam - 72.0 * yt2 - 72.0 * yb2 - 24.0 * ytau2 + 54.0 * g22 + 10.8 * g12)
            + lam * yt2 * (-1.5 * yt2 - 21.0 * yb2 + 40.0 * g32 + 11.25 * g22 + 4.25 * g12)
            + lam * yb2 * (-1.5 * yb2 + 40.0 * g32 + 11.25 * g22 + 1.25 * g12)
            + lam * ytau2 * (-0.5 * ytau2 + 3.75 * g22 + 3.75 * g12)
            + lam * ((-73.0 / 16.0) * g22 * g22 + (1887.0 / 400.0) * g12 * g12 + (117.0 / 40.0) * g22 * g12)
            + yt2 * yt2 * (15.0 * yt2 - 3.0 * yb2 - 16.0 * g32 - 0.8 * g12)
            + yt2 * (-1.125 * g22 * g22 - (171.0 / 200.0) * g12 * g12 + 3.15 * g22 * g12)
            + yb2 * yb2 * (-3.0 * yt2 + 15.0 * yb2 - 16.0 * g32 + 0.4 * g12)
            + yb2 * (-1.125 * g22 * g22 + 0.225 * g12 * g12 + 1.35 * g22 * g12)
            + ytau2 * ytau2 * (5.0 * ytau2 - 1.2 * g12)
            + ytau2 * (-0.375 * g22 * g22 - 1.125 * g12 * g12 + 1.65 * g22 * g12)
            + (305.0 / 32.0) * g22 * g22 * g22 - (3411.0 / 4000.0) * g12 * g12 * g12
            - (289.0 / 160.0) * g22 * g22 * g12 - (1677.0 / 800.0) * g22 * g12 * g12));
    return {g1 * fg1, g2 * fg2, g3 * fg3, yt * fyt, yb * fyb, ys * fyd, yd * fyd, ytau * fytau, flam};
}

using MState = std::array<double, 8>;
MState mssm_rhs(const MState& s) {
    double g1 = s[0], g2 = s[1], g3 = s[2], yt = s[3], yb = s[4], ys = s[5], yd = s[6], ytau = s[7];
    double g12 = g1 * g1, g22 = g2 * g2, g32 = g3 * g3;
    double yt2 = yt * yt, yb2 = yb * yb, ytau2 = ytau * ytau;
    double l1 = 1.0 / kFourPi2, l2 = l1 * l1;
    double dg1 = g1 * g1 * g1 * (l1 * 6.6 + l2 * (7.96 * g12 + 5.4 * g22 + 17.6 * g32 - 5.2 * yt2 - 2.8 * yb2 - 3.6 * ytau2));
    double dg2 = g2 * g2 * g2 * (l1 * 1.0 + l2 * (1.8 * g12 + 25.0 * g22 + 24.0 * g32 - 6.0 * yt2 - 6.0 * yb2 - 2.0 * ytau2));
    double dg3 = g3 * g3 * g3 * (l1 * (-3.0) + l2 * (2.2 * g12 + 9.0 * g22 + 14.0 * g32 - 4.0 * yt2 - 4.0 * yb2));
    double fyt = l1 * (6.0 * yt2 + yb2 - (16.0 / 3.0) * g32 - 3.0 * g22 - (13.0 / 15.0) * g12)
        + l2 * (-22.0 * yt2 * yt2 - 5.0 * yb2 * yb2 - 5.0 * yt2 * yb2 - yb2 * ytau2
            + (16.0 * g32 + 6.0 * g22 + 1.2 * g12) * yt2 + 0.4 * g12 * yb2
            - (16.0 / 9.0) * g32 * g32 + 8.0 * g32 * g22 + (136.0 / 45.0) * g32 * g12
            + 7.5 * g22 * g22 + g22 * g12 + (2743.0 / 450.0) * g12 * g12);
    double fyb = l1 * (6.0 * yb2 + ytau2 + yt2 - (16.0 / 3.0) * g32 - 3.0 * g22 - (7.0 / 15.0) * g12)
        + l2 * (-22.0 * yb2 * yb2 - 3.0 * ytau2 * ytau2 - 3.0 * yb2 * ytau2 - 5.0 * yt2 * yt2 - 5.0 * yt2 * yb2
            + (16.0 * g32 + 6.0 * g22 + 0.4 * g12) * yb2 + 1.2 * g12 * ytau2 + 0.8 * g12 * yt2
            - (16.0 / 9.0) * g32 * g32 + 8.0 * g32 * g22 + (8.0 / 9.0) * g32 * g12
            + 7.5 * g22 * g22 + g22 * g12 + (287.0 / 90.0) * g12 * g12);
    double fyd = l1 * (3.0 * yb2 + ytau2 - (16.0 / 3.0) * g32 - 3.0 * g22 - (7.0 / 15.0) * g12)
        + l2 * (-9.0 * yb2 * yb2 - 3.0 * ytau2 * ytau2 - 3.0 * yt2 * yb2
            + (16.0 * g32 - 0.4 * g12) * yb2 + 1.2 * g12 * ytau2
            - (16.0 / 9.0) * g32 * g32 + 8.0 * g32 * g22 + (8.0 / 9.0) * g32 * g12
            + 7.5 * g22 * g22 + g22 * g12 + (287.0 / 90.0) * g12 * g12);
    double fytau = l1 * (3.0 * yb2 + 4.0 * ytau2 - 3.0 * g22 - 1.8 * g12)
        + l2 * (-9.0 * yb2 * yb2 - 10.0 * ytau2 * ytau2 - 3.0 * yt2 * yb2 - 9.0 * yb2 * ytau2
            + (16.0 * g32 - 0.4 * g12) * yb2 + (6.0 * g22 + 1.2 * g12) * ytau2
            + 7.5 * g22 * g22 + 1.8 * g22 * g12 + 13.5 * g12 * g12);
    return {dg1, dg2, dg3, yt * fyt, yb * fyb, ys * fyd, yd * fyd, ytau * fytau};
}

template <typename State, typename RHS>
State rk4(RHS rhs, State y, double t0, double t1, int n) {
    double h = (t1 - t0) / n;
    for (int step = 0; step < n; ++step) {
        State k1 = rhs(y), y2{}, y3{}, y4{};
        for (size_t i = 0; i < y.size(); ++i) y2[i] = y[i] + 0.5 * h * k1[i];
        State k2 = rhs(y2);
        for (size_t i = 0; i < y.size(); ++i) y3[i] = y[i] + 0.5 * h * k2[i];
        State k3 = rhs(y3);
        for (size_t i = 0; i < y.size(); ++i) y4[i] = y[i] + h * k3[i];
        State k4 = rhs(y4);
        for (size_t i = 0; i < y.size(); ++i)
            y[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    return y;
}

SMState init_sm(double md2, double ms2, double mb_mb, double Mt) {
    constexpr double MZ = 91.1879, Mh = 125.13, alpha_s_MZ = 0.1180, v = 246.21965;
    double a_MZ = alpha_s_MZ / (4.0 * kPi);
    auto [a_mb5, f_MZ_mb] = rk4_qcd(a_MZ, MZ, mb_mb, 5, 800);
    double f_mb_MZ = 1.0 / f_MZ_mb;
    double as_mb_pi = 4.0 * a_mb5;
    double zm_inv = 1.0 + (89.0 / 432.0) * as_mb_pi * as_mb_pi;
    double a_mb4 = a_mb5 * (1.0 + (11.0 / 72.0) * as_mb_pi * as_mb_pi);
    auto [a_2_4, f_mb_2] = rk4_qcd(a_mb4, mb_mb, 2.0, 4, 800);
    (void)a_2_4;
    double f_ds_2_MZ = (1.0 / f_mb_2) * (1.0 / zm_inv) * f_mb_MZ;
    auto [a_Mt5, f_MZ_Mt] = rk4_qcd(a_MZ, MZ, Mt, 5, 800);
    double as_Mt_pi = 4.0 * a_Mt5;
    double a_Mt6 = a_Mt5 / (1.0 + (11.0 / 72.0) * as_Mt_pi * as_Mt_pi);
    double g3_Mt = std::sqrt(4.0 * kPi * (4.0 * kPi * a_Mt6));
    double alpha_em = 1.0 / 127.930, s2w = 0.23129;
    double g2_MZ = std::sqrt(4.0 * kPi * alpha_em / s2w);
    double g1_MZ = std::sqrt((5.0 / 3.0) * 4.0 * kPi * alpha_em / (1.0 - s2w));
    double lt = std::log(Mt / MZ);
    double g1_Mt = g1_MZ / std::sqrt(1.0 - 2.0 * 4.1 / kFourPi2 * g1_MZ * g1_MZ * lt);
    double g2_Mt = g2_MZ / std::sqrt(1.0 - 2.0 * (-19.0 / 6.0) / kFourPi2 * g2_MZ * g2_MZ * lt);
    double at = (4.0 * kPi * a_Mt6) / kPi;
    double mt_Mt = Mt / (1.0 + (4.0 / 3.0) * at + 8.2364 * at * at);
    double yt_Mt = (std::sqrt(2.0) * mt_Mt / v) * 1.0058;
    double lam_Mt = 0.1257 + 0.0020 * (Mh - 125.15) - 0.00004 * (Mt - 173.34);
    double s2v = std::sqrt(2.0) / v;
    return {
        g1_Mt, g2_Mt, g3_Mt, yt_Mt,
        s2v * mb_mb * f_mb_MZ * f_MZ_Mt,
        s2v * (ms2 * 1e-3) * f_ds_2_MZ * f_MZ_Mt,
        s2v * (md2 * 1e-3) * f_ds_2_MZ * f_MZ_Mt,
        s2v * 1.74624, lam_Mt
    };
}

double find_cross_sm(const SMState& y0, double Mt) {
    double t_max = std::log(1.22e19 / Mt);
    auto f = [&](double t) {
        SMState y = rk4(sm_rhs, y0, 0.0, t, std::max(80, static_cast<int>(1200.0 * t / t_max)));
        return k_inv(y[6], y[5], y[4]) - 2.0 / 3.0;
    };
    double prev = 0.0, pv = f(0.0);
    for (int i = 1; i <= 100; ++i) {
        double t = t_max * i / 100.0;
        double v = f(t);
        if (v <= 0.0 && pv > 0.0) {
            double lo = prev, hi = t;
            for (int it = 0; it < 45; ++it) {
                double mid = 0.5 * (lo + hi);
                if (f(mid) > 0.0) lo = mid; else hi = mid;
            }
            return Mt * std::exp(0.5 * (lo + hi));
        }
        prev = t; pv = v;
    }
    return -1.0;
}
} // namespace

int main(int argc, char** argv) {
    // T1: geometry, PDG 2026 mixed, self-dual roots, Galois check
    double kinv_26_mixed = k_inv(4.70, 92.9, 4186.0);
    double r_sq = (23.0 + 5.0 * std::sqrt(21.0)) / 2.0;
    double th_sd_deg = std::acos(5.0 * std::sqrt(2.0) / 8.0) / 3.0 * 180.0 / kPi;
    double x0 = (5.0 - std::sqrt(21.0)) / 4.0, x1 = 0.5, x2 = (5.0 + std::sqrt(21.0)) / 4.0;
    double sd_k = k_ratio(x0 * x0, x1 * x1, x2 * x2);
    double sd_kinv = k_inv(x0 * x0, x1 * x1, x2 * x2);
    double th_e_deg = brannen_abs_deg(0.51099895069, 105.6583755, 1776.93246513409, false);
    double th_d_deg = brannen_abs_deg(4.70, 92.9, 4186.0, true);
    double galois_pos = 159.0 + 96.0 * std::sqrt(3.0) + 24.0 * std::sqrt(25.0 + 16.0 * std::sqrt(3.0)) + 12.0 * std::sqrt(75.0 + 48.0 * std::sqrt(3.0));
    double galois_neg_b = 151.0 + 28.0 * std::sqrt(3.0);
    double mb_g = 16.0 + 8.0 * std::sqrt(3.0), ms_g = 1.0, md_g = mb_g / galois_neg_b;
    auto kinv_signed = [&](double sd, double ss, double sb) {
        double denom = sd / std::sqrt(md_g) + ss / std::sqrt(ms_g) + sb / std::sqrt(mb_g);
        return (1.0 / md_g + 1.0 / ms_g + 1.0 / mb_g) / (denom * denom);
    };
    double kinv_neg_b_151p = kinv_signed(1.0, 1.0, -1.0);
    double kinv_neg_s_151p = kinv_signed(1.0, -1.0, 1.0);

    // T2: Exact rational anomalies (integer scaled to avoid fractions!) for Seiberg Nc=3,Nf=6 & CS Table II
    // 2*SU(6)_L^2 U(1)_R: elec = 3*2*(1/2)*(-1/2) -> *1 => -3; mag = 3*(-1/2) + 6*(+1/2)*(0) = -3/2? Wait:
    // elec: psi_Q (3, 6, 1, R=-1/2) -> sum = 3 * 1 * (1/2) * (-1/2) = -3/4
    // mag: psi_q (3, 6b, 1, R=-1/2) + psi_M (1, 6, 6b, R=0) -> 3*1*(1/2)*(-1/2) + 1*6*(1/2)*0 = -3/4!
    int seiberg_4_suL2R_diff = (3 * 1 * (-1)) - (3 * 1 * (-1) + 1 * 6 * 0);
    // CS Table II SM SU(2)^2 U(1)_Y * 6: Q_L=3*1*(+1), L_L=1*1*(-3), M=3*(+3-3)
    int cs_sm_su2_Y_x6 = 3 * 1 + 1 * (-3) + 3 * (3 - 3);
    int cs_sm_su3_Y_x6 = 2 * 1 + 1 * (-4) + 1 * 2;

    // T3: 4x4 CS Hessian eigenvalues + 3x3 inverse seesaw exact eigenvalues (Lam_F=1e6 & 2e3)
    double u_d[3] = {1.0 / std::sqrt(4.70), 1.0 / std::sqrt(92.9), 1.0 / std::sqrt(4186.0)};
    double u0 = (u_d[0] + u_d[1] + u_d[2]) / 3.0;
    double th_rad = th_d_deg * kPi / 180.0;
    std::array<double, 3> phi = {
        1.0 + std::sqrt(2.0) * std::cos(th_rad),
        1.0 + std::sqrt(2.0) * std::cos(th_rad + 2.0 * kPi / 3.0),
        1.0 + std::sqrt(2.0) * std::cos(th_rad + 4.0 * kPi / 3.0),
    };
    std::swap(phi[1], phi[2]); // order descending: phi[0] >= phi[1] >= phi[2]
    if (phi[1] < phi[2]) std::swap(phi[1], phi[2]);
    if (phi[0] < phi[1]) std::swap(phi[0], phi[1]);
    double M3 = 2000.0, Lam_S = M3 / phi[2];
    double M_b[3] = {Lam_S * phi[0], Lam_S * phi[1], Lam_S * phi[2]};
    double muc2 = (4186.0 / 162500.2847) * M3 * M3;
    std::array<std::array<double, 4>, 4> H{};
    H[0][0] = 125.13 * 125.13 + muc2 * muc2 * (1.0 / (M_b[0] * M_b[0]) + 1.0 / (M_b[1] * M_b[1]) + 1.0 / (M_b[2] * M_b[2]));
    for (int i = 0; i < 3; ++i) { H[i + 1][i + 1] = M_b[i] * M_b[i]; H[0][i + 1] = H[i + 1][0] = -muc2; }
    auto H_ev = jacobi_eigs<4>(H);

    // T3: 9x9 Dirac inverse seesaw light singular values (Lam_F = 2000 GeV, 3x3 symmetric blocks)
    double mLR = 174.104, Lam_F_low = 2000.0;
    double MF3_low = Lam_F_low * phi[2];
    double muS_low = 4.186 * (MF3_low * MF3_low) / (mLR * mLR);
    std::array<double, 3> light_low{};
    for (int g = 0; g < 3; ++g) {
        double MFg = Lam_F_low * phi[g];
        std::array<std::array<double, 3>, 3> Mg = {{{0.0, 0.0, mLR}, {0.0, muS_low, MFg}, {mLR, MFg, 0.0}}};
        auto ev = jacobi_eigs<3>(Mg);
        double mn = std::abs(ev[0]);
        for (double e : ev) mn = std::min(mn, std::abs(e));
        light_low[g] = mn;
    }
    double iss_kinv_2TeV = k_inv(light_low[0], light_low[1], light_low[2]);
    (void)u0;

    // T4: Independent RK4 SM + MSSM check
    double Mt26 = 172.60356;
    SMState y26 = init_sm(4.70, 92.9, 4.186, Mt26);
    SMState y24 = init_sm(4.70, 93.5, 4.183, 172.5);
    double mu_cross_26 = find_cross_sm(y26, Mt26);
    double mu_cross_24 = find_cross_sm(y24, 172.5);
    SMState y_Pl = rk4(sm_rhs, y26, 0.0, std::log(1.22e19 / Mt26), 1200);
    double kinv_Pl_26 = k_inv(y_Pl[6], y_Pl[5], y_Pl[4]);
    // MSSM Lambda_S = 1e6 GeV, tanb = 30 -> Kinv(M_GUT)
    SMState y_LS = rk4(sm_rhs, y26, 0.0, std::log(1e6 / Mt26), 600);
    double g2d = y_LS[1] * (1.0 + 2.0 * y_LS[1] * y_LS[1] / (96.0 * kPi * kPi));
    double g3d = y_LS[2] * (1.0 + 3.0 * y_LS[2] * y_LS[2] / (96.0 * kPi * kPi));
    double yqf = 1.0 - y_LS[2] * y_LS[2] / (12.0 * kPi * kPi);
    double tb = 30.0, sb = tb / std::sqrt(1.0 + tb * tb), cb = 1.0 / std::sqrt(1.0 + tb * tb);
    MState ym0 = {y_LS[0], g2d, g3d, y_LS[3] * yqf / sb, y_LS[4] * yqf / cb, y_LS[5] * yqf / cb, y_LS[6] * yqf / cb, y_LS[7] / cb};
    MState ymG = rk4(mssm_rhs, ym0, 0.0, std::log(2e16 / 1e6), 800);
    double kinv_GUT_1e6_tb30 = k_inv(ymG[6], ymG[5], ymG[4]);

    // T5: U(3)_F Hessian + CW fermion minimum at mu/Lam = 1.584419311
    double lam = 1.3, kap = 0.7, v = 2.5, tht = 0.18812;
    double xc[3];
    for (int k = 0; k < 3; ++k) xc[k] = (v / std::sqrt(6.0)) * (1.0 + std::sqrt(2.0) * std::cos(tht + 2.0 * kPi * k / 3.0));
    double p1 = xc[0] + xc[1] + xc[2];
    std::array<std::array<double, 3>, 3> H3{};
    double gg[3], gh[3];
    for (int i = 0; i < 3; ++i) { gg[i] = 2.0 * p1 - 3.0 * xc[i]; gh[i] = 2.0 * xc[i]; }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            H3[i][j] = lam * gg[i] * gg[j] + 0.5 * kap * gh[i] * gh[j];
    auto H3_ev = jacobi_eigs<3>(H3);

    auto vcw_f = [](double t_deg, double mu_r) {
        double tr = t_deg * kPi / 180.0, s = 0.0;
        for (int k = 0; k < 3; ++k) {
            double xk = 1.0 + std::sqrt(2.0) * std::cos(tr + 2.0 * kPi * k / 3.0);
            double x2 = xk * xk;
            s += x2 * x2 * (std::log(x2 / (mu_r * mu_r)) - 1.5);
        }
        return -s;
    };
    double mu_crit = 1.584419311;
    double cw_min_t = 0.0, cw_min_v = 1e30;
    for (int i = 0; i <= 1500; ++i) {
        double td = 14.99 * i / 1500.0;
        double vv = vcw_f(td, mu_crit);
        if (vv < cw_min_v) { cw_min_v = vv; cw_min_t = td; }
    }

    std::ostringstream os;
    os << std::setprecision(15);
    os << "{\n"
       << "  \"t1_kinv_pdg26_mixed\": " << kinv_26_mixed << ",\n"
       << "  \"t1_self_dual_r_sq\": " << r_sq << ",\n"
       << "  \"t1_self_dual_theta_deg\": " << th_sd_deg << ",\n"
       << "  \"t1_self_dual_K\": " << sd_k << ",\n"
       << "  \"t1_self_dual_Kinv\": " << sd_kinv << ",\n"
       << "  \"t1_theta_e_deg\": " << th_e_deg << ",\n"
       << "  \"t1_theta_d_inv_deg\": " << th_d_deg << ",\n"
       << "  \"t1_galois_pos_s\": " << galois_pos << ",\n"
       << "  \"t1_galois_neg_b\": " << galois_neg_b << ",\n"
       << "  \"t1_kinv_neg_b_at_151p\": " << kinv_neg_b_151p << ",\n"
       << "  \"t1_kinv_neg_s_at_151p\": " << kinv_neg_s_151p << ",\n"
       << "  \"t2_seiberg_suL2R_diff\": " << seiberg_4_suL2R_diff << ",\n"
       << "  \"t2_cs_sm_su2_Y_x6\": " << cs_sm_su2_Y_x6 << ",\n"
       << "  \"t2_cs_sm_su3_Y_x6\": " << cs_sm_su3_Y_x6 << ",\n"
       << "  \"t3_cs_hessian_min_ev\": " << H_ev[0] << ",\n"
       << "  \"t3_cs_hessian_max_ev\": " << H_ev[3] << ",\n"
       << "  \"t3_iss_kinv_2TeV\": " << iss_kinv_2TeV << ",\n"
       << "  \"t4_mu_cross_sm_pdg26_GeV\": " << mu_cross_26 << ",\n"
       << "  \"t4_mu_cross_sm_pdg24_GeV\": " << mu_cross_24 << ",\n"
       << "  \"t4_kinv_M_Pl_pdg26\": " << kinv_Pl_26 << ",\n"
       << "  \"t4_mssm_kinv_GUT_1e6_tb30\": " << kinv_GUT_1e6_tb30 << ",\n"
       << "  \"t5_u3_hessian_eigs\": [" << H3_ev[0] << ", " << H3_ev[1] << ", " << H3_ev[2] << "],\n"
       << "  \"t5_cw_ferm_min_deg\": " << cw_min_t << ",\n"
       << "  \"t5_cw_ferm_min_val\": " << cw_min_v << "\n"
       << "}\n";

    if (argc >= 2) {
        std::ofstream out(argv[1]);
        if (!out) return 2;
        out << os.str();
    } else {
        std::cout << os.str();
    }
    return 0;
}
