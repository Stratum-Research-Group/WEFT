// Independent scalar-reference validation of kernels [50]-[61].
// References are written from the model equations, NOT by calling each kernel's scalar tail.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include "csrc/microkernel/weft_phononic_bandgap_microkernel.h"
#include "csrc/microkernel/weft_qad_saw_cavity_microkernel.h"
#include "csrc/microkernel/weft_optomechanical_squeezing_microkernel.h"
#include "csrc/microkernel/weft_phonon_blockade_microkernel.h"
#include "csrc/microkernel/weft_ergotropy_work_microkernel.h"
#include "csrc/microkernel/weft_finite_time_landauer_microkernel.h"
#include "csrc/microkernel/weft_quantum_refrigerator_microkernel.h"
#include "csrc/microkernel/weft_thermal_rectification_microkernel.h"
#include "csrc/microkernel/weft_eth_spectral_fluctuations_microkernel.h"
#include "csrc/microkernel/weft_mbl_log_entanglement_microkernel.h"
#include "csrc/microkernel/weft_pxp_quantum_scar_microkernel.h"
#include "csrc/microkernel/weft_krylov_complexity_microkernel.h"

using namespace weft::microkernel;

static int fails = 0;

static void chk(const char* k, int i, double got, double ref, double rtol = 4e-15) {
    double tol = rtol * std::max(1.0, std::fabs(ref));
    if (!(std::fabs(got - ref) <= tol)) {
        std::printf("FAIL %s[%d]: got %.17g ref %.17g\n", k, i, got, ref);
        ++fails;
    }
}

int main() {
    const int N = 21;  // exercises 8-lane AVX-512 body (16) + scalar tail (5)
    alignas(64) double a[N], b[N], c[N], o1[N], o2[N];
    for (int i = 0; i < N; ++i) {
        a[i] = 0.37 * i + 0.01;
        b[i] = 1.0 + 0.11 * i;
        c[i] = 0.9 + 0.05 * i;
    }

    { // [50] Topological Phononic Bandgap
        weft_phononic_bandgap_step_avx512(a, 3500.0, 50.0, o1, o2, N);
        for (int i = 0; i < N; ++i) {
            double up = std::hypot(3500.0 * a[i], 50.0);
            chk("50.upper", i, o1[i], up);
            chk("50.gap", i, o2[i], 100.0);
        }
    }
    { // [51] Circuit QAD SAW Cavity
        weft_qad_saw_cavity_step_avx512(b, 3.14159265358979323846, 10.0, 25.0, o1, o2, N);
        for (int i = 0; i < N; ++i) {
            double phi = b[i] * 3.14159265358979323846;
            double dec = 20.0 * (1.0 + std::cos(phi));
            chk("51.decay", i, o1[i], dec, 1e-13);
            chk("51.rabi", i, o2[i], 50.0);
        }
    }
    { // [52] Optomechanical Squeezing
        weft_optomechanical_squeezing_step_avx512(a, 20.0, 100.0, 0.85, o1, o2, N);
        for (int i = 0; i < N; ++i) {
            double x = 2.0 * a[i] / 100.0;
            double S = 1.0 - 0.85 * (20.0 / 21.0) / (1.0 + x * x);
            chk("52.noise", i, o1[i], S);
            chk("52.dB", i, o2[i], -10.0 * std::log10(S), 1e-13);
        }
    }
    { // [53] Non-Classical Phonon Blockade
        weft_phonon_blockade_step_avx512(a, 5.0, 1.0, o1, o2, N);
        for (int i = 0; i < N; ++i) {
            double g = 1.0 / (100.0 + 1.0 + 8.0 * a[i] * a[i]);
            chk("53.g2", i, o1[i], g);
            chk("53.blk", i, o2[i], 1.0 - g);
        }
    }
    { // [54] Quantum Ergotropy
        alignas(64) double p[N];
        for (int i = 0; i < N; ++i) p[i] = 0.5 * c[i];
        weft_ergotropy_work_step_avx512(b, c, p, o1, o2, N);
        for (int i = 0; i < N; ++i) {
            chk("54.tot", i, o1[i], std::max(0.0, b[i] - p[i]));
            chk("54.coh", i, o2[i], std::max(0.0, c[i] - p[i]));
        }
    }
    { // [55] Finite-Time Landauer
        weft_finite_time_landauer_step_avx512(b, 18.0, 500.0, o1, o2, N);
        for (int i = 0; i < N; ++i) {
            chk("55.diss", i, o2[i], 500.0 / b[i]);
            chk("55.tot", i, o1[i], 18.0 + 500.0 / b[i]);
        }
    }
    { // [56] Autonomous Quantum Refrigerator
        weft_quantum_refrigerator_step_avx512(b, 10.0, 0.45, 0.25, o1, o2, N);
        for (int i = 0; i < N; ++i) {
            chk("56.cop", i, o1[i], b[i] / 10.0);
            chk("56.flux", i, o2[i], b[i] * 0.25 * 0.25 * 0.45);
        }
    }
    { // [57] Anomalous Thermal Rectification Diode
        weft_thermal_rectification_step_avx512(a, 2.5, 0.05, 100.0, o1, o2, N);
        for (int i = 0; i < N; ++i) {
            double jf = 2.5 * a[i] * (1.0 + 0.05 * (100.0 + a[i]));
            double jr = 2.5 * a[i] * (1.0 + 0.05 * 100.0);
            chk("57.R", i, o1[i], jf / jr);
            chk("57.eta", i, o2[i], (jf - jr) / (jf + jr));
            assert(o1[i] >= 1.0 && o2[i] >= 0.0 && o2[i] < 1.0);
        }
        assert(o1[N - 1] > o1[0]); // lane-varying, not constant
    }
    { // [58] ETH Spectral Fluctuations
        weft_eth_spectral_fluctuations_step_avx512(a, b, c, 2.0, o1, o2, N);
        for (int i = 0; i < N; ++i) {
            chk("58.delta", i, o1[i], std::fabs(a[i] - b[i]));
            chk("58.bound", i, o2[i], 2.0 * std::exp(-0.5 * c[i]), 1e-13);
        }
    }
    { // [59] MBL Logarithmic Entanglement
        weft_mbl_log_entanglement_step_avx512(a, 0.1, 4.5, 0.5, 1.2, o1, o2, N);
        for (int i = 0; i < N; ++i) {
            double s = std::min(4.5, 0.1 + 0.5 * std::log1p(1.2 * a[i]));
            chk("59.S", i, o1[i], s, 1e-13);
            chk("59.frac", i, o2[i], s / 4.5, 1e-13);
        }
    }
    { // [60] PXP Quantum Scar Revival
        weft_pxp_quantum_scar_step_avx512(a, 1.5, 0.02, 8, o1, o2, N);
        for (int i = 0; i < N; ++i) {
            double cval = std::cos(0.75 * a[i]);
            double f = std::pow(cval, 16) * std::exp(-0.02 * a[i]);
            chk("60.fidelity", i, o1[i], f, 1e-13);
            chk("60.leakage", i, o2[i], 1.0 - f, 1e-13);
        }
    }
    { // [61] Krylov Operator Growth Complexity
        weft_krylov_complexity_step_avx512(a, 0.8, 1.5, o1, o2, N);
        for (int i = 0; i < N; ++i) {
            double sh = std::sinh(0.8 * a[i]);
            double ch = std::cosh(0.8 * a[i]);
            double k_ref = 1.5 * sh * sh;
            double p0_ref = std::pow(ch, -3.0);
            chk("61.K", i, o1[i], k_ref, 1e-13);
            chk("61.P0", i, o2[i], p0_ref, 1e-13);
        }
    }

    if (fails) {
        std::printf("%d reference mismatches\n", fails);
        return 1;
    }
    std::printf("OK: kernels [50]-[61] match independent scalar references (rtol 4e-15 / 1e-13 for libm)\n");
    return 0;
}
