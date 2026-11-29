#include <iostream>
#include <vector>
#include <chrono>
#include <numeric>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <iomanip>
#ifdef __linux__
#include <sched.h>
#endif
#include <x86intrin.h>
#include <immintrin.h>

#include "csrc/avx512/vnni_gemv.h"
#include "csrc/avx512/bf16_gemv.h"
#include "csrc/avx512/bitalg_subbit_gemv.h"
#include "csrc/microkernel/weft_fused_microkernels.h"
#include "csrc/microkernel/weft_speculative_microkernel.h"
#include "csrc/microkernel/weft_attention_microkernel.h"
#include "csrc/microkernel/weft_transpose_microkernel.h"
#include "csrc/microkernel/weft_kv_quant_microkernel.h"
#include "csrc/microkernel/weft_quantum_state_microkernel.h"
#include "csrc/microkernel/weft_stochastic_langevin_microkernel.h"
#include "csrc/microkernel/weft_split_step_optics_microkernel.h"
#include "csrc/microkernel/weft_relativistic_hydro_microkernel.h"
#include "csrc/microkernel/weft_gravitational_wave_microkernel.h"
#include "csrc/microkernel/weft_cosmological_perturbation_microkernel.h"
#include "csrc/microkernel/weft_bbn_reaction_network_microkernel.h"
#include "csrc/microkernel/weft_surface_code_syndrome_microkernel.h"
#include "csrc/microkernel/weft_bcs_quasiparticle_microkernel.h"
#include "csrc/microkernel/weft_ginzburg_landau_vortex_microkernel.h"
#include "csrc/microkernel/weft_helical_dirac_microkernel.h"
#include "csrc/microkernel/weft_bhz_edge_mode_microkernel.h"
#include "csrc/microkernel/weft_chiral_majorana_edge_microkernel.h"
#include "csrc/microkernel/weft_dirac_semimetal_microkernel.h"
#include "csrc/microkernel/weft_kitaev_honeycomb_microkernel.h"
#include "csrc/microkernel/weft_magnetic_skyrmion_microkernel.h"
#include "csrc/microkernel/weft_superfluid_vortex_microkernel.h"
#include "csrc/microkernel/weft_phonon_roton_microkernel.h"
#include "csrc/microkernel/weft_gp_dark_soliton_microkernel.h"
#include "csrc/microkernel/weft_efimov_trimer_microkernel.h"
#include "csrc/microkernel/weft_unitary_fermi_lda_microkernel.h"
#include "csrc/microkernel/weft_jaynes_cummings_microkernel.h"
#include "csrc/microkernel/weft_dicke_superradiance_microkernel.h"
#include "csrc/microkernel/weft_optomechanical_cooling_microkernel.h"
#include "csrc/microkernel/weft_rydberg_blockade_microkernel.h"
#include "csrc/microkernel/weft_css_syndrome_decode_microkernel.h"
#include "csrc/microkernel/weft_magic_state_distillation_microkernel.h"
#include "csrc/microkernel/weft_lattice_surgery_microkernel.h"
#include "csrc/microkernel/weft_nielsen_complexity_microkernel.h"
#include "csrc/microkernel/weft_szilard_engine_microkernel.h"
#include "csrc/microkernel/weft_quantum_otto_microkernel.h"
#include "csrc/microkernel/weft_quantum_battery_microkernel.h"
#include "csrc/microkernel/weft_quantum_trajectory_microkernel.h"
#include "csrc/microkernel/weft_unruh_detector_microkernel.h"
#include "csrc/microkernel/weft_entanglement_harvesting_microkernel.h"
#include "csrc/microkernel/weft_page_curve_microkernel.h"
#include "csrc/microkernel/weft_wormhole_teleportation_microkernel.h"
#include "csrc/microkernel/weft_holographic_propagator_microkernel.h"
#include "csrc/microkernel/weft_ryu_takayanagi_microkernel.h"
#include "csrc/microkernel/weft_syk_otoc_microkernel.h"
#include "csrc/microkernel/weft_chern_simons_knot_microkernel.h"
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

using namespace weft3;
using namespace weft4;
using namespace weft5;
using namespace weft::microkernel;

static inline uint64_t rdtsc_start() {
    unsigned int dummy;
    return __rdtscp(&dummy);
}

static inline uint64_t rdtsc_end() {
    unsigned int dummy;
    uint64_t t = __rdtscp(&dummy);
    _mm_lfence();
    return t;
}


struct CycleStats {
    double median;
    double iqr;
    double mean;
};

static inline CycleStats compute_cycle_stats(std::vector<uint64_t>& samples) {
    if (samples.empty()) return {0.0, 0.0, 0.0};
    double sum = 0.0;
    for (uint64_t v : samples) sum += static_cast<double>(v);
    std::sort(samples.begin(), samples.end());
    size_t n = samples.size();
    double med = (n % 2 == 1)
        ? static_cast<double>(samples[n / 2])
        : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
    double q25 = static_cast<double>(samples[n / 4]);
    double q75 = static_cast<double>(samples[(3 * n) / 4]);
    return {med, q75 - q25, sum / static_cast<double>(n)};
}

static inline int pin_to_first_allowed_cpu() {
#ifdef __linux__
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &mask)) {
                cpu_set_t single;
                CPU_ZERO(&single);
                CPU_SET(cpu, &single);
                if (sched_setaffinity(0, sizeof(single), &single) == 0) {
                    return cpu;
                }
                break;
            }
        }
    }
#endif
    return -1;
}

int main() {
    int pinned_cpu = pin_to_first_allowed_cpu();
    std::cout << "================================================================================" << std::endl;
    std::cout << "     STRATUM WEFT HARDWARE-ACCURATE CYCLE PROFILER (Zen 4 AVX-512 Microkernels)   " << std::endl;
    std::cout << "     [AFFINITY] Pinned CPU Core: " << pinned_cpu << " | Metric: Median cycles/iter [IQR] (WARMUP=100, RUNS=1000)" << std::endl;
    std::cout << "================================================================================" << std::endl;

    const int WARMUP = 100;
    const int RUNS = 1000;

    // 1. WEFT-3 VNNI GEMV (K=4096, N=1 row)
    {
        const int64_t K = 4096;
        alignas(64) std::vector<uint8_t> A(K, 1);
        alignas(64) std::vector<int8_t> B(K, 2);
        volatile int32_t out = 0;

        for (int i = 0; i < WARMUP; ++i) {
            out = dot_product_vnni_avx512(A.data(), B.data(), K);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            out = dot_product_vnni_avx512(A.data(), B.data(), K);
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[1] WEFT-3 VNNI GEMV (K=4096):          " << avg_cycles << " cycles (" 
                  << (double)K / avg_cycles << " ops/cycle)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 2. WEFT-4 BF16 GEMV (K=4096, N=1 row)
    {
        const int64_t K = 4096;
        alignas(64) std::vector<uint16_t> A(K, 0x3F80); // 1.0f in BF16
        alignas(64) std::vector<uint16_t> B(K, 0x4000); // 2.0f in BF16
        volatile float out = 0.0f;

        for (int i = 0; i < WARMUP; ++i) {
            out = dot_product_bf16_avx512(A.data(), B.data(), K);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            out = dot_product_bf16_avx512(A.data(), B.data(), K);
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[2] WEFT-4 BF16 GEMV (K=4096):          " << avg_cycles << " cycles (" 
                  << (double)K / avg_cycles << " ops/cycle)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 3. WEFT-5 BITALG SUB-BIT GEMV (K=4096 elements = 64 uint64 words)
    {
        const int64_t num_u64 = 64;
        alignas(64) std::vector<uint64_t> packed_act(num_u64, 0xAAAAAAAAAAAAAAAAULL);
        alignas(64) std::vector<uint64_t> packed_weight(num_u64, 0x5555555555555555ULL);
        volatile int64_t out = 0;

        for (int i = 0; i < WARMUP; ++i) {
            out = dot_product_bitalg_avx512(packed_act.data(), packed_weight.data(), num_u64);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            out = dot_product_bitalg_avx512(packed_act.data(), packed_weight.data(), num_u64);
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[3] WEFT-5 BITALG SUBBIT (K=4096 bits):   " << avg_cycles << " cycles (" 
                  << (double)(num_u64 * 64) / avg_cycles << " bits/cycle)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 4. Fused RMSNorm-RoPE (dim=4096, head_dim=128)
    {
        const int dim = 4096;
        const int head_dim = 128;
        alignas(64) std::vector<float> x(dim, 1.0f);
        alignas(64) std::vector<float> weight(dim, 1.0f);
        alignas(64) std::vector<float> q_out(dim, 0.0f);
        alignas(64) std::vector<float> k_out(dim, 0.0f);

        for (int i = 0; i < WARMUP; ++i) {
            fused_rmsnorm_rope_avx512(x.data(), weight.data(), q_out.data(), k_out.data(), 1, dim, head_dim);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            fused_rmsnorm_rope_avx512(x.data(), weight.data(), q_out.data(), k_out.data(), 1, dim, head_dim);
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[4] Fused RMSNorm-RoPE (dim=4096):       " << avg_cycles << " cycles" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 5. Fused SwiGLU (dim=4096)
    {
        const int dim = 4096;
        alignas(64) std::vector<float> gate(dim, 1.2f);
        alignas(64) std::vector<float> up(dim, 0.8f);
        alignas(64) std::vector<float> out(dim, 0.0f);

        for (int i = 0; i < WARMUP; ++i) {
            fused_swiglu_avx512(gate.data(), up.data(), out.data(), dim);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            fused_swiglu_avx512(gate.data(), up.data(), out.data(), dim);
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[5] Fused SwiGLU (dim=4096):             " << avg_cycles << " cycles" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 6. Fused Flash Attention (head_dim=64, seq_len=512)
    {
        const int head_dim = 64;
        const int seq_len = 512;
        alignas(64) std::vector<float> Q(head_dim, 0.5f);
        alignas(64) std::vector<float> K(seq_len * head_dim, 0.1f);
        alignas(64) std::vector<float> V(seq_len * head_dim, 0.2f);
        alignas(64) std::vector<float> O(head_dim, 0.0f);

        for (int i = 0; i < WARMUP; ++i) {
            fused_flash_attention_avx512(Q.data(), K.data(), V.data(), O.data(), seq_len, head_dim);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            fused_flash_attention_avx512(Q.data(), K.data(), V.data(), O.data(), seq_len, head_dim);
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[6] Fused Flash Attention (N=512, D=64):  " << avg_cycles << " cycles" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 7. In-Register 64x64 Bitboard Transpose
    {
        alignas(64) uint64_t board[64];
        alignas(64) uint64_t transposed[64];
        for (int i = 0; i < 64; ++i) board[i] = 0xAAAAAAAAAAAAAAAAULL ^ (1ULL << (i % 64));

        for (int i = 0; i < WARMUP; ++i) {
            transpose_64x64_bitboard_avx512(board, transposed);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            transpose_64x64_bitboard_avx512(board, transposed);
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[7] In-Register 64x64 Bitboard Transpose: " << avg_cycles << " cycles" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 8. INT4 Paged KV-Cache Dot Product (dim=128)
    {
        const int dim = 128;
        alignas(64) std::vector<float> q(dim, 0.5f);
        alignas(64) std::vector<uint8_t> k_quant(dim / 2, 0x42);
        float scale = 0.05f;

        for (int i = 0; i < WARMUP; ++i) {
            dot_product_int4_paged_kv_avx512(k_quant.data(), q.data(), scale, 8.0f, dim);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            volatile float res = dot_product_int4_paged_kv_avx512(k_quant.data(), q.data(), scale, 8.0f, dim);
            (void)res;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[8] INT4 Paged KV Dot Product (dim=128):  " << avg_cycles << " cycles" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 9. In-Register 8-Qubit Quantum Gate Simulator (Hadamard + CNOT)
    {
        QuantumState256 qstate;
        init_quantum_state(&qstate);

        for (int i = 0; i < WARMUP; ++i) {
            apply_hadamard_avx512(&qstate, 4);
            apply_cnot_avx512(&qstate, 4, 5);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            apply_hadamard_avx512(&qstate, 4);
            apply_cnot_avx512(&qstate, 4, 5);
            volatile float norm = compute_quantum_norm_avx512(&qstate);
            (void)norm;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[9] In-Register 8-Qubit H+CNOT Gate Sim:  " << avg_cycles << " cycles" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 10. Vectorized Stochastic Langevin Integrator (16 Brownian trajectories)
    {
        LangevinState16 lstate;
        init_langevin_state16(&lstate);

        for (int i = 0; i < WARMUP; ++i) {
            step_langevin_harmonic_avx512(&lstate, 1.0f, 0.001f, 10.0f, 1.0f, 0.05f);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            step_langevin_harmonic_avx512(&lstate, 1.0f, 0.001f, 10.0f, 1.0f, 0.05f);
            volatile float jar = compute_jarzynski_average_avx512(&lstate, 1.0f);
            (void)jar;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[10] Vectorized Langevin Integrator (16x): " << avg_cycles << " cycles (" 
                  << avg_cycles / 16.0 << " cycles/particle)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 11. Vectorized Split-Step Non-Linear Optical Phase Rotation (16 grid points)
    {
        OpticalEnvelope16 env;
        init_optical_envelope16(&env, 1.0f);

        for (int i = 0; i < WARMUP; ++i) {
            apply_kerr_phase_avx512(&env, 1.2f, 0.001f);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            apply_kerr_phase_avx512(&env, 1.2f, 0.001f);
            volatile float energy = compute_optical_energy_avx512(&env);
            (void)energy;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[11] Kerr Split-Step SPM Phase Rotation (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 12. Vectorized Relativistic Israel-Stewart Hydrodynamics Step (16 fluid cells)
    {
        RelativisticHydroState16 hstate;
        init_relativistic_hydro_state16(&hstate, 30.0f);

        for (int i = 0; i < WARMUP; ++i) {
            step_relativistic_hydro_avx512(&hstate, 0.01f, 0.5f, 0.08f);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            step_relativistic_hydro_avx512(&hstate, 0.01f, 0.5f, 0.08f);
            volatile float tot_e = compute_total_energy_avx512(&hstate);
            (void)tot_e;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[12] Relativistic Israel-Stewart Hydro (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/cell)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 13. Vectorized Gravitational Waveform Inspiral & Strain Generator (16 time samples)
    {
        GravitationalWaveState16 gw_state;
        init_gw_state16(&gw_state, 50.0f, 0.0005f);

        for (int i = 0; i < WARMUP; ++i) {
            compute_gw_strain_avx512(&gw_state, 30.0f, 400.0f);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            compute_gw_strain_avx512(&gw_state, 30.0f, 400.0f);
            volatile float peak_s = compute_peak_strain_avx512(&gw_state);
            (void)peak_s;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[13] Gravitational Waveform Generator (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/sample)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 14. Vectorized Mukhanov-Sasaki Cosmological Wave Equation Step (16 Fourier modes)
    {
        MukhanovSasakiState16 ms_state;
        init_mukhanov_sasaki_state16(&ms_state, 0.002f, -10.0f);

        for (int i = 0; i < WARMUP; ++i) {
            step_mukhanov_sasaki_avx512(&ms_state, -5.0f, 0.01f, 0.005f);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            step_mukhanov_sasaki_avx512(&ms_state, -5.0f, 0.01f, 0.005f);
            volatile float p_mean = compute_mean_curvature_power_avx512(&ms_state);
            (void)p_mean;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[14] Mukhanov-Sasaki Perturbation Step (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/mode)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 15. Vectorized Big Bang Nucleosynthesis (BBN) Reaction Step (16 channels)
    {
        BBNReactionState16 bbn_state;
        init_bbn_reaction_state16(&bbn_state, 0.5f);

        for (int i = 0; i < WARMUP; ++i) {
            step_bbn_network_avx512(&bbn_state, 1.0f, 6.1f);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            step_bbn_network_avx512(&bbn_state, 1.0f, 6.1f);
            volatile float y4 = compute_mean_helium4_yield_avx512(&bbn_state);
            (void)y4;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[15] BBN Reaction Network Step (16x):       " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/channel)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 16. Vectorized Planar Surface Code Syndrome Extraction (16 code patches)
    {
        SurfaceCodeState16 sc_state;
        init_surface_code_state16(&sc_state, 1337);

        for (int i = 0; i < WARMUP; ++i) {
            extract_surface_code_syndromes_avx512(&sc_state);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            extract_surface_code_syndromes_avx512(&sc_state);
            volatile uint32_t def = compute_total_defects_avx512(&sc_state);
            (void)def;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[16] Surface Code Syndrome Extraction (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/patch)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 17. Vectorized BCS Superconducting Quasiparticle Dispersion (16 momentum states)
    {
        BCSState16 bcs_state;
        init_bcs_state16(&bcs_state, 5.0f);

        for (int i = 0; i < WARMUP; ++i) {
            compute_bcs_dispersion_avx512(&bcs_state, 0.4f, 1.5f);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            compute_bcs_dispersion_avx512(&bcs_state, 0.4f, 1.5f);
            volatile float mg = compute_mean_gap_avx512(&bcs_state);
            (void)mg;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[17] BCS Superconducting Quasiparticles (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/k-state)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 18. Vectorized Ginzburg-Landau Abrikosov Vortex Profile (16 radial points)
    {
        GLVortexState16 gl_state;
        init_gl_vortex_state16(&gl_state, 50.0f);

        for (int i = 0; i < WARMUP; ++i) {
            compute_gl_vortex_profile_avx512(&gl_state, 5.0f, 40.0f, 2.0f);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            compute_gl_vortex_profile_avx512(&gl_state, 5.0f, 40.0f, 2.0f);
            volatile float mb = compute_mean_vortex_b_avx512(&gl_state);
            (void)mb;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[18] GL Abrikosov Vortex Profile (16x):     " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 19. Vectorized Helical Dirac Surface State Microkernel (16 k-space points)
    {
        alignas(64) float kx[16];
        alignas(64) float ky[16];
        alignas(64) float energy[16];
        alignas(64) float sx[16];
        alignas(64) float sy[16];

        for (int i = 0; i < 16; ++i) {
            kx[i] = 0.05f * (i + 1);
            ky[i] = 0.03f * (16 - i);
        }

        for (int i = 0; i < WARMUP; ++i) {
            helical_dirac_surface_step_avx512(kx, ky, 2.5f, energy, sx, sy, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            helical_dirac_surface_step_avx512(kx, ky, 2.5f, energy, sx, sy, 16);
            volatile float e0 = energy[0];
            (void)e0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[19] Helical Dirac Surface State (16x):      " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/k-point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 20. Vectorized BHZ Helical Edge Mode Microkernel (16 lateral points)
    {
        alignas(64) float y_arr[16];
        alignas(64) float psi_out[16];
        alignas(64) float jx_out[16];

        for (int i = 0; i < 16; ++i) {
            y_arr[i] = 0.5f * (i + 1);
        }

        for (int i = 0; i < WARMUP; ++i) {
            bhz_edge_mode_step_avx512(y_arr, 0.2f, 0.4f, 2.0f, psi_out, jx_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            bhz_edge_mode_step_avx512(y_arr, 0.2f, 0.4f, 2.0f, psi_out, jx_out, 16);
            volatile float p0 = psi_out[0];
            (void)p0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[20] BHZ Helical Edge Mode Profile (16x):    " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 21. Vectorized Chiral Majorana Edge State Microkernel (16 momentum modes)
    {
        alignas(64) float kx_arr[16];
        alignas(64) float energy_out[16];
        alignas(64) float occ_out[16];
        alignas(64) float flux_out[16];

        for (int i = 0; i < 16; ++i) {
            kx_arr[i] = 0.05f * (i + 1);
        }

        for (int i = 0; i < WARMUP; ++i) {
            chiral_majorana_edge_step_avx512(kx_arr, 2.0f, 0.5f, energy_out, occ_out, flux_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            chiral_majorana_edge_step_avx512(kx_arr, 2.0f, 0.5f, energy_out, occ_out, flux_out, 16);
            volatile float f0 = flux_out[0];
            (void)f0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[21] Chiral Majorana Edge Current (16x):    " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/mode)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 22. Vectorized 3D Dirac Semimetal Anisotropic Conical Dispersion (16 momentum points)
    {
        alignas(64) float kx_arr[16];
        alignas(64) float ky_arr[16];
        alignas(64) float kz_arr[16];
        alignas(64) float energy_out[16];
        alignas(64) float vgx_out[16];
        alignas(64) float vgy_out[16];
        alignas(64) float vgz_out[16];

        for (int i = 0; i < 16; ++i) {
            kx_arr[i] = 0.05f * (i + 1);
            ky_arr[i] = 0.04f * (16 - i);
            kz_arr[i] = 0.02f * (i + 2);
        }

        for (int i = 0; i < WARMUP; ++i) {
            dirac_semimetal_step_avx512(kx_arr, ky_arr, kz_arr, 2.5f, 1.2f, energy_out, vgx_out, vgy_out, vgz_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            dirac_semimetal_step_avx512(kx_arr, ky_arr, kz_arr, 2.5f, 1.2f, energy_out, vgx_out, vgy_out, vgz_out, 16);
            volatile float e0 = energy_out[0];
            (void)e0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[22] 3D Dirac Semimetal Dispersion (16x):   " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/k-point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 23. Vectorized Kitaev Honeycomb Plaquette Flux & Majorana Dispersion (16 k-points)
    {
        alignas(64) float kx_arr[16];
        alignas(64) float ky_arr[16];
        alignas(64) float energy_out[16];
        alignas(64) float flux_out[16];

        for (int i = 0; i < 16; ++i) {
            kx_arr[i] = 0.05f * (i + 1);
            ky_arr[i] = 0.04f * (16 - i);
        }

        for (int i = 0; i < WARMUP; ++i) {
            kitaev_honeycomb_step_avx512(kx_arr, ky_arr, 1.0f, 1.0f, 1.0f, energy_out, flux_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            kitaev_honeycomb_step_avx512(kx_arr, ky_arr, 1.0f, 1.0f, 1.0f, energy_out, flux_out, 16);
            volatile float e0 = energy_out[0];
            (void)e0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[23] Kitaev Honeycomb Majorana Step (16x):  " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/k-point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 24. Vectorized Magnetic Skyrmion Emergent Field & THE Step (16 radial points)
    {
        alignas(64) float r_arr[16];
        alignas(64) float b_eff_out[16];
        alignas(64) float mz_out[16];
        alignas(64) float v_hall_out[16];

        for (int i = 0; i < 16; ++i) {
            r_arr[i] = 1.0f * (i + 1);
        }

        for (int i = 0; i < WARMUP; ++i) {
            magnetic_skyrmion_step_avx512(r_arr, 0.1f, 1.0f, 0.5f, b_eff_out, mz_out, v_hall_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            magnetic_skyrmion_step_avx512(r_arr, 0.1f, 1.0f, 0.5f, b_eff_out, mz_out, v_hall_out, 16);
            volatile float b0 = b_eff_out[0];
            (void)b0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[24] Magnetic Skyrmion & THE Step (16x):   " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 25. Vectorized Superfluid Helium Quantized Vortex Velocity & Density Profile (16 points)
    {
        alignas(64) float r_arr[16];
        alignas(64) float v_theta_out[16];
        alignas(64) float rho_s_out[16];
        alignas(64) float e_kin_out[16];

        for (int i = 0; i < 16; ++i) {
            r_arr[i] = 0.5f * (i + 1);
        }

        for (int i = 0; i < WARMUP; ++i) {
            superfluid_vortex_step_avx512(r_arr, 1.0f, 0.2f, 145.0f, v_theta_out, rho_s_out, e_kin_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            superfluid_vortex_step_avx512(r_arr, 1.0f, 0.2f, 145.0f, v_theta_out, rho_s_out, e_kin_out, 16);
            volatile float vt0 = v_theta_out[0];
            (void)vt0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[25] Superfluid Quantized Vortex (16x):      " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 26. Vectorized Bogoliubov Phonon-Roton Dispersion (16 momentum points)
    {
        alignas(64) float p_arr[16];
        alignas(64) float energy_out[16];
        alignas(64) float vg_out[16];
        alignas(64) float vph_out[16];

        for (int i = 0; i < 16; ++i) {
            p_arr[i] = 1.0f + 0.1f * (i + 1);
        }

        for (int i = 0; i < WARMUP; ++i) {
            phonon_roton_step_avx512(p_arr, 8.6f, 1.9f, 0.5f, 1.0f, energy_out, vg_out, vph_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            phonon_roton_step_avx512(p_arr, 8.6f, 1.9f, 0.5f, 1.0f, energy_out, vg_out, vph_out, 16);
            volatile float e0 = energy_out[0];
            (void)e0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[26] Phonon-Roton Dispersion Step (16x):    " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/mode)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 27. Vectorized Gross-Pitaevskii Dark Soliton Profile Step (16 spatial points)
    {
        alignas(64) float x_arr[16];
        alignas(64) float rho_out[16];
        alignas(64) float phase_out[16];

        for (int i = 0; i < 16; ++i) {
            x_arr[i] = -4.0f + 0.5f * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            gp_dark_soliton_step_avx512(x_arr, 0.0f, 1.0f, 0.3f, 100.0f, rho_out, phase_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            gp_dark_soliton_step_avx512(x_arr, 0.0f, 1.0f, 0.3f, 100.0f, rho_out, phase_out, 16);
            volatile float r0 = rho_out[0];
            (void)r0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[27] GP Dark Soliton Profile (16x):         " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 28. Efimov Trimer Hyperradial Wavefunction Step (16 hyperradii)
    {
        alignas(64) double R_arr[16];
        alignas(64) double F_out[16];
        alignas(64) double P_out[16];

        for (int i = 0; i < 16; ++i) {
            R_arr[i] = 1.0 + 0.2 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_efimov_trimer_step_avx512(R_arr, 1.00624, 1.0, 0.0, 0.1, F_out, P_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_efimov_trimer_step_avx512(R_arr, 1.00624, 1.0, 0.0, 0.1, F_out, P_out, 16);
            volatile double f0 = F_out[0];
            (void)f0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[28] Efimov Trimer Hyperradial (16x):       " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 29. Unitary Fermi Gas Local Density Approximation (LDA) Step (16 points)
    {
        alignas(64) double n_arr[16];
        alignas(64) double vtrap_arr[16];
        alignas(64) double ef_out[16];
        alignas(64) double mu_out[16];
        alignas(64) double gap_out[16];
        alignas(64) double vs_out[16];

        for (int i = 0; i < 16; ++i) {
            n_arr[i] = 0.5 + 0.05 * i;
            vtrap_arr[i] = 0.02 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_unitary_fermi_lda_step_avx512(n_arr, vtrap_arr, 0.376, 0.44, 1.0, ef_out, mu_out, gap_out, vs_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_unitary_fermi_lda_step_avx512(n_arr, vtrap_arr, 0.376, 0.44, 1.0, ef_out, mu_out, gap_out, vs_out, 16);
            volatile double e0 = ef_out[0];
            (void)e0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[29] Unitary Fermi Gas LDA (16x):           " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 30. Jaynes-Cummings State Evolution Step (16 photon levels)
    {
        alignas(64) double n_arr[16];
        alignas(64) double omega_out[16];
        alignas(64) double inv_out[16];
        alignas(64) double split_out[16];

        for (int i = 0; i < 16; ++i) {
            n_arr[i] = (double)i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_jaynes_cummings_step_avx512(n_arr, 0.05, 0.01, 10.0, omega_out, inv_out, split_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_jaynes_cummings_step_avx512(n_arr, 0.05, 0.01, 10.0, omega_out, inv_out, split_out, 16);
            volatile double w0 = omega_out[0];
            (void)w0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[30] Jaynes-Cummings State Evolution (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/level)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 31. Dicke Superradiant Collective Spin Emission Step (16 M-states)
    {
        alignas(64) double M_arr[16];
        alignas(64) double gamma_out[16];
        alignas(64) double norm_out[16];

        for (int i = 0; i < 16; ++i) {
            M_arr[i] = -8.0 + (double)i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_dicke_superradiance_step_avx512(M_arr, 10.0, 1.0, gamma_out, norm_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_dicke_superradiance_step_avx512(M_arr, 10.0, 1.0, gamma_out, norm_out, 16);
            volatile double g0 = gamma_out[0];
            (void)g0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[31] Dicke Superradiance Collective (16x):   " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/M-state)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 32. Optomechanical Dynamical Backaction Step (16 detunings)
    {
        alignas(64) double d_arr[16];
        alignas(64) double gamma_out[16];
        alignas(64) double spring_out[16];

        for (int i = 0; i < 16; ++i) {
            d_arr[i] = -10.0 + 1.25 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_optomechanical_cooling_step_avx512(d_arr, 5.0, 1.0, 0.2, gamma_out, spring_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_optomechanical_cooling_step_avx512(d_arr, 5.0, 1.0, 0.2, gamma_out, spring_out, 16);
            volatile double g0 = gamma_out[0];
            (void)g0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[32] Optomechanical Backaction (16x):       " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/detuning)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 33. Rydberg Blockade van der Waals Step (16 distances)
    {
        alignas(64) double r_arr[16];
        alignas(64) double shift_out[16];
        alignas(64) double block_out[16];

        for (int i = 0; i < 16; ++i) {
            r_arr[i] = 1.0 + 0.5 * (i + 1);
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_rydberg_blockade_step_avx512(r_arr, 50.0, 0.01, shift_out, block_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_rydberg_blockade_step_avx512(r_arr, 50.0, 0.01, shift_out, block_out, 16);
            volatile double s0 = shift_out[0];
            (void)s0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[33] Rydberg Blockade Shift (16x):          " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/pair)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 34. Vectorized CSS Syndrome Decode Step (16 blocks)
    {
        alignas(64) uint32_t ex_arr[16];
        alignas(64) uint32_t ez_arr[16];
        alignas(64) uint32_t syn_x[16];
        alignas(64) uint32_t syn_z[16];

        for (int i = 0; i < 16; ++i) {
            ex_arr[i] = 1 << (i % 7);
            ez_arr[i] = 1 << ((i + 3) % 7);
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_css_syndrome_decode_step_avx512(ex_arr, ez_arr, 0b0001111, 0b0110011, syn_x, syn_z, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_css_syndrome_decode_step_avx512(ex_arr, ez_arr, 0b0001111, 0b0110011, syn_x, syn_z, 16);
            volatile uint32_t s0 = syn_x[0];
            (void)s0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[34] CSS Syndrome Decode Step (16x):        " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/block)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 35. Magic State Distillation 15-to-1 Step (16 state batches)
    {
        alignas(64) double eps_arr[16];
        alignas(64) double eps_out[16];
        alignas(64) double pacc_out[16];

        for (int i = 0; i < 16; ++i) {
            eps_arr[i] = 0.005 + 0.005 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_magic_state_distillation_step_avx512(eps_arr, eps_out, pacc_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_magic_state_distillation_step_avx512(eps_arr, eps_out, pacc_out, 16);
            volatile double e0 = eps_out[0];
            (void)e0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[35] Magic State Distillation 15-to-1 (16x):" << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/batch)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 36. Topological Surface Code Lattice Surgery Step (16 junctions)
    {
        alignas(64) uint32_t p1_arr[16];
        alignas(64) uint32_t p2_arr[16];
        alignas(64) uint32_t parity_out[16];
        alignas(64) uint32_t anyon_out[16];

        for (int i = 0; i < 16; ++i) {
            p1_arr[i] = 1 << (i % 5);
            p2_arr[i] = 1 << ((i + 2) % 5);
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_lattice_surgery_step_avx512(p1_arr, p2_arr, 0b11111, parity_out, anyon_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_lattice_surgery_step_avx512(p1_arr, p2_arr, 0b11111, parity_out, anyon_out, 16);
            volatile uint32_t p0 = parity_out[0];
            (void)p0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[36] Surface Code Lattice Surgery (16x):   " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/junction)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 37. Nielsen Geometric Complexity Velocity Step (16 points)
    {
        alignas(64) double he_arr[16];
        alignas(64) double hh_arr[16];
        alignas(64) double vel_out[16];
        alignas(64) double kin_out[16];

        for (int i = 0; i < 16; ++i) {
            he_arr[i] = 0.5 + 0.1 * i;
            hh_arr[i] = 0.01 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_nielsen_complexity_step_avx512(he_arr, hh_arr, 1.0, 100.0, vel_out, kin_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_nielsen_complexity_step_avx512(he_arr, hh_arr, 1.0, 100.0, vel_out, kin_out, 16);
            volatile double v0 = vel_out[0];
            (void)v0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[37] Nielsen Complexity Velocity (16x):    " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 38. Szilard Information Engine & Landauer Dissipation (16 temperatures)
    {
        alignas(64) double t_arr[16];
        alignas(64) double w_out[16];
        alignas(64) double q_out[16];
        alignas(64) double eff_out[16];

        for (int i = 0; i < 16; ++i) {
            t_arr[i] = 100.0 + 20.0 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_szilard_engine_step_avx512(t_arr, 0.05, w_out, q_out, eff_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_szilard_engine_step_avx512(t_arr, 0.05, w_out, q_out, eff_out, 16);
            volatile double w0 = w_out[0];
            (void)w0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[38] Szilard Information Engine (16x):     " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 39. Quantum Otto Heat Engine & Curzon-Ahlborn (16 frequencies)
    {
        alignas(64) double oh_arr[16];
        alignas(64) double w_out[16];
        alignas(64) double eta_otto[16];
        alignas(64) double eta_ca[16];

        for (int i = 0; i < 16; ++i) {
            oh_arr[i] = 20.0 + 2.0 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_quantum_otto_step_avx512(oh_arr, 10.0, 600.0, 300.0, w_out, eta_otto, eta_ca, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_quantum_otto_step_avx512(oh_arr, 10.0, 600.0, 300.0, w_out, eta_otto, eta_ca, 16);
            volatile double w0 = w_out[0];
            (void)w0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[39] Quantum Otto & Curzon-Ahlborn (16x):   " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/cycle)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 40. Quantum Battery Superradiant Charging Step (16 time samples)
    {
        alignas(64) double t_arr[16];
        alignas(64) double e_out[16];
        alignas(64) double p_out[16];

        for (int i = 0; i < 16; ++i) {
            t_arr[i] = 0.1 * (i + 1);
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_quantum_battery_step_avx512(t_arr, 16.0, 1.0, 0.5, e_out, p_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_quantum_battery_step_avx512(t_arr, 16.0, 1.0, 0.5, e_out, p_out, 16);
            volatile double e0 = e_out[0];
            (void)e0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[40] Quantum Battery Charging (16x):        " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/sample)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 41. Stochastic Quantum Trajectory Step (16 trajectories)
    {
        alignas(64) double r_arr[16];
        alignas(64) double dw_arr[16];
        alignas(64) double r_out[16];
        alignas(64) double sig_out[16];

        for (int i = 0; i < 16; ++i) {
            r_arr[i] = 0.5;
            dw_arr[i] = 0.01 * (i - 8);
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_quantum_trajectory_step_avx512(r_arr, dw_arr, 0.001, 1.0, 0.8, r_out, sig_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_quantum_trajectory_step_avx512(r_arr, dw_arr, 0.001, 1.0, 0.8, r_out, sig_out, 16);
            volatile double r0 = r_out[0];
            (void)r0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[41] Stochastic Quantum Trajectory (16x):   " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/trajectory)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 42. Accelerated Unruh-DeWitt Detector Response (16 energy levels)
    {
        alignas(64) double om_arr[16];
        alignas(64) double exc_out[16];
        alignas(64) double deexc_out[16];
        alignas(64) double ratio_out[16];

        for (int i = 0; i < 16; ++i) {
            om_arr[i] = 0.5 + 0.1 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_unruh_detector_step_avx512(om_arr, 1.0, 0.2, exc_out, deexc_out, ratio_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_unruh_detector_step_avx512(om_arr, 1.0, 0.2, exc_out, deexc_out, ratio_out, 16);
            volatile double e0 = exc_out[0];
            (void)e0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[42] Accelerated Unruh Detector (16x):       " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/level)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 43. Vacuum Entanglement Harvesting Concurrence (16 distance samples)
    {
        alignas(64) double d_arr[16];
        alignas(64) double corr_out[16];
        alignas(64) double concur_out[16];

        for (int i = 0; i < 16; ++i) {
            d_arr[i] = 0.2 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_entanglement_harvesting_step_avx512(d_arr, 0.05, 0.5, 1.0, corr_out, concur_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_entanglement_harvesting_step_avx512(d_arr, 0.05, 0.5, 1.0, corr_out, concur_out, 16);
            volatile double c0 = concur_out[0];
            (void)c0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[43] Vacuum Entanglement Harvesting (16x):  " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/sample)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 44. Hawking Radiation Page Curve (16 time slices)
    {
        alignas(64) double t_arr[16];
        alignas(64) double th_out[16];
        alignas(64) double bh_out[16];
        alignas(64) double page_out[16];

        for (int i = 0; i < 16; ++i) {
            t_arr[i] = 10.0 * (i + 1);
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_page_curve_step_avx512(t_arr, 1000.0, 200.0, th_out, bh_out, page_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_page_curve_step_avx512(t_arr, 1000.0, 200.0, th_out, bh_out, page_out, 16);
            volatile double p0 = page_out[0];
            (void)p0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[44] Hawking Page Curve Step (16x):         " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/slice)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 45. Traversable Wormhole Teleportation (16 coupling samples)
    {
        alignas(64) double h_arr[16];
        alignas(64) double shift_out[16];
        alignas(64) double fid_out[16];

        for (int i = 0; i < 16; ++i) {
            h_arr[i] = 0.1 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_wormhole_teleportation_step_avx512(h_arr, 0.5, 2.0, 5.0, shift_out, fid_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_wormhole_teleportation_step_avx512(h_arr, 0.5, 2.0, 5.0, shift_out, fid_out, 16);
            volatile double f0 = fid_out[0];
            (void)f0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[45] Traversable Wormhole Teleport (16x):   " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/sample)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 46. Holographic Bulk-to-Boundary Propagator (16 depth points)
    {
        alignas(64) double z_arr[16];
        alignas(64) double prop_out[16];
        alignas(64) double scale_out[16];

        for (int i = 0; i < 16; ++i) {
            z_arr[i] = 0.1 * (i + 1);
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_holographic_propagator_step_avx512(z_arr, 1.0, 3.0, 1.0, prop_out, scale_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_holographic_propagator_step_avx512(z_arr, 1.0, 3.0, 1.0, prop_out, scale_out, 16);
            volatile double p0 = prop_out[0];
            (void)p0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[46] Holographic Propagator Step (16x):     " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/depth)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 47. Ryu-Takayanagi Entanglement Entropy (16 intervals)
    {
        alignas(64) double l_arr[16];
        alignas(64) double s_out[16];
        alignas(64) double z_out[16];

        for (int i = 0; i < 16; ++i) {
            l_arr[i] = 0.5 + 0.5 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_ryu_takayanagi_step_avx512(l_arr, 1.0, 0.01, 1.0, s_out, z_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_ryu_takayanagi_step_avx512(l_arr, 1.0, 0.01, 1.0, s_out, z_out, 16);
            volatile double s0 = s_out[0];
            (void)s0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[47] Ryu-Takayanagi Holographic EE (16x):   " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/interval)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 48. SYK Out-of-Time-Ordered Correlator (OTOC) (16 time slices)
    {
        alignas(64) double t_arr[16];
        alignas(64) double otoc_out[16];
        alignas(64) double scr_out[16];

        for (int i = 0; i < 16; ++i) {
            t_arr[i] = 0.05 * (i + 1);
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_syk_otoc_step_avx512(t_arr, 0.1, 100.0, 0.01, otoc_out, scr_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_syk_otoc_step_avx512(t_arr, 0.1, 100.0, 0.01, otoc_out, scr_out, 16);
            volatile double o0 = otoc_out[0];
            (void)o0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[48] SYK Chaos OTOC Step (16x):             " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/slice)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 49. Chern-Simons Knot Invariant (16 crossing samples)
    {
        alignas(64) double c_arr[16];
        alignas(64) double l_arr[16];
        alignas(64) double b_out[16];
        alignas(64) double w_out[16];

        for (int i = 0; i < 16; ++i) {
            c_arr[i] = (double)i;
            l_arr[i] = 1.0 + 0.5 * (i % 4);
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_chern_simons_knot_step_avx512(c_arr, l_arr, 5.0, b_out, w_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_chern_simons_knot_step_avx512(c_arr, l_arr, 5.0, b_out, w_out, 16);
            volatile double b0 = b_out[0];
            (void)b0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[49] Chern-Simons Knot Invariant (16x):     " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/crossing)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 50. Topological Phononic Bandgap Dispersion (16 k-points)
    {
        alignas(64) double k_arr[16];
        alignas(64) double up_out[16];
        alignas(64) double gap_out[16];

        for (int i = 0; i < 16; ++i) {
            k_arr[i] = 0.05 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_phononic_bandgap_step_avx512(k_arr, 3500.0, 50.0, up_out, gap_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_phononic_bandgap_step_avx512(k_arr, 3500.0, 50.0, up_out, gap_out, 16);
            volatile double u0 = up_out[0];
            (void)u0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[50] Topological Phononic Bandgap (16x):    " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/k-point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 51. Circuit Quantum Acoustodynamics (cQAD) SAW Cavity (16 frequencies)
    {
        alignas(64) double f_arr[16];
        alignas(64) double dec_out[16];
        alignas(64) double rabi_out[16];

        for (int i = 0; i < 16; ++i) {
            f_arr[i] = 1.0 + 0.1 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_qad_saw_cavity_step_avx512(f_arr, 3.1415926535, 10.0, 25.0, dec_out, rabi_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_qad_saw_cavity_step_avx512(f_arr, 3.1415926535, 10.0, 25.0, dec_out, rabi_out, 16);
            volatile double d0 = dec_out[0];
            (void)d0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[51] Circuit Quantum Acoustodynamics (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/frequency)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 52. Optomechanical Ponderomotive Squeezing (16 sideband points)
    {
        alignas(64) double f_arr[16];
        alignas(64) double noise_out[16];
        alignas(64) double db_out[16];

        for (int i = 0; i < 16; ++i) {
            f_arr[i] = 10.0 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_optomechanical_squeezing_step_avx512(f_arr, 20.0, 100.0, 0.85, noise_out, db_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_optomechanical_squeezing_step_avx512(f_arr, 20.0, 100.0, 0.85, noise_out, db_out, 16);
            volatile double n0 = noise_out[0];
            (void)n0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[52] Optomechanical Squeezing (16x):      " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 53. Non-Classical Phonon Blockade (16 drive amplitudes)
    {
        alignas(64) double d_arr[16];
        alignas(64) double g2_out[16];
        alignas(64) double blk_out[16];

        for (int i = 0; i < 16; ++i) {
            d_arr[i] = 0.2 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_phonon_blockade_step_avx512(d_arr, 5.0, 1.0, g2_out, blk_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_phonon_blockade_step_avx512(d_arr, 5.0, 1.0, g2_out, blk_out, 16);
            volatile double g0 = g2_out[0];
            (void)g0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[53] Non-Classical Phonon Blockade (16x):   " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 54. Quantum Coherence & Ergotropy Work Extraction (16 states)
    {
        alignas(64) double init_e[16];
        alignas(64) double deph_e[16];
        alignas(64) double pass_e[16];
        alignas(64) double tot_w[16];
        alignas(64) double coh_w[16];

        for (int i = 0; i < 16; ++i) {
            init_e[i] = 100.0 + 5.0 * i;
            deph_e[i] = 80.0 + 3.0 * i;
            pass_e[i] = 50.0 + 1.0 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_ergotropy_work_step_avx512(init_e, deph_e, pass_e, tot_w, coh_w, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_ergotropy_work_step_avx512(init_e, deph_e, pass_e, tot_w, coh_w, 16);
            volatile double w0 = tot_w[0];
            (void)w0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[54] Quantum Ergotropy Extraction (16x):   " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/state)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 55. Finite-Time Landauer Dissipation (16 erasure protocols)
    {
        alignas(64) double tau_arr[16];
        alignas(64) double tot_w[16];
        alignas(64) double diss_w[16];

        for (int i = 0; i < 16; ++i) {
            tau_arr[i] = 10.0 + 5.0 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_finite_time_landauer_step_avx512(tau_arr, 18.0, 500.0, tot_w, diss_w, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_finite_time_landauer_step_avx512(tau_arr, 18.0, 500.0, tot_w, diss_w, 16);
            volatile double d0 = diss_w[0];
            (void)d0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[55] Finite-Time Landauer Dissipation (16x):" << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/protocol)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 56. Autonomous Quantum Absorption Refrigerator (16 modes)
    {
        alignas(64) double wc_arr[16];
        alignas(64) double cop_out[16];
        alignas(64) double flux_out[16];

        for (int i = 0; i < 16; ++i) {
            wc_arr[i] = 1.0 + 0.5 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_quantum_refrigerator_step_avx512(wc_arr, 10.0, 0.45, 0.25, cop_out, flux_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_quantum_refrigerator_step_avx512(wc_arr, 10.0, 0.45, 0.25, cop_out, flux_out, 16);
            volatile double c0 = cop_out[0];
            (void)c0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[56] Quantum Absorption Refrigerator (16x):" << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/mode)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 57. Anomalous Thermal Rectification Diode (16 biases)
    {
        alignas(64) double dt_arr[16];
        alignas(64) double r_out[16];
        alignas(64) double eta_out[16];

        for (int i = 0; i < 16; ++i) {
            dt_arr[i] = 5.0 + 2.0 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_thermal_rectification_step_avx512(dt_arr, 2.5, 0.05, 100.0, r_out, eta_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_thermal_rectification_step_avx512(dt_arr, 2.5, 0.05, 100.0, r_out, eta_out, 16);
            volatile double r0 = r_out[0];
            (void)r0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[57] Anomalous Thermal Rectification (16x):" << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/bias)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 58. ETH Spectral Fluctuations (16 eigenstates)
    {
        alignas(64) double a_arr[16];
        alignas(64) double m_arr[16];
        alignas(64) double s_arr[16];
        alignas(64) double del_out[16];
        alignas(64) double bnd_out[16];

        for (int i = 0; i < 16; ++i) {
            a_arr[i] = 1.0 + 0.05 * (i % 3);
            m_arr[i] = 1.0;
            s_arr[i] = 5.0 + 0.5 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_eth_spectral_fluctuations_step_avx512(a_arr, m_arr, s_arr, 2.0, del_out, bnd_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_eth_spectral_fluctuations_step_avx512(a_arr, m_arr, s_arr, 2.0, del_out, bnd_out, 16);
            volatile double d0 = del_out[0];
            (void)d0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[58] ETH Spectral Fluctuations (16x):      " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/eigenstate)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 59. MBL Logarithmic Entanglement Growth (16 time slices)
    {
        alignas(64) double t_arr[16];
        alignas(64) double ent_out[16];
        alignas(64) double frc_out[16];

        for (int i = 0; i < 16; ++i) {
            t_arr[i] = 10.0 * (i + 1);
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_mbl_log_entanglement_step_avx512(t_arr, 0.1, 4.5, 0.5, 1.2, ent_out, frc_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_mbl_log_entanglement_step_avx512(t_arr, 0.1, 4.5, 0.5, 1.2, ent_out, frc_out, 16);
            volatile double e0 = ent_out[0];
            (void)e0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples); double avg_cycles = _cs.median; double _iqr = _cs.iqr;
        std::cout << "[59] MBL Logarithmic Entanglement (16x):   " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/slice)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 60. PXP Quantum Scar Revival (16 time slices)
    {
        alignas(64) double t_arr[16];
        alignas(64) double fid_out[16];
        alignas(64) double leak_out[16];

        for (int i = 0; i < 16; ++i) {
            t_arr[i] = 0.25 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_pxp_quantum_scar_step_avx512(t_arr, 1.5, 0.02, 8, fid_out, leak_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_pxp_quantum_scar_step_avx512(t_arr, 1.5, 0.02, 8, fid_out, leak_out, 16);
            volatile double f0 = fid_out[0];
            (void)f0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples);
        double avg_cycles = _cs.median;
        double _iqr = _cs.iqr;
        std::cout << "[60] PXP Quantum Scar Revival (16x):      " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/slice)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    // 61. Krylov Operator Growth Complexity (16 time slices)
    {
        alignas(64) double t_arr[16];
        alignas(64) double k_out[16];
        alignas(64) double p0_out[16];

        for (int i = 0; i < 16; ++i) {
            t_arr[i] = 0.1 * i;
        }

        for (int i = 0; i < WARMUP; ++i) {
            weft_krylov_complexity_step_avx512(t_arr, 0.8, 1.5, k_out, p0_out, 16);
        }

        std::vector<uint64_t> cycle_samples; cycle_samples.reserve(RUNS);
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            weft_krylov_complexity_step_avx512(t_arr, 0.8, 1.5, k_out, p0_out, 16);
            volatile double k0 = k_out[0];
            (void)k0;
            uint64_t t1 = rdtsc_end();
            cycle_samples.push_back(t1 - t0);
        }
        CycleStats _cs = compute_cycle_stats(cycle_samples);
        double avg_cycles = _cs.median;
        double _iqr = _cs.iqr;
        std::cout << "[61] Krylov Complexity Growth (16x):      " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/slice)" << " [IQR: " << _iqr << "]" << std::endl;
    }

    std::cout << "================================================================================" << std::endl;
    std::cout << "✅ Cycle-accurate hardware microkernel audit complete. All 61 kernels profiled (median cycles, IQR reported)." << std::endl;
    return 0;
}
