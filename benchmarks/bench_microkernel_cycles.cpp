#include <iostream>
#include <vector>
#include <chrono>
#include <numeric>
#include <cmath>
#include <cstring>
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

int main() {
    std::cout << "================================================================================" << std::endl;
    std::cout << "     STRATUM WEFT HARDWARE-ACCURATE CYCLE PROFILER (Zen 4 AVX-512 Microkernels)   " << std::endl;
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

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            out = dot_product_vnni_avx512(A.data(), B.data(), K);
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[1] WEFT-3 VNNI GEMV (K=4096):          " << avg_cycles << " cycles (" 
                  << (double)K / avg_cycles << " ops/cycle)" << std::endl;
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

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            out = dot_product_bf16_avx512(A.data(), B.data(), K);
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[2] WEFT-4 BF16 GEMV (K=4096):          " << avg_cycles << " cycles (" 
                  << (double)K / avg_cycles << " ops/cycle)" << std::endl;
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

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            out = dot_product_bitalg_avx512(packed_act.data(), packed_weight.data(), num_u64);
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[3] WEFT-5 BITALG SUBBIT (K=4096 bits):   " << avg_cycles << " cycles (" 
                  << (double)(num_u64 * 64) / avg_cycles << " bits/cycle)" << std::endl;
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

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            fused_rmsnorm_rope_avx512(x.data(), weight.data(), q_out.data(), k_out.data(), 1, dim, head_dim);
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[4] Fused RMSNorm-RoPE (dim=4096):       " << avg_cycles << " cycles" << std::endl;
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

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            fused_swiglu_avx512(gate.data(), up.data(), out.data(), dim);
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[5] Fused SwiGLU (dim=4096):             " << avg_cycles << " cycles" << std::endl;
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

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            fused_flash_attention_avx512(Q.data(), K.data(), V.data(), O.data(), seq_len, head_dim);
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[6] Fused Flash Attention (N=512, D=64):  " << avg_cycles << " cycles" << std::endl;
    }

    // 7. In-Register 64x64 Bitboard Transpose
    {
        alignas(64) uint64_t board[64];
        alignas(64) uint64_t transposed[64];
        for (int i = 0; i < 64; ++i) board[i] = 0xAAAAAAAAAAAAAAAAULL ^ (1ULL << (i % 64));

        for (int i = 0; i < WARMUP; ++i) {
            transpose_64x64_bitboard_avx512(board, transposed);
        }

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            transpose_64x64_bitboard_avx512(board, transposed);
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[7] In-Register 64x64 Bitboard Transpose: " << avg_cycles << " cycles" << std::endl;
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

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            volatile float res = dot_product_int4_paged_kv_avx512(k_quant.data(), q.data(), scale, 8.0f, dim);
            (void)res;
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[8] INT4 Paged KV Dot Product (dim=128):  " << avg_cycles << " cycles" << std::endl;
    }

    // 9. In-Register 8-Qubit Quantum Gate Simulator (Hadamard + CNOT)
    {
        QuantumState256 qstate;
        init_quantum_state(&qstate);

        for (int i = 0; i < WARMUP; ++i) {
            apply_hadamard_avx512(&qstate, 4);
            apply_cnot_avx512(&qstate, 4, 5);
        }

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            apply_hadamard_avx512(&qstate, 4);
            apply_cnot_avx512(&qstate, 4, 5);
            volatile float norm = compute_quantum_norm_avx512(&qstate);
            (void)norm;
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[9] In-Register 8-Qubit H+CNOT Gate Sim:  " << avg_cycles << " cycles" << std::endl;
    }

    // 10. Vectorized Stochastic Langevin Integrator (16 Brownian trajectories)
    {
        LangevinState16 lstate;
        init_langevin_state16(&lstate);

        for (int i = 0; i < WARMUP; ++i) {
            step_langevin_harmonic_avx512(&lstate, 1.0f, 0.001f, 10.0f, 1.0f, 0.05f);
        }

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            step_langevin_harmonic_avx512(&lstate, 1.0f, 0.001f, 10.0f, 1.0f, 0.05f);
            volatile float jar = compute_jarzynski_average_avx512(&lstate, 1.0f);
            (void)jar;
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[10] Vectorized Langevin Integrator (16x): " << avg_cycles << " cycles (" 
                  << avg_cycles / 16.0 << " cycles/particle)" << std::endl;
    }

    // 11. Vectorized Split-Step Non-Linear Optical Phase Rotation (16 grid points)
    {
        OpticalEnvelope16 env;
        init_optical_envelope16(&env, 1.0f);

        for (int i = 0; i < WARMUP; ++i) {
            apply_kerr_phase_avx512(&env, 1.2f, 0.001f);
        }

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            apply_kerr_phase_avx512(&env, 1.2f, 0.001f);
            volatile float energy = compute_optical_energy_avx512(&env);
            (void)energy;
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[11] Kerr Split-Step SPM Phase Rotation (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << std::endl;
    }

    // 12. Vectorized Relativistic Israel-Stewart Hydrodynamics Step (16 fluid cells)
    {
        RelativisticHydroState16 hstate;
        init_relativistic_hydro_state16(&hstate, 30.0f);

        for (int i = 0; i < WARMUP; ++i) {
            step_relativistic_hydro_avx512(&hstate, 0.01f, 0.5f, 0.08f);
        }

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            step_relativistic_hydro_avx512(&hstate, 0.01f, 0.5f, 0.08f);
            volatile float tot_e = compute_total_energy_avx512(&hstate);
            (void)tot_e;
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[12] Relativistic Israel-Stewart Hydro (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/cell)" << std::endl;
    }

    // 13. Vectorized Gravitational Waveform Inspiral & Strain Generator (16 time samples)
    {
        GravitationalWaveState16 gw_state;
        init_gw_state16(&gw_state, 50.0f, 0.0005f);

        for (int i = 0; i < WARMUP; ++i) {
            compute_gw_strain_avx512(&gw_state, 30.0f, 400.0f);
        }

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            compute_gw_strain_avx512(&gw_state, 30.0f, 400.0f);
            volatile float peak_s = compute_peak_strain_avx512(&gw_state);
            (void)peak_s;
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[13] Gravitational Waveform Generator (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/sample)" << std::endl;
    }

    // 14. Vectorized Mukhanov-Sasaki Cosmological Wave Equation Step (16 Fourier modes)
    {
        MukhanovSasakiState16 ms_state;
        init_mukhanov_sasaki_state16(&ms_state, 0.002f, -10.0f);

        for (int i = 0; i < WARMUP; ++i) {
            step_mukhanov_sasaki_avx512(&ms_state, -5.0f, 0.01f, 0.005f);
        }

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            step_mukhanov_sasaki_avx512(&ms_state, -5.0f, 0.01f, 0.005f);
            volatile float p_mean = compute_mean_curvature_power_avx512(&ms_state);
            (void)p_mean;
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[14] Mukhanov-Sasaki Perturbation Step (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/mode)" << std::endl;
    }

    // 15. Vectorized Big Bang Nucleosynthesis (BBN) Reaction Step (16 channels)
    {
        BBNReactionState16 bbn_state;
        init_bbn_reaction_state16(&bbn_state, 0.5f);

        for (int i = 0; i < WARMUP; ++i) {
            step_bbn_network_avx512(&bbn_state, 1.0f, 6.1f);
        }

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            step_bbn_network_avx512(&bbn_state, 1.0f, 6.1f);
            volatile float y4 = compute_mean_helium4_yield_avx512(&bbn_state);
            (void)y4;
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[15] BBN Reaction Network Step (16x):       " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/channel)" << std::endl;
    }

    // 16. Vectorized Planar Surface Code Syndrome Extraction (16 code patches)
    {
        SurfaceCodeState16 sc_state;
        init_surface_code_state16(&sc_state, 1337);

        for (int i = 0; i < WARMUP; ++i) {
            extract_surface_code_syndromes_avx512(&sc_state);
        }

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            extract_surface_code_syndromes_avx512(&sc_state);
            volatile uint32_t def = compute_total_defects_avx512(&sc_state);
            (void)def;
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[16] Surface Code Syndrome Extraction (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/patch)" << std::endl;
    }

    // 17. Vectorized BCS Superconducting Quasiparticle Dispersion (16 momentum states)
    {
        BCSState16 bcs_state;
        init_bcs_state16(&bcs_state, 5.0f);

        for (int i = 0; i < WARMUP; ++i) {
            compute_bcs_dispersion_avx512(&bcs_state, 0.4f, 1.5f);
        }

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            compute_bcs_dispersion_avx512(&bcs_state, 0.4f, 1.5f);
            volatile float mg = compute_mean_gap_avx512(&bcs_state);
            (void)mg;
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[17] BCS Superconducting Quasiparticles (16x): " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/k-state)" << std::endl;
    }

    // 18. Vectorized Ginzburg-Landau Abrikosov Vortex Profile (16 radial points)
    {
        GLVortexState16 gl_state;
        init_gl_vortex_state16(&gl_state, 50.0f);

        for (int i = 0; i < WARMUP; ++i) {
            compute_gl_vortex_profile_avx512(&gl_state, 5.0f, 40.0f, 2.0f);
        }

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            compute_gl_vortex_profile_avx512(&gl_state, 5.0f, 40.0f, 2.0f);
            volatile float mb = compute_mean_vortex_b_avx512(&gl_state);
            (void)mb;
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[18] GL Abrikosov Vortex Profile (16x):     " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/point)" << std::endl;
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

        uint64_t total_cycles = 0;
        for (int i = 0; i < RUNS; ++i) {
            uint64_t t0 = rdtsc_start();
            helical_dirac_surface_step_avx512(kx, ky, 2.5f, energy, sx, sy, 16);
            volatile float e0 = energy[0];
            (void)e0;
            uint64_t t1 = rdtsc_end();
            total_cycles += (t1 - t0);
        }
        double avg_cycles = (double)total_cycles / RUNS;
        std::cout << "[19] Helical Dirac Surface State (16x):      " << avg_cycles << " cycles ("
                  << avg_cycles / 16.0 << " cycles/k-point)" << std::endl;
    }

    std::cout << "================================================================================" << std::endl;
    std::cout << "✅ Cycle-accurate hardware microkernel audit complete. All 19 kernels profiled." << std::endl;
    return 0;
}
