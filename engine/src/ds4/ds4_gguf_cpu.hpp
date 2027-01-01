// src/ds4/ds4_gguf_cpu.hpp - a GGUF's MXFP4 experts on the CPU lane of maya-ds4 (the format: ds4_gguf.cuh).  The
// weights are read where they lie (the GGUF file's mapping), each block decoded once for all the activations of a
// call (mx_rows: int8 dots, the CPU's best vector tier at run time; a scalar loop otherwise).
#pragma once

#include "../../include/maya/kernels/cpu/iq_few.hpp"   // (some tests take this header without include/)
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maya::ds4::gguf {

constexpr int kMxCpuMaxN = 8;   // activations a call

/// y[i][r - r0] = (row r of W) . x[i] for r0 <= r < r1 and i < n (n <= kMxCpuMaxN): W's rows hold k values
/// (k % 32 == 0) as MXFP4 blocks, rb bytes apart.  (F32 activations: the tests' and the benchmark's old path.)
void mx_cpu_rows(const uint8_t* w, size_t rb, int k, int r0, int r1, const float* const* x, int n, float* const* y);

/// A GGUF's low-bit experts (ds4_iq.cuh's types) on the CPU lane - ggml-cpu's arithmetic through the GLM CPU lane's
/// native experts (maya::kernels::cpu::native_*: its AVX-512 / AVX2 multi-token rows where they are ggml's bit for bit,
/// ggml's dots otherwise; ds4_iq_cpu.cpp): an activation quantized once to the weight type's vec_dot_type (Q8_K: an F32
/// scale per 256 values - the device takes one per 32, so the two sides agree to that rounding), each row one dot.
using LaneOptions = maya::kernels::cpu::iq_few::Options;
bool lane_rows_check(LaneOptions opt);
bool lane_warm_rows();
bool lane_q3x_check();
bool lane_swiglu_check();
// Return false for the scalar epilogue when disabled or unsupported.
bool lane_swiglu_avx2(const float* gate, const float* up, float* dst, int n, float limit);
// Initialize between windows. Lookup results borrow part-local rows until reset.
// Drain consumers before reset. In-flight producers cancel on the epoch change.
bool l3_predec_init(int num_sockets, size_t bytes_per_socket, std::string& err);
void l3_predec_reset_gen(uint64_t gen, int layer);
void l3_predec_report();
void lane_poll_mode(bool service);
void lane_poll();
void lane_pack_qs(void* row, int nb, int first, int count);
struct IqCpu {
    LaneOptions lane;
    int tg = 0, td = 0, n_embd = 0, n_ff = 0;
    int gu_act = 0, d_act = 0;                 // the activations' ggml types
    int gu_blk = 0, d_blk = 0;                 // block size when activation quant is block-independent
    size_t gu_row = 0, d_row = 0;              // bytes a weight row
    size_t act_bytes = 0, h_bytes = 0;         // bytes of x (n_embd) and of h (n_ff) as those
    size_t gu_blk_bytes = 0, d_blk_bytes = 0;  // bytes per independent activation block
};
/// The layer's geometry; false (err) when this build or ggml-cpu cannot take it.
bool iq_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err);
/// x (k values) as the activation type `act` (f.gu_act / f.d_act) into dst.
void iq_cpu_quant(int act, const float* x, int k, void* dst);
/// ff[t][r] = clamped swiglu(gate_r . a[t], up_r . a[t]) for rows [r0, r1) (limit 0: no clamp), nt tokens.
void iq_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float limit);
/// out[t][r] = down_r . hq[t] for rows [r0, r1).
void iq_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1);
/// The CPU lane's weighted sum of a token's picks (serve_lane): out[e] = w[0] y[0][e] + w[1] y[1][e] + ... for e in
/// [e0, e1), n >= 1 picks - from 0.0f, in the picks' order, every product and every sum rounded on its own: the bits of
/// the plain FP32 loop.  AVX2 where the CPU has it, whatever flags the caller's file was built with (nvcc hands a .cu
/// file's host code no -march: a loop there is SSE2 at best).  stream: `out` written past the caches; the
/// lines the range covers in part, at its two ends, through them), in order before the return.
void lane_sum_rows(float* out, const float* const* y, const float* w, int n, int e0, int e1, bool stream);
/// (Wave 13, TLLX_LIVE_combine_fp16) lane_sum_rows' sums held to +-65504 and rounded to FP16, to nearest even
/// (f16_from_f32's bits); `stream` takes effect where out + e0 is 16-byte aligned
void lane_sum_rows_f16(uint16_t* out, const float* const* y, const float* w, int n, int e0, int e1, bool stream);
// The source band starts at zero. Retain the sum's +0 even with one pick.
inline void lane_single_band(float* part, int first, const float* y, float weight, int n, bool half, bool stream) {
    if (half) lane_sum_rows_f16(reinterpret_cast<uint16_t*>(part) + first, &y, &weight, 1, 0, n, stream);
    else lane_sum_rows(part + first, &y, &weight, 1, 0, n, stream);
}
bool lane_single_check();
void lane_size_rows(const float* y, int width, int rows, float* out);
bool lane_size_check();
/// (Wave 13, TLLX_LIVE_pub_fp16) n FP16 values as F32, exact
void lane_rows_f32(const uint16_t* src, float* dst, int n);
/// (Wave 13, TLLX_LIVE_pp_lane_sum) out[e] = lane_sum_rows' sum (first), or that sum continued from out[e]
void lane_add_rows(float* out, const float* const* y, const float* w, int n, int e0, int e1, bool first);
/// One matrix's rows alone (maya-mm3: MiniMax's gate and up, of different types or not, then its own swigluoai):
/// out[t][r] = row_r . act[t] for rows [r0, r1) of a matrix of `type` with k inputs (rb bytes a row), act[t]
/// iq_cpu_quant(iq_cpu_act_type(type), ...)'s - the arithmetic of iq_cpu_down's rows (ggml-cpu's dot, or the own rows
/// where they are its bits).  iq_cpu_act_type: the activations' ggml type for `type` (-1: not one ggml-cpu takes).
int iq_cpu_act_type(int type);
void iq_cpu_rows(int type, const uint8_t* w, size_t rb, int k, const void* const* act, int nt, float* const* out, int r0,
                 int r1);
/// The CPU lane's MXFP4 rows in the device's arithmetic (ds4_gguf.cu's mx_dot): the activations rounded to int8 per 32
/// values as the device rounds them (q8_round's q and scale), each block's products summed exactly in integers, then
/// times (weight scale x activation scale) into F32 sums - the same numbers as the device up to the order of the
/// blocks' sums. The vector tiers: SSSE3 pshufb/pmaddubsw (scalar fma), AVX1 pmaddubsw (fma in software, 8 lanes:
/// ds4_fma_ro.hpp), AVX2 vpmaddubsw, AVX-VNNI and AVX-512 (VNNI) vpdpbusd; the CPU's
/// fastest is taken at run time (DS4_MX_TIER=<name> picks another one it runs).  Every tier, the scalar one included,
/// sums in the same order: they give the same bits, so the choice never changes an answer.
// Append new tiers so existing numeric tier IDs remain unchanged.
enum MxTier { kMxScalar = 0, kMxAvx2, kMxAvxVnni, kMxAvx512, kMxAvx512Vnni, kMxSsse3, kMxAvx1, kMxTiers };
/// Bytes of an activation of k values (k % 32 == 0) for mx_rows: the int8 values in quads of blocks, then a scale and
/// an offset correction a block in groups of 8 (ds4_mx_kern.inc) - 1.25 k for k % 256 == 0.
inline size_t mx_act_bytes(int k) {
    const size_t nb = (size_t) k / 32;
    return 128 * ((nb + 3) / 4) + 64 * ((nb + 7) / 8);
}
/// (tests) value j (0..31) of block b of an activation, and the block's scale
int mx_act_value(const void* act, int b, int j);
float mx_act_scale(const void* act, int k, int b);
/// Blocks [b0, b1) of a k-value activation (x at block b0's first value: x[32 (b - b0) + j]) into act.
void mx_quant_blocks(const float* x, int b0, int b1, void* act, int k);
void mx_quant_blocks_scalar(const float* x, int b0, int b1, void* act, int k);   // (the same bytes, no vectors)
inline void mx_quant(const float* x, int k, void* act) { mx_quant_blocks(x, 0, k / 32, act, k); }
/// y[i][r - r0] = (row r of W) . act[i] for r0 <= r < r1, i < n (any n; act[i] mx_quant's of k values).
void mx_rows(const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n, float* const* y);
/// The same with tier t (scalar if unsupported; AVX2+ also needs k % 256 == 0, SSSE3 only k % 32 == 0).
/// pf: bytes prefetched ahead.
void mx_rows_tier(int t, const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n,
                  float* const* y, int pf = 0);
int mx_tier();                   // the tier mx_rows takes (measured on first use: the fastest a core, ds4_gguf_cpu.cpp)
const char* mx_tier_report();    // the measurement behind it (each candidate's time), or how it was picked
bool mx_tier_ok(int t);          // this CPU runs tier t
const char* mx_tier_name(int t);
bool mx_ssse3_enabled();         // DS4_MX_SSSE3=0 disables, 1 forces when supported, unset keeps the automatic selection
bool mx_fast_fma_requested();    // DS4_MX_FAST_FMA=0/1 overrides; unset enables guarded FMA on the selected SSSE3 tier
bool mx_fast_fma_active();       // requested and this thread's FP environment is supported
/// Unchanged scalar std::fma arithmetic, independent of both flags: numerical reference / diagnostics.
void mx_rows_reference(const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n,
                       float* const* y);
/// Whether the rows of `type` are ds4's own here (IQ3_XXS / IQ3_S on AVX2 / AVX-512 VBMI, IQ2_XS / IQ1_M on AVX-512
/// without VBMI - ds4_iq512_kern.inc, DS4_IQ512: ggml-cpu's numbers bit for bit, checked against its dot on first use;
/// DS4_IQ_OWN=0 turns them off) rather than ggml's / the GLM lane's.
bool iq_cpu_own_rows(int type);
/// IQ2_XXS experts re-coded at 4 bits a weight (maya-hy4's CPU lane keeps its hottest experts so in spare RAM): the
/// same integer sums and float steps as ggml-cpu's dot, bit for bit, from a nibble mask and a byte shuffle instead of
/// the grid's index and table work.  q4x_ok: this CPU runs them and they give ggml's bits (checked once; DS4_IQ_Q4X=0
/// never); q4x_row_bytes: a row of n values; q4x_convert: rows of IQ2_XXS (src_row bytes apart) into the form;
/// q4x_gate_up / q4x_down: iq_cpu_gate_up / iq_cpu_down on rows of the form (the same epilogue).
bool iq_cpu_q4x_ok(int type);
size_t iq_cpu_q4x_row_bytes(int n);
void iq_cpu_q4x_convert(const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst);
void iq_cpu_q4x_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                        float* const* ff, int r0, int r1, float limit);
void iq_cpu_q4x_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0,
                     int r1);
/// IQ2_XS / IQ2_S experts re-coded at 4 bits a weight (q4x16): their grids hold IQ2_XXS's three magnitudes (8, 25,
/// 43) with a sign each, so q4x's nibble codes and rows carry over, with two scales a 32-value chunk (one per 16
/// values) instead of one.  Bit for bit ggml-cpu's dot (checked once per type by q4x16_ok; DS4_IQ_Q4X16=0 never).
/// q4x16_ok: true for IQ2_XS / IQ2_S on an AVX2 CPU whose check passed; q4x16_convert: rows of `type` (src_row bytes
/// apart) into the form; q4x16_gate_up / q4x16_down: iq_cpu_gate_up / iq_cpu_down on rows of the form.
bool iq_cpu_q4x16_ok(int type);
size_t iq_cpu_q4x16_row_bytes(int n);
void iq_cpu_q4x16_convert(int type, const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst);
void iq_cpu_q4x16_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                          float* const* ff, int r0, int r1, float limit);
void iq_cpu_q4x16_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0,
                       int r1);
/// Decode experiments. -1 restores the environment, 0/1 override at request boundaries.
void iq_cpu_switches(int lut, int fast);
/// One live switch by name (iq_cpu_live_name lists them; a new one is a line in ds4_iq_cpu.cpp's kLive):
/// value -1 = back to its environment switch, 0 / 1 force it; false for an unknown name or value.  For in-process A/B
/// benches (not the engine).
bool iq_cpu_live_set(const char* name, int value);
int iq_cpu_live_count();
const char* iq_cpu_live_name(int i);   // (the registry's names, 0 <= i < iq_cpu_live_count())
bool iq_cpu_iq1_lut_enabled();
/// IQ1_S row variants (each default off; MAYA_DS4_<NAME> / DS4_<NAME> in the environment, bit-exact like the rows they
/// replace). kIq1Pf: the raw rows prefetch the next row's lines while they work on this one (MAYA_DS4_IQ1_PF);
/// kIq1xPf: the same for the iq1x recode (MAYA_DS4_IQ1X_PF); kIq1Fast8: IQ1_FAST's packed-activation rows for 5-16
/// tokens, up to eight a pass (MAYA_DS4_IQ1_FAST8; one to four tokens stay with MAYA_DS4_IQ1_FAST).
/// The setter takes -1 (the environment's value), 0 or 1.
enum Iq1Variant { kIq1Pf = 0, kIq1xPf, kIq1Fast8, kIq1Variants };
void iq_cpu_iq1_variant_set(int variant, int value);
bool iq_cpu_iq1_variant(int variant);
bool iq_cpu_iq2_fast_enabled();
bool iq_cpu_iq2_fast_ok(int type);
/// Restrict the IQ2_FAST switch to measured AVX2 wins. Shared by dispatch and lane accounting.
bool iq_cpu_iq2_selective();
bool iq_cpu_iq2_fast_use(int type, int nt);
/// MAYA_DS4_IQ2_FAST2 (default off): the second AVX2 form of the IQ2 down rows (iq2v::fast_down2), live override as
/// iq_cpu_switches' (-1 restores the environment). fast2_ok: whether it gave ggml-cpu's bits here (a one-time check).
bool iq_cpu_iq2_fast2_enabled();
void iq_cpu_iq2_fast2_live(int on);
bool iq_cpu_iq2_fast2_ok(int type);
/// MAYA_DS4_IQ2_SELECT=<spec> (default unset: nothing changes) names the widths each IQ2 format takes the fast kernel
/// (FAST2's, else FAST's) at, e.g. "xxs:1-4,8;xs:2-4;s:none"; a format left out takes none.  Formats xxs, xs, s;
/// widths: n, a-b (1-16), all, none.  A bad spec is reported once and ignored.  It replaces IQ2_SELECTIVE's table.
/// parse: spec -> the bit masks (bit nt) of IQ2_XXS, IQ2_XS, IQ2_S; select_live: a live spec (nullptr: the
/// environment's), false when it does not parse.
bool iq_cpu_iq2_select_parse(const char* spec, uint32_t masks[3], std::string* err);
bool iq_cpu_iq2_select_live(const char* spec);
/// The AVX2 down kernel for (type, nt) of one down call: 0 the lane's usual rows, 1 IQ2_FAST's, 2 IQ2_FAST2's.
int iq_cpu_iq2_down_kernel(int type, int nt);
/// The few/wide row path takes precedence over IQ2_FAST and IQ2_FAST2.
bool iq_cpu_uses_few_rows(int type, int n, int nt);
/// IQ1_S gate/up recode. Allocate row_bytes(n) * round_up(rows, 16).
bool iq_cpu_iq1_lut_ok(int type);
size_t iq_cpu_iq1_lut_row_bytes(int n);
void iq_cpu_iq1_lut_convert(const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst);
void iq_cpu_iq1_lut_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                           float* const* ff, int r0, int r1, float limit);
/// IQ1_S experts re-coded as 2-bit ternary (80 bytes / 256 weights = 1.60x raw IQ1_S; zero LUTs, zero pdep):
/// 00 -> 0, 01 -> +1 (0x40), 10 -> -1 (0x80) fed directly to vpsignb. Bit-for-bit identical to ggml_vec_dot_iq1_s_q8_K
/// (checked once by iq_cpu_iq1x_ok). Measured on Broadwell: 3.18x faster at nt=1, 4.14x at nt=4, 4.55x at nt=6.
bool iq_cpu_iq1x_ok(int type);
size_t iq_cpu_iq1x_row_bytes(int n);
void iq_cpu_iq1x_convert(const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst);
void iq_cpu_iq1x_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                         float* const* ff, int r0, int r1, float limit);
void iq_cpu_iq1x_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0,
                      int r1);
/// The length of the rows the lane will run (its experts' inputs), before its first call: the choice between this
/// CPU's row forms (own()) is timed on rows of it - the first one said is kept
void iq_cpu_row_hint(int n);
/// Load-time preparation of the same guarded one/multi CPU row selection/parity checks.
void iq_cpu_prepare_rows(int type);
/// IQ1_S's own multi-token rows (the same bits as ggml-cpu's dot): allowed by default; the engine turns them off where
/// the one-GPU decode path is off (Model::Impl::one_gpu_path), so those setups keep ggml's rows as before.
void iq_cpu_iq1s_rows(bool on);

/// (DS4_DENSE_REQ) n rows of k Q8_0 values re-quantized to ggml type `type` (Q4_K, IQ4_XS, ...) by ggml's own
/// quantizer, on the CPU's threads: out = n rows of ggml_row_size(type, k) bytes. False (err says why): not covered.
bool dense_requant(const uint8_t* q8, int n, int k, int type, std::vector<uint8_t>& out, std::string& err);

/// x rounded as the device's MXFP4 kernels round their activations (q8_quant: per 32 values sc = max|x| / 127, q =
/// round-half-even(x / sc), the same F32 operations, so the same q), into out as q sc - an expert gives the same sums
/// on the CPU lane as in VRAM (up to their order), whichever side the expert cache puts it on.
void q8_round(const float* x, int k, float* out);

}  // namespace maya::ds4::gguf
