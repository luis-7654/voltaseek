// src/ds4/ds4_iq.cuh - a GGUF's routed experts in ggml's low-bit block types on the device for maya-ds4: the i-quants
// IQ1_S, IQ1_M, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS and the K-quants Q2_K, Q3_K, Q4_K (256 values a block, ggml's
// layouts: ggml-common.h, llama.cpp MIT), IQ4_NL (32 values a block); Q5_K and Q6_K for a GGUF's dense matrices.  ds4_gguf.cu sends an expert
// layer's gate / up, or its down, here when that role is not MXFP4 (x3::ExpertLayout::fmt kFmtMXFP4 with K[r] = role
// r's ggml type; K[r] == kTypeMXFP4: ds4_gguf.cu's own kernels).
//
// Every weight is decoded exactly (ggml's dequantize_row_*: a block scale times an integer scale times a grid or code
// value) and every product takes the activations rounded to int8 per 32 values with an F32 scale (ds4_gguf.cu's
// q8_quant): a 32-value sub-block's sum is an exact integer dot (dp4a) times its scales in F32 - no integer division as
// llama.cpp's vecdotq takes (its sums truncate), so these are the double reference's sums to F32 rounding.  A window's
// entry gets the token path's bits (the same kernel, the same order).  IQ1_S / IQ1_M's +-1/8 shift of each grid value
// (IQ1S_DELTA, a sign a sub-block or a group of 8) rides in the integer dot: the codes are 8 g +- 1 (g in {-1, 0, 1}),
// the scale d / 8 - so the dot carries the int8 activations' group sums exactly.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <string>

namespace maya::ds4::gguf::iq {

// ggml type ids
constexpr int kQ2_K = 10, kQ3_K = 11, kQ4_K = 12, kQ5_K = 13, kIQ2_XXS = 16, kIQ2_XS = 17, kIQ3_XXS = 18, kIQ1_S = 19,
              kIQ4_NL = 20, kIQ3_S = 21, kIQ2_S = 22, kIQ4_XS = 23, kIQ1_M = 29;
// the dense matrices' types (a GGUF's attention, shared experts, output head - maya-mm3's MiniMax quants): the GEMVs
// (mv), the FP16 rows (f16_rows) and decode_values only - not the routed experts' kernels
constexpr int kQ8_0 = 8, kQ6_K = 14;
/// (w3q6k, DS4_Q6K_REPACK=1) a Q6_K matrix in the repacked layout (ds4_q6k_repack.hpp): not a ggml type id - its
/// GEMVs (mv) and FP16 rows (f16_rows) only, 210 bytes a 256 values as Q6_K; every other path refuses it
constexpr int kQ6_KR = 114;
/// (MAYA_DS4_IQ_REPACK=1) an IQ2_XXS / IQ1_S expert matrix in planes (ds4_iq_repack.hpp): not ggml type ids - what VRAM
/// holds, the same bytes a block.  The routed experts' kernels with the clamped SwiGLU in one pass (gate_up, down, the
/// light and the set forms) and f16_rows take them, nothing else does
constexpr int kIQ2_XXSR = 116, kIQ2_XSR = 117, kIQ1_SR = 119, kIQ2_SR = 122;

/// The routed experts' activation between gate / up and down (Args::act, SetArgs::act):
///   kActSwiglu  DeepSeek's clamped SwiGLU: g = min(g, limit), u = clamp(u, -limit, limit), silu(g) u (limit 0: none)
///   kActOai     MiniMax's swigluoai (gpt-oss's, llama.cpp's LLM_FFN_SWIGLU_OAI_MOE): the same clamps, then
///               g sigmoid(kOaiAlpha g) (u + 1)
constexpr int kActSwiglu = 0, kActOai = 1;
constexpr float kOaiAlpha = 1.702f;

/// Whether the routed experts' kernels take this ggml type.
bool supported(int type);
/// Whether the experts' kernels take it with the clamped SwiGLU (kActSwiglu: gate_up, down, the light and the set
/// forms): the experts' types, Q6_K and Q8_0 (maya-hy4's); down_supported: the same
bool expert_supported(int type);
bool down_supported(int type);
/// Whether the GEMVs and FP16 rows take it (the experts' types and the dense ones: Q8_0, Q6_K).
bool mv_supported(int type);
/// Values a block of the type (32: Q8_0, IQ4_NL; 256: the others).
inline int block_values(int type) { return type == kQ8_0 || type == kIQ4_NL ? 32 : 256; }
/// Bytes of a block of the type (0: not one of these).
int block_bytes(int type);
/// Bytes of a row of k values (k a multiple of the type's block).
inline size_t row_bytes(int type, int64_t k) { return (size_t) (k / block_values(type)) * (size_t) block_bytes(type); }
/// The type's name ("?" when unknown).
const char* name(int type);

/// The token / window experts (ds4_gguf.cu's MxArgs, with the roles' types): group g = an expert (grp_ptr null: expert g
/// of the plan, plan_ptr[g] its blob or 0, its entry g, input row 0; else blob grp_ptr[g], entries grp_ent[grp_start[g]
/// ..], entry e's input row e >> 3).  x / h as int8 rows with an F32 scale per 32 (xq, xd: rows of n_embd; hq, hd: row e
/// = entry e, rows of n_ff).
struct Args {
    int n8_pair = 0, n8_sign = 0;
    const unsigned long long* plan_ptr = nullptr;
    const unsigned long long* grp_ptr = nullptr;
    const int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
    size_t tr[3] = {0, 0, 0};   // the roles' offsets in a blob
    int n_embd = 0, n_ff = 0;
    float limit = 0.0f;
    int pexp = 0;            // 1: the token kernels' SwiGLU takes exp_portable (ds4_par_exp.h, DS4_LANE_PARITY), the
                             // CPU lane's exp bit for bit, in place of CUDA's expf (its ex2.approx)
    const int8_t* xq = nullptr;
    const float* xd = nullptr;
    const int8_t* hq = nullptr;
    const float* hd = nullptr;
    float* h = nullptr;      // [entries][n_ff]: the activation (act's)
    float* part = nullptr;   // [entries][n_embd]: each entry's down output
    int tg = 0, td = 0;      // gate / up's type, down's
    int act = kActSwiglu;    // the activation (kActOai: MiniMax's)
    int tu = 0;              // the up's type when it is not the gate's (0: tg; any act): gate and up then in two passes,
                             // the gate's sums in h first - each value the same as one pass gives
    int xq_planar = 0;       // reserved ABI slot. On a private decode copy, -3/-4 excludes WMMA groups.
    int hq_planar = 0;       // (Wave 10B, unused after Opus R7 revert)
    const int2* xs = nullptr;   // (Wave 11B) precomputed IQ1_S sub-block sums (-14*sum, -18*sum) from q8k_quant
    const int2* hs = nullptr;   // (Wave 11B) precomputed IQ1_S sub-block sums (-14*sum, -18*sum) for down hq
};
// Keep Args free of uninitialized interior/trailing padding: MAYA_DS4_GRAPHS audits kernel arguments byte-for-byte,
// and member-wise copy/assignment (e.g. `ia = iq::Args{}`) does not overwrite padding bytes.
static_assert(sizeof(Args) == 176, "Args must have no implicit padding bytes");
/// grid (n_ff / 8, groups): h of every entry (ne_max: a group's most entries).  false: a type not covered.
bool gate_up(const Args& a, int groups, int ne_max, cudaStream_t s, int max_t = 16);
/// grid (n_embd / 8, groups): part of every entry.
bool down(const Args& a, int groups, int ne_max, cudaStream_t s, int max_t = 16);

/// The prompt path's expert sets (ds4_gguf.cu's SetK): expert i's blob at wbase + i stride owns the sorted rows
/// [bounds[i], bounds[i + 1]) (local row = sorted row - row0); gate / up: h16[local] = F16 swiglu over x[idx[local]]
/// (F32 rows, ldx); down: y[local] = down(h16[local]) (F16 rows in, ldx; F32 out, ldo).  A set's experts of at most 16
/// rows take the token kernels' form (each weight read once, the rows' inputs rounded to int8 per 32 as the token path
/// rounds them; MAYA_DS4_NO_LIGHT=1: never), the others GEMM tiles (tensor cores on CUDA, F16 operands).
// A prompt set can lend its idle attention slabs to the light kernels on this stream.
// Never cache this pointer in the per-device allocations: a prompt or model may end.
struct LightArena {
    uint8_t* base;
    size_t bytes;
    cudaStream_t stream;
    static inline thread_local const LightArena* active = nullptr;
    const LightArena* prev;
    LightArena(uint8_t* p, size_t n, cudaStream_t s) : base(p), bytes(n), stream(s), prev(active) {
        if (bytes) active = this;
    }
    ~LightArena() { if (bytes) active = prev; }
};

// Scoped to one sorted prompt set. Both roles consume the same mapping
// on the caller's stream, before the next projection reuses its scratch.
struct GroupPlan {
    const uint32_t* list = nullptr;
    int ends[4] = {};
    GroupPlan(const int* bounds, int n, int max_rows, int skip_ge, void* scratch, cudaStream_t stream);
    ~GroupPlan();
    void finish();
    GroupPlan(const GroupPlan&) = delete;
    GroupPlan& operator=(const GroupPlan&) = delete;
};
struct SetArgs {
    const uint8_t* wbase = nullptr;
    size_t stride = 0;
    size_t tr[3] = {0, 0, 0};
    const int* bounds = nullptr;
    int row0 = 0, max_rows = 0, n_exp = 0;
    int n_embd = 0, n_ff = 0;
    float limit = 0.0f;
    const float* xf = nullptr;
    const int* idx = nullptr;
    const uint16_t* xh = nullptr;
    int ldx = 0;
    uint16_t* h = nullptr;
    float* y = nullptr;
    int ldo = 0;
    int tg = 0, td = 0;
    int skip_le = 0;   // (the tiles) the experts of at most this many rows are left out: the light kernels took them
    int xh_vec = 0;    // (launch_set's: xh 16-byte aligned rows - the tensor-core tiles load 8 values at once)
    int skip_ge = 0;   // (the tiles) > 0: the experts of at least this many rows are left out - the caller's GEMMs
    int act = kActSwiglu;      // the activation (Args::act)
    int tu = 0;                // the up's type when it is not the gate's (0: tg; any act) - two passes, as Args::tu
    float* graw = nullptr;     // ... the gate's F32 sums between them: [local rows][n_ff] (the caller's scratch)
    const uint32_t* tiles = nullptr;   // optional compact (expert<<16 | row_tile) list to skip empty blocks
    int n_tiles = 0;
};
#if defined(MAYA_USE_HIP)
// Host metadata for a prompt set, valid only within this scope; nested calls restore their caller's metadata.
// Keeping it here leaves the shared EXL3/GGUF SetArgs ABI unchanged.
class MmqRowsScope {
public:
    MmqRowsScope(int total_rows, const int* host_bounds);
    ~MmqRowsScope();
    MmqRowsScope(const MmqRowsScope&) = delete;
    MmqRowsScope& operator=(const MmqRowsScope&) = delete;
private:
    int previous_rows_;
    const int* previous_bounds_;
};
// The prompt set's scratch for its int8 activations (the fused experts, MAYA_DS4_PREFILL_FUSED): the caller's down
// output rows, which the set's gate / up leaves unused until its down writes them; nested scopes restore their caller's.
class FusedScratchScope {
public:
    FusedScratchScope(void* scratch, size_t bytes);
    ~FusedScratchScope();
    FusedScratchScope(const FusedScratchScope&) = delete;
    FusedScratchScope& operator=(const FusedScratchScope&) = delete;
private:
    void* previous_;
    size_t previous_bytes_;
};
#endif
bool set_gate_up(const SetArgs& a, cudaStream_t s);
bool set_down(const SetArgs& a, cudaStream_t s);
/// The busy experts' path (a prompt's experts of many rows): one expert's matrix - n rows of k values, row_bytes(k)
/// apart - as FP16 rows (ldd apart), the values the tensor-core tiles multiply (their loader's, rounded to FP16 the same
/// way), for the caller's GEMM: the tiles decode an expert's weights again for every 64 of its rows.
bool f16_rows(int type, const uint8_t* w, int k, int n, uint16_t* dst, int ldd, cudaStream_t s);
/// f16_rows of one matrix (w1 null) or of two alike, the second's rows after the first's; TLLX_LIVE_pp_dec: in one launch
bool f16_rows2(int type, const uint8_t* w0, const uint8_t* w1, int k, int n, uint16_t* dst, int ldd, cudaStream_t s);
/// dst[r] = x[idx[r]] for r < n (FP16 rows of k values; x ldx apart, dst k apart)
void gather_f16(const uint16_t* x, int ldx, const int* idx, int n, int k, uint16_t* dst, cudaStream_t s);
/// h[r][c] = FP16 of the tiles' clamped SwiGLU of gu[r][c] (gate) and gu[r][ff + c] (up), F32 rows ld apart
void swiglu_f16(const float* gu, int ld, int n, int ff, float limit, uint16_t* h, int ldh, cudaStream_t s);
/// The light form alone (the set's experts of at most 16 rows; the others untouched), for any of these types and MXFP4
/// (tg / td 39: ds4_gguf.cu's experts): false (nothing launched) when it is switched off - the caller's tiles take every
/// expert then; true: they take those of more rows (skip_le 16).
bool light_gate_up(const SetArgs& a, cudaStream_t s);
bool light_down(const SetArgs& a, cudaStream_t s);

void q6k_set(int value);  // -1 übernimmt die Startoption
/// (w3q6k) TLLX_LIVE_q6k_repack: 1 the repacked layout's fast GEMV, 0 its plain one (mv_kernel's shape), -1 the start
/// value (DS4_Q6K_REPACK_FAST, default 1) - both read kQ6_KR matrices only and give the same bits
void q6k_repack_set(int value);
/// (tests, q6k_bench) the repacked GEMV's rows a warp for rows without a tail: 1, 2, 4; 0 back to DS4_Q6K_REPACK_ROWS
void q6k_repack_rows_set(int rows);
/// (w3q6k) TLLX_LIVE_q6k_repack_tail: 1 the TAIL kernel for K with 8 / 16 sub-blocks past the last 32 (K = 1280), 0 the
/// general kernel (q6k_repack_rows rows a warp, a part step), -1 the start value (DS4_Q6K_REPACK_TAIL, default 1)
void q6k_repack_tail_set(int value);
/// (MAYA_DS4_IQ_REPACK) the kernels that read IQ1_S and IQ2_XXS experts in planes against those for the GGUF's blocks on
/// GPU `dev` (s: its idle stream), bit for bit, on random experts
void gpuexp_count(const int* start, const int* count, cudaStream_t s);
void gpuexp_report(int dev, cudaStream_t s);
bool gpuexp_check(int dev, cudaStream_t s, int id, std::string& err);
int gpuexp_round(const Args& a, int groups, unsigned* counters, cudaStream_t s, bool ticket);
bool planes_check(int dev, cudaStream_t s, std::string& err);
/// (Wave 13) the kernels TLLX_LIVE_iq_lean and TLLX_LIVE_pp_dec add against those they replace on GPU `dev` (s: its idle
/// stream), bit for bit; the switches are left as they were
bool planes_lean_check(int dev, cudaStream_t s, std::string& err);
bool ppexp_x32_check(int dev, cudaStream_t s, std::string& err);
bool ppexp_check(int dev, cudaStream_t s, std::string& err, bool split);
bool pp_dec_check(int dev, cudaStream_t s, std::string& err);
/// (Wave 13, TLLX_LIVE_iq_lean=0|1) the token / window experts' IQ2 types without the sign table
void iq_lean_set(int value);
/// (Wave 13, TLLX_LIVE_pp_dec=0|1) the prompt's experts out of planes decoded with 3 conversions per 8 values
void pp_dec_set(int value);
/// (TLLX_LIVE_q6r_v5, q6r::v5) the plane GEMV that switch adds against the one it replaces on GPU `dev` (s: its idle
/// stream), bit for bit; the switch itself is left as it was
bool q6r_v5_check(int dev, cudaStream_t s, std::string& err);
bool dense_w17_check(int dev, cudaStream_t s, bool wmma, std::string& err);
/// (Wave 9A/10, TLLX_LIVE_iq_gu_pass=0|1|2) gate_up_planes_kernel rows passes per CTA (0: 1, 1: 2, 2: 4)
void iq_gu_pass_set(int value);
/// (Wave 10, TLLX_LIVE_iq_dn_pass=0|1) down_planes_kernel rows passes per CTA (0: 2 = 128 rows, 1: 4 = 256 rows)
void iq_dn_pass_set(int value);
/// (Wave 9B, TLLX_LIVE_iq_ne2_cap=0|1) cap ds4_iq_planes at NE<=2 so 2U/3U keep kPreload=true & kRowsWarp=2
void iq_ne2_cap_set(int value);
/// (Wave 10B, TLLX_LIVE_iq_act_planar=0|1) store Q8_K xq/hq planar [nsb*16 lo][nsb*16 hi] for 100% sector util in planes
void iq_act_planar_set(int value);
int iq_act_planar_get();
/// Whether gate_up (gu=true) or down (gu=false) for `type` & dims dispatches to ds4_iq_planes kernels.
bool uses_planes(bool gu, int type, int n_embd, int n_ff);
/// DS4_LIVE_TUNE: DS4_IQ_TC_RM (the prompt sets' tile rows, 1 / 2 / 4) and MAYA_IQ_MV_ROWS (the Q6_K / Q8_0 GEMVs'
/// rows a warp, 1 / 2 / 4) between requests - 0: the start's (the environment's, else the device's default)
void tc_rm_set(int value);
void mv_rpw_set(int value);

/// GEMV jobs on such matrices (an expert's views on the host-routed path): y[c][r] = alpha (row r . x_c) + bias[r] for
/// ncol activations, x as int8 rows (xq + c k, scales xd + c k / 32).
struct MvJob {
    const uint8_t* w = nullptr;
    size_t ld = 0;   // bytes a row
    int type = 0, k = 0, n = 0, ncol = 1;
    const int8_t* xq = nullptr;
    const float* xd = nullptr;
    float* y = nullptr;
    size_t ycs = 0;
    const float* bias = nullptr;
    float alpha = 1.0f;
    int pad_ = 0;   // zero-initialized trailing padding (same MAYA_DS4_GRAPHS byte-for-byte audit contract as Args)
    const float* xf = nullptr;   // (Wave 9C, #13) raw F32 activations for Q6_K_R FP16-WMMA (skips q8_quant)
    size_t xf_cs = 0;
};
static_assert(sizeof(MvJob) == 96, "MvJob must have no implicit trailing padding bytes");
bool mv(const MvJob* jobs, int n, cudaStream_t s);
/// Same sums, Q6_K_R only. xq is [ncol][2][k/32][16] as written by the
/// batched quantizer. Never pass these inputs to the regular mv fallback.
bool mv_q6r_planes(const MvJob* jobs, int n, cudaStream_t s);
/// (Wave 9C, #13, TLLX_LIVE_q6r_wmma) Volta FP16 Tensor Core WMMA GEMV for Q6_K_R directly from F32 activations xf.
bool mv_q6r_wmma(const MvJob* jobs, int n, cudaStream_t s);
/// H jobs alike but for their offsets, in one launch (a 3D matrix's heads): job h = b with w + h w_stride (bytes),
/// xq + h xq_stride, xd + h xd_stride, y + h y_stride; each row's sums as mv's.  false: a type or size mv refuses.
bool mv_heads(const MvJob& b, int H, size_t w_stride, size_t xq_stride, size_t xd_stride, size_t y_stride,
              cudaStream_t s);
/// (tests) mv_heads's short-row form (MAYA_IQ_MV_RW: rows of at most 16 sub-blocks packed 2 or 4 a warp, the same
/// bits): 1 / 0 on / off whatever the environment, -1 back to MAYA_IQ_MV_RW (default: on with gfx1100)
void set_mv_rows(int on);
/// (tests) whether mv_heads packs short rows on the current GPU now (set_mv_rows, else MAYA_IQ_MV_RW, else gfx1100)
bool mv_rows_on();

/// (tests) every value of n rows of k (rows row_bytes(type, k) apart, on the device) as the kernels decode them: sub =
/// the token / window / light kernels' codes times their scales (d s q - m; IQ1_M through the persistent kernels'
/// code table while those are on), tile = the prompt tiles' loader (F32, before their F16) - both ggml's
/// dequantize_row_* values to the bit.  false: a type not covered.
bool decode_values(int type, const uint8_t* w, int k, int n, float* sub, float* tile, cudaStream_t s);

/// The token / window kernels and the light sets of experts of <= 4 rows for the types of a large codebook (IQ1_S,
/// IQ1_M, IQ2_S: 8 KiB and more), maya-ds4's on CUDA: a grid of the blocks the device holds at once, each block loading
/// its codebook once and taking work items (a group, a tile of rows) round it - IQ1_M's codes then from a table of 4096
/// entries (ds4_iq1_codes.hpp).  Each output the same lanes' sums in the same order as the full grid's: the same bits.
/// DS4_IQ_PERSIST=0 (MAYA_DS4_IQ_PERSIST): the full grids, as before (HIP and maya-mm3: always); unset: on for a device of
/// compute capability 8.0 and up, off below (a V100 is about 2% slower with them); 1: on everywhere.  (tests)
/// set_persist(1 / 0): on / off for the calls after it, -1: the environment's again.
bool persist_on();
void set_persist(int on);

}  // namespace maya::ds4::gguf::iq
