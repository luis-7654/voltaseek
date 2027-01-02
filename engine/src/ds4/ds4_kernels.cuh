// src/ds4/ds4_kernels.cuh - DeepSeek-V4.1's own device kernels for a window of T tokens (1 <= T <= kWin) at positions
// p0 .. p0 + T - 1 (the EXL3 matrices go through maya::kernels::exl3).  The math is DeepSeek's inference/model.py
// (MIT); tools/ds4/ref.py is the oracle the engine is checked against.  Every pointer is device memory, every activation
// F32, rows of a window back to back; the KV caches keep the reference's FP8 / FP4 roundings packed as DeepSeek stores
// them (codes and scales, kv_row_bytes), the window attention's working rows BF16 (those values are exact in BF16).
// What differs from query to query (its window, how much of the compressed KV it sees, how many rows it selects) is
// known on the host and passed by value.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "maya/kernels/sampler.hpp"
#include "ds4_logprobs.hpp"

#include <string>
#include <vector>

#if defined(__CUDACC__) && !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
#include <mutex>
#endif

namespace maya::ds4 {

#if defined(__CUDACC__) && !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
// The host FLy guard copies a dense vocabulary. Check its current settings
// at each restore, including live reloads that leave sampler_fast unchanged.
// Restrict compact output to the registered model's verification buffer.
struct SparseHeadPolicy {
    inline static std::mutex mutex;
    inline static SparseHeadPolicy* active = nullptr;
    const float* logits = nullptr;
    const int* window = nullptr;
    const bool* gpu = nullptr;

    void bind(const float* l, const int& w, const bool& g) {
        std::lock_guard<std::mutex> lock(mutex);
        logits = l, window = &w, gpu = &g;
        active = this;
    }
    ~SparseHeadPolicy() {
        std::lock_guard<std::mutex> lock(mutex);
        if (active == this) active = nullptr;
    }
    static bool allows(const float* l) {
        std::lock_guard<std::mutex> lock(mutex);
        return active && active->logits == l && (!*active->window || *active->gpu);
    }
};

// The next dense projection always overwrites the prefix. Include the
// address so copying an arbitrary NaN row cannot create a compact view.
struct SparseHeadRow {
    unsigned tag[4];
    int id[130];
    float score[130];
    __device__ void mark() {
        tag[0] = 0x7fda5731u, tag[1] = 0xffda5732u;
        tag[2] = (unsigned) (uintptr_t) this, tag[3] = (unsigned) ((uintptr_t) this >> 32);
    }
    __device__ static const SparseHeadRow* view(const float* l, int vocab) {
        if (vocab < (int) (sizeof(SparseHeadRow) / sizeof(float))) return nullptr;
        const auto* r = (const SparseHeadRow*) l;
        return r->tag[0] == 0x7fda5731u && r->tag[1] == 0xffda5732u &&
               r->tag[2] == (unsigned) (uintptr_t) l && r->tag[3] == (unsigned) ((uintptr_t) l >> 32) ? r : nullptr;
    }
};
#endif

constexpr int kWin = 48;      // tokens a window takes at most (Wave 20: up to 8 slots x 6 rows)
constexpr int kPicks = 8;     // routed experts a token can take at most

/// The caches' rows: DeepSeek's own roundings kept as codes and scales - lossless, the values are on those grids already
/// (the numbers are Finish::quant's; a finish with that quant and a pdst writes the format), a row of d values in
/// kv_row_bytes(fmt, d) bytes, padded to 16 (the hand-offs copy 16-byte units):
///   kKvFp8   the window ring: d E4M3 codes, then d / 32 power-of-two scales (UE8M0: the F32 exponent byte)
///   kKvFp4   the compressed KV: d / 2 bytes of E2M1 codes (value 2i in the low nibble), then d / 16 E4M3 scales
///   kKvFp4p  the index keys: d / 2 bytes of E2M1 codes, then d / 32 UE8M0 scales
/// kKvBf16: plain BF16 rows (a DSpark block's own rows, and the reference the tests check the packed rows against).
constexpr int kKvBf16 = 0, kKvFp8 = 1, kKvFp4 = 2, kKvFp4p = 3;
__host__ __device__ constexpr size_t kv_row_bytes(int fmt, int d) {
    return fmt == kKvBf16  ? (size_t) d * 2
           : fmt == kKvFp8 ? ((size_t) d + (size_t) d / 32 + 15) / 16 * 16
           : fmt == kKvFp4 ? ((size_t) d / 2 + (size_t) d / 16 + 15) / 16 * 16
                           : ((size_t) d / 2 + (size_t) d / 32 + 15) / 16 * 16;
}

/// h[t][s][e] = BF16 rows[t][e] for each of the hc streams.
void embed(const uint16_t* rows_bf16, int T, float* h, int dim, int hc, cudaStream_t s);

/// The per-vector finish: n_vec vectors of len values at x + v * stride, each in order
///   norm  (w != null): x = x * rsqrt(mean(x^2) + eps) * w
///   rope  (rd > 0): the last rd values as adjacent complex pairs rotated by pos_v * freqs[i] (inverse: the conjugate),
///         pos_v = pos + (v / vpp) * pos_step
///   quant 0 none, 1 FP8 E4M3 with a power-of-two scale per 32, 2 FP4 E2M1 with an E4M3 scale per 16, 3 FP4 with a
///         power-of-two scale per 32 (the reference kernels' act_quant / fp4_act_quant, inplace)
/// and written back to x, or as BF16 (dst_f16: FP16, __float2half_rn - rows_f16's rounding) to dst + v * dst_stride when
/// dst is given, or packed (quant > 0: the cache format of that number, kv_row_bytes) to pdst + v * pdst_stride bytes
/// when pdst is given (x then left as it was).
struct Finish {
    const float* w = nullptr;
    float eps = 1e-20f;
    int rd = 0, pos = 0, inverse = 0, vpp = 1, pos_step = 1;
    const float* freqs = nullptr;   // rd / 2 values
    int quant = 0;
    int pad0_ = 0;   // (the holes before the pointers as members: the graphs audit reads the bytes whole - #1728)
    uint16_t* dst = nullptr;
    long long dst_stride = 0;
    int dst_f16 = 0;
    int q8_planes = 0;   // Q6_K_R: store the two 16-byte halves in separate planes
    uint8_t* pdst = nullptr;
    long long pdst_stride = 0;
    // (DS4_DECODE_TRIM 2) non-null: the values written to x also rounded to int8 as gguf mv rounds a Q8_0 job's input
    // (q8_quant_block's ops on the stored value) - q8 [n_vec][len], q8d [n_vec][len / 32]; len % 32 == 0, stride len,
    // no dst / pdst (finish refuses otherwise, nothing launched)
    int8_t* q8 = nullptr;
    float* q8d = nullptr;
};
static_assert(sizeof(Finish) == 104, "Finish must have no implicit padding bytes (MAYA_DS4_GRAPHS' audit, #1728)");
/// a packed FP4 row's bytes (Finish::pdst): len / 2 of codes, a scale byte a group (quant 2: 16 values, quant 3: 32)
constexpr size_t fp4_row_bytes(int len, int quant) { return (size_t) len / 2 + (size_t) len / (quant == 2 ? 16 : 32); }
void finish(float* x, int n_vec, int len, long long stride, const Finish& f, cudaStream_t s);
/// The finish, KV and compressor kernels cut to their vectors' length and ratio, against the general ones on GPU `dev`,
/// bit for bit (random rows, every rounding, rope and packed form; s: its idle stream).  false (err): other bits, the
/// general ones are used from here on, on every GPU; true with err set: the check itself could not run.  No window may
/// run meanwhile
bool tiers_check(int dev, cudaStream_t s, std::string& err);

/// Hyper-Connections, row t of each [T][..] array: mixes[t][m] = (h_flat . fn[m]) * rsqrt(mean(h_flat^2) + eps), then
/// pre / post / comb as hc_split_sinkhorn (comb[t][j * hc + k], j the source stream, k the destination).  Strides: mixes
/// 32, pre / post 8, comb 64 floats a row.
void hc_mix(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s);
void hc_mix(const float* h, const uint16_t* fn, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s);
void hc_split(const float* mixes, const float* scale, const float* base, int hc, int iters, float hc_eps, int T,
              float* pre, float* post, float* comb, cudaStream_t s);
/// (DS4_HC_MIX_SPLIT) hc_mix then hc_split in one launch, the same values: the block that ends a token's mixes runs its
/// split.  cnt: T unsigned counters on the device, 0 before and left 0 (one set per stream: launches on two streams
/// at once may not share them); n_mix <= 32, hc <= 8.
void hc_mix_split(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, unsigned* cnt,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post,
                  float* comb, cudaStream_t s);
void hc_mix_split(const float* h, const uint16_t* fn, int hcdim, int n_mix, int T, float eps, float* mixes, unsigned* cnt,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post,
                  float* comb, cudaStream_t s);
/// x[t][e] = sum_s mix[t][s] h[t][s][e], then x = rmsnorm(x) * w (w null: no norm).
void hc_pre_norm(const float* h, const float* mix, const float* w, int dim, int hc, int T, float eps, float* x,
                 cudaStream_t s);
/// out[t][k][e] = post[t][k] y[t][e] + sum_j comb[t][j][k] res[t][j][e]  (out must not alias res).
void hc_post(const float* y, const float* res, const float* post, const float* comb, int dim, int hc, int T,
             float* out, cudaStream_t s);
/// hc_post with out = res (h), the same arithmetic: a chunk keeps one copy of its streams.
void hc_post_inplace(const float* y, float* h, const float* post, const float* comb, int dim, int hc, int T,
                     cudaStream_t s);
/// (DS4_HC_FUSE) a decoded token's hc_split and hc_pre_norm (T 1, hc 4) in one launch - they share nothing, the norm
/// reading the lagged mix (the split before this one's) - each block its old kernel's code: the split of mixes into
/// pre / post / comb (pre_copy set: the 8 pre slots there too, the values for k < hc and pre's own bits for the rest,
/// as the layer's copy of them did), and x = rmsnorm(sum_s mix[s] h[s]) * w (q set: x's int8 rounding too, gguf mv's
/// for a Q8_0 job's input - q [dim], qd [dim / 32]).  dim % 32 == 0, dim <= 8192; pre_copy not mix.
struct HcFuse {
    const float *mixes = nullptr, *scale = nullptr, *base = nullptr;
    int hc = 4, iters = 1;
    float hc_eps = 0.0f;
    float *pre = nullptr, *post = nullptr, *comb = nullptr, *pre_copy = nullptr;
    const float *h = nullptr, *mix = nullptr, *w = nullptr;
    int dim = 0;
    float eps = 0.0f;
    float* x = nullptr;
    int8_t* q = nullptr;
    float* qd = nullptr;
    int q8_planes = 0;   // (TLLX_LIVE_hc_msn) 1: store q in q6r::x_index planar layout for Q6_K_R
};
/// T rows (DS4_HC_FUSE=2: a decode window's): row t's at hc_split's / hc_pre_norm's / q8's strides - mixes + 32 t,
/// pre / post / pre_copy + 8 t, comb + 64 t, h + hc dim t, mix + 8 t, x / q + dim t, qd + dim / 32 t
void hc_split_pre_norm(const HcFuse& a, cudaStream_t s, int T = 1);
/// (DS4_HC_MSN) hc_mix on h (hc_post's output, in memory) and hc_split_pre_norm (f) in one launch: grid (nmb + 1, T)
/// of 1024 threads, nmb = ceil(n_mix / 4).  Block b < nmb holds four of hc_mix_kernel's blocks (m = 4 b + its 256-thread
/// group), each its code and block_sum's order on its own 8 warps; the row's group that ends its mixes last (a count a
/// row in cnt, set back to 0 by it) runs hc_split_pre_norm's split warp on them.  Block nmb is hc_split_pre_norm's norm
/// block as it is - the same bits.  f.mixes the mixes' rows (32 apart), f.h = h; hc 4, n_mix <= 32, dim <= 8192.
struct HcMsn {
    const float* fn = nullptr;
    const uint16_t* fn_h = nullptr;   // (DS4_HC_FP16=1) FP16 weights: half HBM2 traffic and VRAM
    int n_mix = 0;
    float mix_eps = 0.0f;
    unsigned* cnt = nullptr;
    HcFuse f;
    // (Wave 13, TLLX_LIVE_hc_q8k) given: f.x's rows as ggml's Q8_K as well - q [T][dim], scales [T][dim / 32] and, where
    // ks is, IQ1_S's sums [T][dim / 32]: what q8k_quant (ds4_gguf.cu) makes of them
    int8_t* kq = nullptr;
    float* kd = nullptr;
    int2* ks = nullptr;
};
/// true: a.kq, a.kd (and a.ks) were given and are written - hc_msn_q8k_ok's shapes, TLLX_LIVE_hc_msn=2|3, f.q given
bool hc_msn(const HcMsn& a, cudaStream_t s, int T);
bool hc_msn_q8k_ok(int dim, int hc, int T);
/// (Wave 4/9A, TLLX_LIVE_hc_msn=1|2|3) 1=hc_msn 1024t, 2=hc_msn_wide (T,n_mix+1), 3=hc_msn_batch (fn shared across T + 1-pass SMEM norm), bit-exact.
void hc_msn_wide_set(bool on);
void hc_msn_mode_set(int mode);
/// Abliteration: y[t] -= scale * r (r . y[t]) for each of the T rows (r unit length, [dim]).
void project_out(float* y, const float* r, float scale, int dim, int T, cudaStream_t s);
/// A chunk's hc_mix: the dots of each row with the n_mix weights already in mixes (a GEMM's, rows 32 apart), times
/// rsqrt(mean(h_row^2) + eps) - hc_mix's value up to the dots' summation order.
void hc_mix_scale(const float* h, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s);

/// y[t][r] = alpha * sum_k W[r][k] x[t][k], W F16 bits [n][k] (the indexer's weights_proj).
void gemv_f16(const uint16_t* W, const float* x, int n, int k, int T, float alpha, float* y, cudaStream_t s);
/// The same for T activations x[t] = x + t ldx into y + t ldy, each weight read once for all of them; each output is
/// gemv_f16's bit for bit.
#if defined(MAYA_USE_HIP)
/// (DS4_PROMPT_F16) rows of n values an FP16-out GEMM left as FP16 at the start of each FP32 row (ldy floats apart), widened
/// in place (exact); count_bad: the values that are not finite counted (widen_bad_take, the current device)
void widen_rows_f16(float* y, int n, size_t ldy, int rows, cudaStream_t s, int count_bad = 0);
unsigned long long widen_bad_take();
#endif
void gemv_f16_rows(const uint16_t* W, const float* x, size_t ldx, int n, int k, int T, float alpha, float* y, size_t ldy,
                   cudaStream_t s);
/// The router's weights on the device: F32 (f), or the pack's BF16 rows as they are (h; half the bytes to read, each
/// value widened to F32 exactly in the kernels - the same sums, so the same bits as an F32 copy of them).  One is set.
struct GateW {
    const float* f = nullptr;
    const uint16_t* h = nullptr;
    bool operator==(std::nullptr_t) const { return f == nullptr && h == nullptr; }
    bool operator!=(std::nullptr_t) const { return !(*this == nullptr); }
};
/// y[t ldy + r] = sum_k W[r][k] x[t][k] in F32 (W [n][k], k % 128 == 0): the router's logits, as DeepSeek's
/// inference computes them (linear(x.float(), weight.float())) - a warp a row, the same summing order for any T, so
/// the token, window and chunk paths get the same bits.
void gemv_f32(const float* W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s);
void gemv_f32(GateW W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s,
              float* xdst = nullptr, size_t xpitch = 0, bool* x_copied = nullptr);
/// (DS4_ROUTE_FUSE) gemv_f32 for one token (T 1) of two matrices on the same x in one launch: y0 = x W0 (n0 rows), y1 =
/// x W1 (n1 rows), each row gemv_f32's bits.  k a multiple of 4, else false and nothing launched; false too when the
/// launch did not go in.  (=2) T up to kWin tokens: x's rows k apart, y0's and y1's ldy apart (ldy >= n0, n1).
/// (DS4_X_EARLY) xdst: x's T rows also copied there (xpitch floats apart: the request's rows, host memory) by extra
/// blocks of the same launch, beside the dots; *x_copied says whether this launch did (the one-token kernels' paths
/// only: T 1, DS4_ROUTER_ROWS 2 or 0)
/// (TLLX_LIVE_router_fast) live override for DS4_ROUTER_ROWS: -1 env default, 0/1/2 override
void router_rows_set(int v);
bool gemv_f32_pair(const float* W0, int n0, float* y0, const float* W1, int n1, float* y1, const float* x, int k,
                   cudaStream_t s, int T = 1, int ldy = 0, float* xdst = nullptr, size_t xpitch = 0,
                   bool* x_copied = nullptr);
bool gemv_f32_pair(GateW W0, int n0, float* y0, GateW W1, int n1, float* y1, const float* x, int k, cudaStream_t s,
                   int T = 1, int ldy = 0, float* xdst = nullptr, size_t xpitch = 0, bool* x_copied = nullptr);

/// The router, row t: scores = sqrt(softplus(logits[t])) (n experts, rows 1024 apart), the top `k` of scores + bias;
/// weights from the unbiased scores, normalized to sum 1 (+1e-20) and times route_scale -> idx[t][i], w[t][i] (rows
/// kPicks apart).  Rows of image tokens (bit t of vl) take bias_vl instead (training's noaux_tc_for_vl).
constexpr int kVlRows = 8192;
struct VlBits {
    uint32_t w[kVlRows / 32];
};
/// (DS4_PROMPT_ROUTE_PRIOR, prior > 0 and vs given) an expert whose virtual slot vs[e] is under pv_n (resident in
/// VRAM for the chunk) gains `prior` on its selection score only - the weights stay the unbiased scores'.  prior 0 or
/// vs null: the router as it was.
void route(const float* logits, const float* bias, int n, int k, int T, float route_scale, int* idx, float* w,
           cudaStream_t s, const float* bias_vl = nullptr, const VlBits* vl = nullptr, const int* vs = nullptr,
           int pv_n = 0, float prior = 0.0f);
/// (DS4_PROMPT_SKIP_LIGHT, CHANGES THE ANSWERS) a chunk's T tokens' picks (idx / w, rows kPicks apart, k of each):
/// an expert streamed for the chunk (vs[e] in [v0, v1)) that every token picked with weight under w_min (route_scale
/// included) and outside its keep_min (>= 1) heaviest picks leaves the chunk - each such pick's weight set to 0 and its
/// index to its token's heaviest pick's, so moe_sort's bounds never count it and the flow never streams it.  One block;
/// n <= 1024.  dropped (device int, optional): += the picks dropped
void prompt_skip_light(int* idx, float* w, int T, int k, int n, const int* vs, int v0, int v1, float w_min,
                       int keep_min, int* dropped, cudaStream_t s);
/// (DS4_PROMPT_TOPK) a chunk's T rows of picks (rows kPicks apart) cleared from pick k0 to k1: idx and pos -1, w 0 -
/// the picks a router of k0 left over from an earlier layer, so a reader of k1 picks finds none there
void clear_picks(int* idx, float* w, int* pos, int T, int k0, int k1, cudaStream_t s);
/// (DS4_PROMPT_SINGLETON_TOKS, CHANGES THE ANSWERS) prompt_skip_light's rule for the chunk's thinly picked streamed
/// experts: one (vs[e] in [v0, v1)) picked by at most max_toks of the chunk's picks, none of them weighing w_min or more
/// (route_scale included) nor among its token's keep_min (>= 1) heaviest, leaves the chunk - each such pick's weight
/// set to 0 and its index to its token's heaviest pick's, as prompt_skip_light's (the other weights unchanged).  One
/// block; n <= 1024.  dropped (device int, optional): += the picks dropped
void prompt_skip_singleton(int* idx, float* w, int T, int k, int n, const int* vs, int v0, int v1, int max_toks,
                           float w_min, int keep_min, int* dropped, cudaStream_t s);

/// h = silu(min(g, lim)) * clamp(u, -lim, lim)  (lim <= 0: no clamp); n values.
void swiglu(const float* g, const float* u, int n, float lim, float* h, cudaStream_t s);
/// (DS4_DECODE_TRIM 1) swiglu, its stored values also rounded to int8 as gguf mv rounds a Q8_0 job's input: q [n],
/// qd [n / 32], 32-blocks of the flat array (rows of k values, k % 32 == 0, are rows of q k apart).  n % 32 == 0
/// (false, nothing launched, otherwise)
bool swiglu_q8(const float* g, const float* u, int n, float lim, float* h, int8_t* q, float* qd, cudaStream_t s,
               int row_len = 0, int q8_planes = 0);
/// (DS4_DECODE_TRIM 4) up to 4 copies of 4-byte multiples between 4-aligned device ranges in one launch (false,
/// nothing launched: a range not so)
struct CopyRegions {
    void* dst[4] = {nullptr, nullptr, nullptr, nullptr};
    const void* src[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t bytes[4] = {0, 0, 0, 0};
    int n = 0;
};
bool copy_regions(const CopyRegions& r, cudaStream_t s);

/// The ratio-r compressor over a window: token t (position p0 + t) takes slot (p0 + t) % r of the state; each token that
/// completes a group writes the group's pooled latent (softmax over the slots, per value, then rmsnorm(w)) to the next
/// row of latent.
void compress_win(const float* kv, const float* score, float* kv_state, float* score_state, int ratio, int p0, int T,
                  int d, const float* w, float eps, float* latent, cudaStream_t s);

/// Per-query sizes, by value - or (gen > 0, a chunk of any length) made on the device from the query's position: query
/// t at position p0 + t has nn = (p0 + t + 1) / R compressed positions and cb = min(ccap, ceil(nn / blk)) candidate
/// blocks;  gen 1: n = nn, k = min(kcap, nn)  (the indexer's scores and their top-k)
///          gen 2: n = nn, k = cb             (index_score over the candidates)
///          gen 3: n = cb * blk, k = min(kcap, nn)   (the top-k of the candidates' scores)
///          gen 4: n = ceil(nn / blk), k = kcap      (the candidate blocks' top-k)
struct Rows {
    int n[kWin];
    int k[kWin];
    int gen = 0, R = 1, kcap = 0, ccap = 0, blk = 1;
    long long p0 = 0;
};

// One per query, owned by the caller so simultaneous streams and graph replays stay independent.
struct alignas(16) IndexQ8 { int32_t v[32 * 32]; float scale[32 * 4]; };

/// The indexer's scores, row t: out[t][i] = sum_h relu(q[t][h] . k[p]) w[t][h] for i < n (the widest query's), p = i, or
/// with candidates p = cand[t][i / blk] * blk + i % blk for i < lim.k[t] * blk; positions >= lim.n[t] (or past the
/// query's candidates) -> -inf.  q rows heads * hd apart, w rows 64, cand rows cand_stride, out rows out_stride; the keys
/// k rows of format kfmt (the cache's kKvFp4p, or kKvBf16).
/// With kKvFp4p keys (and tc) the tensor cores' kernel where it is on: HIP gfx11 (RDNA 3 / 3.5, its WMMAs) by default,
/// DS4_INDEX_TC=0 off; CUDA (8.0+) with DS4_INDEX_TC=1. The same products, FP32 sums in another order.
void index_score(const float* q, const float* w, const void* k, int heads, int hd, int T, int n, const int* cand,
                 int cand_stride, int blk, const Rows& lim, float* out, long long out_stride, cudaStream_t s,
                 int kfmt = kKvFp4p, bool tc = true, bool tile128 = false, IndexQ8* scratch = nullptr);
/// (Wave 4, TLLX_LIVE_index_v7=1) Volta sm_70 FP16-WMMA tensor-core indexer for kKvFp4p (heads=32, hd=128).
/// (Wave 4 / Wave 6, TLLX_LIVE_index_v7=0|1|2): 0=tile128 FP32, 1=Volta FP16 WMMA, 2=Volta INT8 __dp4a (62.8 TOPS).
/// 3: mode 2's bits, the keys decoded in registers.
void index_v7_set(int mode);
bool index_v7_tc_check(int dev, cudaStream_t s, std::string& err);
bool router_t16_check(int dev, cudaStream_t s, std::string& err);
bool hc_mix_f16_fused_check(int dev, cudaStream_t s, std::string& err);
/// With index_v7 >= 2, tile multi-user and T>kWin prefill scores. 1: W14 FP32, 2: dp4a_v7. Mode 2 also shares keys across solo verify rows.
void index_v7_wide_set(int mode);
/// Compare every score bit against a separate untiled launch for each query.
bool index_v7_wide_check(int dev, cudaStream_t s, std::string& err, int mode = 1);
/// index_score's FP32 kernel for kKvFp4p keys (hd 128) whatever is switched on: what the checks measure a mode against
void index_score_ref(const float* q, const float* w, const void* k, int heads, int T, int n, const int* cand, int cand_stride,
                     int blk, const Rows& lim, float* out, long long out_stride, cudaStream_t s);
/// TLLX_LIVE_index_v7=3's kernel on this GPU: all 65,536 codewords, then its scores against mode 2's and the FP32 kernel's
bool index_v7_check(int dev, cudaStream_t s, std::string& err);
/// index_score_rows' keys a row each: row t's conversation's own array.  Passed by value with the launch, so the
/// caller may fill the next layer's at once (#1743: a pinned host array uploaded with cudaMemcpyAsync and filled again
/// for the next layer before the copy ran gave a row another layer's keys)
struct KeyRows {
    const void* p[kWin];
};
/// index_score over the rows of several conversations: the keys a row each (k_rows.p[t]), otherwise index_score's -
/// the multi window's per-run chains one launch, each row's picks the per-run call's, bit for bit.  The tensor
/// cores' kernel takes one base only: false when it is on (index_rows_ok tells beforehand), the caller its per-run
/// calls
bool index_score_rows(const float* q, const float* w, const KeyRows& k_rows, int heads, int hd, int T, int n,
                      const int* cand, int cand_stride, int blk, const Rows& lim, float* out, long long out_stride,
                      cudaStream_t s, int kfmt = kKvFp4p, IndexQ8* scratch = nullptr);
/// whether index_score_rows serves this device now (the tensor cores' kernel off): false, its caller falls back
bool index_rows_ok();
/// The top r.k[t] of vals[t][0, r.n[t]) (row t at vals + t * stride): their positions (with candidates
/// cand[t][i / blk] * blk + i % blk) into out[t][0, k) - those above the k-th value, then of the values equal to it the
/// first, each run in position order (the same every run).  r.k[t] >= r.n[t] takes them all.
/// sc (a decode window's rows, T <= sc->T): rows of kTopkSegMin positions or more in segments of ~kTopkSeg, a block
/// each (their own top k, at most sc->K) and then a block a row over the picks above the segments' largest k-th - the
/// same picks in the same order, a long row's passes over P blocks instead of one (3 rows: 164 -> 78 us at 64K
/// positions, 316 -> 88 us at 128K on an RTX 5060 Ti)
struct TopkScratch {
    float* val = nullptr;   // [T][P][K]
    int* idx = nullptr;     // [T][P][K]
    int* cnt = nullptr;     // [T][P]
    uint32_t* kth = nullptr;   // [T][P]: each segment's k-th (ordered key)
    int T = 0, P = 0, K = 0;
};
constexpr int kTopkSeg = 16384, kTopkSegMin = 32768, kTopkSegMax = 64;
void topk(const float* vals, long long stride, int T, const Rows& r, const int* cand, int cand_stride, int blk,
          int* out, int out_stride, cudaStream_t s, const TopkScratch* sc = nullptr);
/// Level one of the candidate pre-filter, row t: block b's score = the max over its blk positions of the r.n[t] the
/// query sees; the block of its newest position is pinned; the top r.k[t] blocks -> out[t] (bm: scratch rows bm_stride).
void cand_blocks(const float* score, long long stride, int T, const Rows& r, int blk, float* bm, long long bm_stride,
                 int* out, int out_stride, cudaStream_t s);
/// (TLLX_LIVE_index_tp2) Host-mapped TP2 50/50 full-scan indexer top-k & block-max exchange ring (bit-exact).
struct IndexTp2 {
    int slots = 0, max_t = 0, max_k = 0, max_bm = 0;
    float* val[2] = {nullptr, nullptr};      // [rank][slots * max_t * max_k]
    int* idx[2] = {nullptr, nullptr};        // [rank][slots * max_t * max_k]
    int* cnt[2] = {nullptr, nullptr};        // [rank][slots * max_t]
    uint32_t* kth[2] = {nullptr, nullptr};   // [rank][slots * max_t]
    float* bm[2] = {nullptr, nullptr};       // [rank][slots * max_t * max_bm]
    unsigned* flag[2] = {nullptr, nullptr};  // [rank][slots * 32]
    unsigned* ack[2] = {nullptr, nullptr};   // [rank][slots * 32]
};
void topk_tp2_exchange(const float* vals, long long stride, int T, const Rows& global_r, const Rows& local_r,
                       int idx_off, int mid_blk, int blk, bool cand_src, const IndexTp2& ix, int mi, unsigned seq,
                       int* topk_out, int topk_stride, float* bm_out, long long bm_stride, cudaStream_t s,
                       const TopkScratch* sc = nullptr);
bool index_tp2_check(int dev, cudaStream_t s, const TopkScratch* sc, std::string& err);

/// Sparse attention, query t: heads x d values of q[t] against win rows win0[t] .. win0[t] + nwin[t] - 1 of the window
/// buffer (d BF16 each) and the nsel[t] compressed rows ckv[sel[t][i]] (format ckv_fmt: the cache's kKvFp4, or kKvBf16);
/// K = V, a learned sink logit per head.  The packed rows, the same bits either way: up to kAttnScratchT queries (with
/// a scratch, heads_per_block 0; or -1, any T) decoded once a query into scr's BF16 rows for the BF16 rows' kernel;
/// else a kernel that decodes each staged row once for heads_per_block heads of a query (1, 2, 4, 8; 0: as many as
/// keep two blocks a multiprocessor).
struct AttnScratch {
    uint16_t* rows = nullptr;   // [max_t * cap][512] BF16
    int max_t = 0, cap = 0;     // queries, rows a query (at least the sel_stride)
    float* v2 = nullptr;        // (DS4_SPARSE_V2_SPLITS) sparse v2's partials for the fixed split count at win_cap queries
    size_t v2_floats = 0;
    int v2_max_t = 16;
};
constexpr int kAttnScratchT = 7;   // (the staged kernel wins from 8 queries: V100, Sun)
// heads_per_block kAttnWmma (a prompt chunk's queries): on RDNA 3/4 (gfx11/gfx12), 16 heads a block on matrix cores - the
// products in BF16 (the query and the probabilities as a high and a low part: within rounding of the FP32 kernels,
// not their bits); on Ampere and newer (sm_80+) the same on the tensor cores (mma.sync, BF16; DS4_ATTN_MMA=0 for
// the FP32 kernel); elsewhere, or DS4_ATTN_WMMA=0, as 0
constexpr int kAttnWmma = 16;
struct AttnRows {
    int win0[kWin], nwin[kWin], nsel[kWin];
    // gen: query t is a chunk's row t0 + t at position p0 + t0 + t (the window buffer: the ring's win rows before p0,
    // then the chunk's), selecting min(kcap, (its position + 1) / R) compressed rows when R > 0; its window starts at
    // position lo or later (0: the whole window - a truncated prompt's consumer layers see only its tail)
    int gen = 0, t0 = 0, win = 0, R = 0, kcap = 0;
    long long p0 = 0, lo = 0;
};
/// (DS4_V7_WSYNC, live) the prompt's tensor-core attention (sparse_attn_v7_kernel) with phase 1 synchronised by warps
void set_v7_wsync(bool on);
/// (Wave 12, TLLX_LIVE_v7_h2=1, with pp_sparse_fp16) its compressed rows unpacked in packed FP16, not by FP32: the same bits
void set_v7_h2(bool on);
/// (Wave 7, TLLX_LIVE_pp_sparse_fp16=1) single-pass FP16 WMMA prefill sparse attention (halves WMMAs & regs on V100).
void set_pp_sparse_fp16(bool on);
/// (Wave 4, TLLX_LIVE_sparse_v2=1|2|3) 1=orig 128t FP32, 2=zero-spill 256t FP32, 3=Volta FP16-WMMA split-K tensor cores
/// (w7sparse + Wave 4/6/8, TLLX_LIVE_sparse_v2=1..5): 1=128t FP32, 2=256t zero-spill FP32, 3=WMMA hi+lo, 4=WMMA FP16 2blk/SM, 5=WMMA FP16 prefetched+FP8shift
void sparse_v2_mode_set(int mode);
/// (Wave 6, TLLX_LIVE_v2_splits=N): live override for DS4_SPARSE_V2_SPLITS (0 = env default, 1..64 = override).
void sparse_v2_splits_set(int splits);
/// TLLX_LIVE_index_v2_pair=1: eight CTAs for mode 4's fixed 16 logical splits.
void sparse_v2_pair_set(bool on);
/// (Wave 6, TLLX_LIVE_fly_gpu=1): GPU-side FLy guard (100% bit-identical to fly_guard_host, writes 1 int 0/1 to `out`).
void fly_guard_gpu(const float* logits, int V, int tok, float temperature, int topk, float min_p, int* out,
                   cudaStream_t s);
/// (TLLX_LIVE_direct_ring) the window rows' other source: query t's out of its conversation's ring as the window left it
/// (kKvFp8 rows, n of them, a power of two) - AttnRows::win0[t] + j is still row e of a window buffer of its own run
/// (e < n: the ring's row (at + e) % n, positions p0 - n + e; e >= n: the window's new row e - n, in the ring already),
/// at = p0 % n.  The first rep rows were replaced by the window's own: read from its backups bak (ext_to_ring's)
struct RingWin {
    const uint8_t* ring[kWin] = {};
    const uint8_t* bak[kWin] = {};
    int at[kWin] = {}, rep[kWin] = {};
    int n = 0, pad_ = 0;
};
/// Whether sparse_attn's / sparse_attn_v2_rows' v2 kernels take T queries of `heads` heads with this scratch - what
/// kv_rows' and kv_rows_runs' `direct` needs to know first: nothing else reads the window's rows from the rings.
bool sparse_v2_takes(int T, int heads, const AttnScratch* scr);
bool sparse_v2_rows_takes(int T, int heads, const AttnScratch& scr);
/// (TLLX_LIVE_direct_ring) on GPU `dev` (s, scr: its idle stream and the windows' own scratch): the KV rows' launch without
/// the unpacked window and sparse v2 (the mode set now) out of the rings, against the window buffer's - rings, backups and
/// outputs, one conversation's windows and two conversations' where the scratch takes those, bit for bit
bool direct_ring_check(int dev, cudaStream_t s, int heads, int sel_stride, const AttnScratch& scr, std::string& err);
/// (TLLX_LIVE_sparse_v2=2 and up) the mode set now against mode 1's FP32, within the mode's tolerance: the window buffer and
/// the rings, a few selected rows and 512 of them (true for mode 1, and where no window takes sparse v2)
/// pair: check paired and ordinary 16-split mode 4 byte for byte against solo queries, T=1..16.
bool sparse_v2_check(int dev, cudaStream_t s, int heads, int sel_stride, const AttnScratch& scr, std::string& err,
                     bool pair = false);
/// (rw: the window's rows from there, `win` unread - only where sparse_v2_takes said so)
void sparse_attn(const float* q, const uint16_t* win, const void* ckv, const int* sel, int sel_stride,
                 const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out, cudaStream_t s,
                 int ckv_fmt = kKvFp4, int heads_per_block = 0, const AttnScratch* scr = nullptr,
                 const Finish* fin = nullptr, bool* fin_done = nullptr, bool v2 = false, const RingWin* rw = nullptr);
/// (v2, w7sparse - TLLX_LIVE_sparse_v2=1; CUDA, kKvFp4, a.gen 0, heads_per_block 0 / -1, heads % 16 == 0, T <= kWin and
/// a scratch) one pass over the packed rows, 16 heads a block, the rows split over blocks and merged by a second
/// launch, the splits' partials in scr's memory: the same values up to FP32 re-association (not the old path's bits).
/// DS4_SPARSE_V2_BLOCKS (start, default 240): the blocks it aims at.
/// (fin, DS4_FIN_FOLD: the few-queries path's plain kernel applies finish(out vectors, fin) in the same launch and sets
/// *fin_done; elsewhere *fin_done stays false and the caller runs finish)
/// Whether sparse_attn (kKvFp4, heads_per_block 0) takes T queries through the few-queries path: the selected rows
/// decoded into scr, then the BF16 rows' kernel.
bool attn_few(int T, int sel_stride, const AttnScratch* scr);
/// (DS4_MULTI_ATTN, --parallel) that path for T rows of several conversations in one launch each: row t's compressed
/// rows from its own cache ckv[t] (kKvFp4; null with nsel 0), its window rows a.win0 / a.nwin of `win`, its selection
/// sel[t], its scratch rows scr's t-th - the kernels sparse_attn runs for a run of one query (`one`) or of a few, each
/// row's arithmetic theirs.  false, nothing launched: not that path's shapes (d 512, a.gen 0, T <= scr->max_t,
/// sel_stride <= scr->cap)
struct AttnCkv {
    const void* ckv[kWin] = {};
};
// Multiple conversation bases with the same fixed number of v2 splits as each separate run.
bool sparse_attn_v2_rows(const float* q, const uint16_t* win, const AttnCkv& c, const int* sel, int sel_stride,
                         const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out,
                         cudaStream_t s, const AttnScratch& scr, const RingWin* rw = nullptr);
bool sparse_attn_rows(const float* q, const uint16_t* win, const AttnCkv& c, const int* sel, int sel_stride,
                      const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out,
                      cudaStream_t s, bool one, const AttnScratch* scr);
/// The window buffer: ext[r] = ring[(p0 - n + r) % n] for the n rows before p0 (zeros before position 0); afterwards
/// ring[(p0 + t) % n] = ext[n + t] for t < T.  The ring's rows kKvFp8 (each group of 32 at the smallest power-of-two
/// scale its BF16 values fit under: exact for values on the FP8 grid, the window's), the window buffer's BF16 (p0 = n:
/// the ring's rows as they lie).
void ring_to_ext(const uint8_t* ring, uint16_t* ext, int64_t p0, int n, int d, cudaStream_t s);
/// (DS4_KV_ONE) ring_to_ext (n rows), finish (the T KV rows, f.dst into ext row n ..) and ext_to_ring in one launch, the
/// same bits; false (nothing launched) where it does not cover the case (packed / int8 finish, T > n, d % 32)
/// (DS4_FIN_FOLD) qx: q's nq vectors (len values, qstride apart) finished by fq in the same launch, past the window's
/// blocks (finish's code, the same bits); false (nothing launched) where fq is packed / int8
/// (direct, TLLX_LIVE_direct_ring) the n old rows left packed - ext holds the T new ones alone; the attention reads the
/// ring (RingWin).  Needs the backups for T > 1 and vectors of at most 512 values (false otherwise)
bool kv_rows(uint8_t* ring, uint16_t* ext, int64_t p0, int n, int d, float* x, int T, int len, long long stride,
             const Finish& f, uint8_t* backup, cudaStream_t s, float* qx = nullptr, int nq = 0, long long qstride = 0,
             const Finish* fq = nullptr, bool direct = false);
void ext_to_ring(const uint16_t* ext, uint8_t* ring, int64_t p0, int n, int T, int d, cudaStream_t s,
                 uint8_t* backup = nullptr);

/// (DS4_MULTI_ATTN, --parallel) a multi step's runs at once - run k one conversation's T[k] rows from position p0[k],
/// its ring ring[k], its window buffer the rows e0[k] .. e0[k] + n + T[k] - 1 of one shared buffer (ds4_multi_attn.hpp):
/// ring_to_ext's and ext_to_ring's rows (bak[k]: run k's backups, or null) for every run in one launch each, every row
/// those kernels' own code.
struct RingRuns {
    uint8_t* ring[kWin] = {};
    uint8_t* bak[kWin] = {};
    long long p0[kWin] = {};
    int e0[kWin] = {}, T[kWin] = {};
    int runs = 0;
};
void ring_to_ext_runs(const RingRuns& r, uint16_t* ext, int n, int d, cudaStream_t s);
void ext_to_ring_runs(const RingRuns& r, const uint16_t* ext, int n, int d, cudaStream_t s);
/// (Wave 9A, TLLX_LIVE_kv_pack=1) Pack 8 Q-RoPE heads per 256-thread CTA in kv_rows_kernel (100% active warps vs 1/8).
void kv_pack_set(bool on);
/// Fuse the three KV launches for disjoint, consecutive trunk runs. No launch
/// on an unsupported layout. The drafter uses a different ring origin.
/// (direct: as kv_rows')
bool kv_rows_runs(const RingRuns& r, int n, int d, float* x, const Finish& f, cudaStream_t s, bool direct = false);
/// (DS4_MULTI_ATTN) finish over the rows of several conversations: vector v is row v / f.vpp's, which takes the rope
/// position pos[row] (f.pos and f.pos_step not read) and with f.dst writes to f.dst + (dst[row] f.vpp + v % f.vpp)
/// f.dst_stride - each vector finish's own code.  No pdst, no q8 (false, nothing launched; also more than kWin rows)
struct FinishRows {
    int pos[kWin] = {};
    int dst[kWin] = {};
};
bool finish_rows(float* x, int n_vec, int len, long long stride, const Finish& f, const FinishRows& r, cudaStream_t s);
/// out[t][i] = base[t] + i for i < n[t], rows `stride` apart (DS4_MULTI_ATTN: drafter blocks' rows in a shared window
/// buffer as their queries' selection, iota_rows' for each block).
struct IotaRows {
    int base[kWin] = {}, n[kWin] = {};
};
void iota_rows_at(int* out, int T, const IotaRows& r, int stride, cudaStream_t s);
/// A speculative window's rollback: ring[(p0 + t) % n] = backup[t] for keep <= t < T (the rows ext_to_ring replaced).
void ring_restore(uint8_t* ring, const uint8_t* backup, int64_t p0, int n, int keep, int T, int d, cudaStream_t s);
/// The same for up to kMaxRingBatch layers' rings at once (one launch).
constexpr int kMaxRingBatch = 64;
struct RingBatch {
    uint8_t* ring[kMaxRingBatch] = {};
    const uint8_t* bak[kMaxRingBatch] = {};
    int n = 0;
};
void ring_restore_batch(const RingBatch& b, int64_t p0, int n, int keep, int T, int d, cudaStream_t s);
/// The compressors' state back to a window's first `keep` positions, up to kMaxRingBatch layers at once: each layer's
/// snapshot (ratio x d kv, then ratio x d scores: the state before the window), then the kept rows (kv[t], score[t],
/// t < keep) at their slots (p0 + t) % ratio - compress_win's state over the snapshot, its pools' latent rows left out.
struct CompBatch {
    float* kv_state[kMaxRingBatch] = {};
    float* score_state[kMaxRingBatch] = {};
    const float* snap[kMaxRingBatch] = {};
    const float* kv[kMaxRingBatch] = {};
    const float* score[kMaxRingBatch] = {};
    int ratio[kMaxRingBatch] = {};
    int n = 0;
};
void comp_restore_batch(const CompBatch& b, int64_t p0, int keep, int d, cudaStream_t s);

/// Engram.  rows: n FP8 E4M3 rows of hd values, scales n x (hd / 32) E8M0 -> out F32 [n * hd].  fmt 1 / 2 / 3: the rows are
/// ggml Q6_K superblocks (210 bytes a 256 values), IQ4_NL blocks (18 a 32) or Q5_K superblocks (176 a 256) instead,
/// at the start of each row's hd bytes (no scales), decoded as ggml's dequantize_row_* (eg_block_value).
void engram_dequant(const uint8_t* rows, const uint8_t* scales, int n, int hd, float* out, cudaStream_t s, int fmt = 0);
/// The same over the host's per-token layout (a chunk): token t's cols rows, then their scales, `per` bytes a token;
/// T tokens -> out F32 [T * cols][hd].
void engram_dequant_tok(const uint8_t* src, size_t per, int cols, int T, int hd, float* out, cudaStream_t s,
                        int fmt = 0);
/// h[t][k] += gate[t][k] * value[t] with the gate from the normalized dot of h[t][k] * w[k] * key[t][k]
/// (kv[t] = [key hc x dim | value dim]).
void engram_gate(float* h, const float* kv, const float* w, int hc, int dim, int T, float eps, cudaStream_t s);
/// (Wave 9B, DS4_EG_TP2=1) 100% bit-exact TP=2 sharded Engram gate (hc == 4, dim % 8 == 0):
/// each rank owns 2 keys (mi*2, mi*2+1) and half of V (dim/2), exchanges (2 gates + half V) via host-mapped slots.
struct EngramTp2 {
    float* buf[2] = {nullptr, nullptr};      // host-mapped [slots][max_T][stride] per rank
    unsigned* flag[2] = {nullptr, nullptr};  // host-mapped [slots][32] published seq per rank
    unsigned* ack[2] = {nullptr, nullptr};   // host-mapped [slots][32] consumed seq per rank
    size_t stride = 0;                       // floats per token (dim / 2 + 4)
    size_t slot_stride = 0;                  // floats per slot (max_T * stride)
    int slots = 0;
};
void engram_gate_tp2(float* h, const float* my_k, const float* my_v, const float* w, int hc, int dim, int T, float eps,
                     const EngramTp2& eg, int mi, unsigned seq, unsigned* cnt, cudaStream_t s);

/// out[r] = x[src[r]] for r < n (rows of cols floats).
struct Gather {
    int src[kWin * kPicks];
};
void gather_rows(const float* x, const Gather& g, int n, int cols, float* out, cudaStream_t s);
// bytes [col0, col0 + width) of each of `rows` rows of a matrix `pitch` bytes a row, side by side into out
void gather_cols(const uint8_t* src, size_t pitch, size_t col0, size_t width, int rows, uint8_t* out, cudaStream_t s);
/// The MoE's sum, token t: out[t] = sum_j w[t][j] ed[row[t][j]] (its VRAM experts, in pick order) + cpu[t] (when its
/// cpu flag is set) + sh[t].
struct Combine {
    int n[kWin];
    int row[kWin][kPicks];
    float w[kWin][kPicks];
    int cpu[kWin];
};
static_assert(sizeof(Combine) <= 4096, "Combine kernel arg must fit CUDA 4 KB parameter limit");
static_assert(sizeof(Gather) <= 4096, "Gather kernel arg must fit CUDA 4 KB parameter limit");
static_assert(sizeof(RingWin) <= 4096, "RingWin kernel arg must fit CUDA 4 KB parameter limit");
static_assert(sizeof(RingRuns) <= 4096, "RingRuns kernel arg must fit CUDA 4 KB parameter limit");
void combine(const float* ed, const float* cpu, const float* sh, const Combine& c, int T, int dim, float* out,
             cudaStream_t s);

/// The mailboxes of a small window (decode, a draft's verification, the drafter's block): host-mapped memory, a ring of
/// kRing.  The device publishes a layer's routing and its FFN inputs for the window's T tokens (seq written last, after
/// a system fence); the host answers with the CPU lane's weighted part of each token that took a CPU-lane expert.
constexpr int kRing = 64;
constexpr int kMaxDim = 8192;
constexpr int kAhead1 = 16, kAhead = kAhead1 + kPicks;   // a token's guesses for the next layer, then the one after
struct Req {
    unsigned seq;
    int T;
    int na[2];   // lookahead: ahead[t][0 .. na[0]) the next layer's likely picks, ahead[t][kAhead1 ..) +na[1] the one after's
    int x_fmt;   // (Wave 10, TLLX_LIVE_pub_fp16=1) 0: FP32 x[t], 1: FP16 x[t] (uint16_t packed in first half of x[t])
    int pad_x[3];
    int ids[kWin][kPicks];
    float w[kWin][kPicks];
    int ahead[kWin][kAhead];
    float x[kWin][kMaxDim];
};
struct Resp {
    unsigned seq;
    unsigned late;   // the seq of an answer the device had to wait for (WinArgs::wait_late)
    int pad[2];
    int cpu[kWin];   // 1: part[t] is the CPU lane's weighted sum for token t
    int pmask[kWin];   // (DS4_LANE_PARITY) bit i: token t's pick i answered on its own in the picks buffer
    float part[kWin][kMaxDim];
};
/// route() for the T tokens of a window, plus: plan_ptr[t][i] = vram[idx[t][i]] (0: not on the device), each token's x
/// (dim floats) and picks into the request slot, then T and seq (req null: no request, the plan alone).  resp given
/// (with cpu_any, a device int left 0, and host_done, the host's last answered seq): when no pick of the window is on
/// the CPU lane the device writes the answer itself - every token's part empty, then seq - so the layer does not wait
/// for the host to say so (the host answers the same later); not while the host is kRing / 2 requests behind.
/// count given (n unsigned on the device): each kept pick adds one to count[expert] - the expert profile's routes of a
/// layer the host never sees (every expert in VRAM: no request, issue #501); the picks themselves unchanged.
/// prior > 0 (DS4_ROUTE_PRIOR, changes the answers): an expert vram[] holds gains prior on its selection score; the
/// weights stay the unbiased scores' (route_pair's RoutePair::prior the same).
void route_publish(const float* logits, const float* bias, int n, int k, int T, float route_scale,
                   const unsigned long long* vram, const float* x, int dim, int* idx, float* w,
                   unsigned long long* plan_ptr, Req* req, unsigned seq, cudaStream_t s, const float* bias_vl = nullptr,
                   unsigned vl = 0, int na0 = 0, int na1 = 0, Resp* resp = nullptr, int* cpu_any = nullptr,
                   const unsigned* host_done = nullptr, unsigned* count = nullptr, float prior = 0.0f);
/// Lookahead: the m picks a later layer will likely make (its gate's logits on this layer's FFN input, the routing's
/// score + bias, the m best of n) into req->ahead[t][off ..) for the T tokens - before route_publish, which publishes them.
void route_ahead(const float* logits, const float* bias, int n, int m, int T, Req* req, int off, cudaStream_t s);
/// (DS4_ROUTE_FUSE) a decoded token's (T 1) route_publish and route_ahead in one launch of two blocks, each its old
/// kernel's code (disjoint request fields), then publish_kernel as route_publish launches it (na0 / na1, T 1, seq).
/// (=2) T up to kWin: the two blocks a row (both logits rows 1024 apart), the publish with T.
/// The caller passes bias_vl only when vl != 0, as route_publish does.  false, nothing launched: no request, n or a_n
/// not 1 .. 1024, k not 1 .. kPicks, m < 1 or off + m past kAhead, dim not 1 .. kMaxDim, T not 1 .. kWin; false,
/// nothing published: the routing's launch did not go in; false: the publish's launch did not go in.
struct RoutePair {
    const float *logits = nullptr, *bias = nullptr;   // route_publish's
    int n = 0, k = 0;
    float route_scale = 1.0f;
    const unsigned long long* vram = nullptr;
    const float* x = nullptr;
    int dim = 0;
    int* idx = nullptr;
    float* w = nullptr;
    unsigned long long* plan_ptr = nullptr;
    Req* req = nullptr;
    const float* bias_vl = nullptr;
    unsigned vl = 0;
    unsigned seq = 0;
    int na0 = 0, na1 = 0;
    const float *a_logits = nullptr, *a_bias = nullptr;   // route_ahead's
    int a_n = 0, m = 0, off = 0;
    int T = 1;   // (=2: a window's rows, 1 .. kWin)
    float rs_w = 0.0f;   // (route_pair sets these from MAYA_DS4_RESIDENT_SKIP_W / _TOPK)
    int rs_k = 0;
    int x_sent = 0;   // (DS4_X_EARLY: req->x already copied by the router GEMV's launch - the kernel leaves it)
    int warp_topk = 0;   // (DS4_ROUTE_WARP: route_pair sets it)
    int x_vec = 0;       // (TLLX_LIVE_combine_vec: float4 stores to req->x)
    int x_fp16 = 0;      // (Wave 10, TLLX_LIVE_pub_fp16=1: FP16 stores to req->x)
    unsigned* pub_cnt = nullptr;   // (DS4_PUB_FOLD: the device's arrival count, 0 between launches - the last block publishes)
    float prior = 0.0f;   // (DS4_ROUTE_PRIOR: route_publish's prior; 0 = none)
    // (TLLX_LIVE_pub_fold=2) moe_win_group's outputs for this window's plan (MoeWin's fields), [T * kPicks] each, one
    // more start, one count
    unsigned long long* grp_ptr = nullptr;
    int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
};
/// grouped (given and the grp_ fields set): whether the launch grouped the plan too - moe_win_group's launch is done.
bool route_pair(const RoutePair& a, cudaStream_t s, bool* grouped = nullptr);
/// (Wave 12) TLLX_LIVE_pub_fold: 0 DS4_PUB_FOLD's value, 1 / -1 on / off, 2 on and the plan grouped in the same launch.
void route_pub_fold_set(int mode);
/// (=2, before its first use) that launch against the ones it stands for, on GPU dev and stream s: false (err) where any
/// byte differs.  dim: the model's; pub_cnt: the device's arrival count; group: moe_win_group's launch into g's grp_ fields.
using GroupLaunch = void (*)(const RoutePair& g, cudaStream_t s);
bool route_group_check(int dev, cudaStream_t s, int dim, float route_scale, unsigned* pub_cnt, GroupLaunch group, std::string& err,
                       bool noreq = false);
void set_resident_skip(float w, int k);
void route_vec_set(bool on);
/// (Wave 10, TLLX_LIVE_pub_fp16=1) write FP16 into req->x (halves GPU->host PCIe bytes; per-request x_fmt flag)
void route_pub_fp16_set(bool on);
/// Waits (one thread, on the device) until *seq_ptr == seq.
void wait_seq(const unsigned* seq_ptr, unsigned seq, cudaStream_t s);
/// (DS4_ATTN_PF) wait_seq with a read ahead beside it: block 0 waits for *seq_ptr == seq as wait_seq_kernel does, then
/// writes tok to *stop (device memory; tok: a launch's own, the device's count of them - a seq can come again on another
/// slot); blocks 1.. meanwhile read pf's ranges in order (all of them on range 0, then range 1, ...), 8 uint4 a thread
/// in flight, plain loads (the Infinity Cache keeps what they read for the GEMVs after the wait), and stop at the ranges'
/// end or within one step of seeing *stop == tok.  Nothing is written but *stop
/// (and sink, never in practice: it keeps the loads): the same results as wait_seq.  blocks: the read ahead's blocks
struct PfSet {
    static constexpr int kMax = 24;
    const uint4* p[kMax];
    unsigned n[kMax];   // uint4s
    int nr = 0;
};
void wait_seq_pf(const unsigned* seq_ptr, unsigned seq, const PfSet& pf, unsigned* stop, unsigned tok, int blocks,
                 cudaStream_t s);
/// DS4_MOE_LATE_PART: out[t] += part[t] (part rows `stride` floats apart) for every t < T with flag[t] != 0 - the host's
/// answer added after a group's all-reduce, the same F32 add on every member
void add_part_rows(float* out, int T, int dim, const float* part, size_t stride, const int* flag, cudaStream_t s);
/// The helper GPU's share of request seq (DS4_HELPER): waits on the device until req holds it - or a later one, or
/// *quit: nothing taken - then its T tokens' picks the helper holds (tab[expert] its blob, 0: not held; n experts) into
/// plan[t][i] (rows kPicks apart, every other entry 0) with their weights w[t][i], the tokens' x (dim floats each, rows
/// back to back) into x, and seq into *ack: it has read the slot, which the host's answer lets the device write again.
void helper_take(const Req* req, unsigned seq, int k, int dim, const unsigned long long* tab, int n,
                 unsigned long long* plan, float* w, float* x, unsigned* ack, const unsigned* quit, cudaStream_t s);
/// *flag = seq after a system fence: the stream's work before it (the helper's answer) is in place.
void signal_seq(unsigned* flag, unsigned seq, cudaStream_t s);
/// A chunk's routed experts as sorted rows: the picks (t, i < k) of T tokens (idx rows kPicks apart) by the virtual
/// slot vs[expert] (n_vs of them: the VRAM slots, then the experts streamed in), each slot's rows in token order:
/// bounds[n_vs + 1], row_tok[r], pos[t][i] (the pick's sorted row, rows kPicks apart).
void moe_sort(const int* idx, int T, int k, const int* vs, int n_vs, int* bounds, int* row_tok, int* pos,
              cudaStream_t s);
/// acc[t] += w[t][i] * y[pos[t][i] - r0] for each pick of t (in pick order) whose sorted row is in [r0, r1).
/// (DS4_LANE_PARITY) moe_combine's sum exact and order-free: acc64 (2^-32 units) += round(w y 2^32) for each pick;
/// moe_x_finish: acc[i] += acc64[i] 2^-32 (one F32 rounding) after the layer's last set
void moe_combine_x(long long* acc, const float* y, const int* pos, const float* w, int T, int k, int r0, int r1,
                   int dim, cudaStream_t s);
void moe_x_finish(float* acc, const long long* acc64, size_t n, cudaStream_t s);
/// (DS4_CHUNK_CPU_MAX) acc[i] += y[i]; with acc64 (DS4_LANE_PARITY's exact sum) acc64[i] += round(y[i] 2^32) instead
void add_rows_into(float* acc, long long* acc64, const float* y, size_t n, cudaStream_t s);
void moe_combine(float* acc, const float* y, const int* pos, const float* w, int T, int k, int r0, int r1, int dim,
                 cudaStream_t s, const int* row_tok = nullptr);
/// rows[t][0] = 1, the rest 0 (the first layer's pre-mix: stream 0).
void init_pre(float* pre, int T, cudaStream_t s);

/// out[t][e] = mean over the hc streams of h[t][s][e] (the DSpark drafter's taps), rows out_stride floats apart.
void hc_mean(const float* h, int T, int hc, int dim, float* out, long long out_stride, cudaStream_t s);
/// out[t][i] = i for i < n, rows `stride` apart (the drafter's block rows as every query's selection).
void iota_rows(int* out, int T, int n, int stride, cudaStream_t s);
/// The DSpark markov head: logits[v] += E[*tok] . H[v] for v < V (E BF16 [V][R], H F16 [V][R]).
void markov_add(float* logits, const uint16_t* E, const uint16_t* H, const int* tok, int V, int R, cudaStream_t s);
/// The markov bias over a head group: a member's rows [v0, v0 + vn) of it added to its share of a logits row (erow:
/// the previous token's E row, BF16, on the device) - markov_add's sums; the share's argmax (the greedy sampler's rule)
/// into a host-mapped slot {value, index, seq}; every member's slot of the step -> the global argmax into *tok and its
/// E row (E host-mapped) into erow.
void markov_share(float* logits, const uint16_t* H, const uint16_t* erow, int vn, int R, cudaStream_t s);
void argmax_share(const float* row, int vn, int v0, unsigned* slot, unsigned seq, cudaStream_t s);
void markov_pick(const unsigned* slots, int nm, unsigned seq, int* tok, const uint16_t* E, uint16_t* erow, int R,
                 cudaStream_t s);
/// (DS4_MARKOV_Q8) markov_add / markov_share with the head as Q8_0 blocks (Hq: rows of R / 32 blocks of 34 bytes,
/// an F16 scale and 32 int8 - ds4_markov_q8.hpp's; R % 32 == 0): half the bytes, the sums off by the quantisation.  A
/// share's rows give markov_add_q8's bits for them.
void markov_add_q8(float* logits, const uint16_t* E, const uint8_t* Hq, const int* tok, int V, int R, cudaStream_t s);
void markov_share_q8(float* logits, const uint8_t* Hq, const uint16_t* erow, int vn, int R, cudaStream_t s);
/// (Wave 4, TLLX_LIVE_mk_dp4a=1) Q8_0-quantized erow + Volta __dp4a path for markov_share_q8(_multi).
void markov_dp4a_set(bool on);
/// (TLLX_LIVE_mk_sample) batched markov_share_q8 over 1..4 conversations at once: each Q8_0 block of Hq read once.
struct MkMultiArgs {
    float* logits[8] = {};
    const uint16_t* erow[8] = {};
    int na = 0;
};
void markov_share_q8_multi(const MkMultiArgs& a, const uint8_t* Hq, int vn, int R, cudaStream_t s);
struct MkTopkSlot;
struct MarkSampleParams;
struct MkDrawBatch;
void draft_topk_batch(const MkDrawBatch& a, int n, const float* logits, int stride, int vn, int v0,
                      MkTopkSlot* slots, int nm, unsigned seq, cudaStream_t s);
void draft_draw_batch(const MkDrawBatch& a, int n, const MkTopkSlot* slots, int nm, unsigned seq,
                      void* lists, int* tok, unsigned* bcast, const uint16_t* E, uint16_t* erow, int R, cudaStream_t s);
/// (TLLX_LIVE_mk_sample) shard top-k selection (exact composite key matching sampler.cu), host-mapped slot + seq.
/// (Wave 9C, #22, TLLX_LIVE_topk_fast=1) optional 16*64-entry uint64_t device scratch enables 16-SM 2-stage top-k.
void topk_share(const float* row, int vn, int v0, int k, MkTopkSlot* slot, unsigned seq, cudaStream_t s,
                uint64_t* scratch = nullptr);
/// (TLLX_LIVE_mk_sample) merge nm shards' top-k slots on the lead GPU, run exact sample_draft epilogue into ql,
/// write *tok, broadcast pick via bcast_slot (4 unsigneds, seq at +2), and load E[pick] into erow.
void markov_sample_pick(const MkTopkSlot* slots, int nm, unsigned seq, const MarkSampleParams& p,
                        void* ql_spec_list, int* tok, unsigned* bcast_slot, const uint16_t* E, uint16_t* erow,
                        int R, cudaStream_t s);
/// (TLLX_LIVE_mk_sample) non-lead member waits on bcast_slot, writes *tok, and loads E[pick] into erow.
void markov_follow(const unsigned* bcast_slot, unsigned seq, int* tok, const uint16_t* E, uint16_t* erow,
                   int R, cudaStream_t s);
/// (Wave 19) Indirect-parameter variants for cached draft_preconf conditional graphs (bit-identical to direct kernels).
void argmax_share_dyn(const float* row, int vn, int v0, unsigned* slot, const unsigned* p_seq, cudaStream_t s);
void markov_pick_dyn(const unsigned* slots, int nm, const unsigned* p_seq, int* tok, const uint16_t* E,
                     uint16_t* erow, int R, cudaStream_t s);
void topk_share_dyn(const float* row, int vn, int v0, int k, MkTopkSlot* slot, const unsigned* p_seq,
                    cudaStream_t s, uint64_t* scratch = nullptr);
void markov_sample_pick_dyn(const MkTopkSlot* slots, int nm, const unsigned* p_seq, const MarkSampleParams* p_mp,
                            void* ql_spec_list, int* tok, unsigned* bcast_slot, const uint16_t* E, uint16_t* erow,
                            int R, cudaStream_t s);
void markov_follow_dyn(const unsigned* bcast_slot, const unsigned* p_seq, int* tok, const uint16_t* E,
                       uint16_t* erow, int R, cudaStream_t s);
/// The DSpark confidence: out[t] = sigmoid(w . [x[t] | E[tok[t]]]) (x rows dim floats, w F32 [dim + R]).
void confidence(const float* x, const uint16_t* E, const int* tok, const float* w, int T, int dim, int R, float* out,
                cudaStream_t s);
/// A request's log-probabilities (GEN logprobs=<k>, ds4_logprobs.hpp): T logit rows (V each) -> out[t], the row's
/// logprob of the token ids[t] and its top k (0 .. kTopLogprobs), over the logits after the penalties (hist: the rows
/// of sample_tokens' penalty windows, h ids each, or nullptr), at temperature 1.  One block a row; only when asked.
void logprob_rows(const float* logits, int V, int T, const int* hist, int h, float repeat, float freq, float present,
                  const int* ids, int k, LogprobRow* out, cudaStream_t s);

/// The pipeline's hand-offs and tensor parallelism, through host-mapped memory (these cards copy peer to peer only
/// through the driver's staging).  xfer_put copies up to 4 segments (any size and alignment: each in 16-byte units
/// where its ends and size are 16-byte multiples, else in 4-byte or single-byte units) device ->
/// host-mapped, then (flag given) sets *flag = seq after a system fence (cnt: a device counter of the stream, 0
/// between uses); xfer_get waits on the device until *flag >= seq, then copies host-mapped -> device.
struct Xfer {
    const void* src[4] = {nullptr, nullptr, nullptr, nullptr};
    void* dst[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t bytes[4] = {0, 0, 0, 0};
    int n = 0;
};
void xfer_put_1(const void* src, size_t sp, void* dst, size_t dp, size_t bytes, int rows,
                unsigned* flag, unsigned seq, unsigned* cnt, cudaStream_t s);
void xfer_get_1(const void* src, size_t sp, void* dst, size_t dp, size_t bytes, int rows,
                const unsigned* flag, unsigned seq, cudaStream_t s);
void xfer_put(const Xfer& x, unsigned* flag, unsigned seq, unsigned* cnt, cudaStream_t s);
// Windows (WDDM, CUDA and HIP alike) holds launches back until the host waits or queries the stream: the work queued on
// `s` submitted now (cudaStreamQuery, which does not wait).  Elsewhere nothing.  DS4_WIN_SUBMIT=0: off (A/B tests)
void win_submit(cudaStream_t s);
void xfer_get(const Xfer& x, const unsigned* flag, unsigned seq, cudaStream_t s);
/// (Wave 9B, TLLX_LIVE_dhand_f16=1) FP16 wire hand-off for DSpark h / x (+ optional F32 pre): halves PCIe-x8 traffic.
void dhand_put_f16(const float* src, uint16_t* dst_h16, int n_f32, const float* pre_src, float* pre_dst, int n_pre,
                   unsigned* flag, unsigned seq, unsigned* cnt, cudaStream_t s);
void dhand_get_f16(const uint16_t* src_h16, float* dst, int n_f32, const float* pre_src, float* pre_dst, int n_pre,
                   const unsigned* flag, unsigned seq, cudaStream_t s);
/// Waits (one thread) until flags[i * stride] >= seq for i < n (a pipelined chunk's readers have taken a buffer);
/// set_flag: *flag = v after a system fence (a reader's acknowledgement).
void wait_flags(const unsigned* flags, int n, int stride, unsigned seq, cudaStream_t s);
void set_flag(unsigned* flag, unsigned v, cudaStream_t s);
/// A tensor-parallel group's all-reduce: host-mapped rows data[member][slot] (stride floats), flags[member][slot]
/// (32 apart).  x (n floats, n % 4 == 0: this member's partial) -> the sum of the nm members' partials in member order,
/// the same bits on every member; seq counts the group's all-reduces (the same on each member), slot = seq % slots.
struct ArGroup {
    float* data = nullptr;
    unsigned* flags = nullptr;
    size_t stride = 0;
    int nm = 1, slots = 4;
    // three members or more: a reduce-scatter + all-gather (each member sums its chunk of every block's range, in
    // member order, then reads the others' sums) - [slots][stride] sums, [2][nm][slots][kArBlocks][8] flags
    float* sums = nullptr;
    unsigned* bflags = nullptr;
    // two members, a chunk's all-reduces (DS4_AR2 1 / 2): ar2_kernel's progress words, [nm][slots][kAr2Blocks][16]
    // (2: FP16 on the wire)
    unsigned* pflags = nullptr;
    int ar2 = 0;
    int sig = 0;   // (ar2_one) the group's first signal word, from cnt + kAr2OneWord on: kAr2OneMaxBlocks a slot
};
constexpr int kArBlocks = 64;
constexpr int kAr2Blocks = 64;
constexpr int kAr2Piece = 8192;   // (float4s a piece: 128 KB of F32 rows, 64 KB on an FP16 wire)
/// (TLLX_LIVE_ar2_one=1 .. 4) ar2_kernel's exchange of a decode window's rows - n / 4 <= kAr2OneMax float4s, FP16 on the
/// wire - by that many blocks of 512 threads (one: one system fence, one flag out and one waited for, where ar2_kernel
/// launches a block a 256 float4s, each with its own), 0: ar2_kernel.  Both members must launch alike: set between
/// windows only.  The same sums; ar2_kernel's flags and sequence, so the two may follow each other.
constexpr int kAr2OneMax = 8192, kAr2OneThreads = 512, kAr2OneMaxBlocks = 4;
/// the counter allreduce / allreduce_post get (cnt): word 0 xfer_put's, from kAr2OneWord on the fused hc_post's signals -
/// each group's slots their own (ArGroup::sig: a chunk's and a window's all-reduce may be under way on two streams)
constexpr int kArCntWords = 64, kAr2OneWord = 8;
void ar2_one_set(int blocks);
/// (Wave 9A, TLLX_LIVE_ar2_backoff=1) Exponential PCIe-x8 nanosleep backoff (100..800 ns) inside ar2 wait_piece.
void ar2_backoff_set(bool on);
/// ar2_one's sums against ar2_kernel's over the group's two GPUs (devs, their idle streams), plain and with hc_post
bool ar2_one_check(const int devs[2], const cudaStream_t s[2], int blocks, std::string& err);
/// *pairs[2i] = pairs[2i + 1] for i < n (pairs: host-mapped or device memory): table entries set in one launch
void tab_set(const unsigned long long* pairs, int n, cudaStream_t s);
/// A group of two with pflags (DS4_AR2): ar2_kernel, the put and the sums in one pipelined launch
/// (DS4_AR_POST) hc_post's arguments for allreduce_post: out[t][k][e] = post[t][k] y[t][e] + sum_j comb[t][j][k] res[t][j][e]
struct HcPost {
    const float* res = nullptr;
    const float* post = nullptr;
    const float* comb = nullptr;
    int dim = 0, hc = 0;
    float* out = nullptr;
};
// Prompt TP2: the two halves of scratch hold the local and the incoming FP16 rows.
#if !defined(MAYA_USE_HIP)
cudaError_t ar2dup_pack(const float* x, uint2* tx, int n4, cudaStream_t s);
cudaError_t ar2dup_sum(float* x, const uint2* tx, const uint2* rx, int q0, int q1, int mi, const HcPost& hp, cudaStream_t s);
#endif
/// allreduce, and where it takes the two members' pipelined kernel (DS4_AR2) hc_post(y = x, hp) in its sums' loop -
/// hc_post_kernel's expression on each summed value, the same bits; false where it did not (the caller runs hc_post)
/// (DS4_LATE_POST) add_part_rows and then hc_post(y = out, hp) in one launch, the same bits; false (nothing launched) where
/// it does not cover the case
bool late_post(float* out, int T, int dim, const float* part, size_t stride, const int* flag, const HcPost& hp,
               cudaStream_t s);
bool allreduce_post(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s,
                    const HcPost& hp);
void allreduce(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s,
               int max_blocks = 0);
#if defined(MAYA_USE_HIP) || defined(DS4_CUDA_PEER_AR)
constexpr int kPeerArBlocks = 64, kPeerArFlagStride = 32;
// The piece ring (DS4_HIP_PEER_AR=piece, and where two full rows do not fit): floats a peer slot holds - 1 MiB - so a
// chunk's row is reduced in pieces of at most this many floats and the pool is 2 MiB a rank whatever the chunk, where
// two full rows are 168 MiB at a 4096-token chunk and 336 MiB at 8192
constexpr int kPeerPiece = 1 << 18;
// Optional diagnostic written only by the first block to set the timeout bit.
struct PeerArFailure {
    unsigned captured = 0, sequence = 0, observed = 0, block = 0, n4 = 0, rank = 0;
    uint64_t elapsed_ticks = 0, timeout_ticks = 0;
};
/// Experimental exact two-rank push/reduce. All payload/flag buffers are fine-grained device memory,
/// and both devices must have peer access enabled. Each rank owns two `stride`-float receive slots
/// (a call reduces at most `stride` floats: a longer row goes in pieces, each its own call)
/// and 2*kPeerArBlocks*kPeerArFlagStride flags; `peer_*` points to the other rank's allocations.
/// Calls on each rank's single stream must have matching shapes/sequence, with no skipped calls.
/// Initialize all flags to first_seq-1. Sequence wraps modulo2^32, with live distances below2^31.
/// Two slots are safe because completing a call requires the peer to have started that call: a rank
/// cannot start call k+2 before the peer has finished reading call k. This is not graph-replay safe
/// with a frozen host sequence. The bounded wait sets sticky *error on timeout; caller MUST check it.
struct PeerAr {
    float* recv = nullptr;
    float* peer_recv = nullptr;
    unsigned* flags = nullptr;
    unsigned* peer_flags = nullptr;
    unsigned* error = nullptr;
    PeerArFailure* failure = nullptr; // optional first-timeout record; read only after stream synchronization
    size_t stride = 0;
    uint64_t timeout_ticks = 0; // HIP wall_clock64 ticks, calibrated with hipDeviceAttributeWallClockRate.
};
bool allreduce_peer(float* x, int n, const PeerAr& a, int mi, unsigned seq, cudaStream_t s);
/// load the transports' kernels on the current device before any of them spins (CUDA lazy loading; HIP: no-op)
void peer_ar_preload();
enum class PeerTransport { host, ar2, peer };
struct PeerCalibration {
    PeerTransport selected = PeerTransport::host;
    bool complete = false, quiescent = true, valid = true;
    int samples = 0;
    double ms[3] = {0, 0, 0}, elapsed_ms = 0;
};
// Startup only, before requests: private input rows/streams, original exact-F32 transport and optional AR2.
// Both ranks' production flags are reset before returning. budget_ms bounds submission/polling;
// driver API calls themselves cannot be interrupted by a userspace deadline.
PeerCalibration calibrate_peer(const int ids[2], const ArGroup& host, const ArGroup* ar2,
                               const PeerAr peer[2], int n, double budget_ms);
#endif

/// A chunk's all-reduce (three members or more) through the copy engines: allreduce's FP16 sums bit for bit (each
/// partial rounded to FP16, each value summed in member order and rounded), the bytes moved by cudaMemcpyAsync where
/// ar_rs16_kernel's loads read host memory a round trip at a time.  scratch: n * 4 + nm * 8 bytes on the device.
/// The pieces allreduce_dma's phases overlap in (aux): a second stream for the copies out and events between them.
constexpr int kArPieces = 4;
struct ArAux {
    cudaStream_t s2 = nullptr;
    cudaEvent_t ev[1 + kArPieces] = {};
};
void allreduce_dma(float* x, int n, const ArGroup& a, int mi, unsigned seq, void* scratch, cudaStream_t s,
                   const ArAux* aux = nullptr);
/// A chunk's all-reduce summed by the host: each member's FP16 partial out on aux's stream (the D2H engine) in
/// kArPieces pieces, the group's HostReducer sums each piece once every member's is in (ar_host_sum: ar_rs16_kernel's
/// arithmetic), each member reads the sums back with the SMs - a member's H2D the row once, where the reduce-scatter
/// read it nearly twice.  The group's lead submits each all-reduce (seq, n) to the reducer as it enqueues it.
void ar_host_sum(const uint16_t* const* rows, int nm, uint16_t* out, size_t i0, size_t i1);
/// pieces an all-reduce is cut in (DS4_AR_HOST_PIECES, 4; at most kArBlocks)
int ar_host_pieces();
class HostReducer {
public:
    /// devs: the members' CUDA devices (each one's partials in host memory on its NUMA node, the sums on the node most
    /// of them are on); max_n: the most values an all-reduce has; threads: the sum's
    HostReducer(const ArGroup& a, const std::vector<int>& devs, size_t max_n, int threads);
    ~HostReducer();
    bool ok() const;
    void submit(unsigned seq, int n);
    uint16_t* row(int m, int slot) const;   // member m's FP16 partials, slot `slot` (host-mapped)
    uint16_t* sum(int slot) const;
    HostReducer(const HostReducer&) = delete;
    HostReducer& operator=(const HostReducer&) = delete;
private:
    struct Impl;
    Impl* p_;
};
void allreduce_host(float* x, int n, const ArGroup& a, const HostReducer& hr, int mi, unsigned seq, void* scratch,
                    cudaStream_t s, const ArAux& aux);

}  // namespace maya::ds4
