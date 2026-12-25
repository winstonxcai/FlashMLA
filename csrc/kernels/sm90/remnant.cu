// Author: Winston Cai.
// SM90 persistent cache writers and direct paged attention for DeepSeek V4/V4.1.
#include "api/remnant.h"
#include "remnant_attention.h"

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <limits>
#include <math_constants.h>
#include <optional>
#include <tuple>

namespace {
using at::Tensor;
using OptionalTensor = std::optional<Tensor>;
using bf16 = __nv_bfloat16;
constexpr int dim = 512;
constexpr int words = 8;

__device__ float from_fp8(uint8_t x) {
  __nv_fp8_e4m3 f;
  f.__x = x;
  return static_cast<float>(f);
}

__device__ float rounded_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ float from_fp4(unsigned code) {
  constexpr float magnitudes[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return (code & 8) ? -magnitudes[code & 7] : magnitudes[code & 7];
}

__device__ uint8_t to_fp4(float scaled) {
  if (isnan(scaled)) return 0;
  const float a = fminf(fabsf(scaled), 6.f);
  const int mag =
      (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
  return mag | ((__float_as_uint(scaled) >> 28) & 8);
}

// Each coordinate has a unique key. Sorting keys determines membership only;
// the bitmap and compact payload always use ascending logical coordinate order.
__device__ bool selected(uint64_t key, int n, uint64_t* sort) {
  int d = threadIdx.x;
  sort[d] = key;
  __syncthreads();
  for (int span = 2; span <= dim; span *= 2) {
    for (int step = span / 2; step > 0; step /= 2) {
      const int peer = d ^ step;
      if (peer > d) {
        const uint64_t a = sort[d], b = sort[peer];
        if ((a > b) == ((d & span) == 0)) {
          sort[d] = b;
          sort[peer] = a;
        }
      }
      __syncthreads();
    }
  }
  return key >= sort[dim - n];
}

// Warps write 32-bit bitmap halves, eliminating contended global atomics.
// idx[d] is the number of earlier retained coordinates in this row.
__device__ int compact_rank(bool keep, uint32_t* halves, uint64_t* bitmap) {
  const int d = threadIdx.x, warp = d / 32;
  const unsigned bits = __ballot_sync(0xffffffff, keep);
  if ((d & 31) == 0) halves[warp] = __brev(bits);
  __syncthreads();
  if (d < words) bitmap[d] = (uint64_t(halves[2 * d]) << 32) | halves[2 * d + 1];
  int rank = __popc(bits & ((1u << (d & 31)) - 1u));
  for (int i = 0; i < warp; ++i)
    rank += __popc(halves[i]);
  return rank;
}

// ceil(log2(max(amax, 1e-4) / 448)), including exact powers of two without fast-math error.
__device__ int fp8_exponent(float amax) {
  int exp;
  const float mantissa = frexpf(__fdiv_rn(fmaxf(amax, 1.e-4f), 448.f), &exp);
  return exp - (mantissa == .5f);
}

template <typename Id>
__global__ void store_c4_kernel(
    const float* latent,
    const float* weight,
    float eps,
    const int* plan,
    const Id* locations,
    int64_t nloc,
    bool decode,
    uint8_t* values,
    uint64_t* bitmap,
    uint8_t* scales,
    int64_t slots,
    int n) {
  const int64_t row = blockIdx.x;
  const int seq = plan[row * 4];
  const int64_t ragged = decode ? row : (plan[row * 4 + 1] & 0xffff);
  if (seq < 0 || (decode && (seq & 3)) || ragged >= nloc) return;
  const int64_t slot = locations[ragged];
  if (slot < 0 || slot >= slots) return;
  const int d = threadIdx.x;
  const float raw = latent[row * dim + d];
  // C4 drops the lowest coordinate first on equal magnitudes.
  const uint64_t key = (uint64_t(__float_as_uint(fabsf(raw))) << 9) | d;
  __shared__ uint64_t sort[dim];
  __shared__ uint32_t halves[16];
  __shared__ float scratch[dim];
  const bool keep = selected(key, n, sort);
  const int rank = compact_rank(keep, halves, bitmap + slot * words);
  const float x = keep ? raw : 0.f;
  scratch[d] = x;
  __syncthreads();
  // Native rounds odd^2 before fusing the partner's square.
  float pair = 0;
  if (d < 256) {
    const float odd = scratch[2 * d + 1], even = scratch[2 * d];
    pair = __fmaf_rn(even, even, __fmul_rn(odd, odd));
  }
  __syncthreads();
  // The original eight-warp reduction sums each contiguous group of 32
  // pair products first, then reduces the eight warp totals.
  if (d < 256) {
    for (int offset = 16; offset; offset /= 2)
      pair += __shfl_down_sync(0xffffffff, pair, offset);
    if ((d & 31) == 0) scratch[d / 32] = pair;
  }
  __syncthreads();
  if (d < 32) {
    float total = d < 8 ? scratch[d] : 0.f;
    for (int offset = 4; offset; offset /= 2)
      total += __shfl_down_sync(0xffffffff, total, offset);
    if (d == 0) scratch[0] = total;
  }
  __syncthreads();
  const float inv_rms = rsqrtf(__fadd_rn(scratch[0] / dim, eps));
  const float norm = rounded_bf16((x * inv_rms) * weight[d]);
  __syncthreads();
  scratch[d] = fabsf(norm);
  __syncthreads();
  for (int step = 32; step > 0; step /= 2) {
    if ((d & 63) < step) scratch[d] = fmaxf(scratch[d], scratch[d + step]);
    __syncthreads();
  }
  const int exp = fp8_exponent(scratch[d & ~63]);
  if (!(d & 63)) scales[slot * words + d / 64] = static_cast<uint8_t>(exp + 127);
  if (keep) values[slot * n + rank] = __nv_fp8_e4m3(ldexpf(norm, -exp)).__x;
}

template <typename Id>
__global__ void store_fp4_kernel(
    const bf16* x,
    int64_t xs,
    const Id* loc,
    uint8_t* pages,
    int page_size,
    int64_t page_stride,
    int64_t slots,
    int n,
    const float* freqs) {
  const int64_t r = blockIdx.x, slot = loc[r];
  if (slot <= 0 || slot >= slots) return;  // physical slot zero is padding
  const int d = threadIdx.x;
  float v = __bfloat162float(x[r * xs + d]);
  if (d >= 448 && freqs) {
    const int pair = d & ~1;
    const float re = __bfloat162float(x[r * xs + pair]);
    const float im = __bfloat162float(x[r * xs + pair + 1]);
    const float* f = freqs + r * 64 + pair - 448;
    // Upstream FP4 writer disables contraction for this pre-store rotation.
    v = rounded_bf16(
        (d & 1) ? __fadd_rn(__fmul_rn(re, f[1]), __fmul_rn(im, f[0]))
                : __fsub_rn(__fmul_rn(re, f[0]), __fmul_rn(im, f[1])));
  }
  float amax = fabsf(v);
  const unsigned nan_lanes = __ballot_sync(0xffffffff, isnan(v));
  for (int step = 8; step > 0; step /= 2)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, step, 16));
  // Only NaN poisons a group. Infinite magnitudes saturate the E4M3 scale.
  const bool has_nan = nan_lanes & (0xffffu << (d & 16));
  const float s = has_nan ? CUDART_NAN_F : fminf(448.f, fmaxf(1.f / 512.f, __fdiv_rn(amax, 6.f)));
  const uint8_t scale = __nv_fp8_e4m3(s).__x;
  const float real_scale = from_fp8(scale);
  const uint8_t code = to_fp4(__fdiv_rn(v, real_scale));
  float mag = fabsf(from_fp4(code) * real_scale);
  if (isnan(mag)) mag = CUDART_INF_F;
  const uint64_t key = (uint64_t(__float_as_uint(mag)) << 9) | (511 - d);
  __shared__ uint64_t sort[dim];
  __shared__ uint32_t halves[16];
  __shared__ uint8_t codes[dim];
  const bool keep = selected(key, n, sort);
  const int data_bytes = n / 2 + 64;
  uint8_t* page = pages + (slot / page_size) * page_stride;
  uint8_t* data = page + (slot % page_size) * data_bytes;
  const int rank = compact_rank(keep, halves, reinterpret_cast<uint64_t*>(data + n / 2));
  if (keep) codes[rank] = code;
  __syncthreads();
  if (d < n / 2) data[d] = codes[2 * d] | (codes[2 * d + 1] << 4);
  if (!(d & 15)) page[int64_t(page_size) * data_bytes + (slot % page_size) * 32 + d / 16] = scale;
}

// Rows arrive finished: the native producer has already rotated and FP4-rounded them. This keeps the
// n largest magnitudes, lower coordinate first on ties, with the scales of the native V4 FP8 store.
template <typename Id>
__global__ void store_fp8_kernel(
    const bf16* x,
    int64_t xs,
    const Id* loc,
    uint8_t* pages,
    int page_size,
    int64_t page_stride,
    int64_t slots,
    int n) {
  const int64_t r = blockIdx.x, slot = loc[r];
  if (slot <= 0 || slot >= slots) return;  // physical slot zero is padding
  const int d = threadIdx.x, warp = d / 32;
  const float v = __bfloat162float(x[r * xs + d]);
  const uint64_t key = (uint64_t(__float_as_uint(fabsf(v))) << 9) | (511 - d);
  __shared__ uint64_t sort[dim];
  __shared__ uint32_t halves[16];
  __shared__ float maxima[16];
  const bool keep = selected(key, n, sort);
  const int data_bytes = n + 64;
  uint8_t* page = pages + (slot / page_size) * page_stride;
  uint8_t* data = page + (slot % page_size) * data_bytes;
  const int rank = compact_rank(keep, halves, reinterpret_cast<uint64_t*>(data + n));
  float amax = fabsf(v);
  for (int step = 16; step > 0; step /= 2)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, step));
  if (!(d & 31)) maxima[warp] = amax;
  __syncthreads();
  // One scale covers 64 coordinates, which is two warps.
  const int exp = fp8_exponent(fmaxf(maxima[warp & ~1], maxima[warp | 1]));
  if (keep) data[rank] = __nv_fp8_e4m3(ldexpf(v, -exp)).__x;
  if (!(d & 63))
    page[int64_t(page_size) * data_bytes + (slot % page_size) * words + d / 64] = static_cast<uint8_t>(exp + 127);
}

struct Region {
  const uint8_t* data;
  int64_t pages, page_size, page_stride;
};

struct Indices {
  const int* ids;
  const int* lengths;
  int64_t width, batch_stride, query_stride, length_batch_stride, length_query_stride;
  __device__ const int* row(int64_t b, int64_t s) const {
    return ids + b * batch_stride + s * query_stride;
  }
  __device__ int64_t length(int64_t b, int64_t s) const {
    if (!lengths) return width;
    int64_t requested = lengths[b * length_batch_stride + s * length_query_stride];
    return requested < 0 ? 0 : (requested < width ? requested : width);
  }
};

struct Attention {
  const bf16* q;
  int64_t queries, heads, batch_stride, query_stride, head_stride;
  Region swa, extra;
  Indices local, selected, raw;
  const uint64_t* bitmap;
  const uint8_t* scales;
  const float* freqs;
  int64_t frequency_rows;
  const float* sink;
  float scale_log2e;
  int keep;
  bf16* out;
  float* lse;
  int splits;
  float* partials;  // Optional FP32 [query_head,split,512 numerator values + maximum + sum].
};

__device__ float read_swa(const uint8_t* page, int64_t size, int64_t row, int d) {
  const uint8_t* data = page + row * 576;
  if (d >= 448) {
    // Load separately to support odd byte offsets in caller-owned SWA views.
    const int address = 448 + (d - 448) * 2;
    const unsigned bits = unsigned(data[address]) | (unsigned(data[address + 1]) << 8);
    return __uint_as_float(bits << 16);
  }
  const auto scale = page[size * 576 + row * 8 + d / 64];
  return rounded_bf16(ldexpf(from_fp8(data[d]), int(scale) - 127));
}

namespace attention_math = flashmla::remnant;

constexpr int attention_warps = 16;
constexpr int rows_per_warp = attention_math::attention_tile / attention_warps;

// C4 keeps separate planes and rotates on read. V4.1 rows are finished and share one paged buffer.
enum class RowFormat { C4, V41_FP4, V41_FP8 };

template <RowFormat F>
__device__ __forceinline__ float load_attention_row(
    const Attention& p, int64_t b, int64_t s, bool local, int64_t i, int64_t length,
    const float (&query)[16], float (&kv)[16]) {
  constexpr bool C4 = F == RowFormat::C4, fp4 = F == RowFormat::V41_FP4;
  if (i >= length) return -CUDART_INF_F;
  const int lane = threadIdx.x & 31;
  const int64_t slot = local ? p.local.row(b, s)[i] : p.selected.row(b, s)[i];
  const Region& region = local ? p.swa : p.extra;
  if (!attention_math::valid_slot(slot, region.pages, region.page_size, !C4 && !local)) return -CUDART_INF_F;
  int64_t position = 0;
  if (C4 && !local) {
    position = int64_t(p.raw.row(b, s)[i]) * 4;
    if (position < 0 || position >= p.frequency_rows) return -CUDART_INF_F;
  }
  const int64_t row = slot % region.page_size;
  const uint8_t* page = region.data + (slot / region.page_size) * region.page_stride;
  const uint8_t* data = nullptr;
  const uint8_t* scales = nullptr;
  const uint64_t* bitmap = nullptr;
  unsigned long long word = 0;
  int prefix = 0;
  if (!local) {
    if constexpr (C4) {
      data = page + row * p.keep;
      scales = p.scales + slot * 8;
      bitmap = p.bitmap + slot * 8;
    } else {
      const int value_bytes = fp4 ? p.keep / 2 : p.keep, data_bytes = value_bytes + 64;
      data = page + row * data_bytes;
      scales = page + region.page_size * data_bytes + row * (fp4 ? 32 : 8);
      bitmap = reinterpret_cast<const uint64_t*>(data + value_bytes);
    }
    if (lane < 8) word = bitmap[lane];
    const int count = __popcll(word);
    prefix = count;
#pragma unroll
    for (int delta = 1; delta < 8; delta *= 2) {
      const int previous = __shfl_up_sync(0xffffffff, prefix, delta);
      if (lane >= delta) prefix += previous;
    }
    prefix -= count;
  }
  float partial = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int d = j * 32 + lane;
    float v;
    if (local) {
      v = read_swa(page, region.page_size, row, d);
    } else {
      const unsigned long long bits = __shfl_sync(0xffffffff, word, j / 2);
      const int base = __shfl_sync(0xffffffff, prefix, j / 2);
      const int bit = 63 - d % 64;
      const bool keep = (bits >> bit) & 1;
      const int rank = base + (bit == 63 ? 0 : __popcll(bits >> (bit + 1)));
      v = 0.f;
      if (keep && rank < p.keep) {
        if constexpr (fp4) {
          const unsigned code = (data[rank / 2] >> (4 * (rank & 1))) & 15;
          v = rounded_bf16(from_fp4(code) * from_fp8(scales[d / 16]));
        } else {
          v = rounded_bf16(ldexpf(from_fp8(data[rank]), int(scales[d / 64]) - 127));
        }
      }
      if constexpr (C4) {
        if (j >= 14) {
          const float partner = __shfl_xor_sync(0xffffffff, v, 1);
          const float* f = p.freqs + position * 64 + ((d - 448) & ~1);
          v = rounded_bf16((d & 1) ? fmaf(partner, f[1], v * f[0]) : fmaf(v, f[0], -partner * f[1]));
        }
      }
    }
    kv[j] = v;
    partial = fmaf(query[j], v, partial);
  }
#pragma unroll
  for (int delta = 16; delta; delta /= 2)
    partial += __shfl_down_sync(0xffffffff, partial, delta);
  return __shfl_sync(0xffffffff, partial, 0) * p.scale_log2e;
}

// Finish a whole query after merging all unnormalized FP32 contributions. The sink is used only for output.
__device__ float finish_attention(const Attention& p, int64_t qh, float maximum, float sum) {
  const int64_t h = qh % p.heads;
  const int64_t s = qh / p.heads % p.queries;
  const int64_t b = qh / (p.heads * p.queries);
  const float lse = sum ? maximum / attention_math::log2e + logf(sum) : CUDART_INF_F;
  p.lse[(b * p.heads + h) * p.queries + s] = lse;
  if (!sum) return 0.f;
  const float sink_weight = p.sink ? exp2f(p.sink[h] * attention_math::log2e - maximum) : 0.f;
  return 1.f / (sum + sink_weight);
}

template <RowFormat F>
__global__ __launch_bounds__(attention_warps * 32) void attention_kernel(Attention p) {
  const int64_t qh = blockIdx.x;
  const int split = blockIdx.y;
  const int64_t h = qh % p.heads, s = qh / p.heads % p.queries;
  const int64_t b = qh / (p.heads * p.queries);
  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  const bf16* qrow = p.q + b * p.batch_stride + s * p.query_stride + h * p.head_stride;
  float query[16], accum[16] = {};
#pragma unroll
  for (int j = 0; j < 16; ++j)
    query[j] = __bfloat162float(qrow[j * 32 + lane]);

  const int64_t local_len = p.local.length(b, s), selected_len = p.selected.length(b, s);
  // Start history on a fresh tile, as stock FlashMLA does after its last SWA tile.
  const int64_t local_tiles = attention_math::tile_count(local_len);
  const int64_t tiles = local_tiles + attention_math::tile_count(selected_len);
  const int64_t begin = attention_math::split_begin(tiles, split, p.splits);
  const int64_t end = attention_math::split_begin(tiles, split + 1, p.splits);
  __shared__ float scores[attention_math::attention_tile], operands[attention_math::attention_tile];
  __shared__ float old_weight, inverse;
  // Warp zero carries the partition maximum and denominator across tiles.
  float maximum = -1.e30f, sum = 0.f;  // Same finite initial maximum as stock SM90.
  for (int64_t tile = begin; tile < end; ++tile) {
    const bool local = tile < local_tiles;
    const int64_t first = (local ? tile : tile - local_tiles) * attention_math::attention_tile;
    float kv[rows_per_warp][16];
#pragma unroll
    for (int k = 0; k < rows_per_warp; ++k) {
      const int row = k * attention_warps + warp;
      const float score = load_attention_row<F>(
          p, b, s, local, first + row, local ? local_len : selected_len, query, kv[k]);
      if (lane == 0) scores[row] = score;
    }
    __syncthreads();
    if (warp == 0) {
      float next = fmaxf(scores[lane], scores[lane + 32]);
      for (int delta = 16; delta > 0; delta /= 2)
        next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, delta));
      next = fmaxf(maximum, next);
      const float rescale = attention_math::exponent_weight(maximum, next);
      const auto a = attention_math::attention_probability(scores[lane], next);
      const auto b_weight = attention_math::attention_probability(scores[lane + 32], next);
      operands[lane] = a.value_operand;
      operands[lane + 32] = b_weight.value_operand;
      float tile_sum = a.normalizer + b_weight.normalizer;
      for (int delta = 16; delta > 0; delta /= 2)
        tile_sum += __shfl_down_sync(0xffffffff, tile_sum, delta);
      if (lane == 0) {
        sum = fmaf(sum, rescale, tile_sum);
        old_weight = rescale;
      }
      maximum = next;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; ++j)
      accum[j] *= old_weight;
#pragma unroll
    for (int k = 0; k < rows_per_warp; ++k) {
      const float operand = operands[k * attention_warps + warp];
      // Invalid rows have zero weight and load no KV bytes.
      if (operand != 0.f) {
#pragma unroll
        for (int j = 0; j < 16; ++j)
          accum[j] = fmaf(kv[k][j], operand, accum[j]);
      }
    }
    __syncthreads();
  }
  __shared__ float warp_numerators[attention_warps][dim];
#pragma unroll
  for (int j = 0; j < 16; ++j)
    warp_numerators[warp][j * 32 + lane] = accum[j];
  float* partial = p.partials ? p.partials + (qh * p.splits + split) * (dim + 2) : nullptr;
  if (threadIdx.x == 0) {
    if (partial) {
      partial[dim] = sum ? maximum : -CUDART_INF_F;
      partial[dim + 1] = sum;
    } else {
      inverse = finish_attention(p, qh, maximum, sum);
    }
  }
  __syncthreads();
  const int d = threadIdx.x;
  static_assert(attention_warps * 32 == dim);
  float numerator = 0.f;
#pragma unroll
  for (int w = 0; w < attention_warps; ++w)
    numerator += warp_numerators[w][d];
  if (partial)
    partial[d] = numerator;
  else
    p.out[qh * dim + d] = __float2bfloat16_rn(numerator * inverse);
}

__global__ void attention_combine_kernel(Attention p) {
  const int64_t qh = blockIdx.x;
  const float* partials = p.partials + qh * p.splits * (dim + 2);
  __shared__ float weights[attention_math::max_attention_splits], inverse;
  if (threadIdx.x < 32) {
    const int split = threadIdx.x;
    const float* partial = split < p.splits ? partials + split * (dim + 2) : nullptr;
    const float m = partial ? partial[dim] : -CUDART_INF_F;
    float maximum = m;
    for (int delta = 16; delta > 0; delta /= 2)
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
    const float w = attention_math::exponent_weight(m, maximum);
    if (partial) weights[split] = w;
    float sum = partial ? w * partial[dim + 1] : 0.f;
    for (int delta = 16; delta > 0; delta /= 2)
      sum += __shfl_down_sync(0xffffffff, sum, delta);
    if (split == 0) inverse = finish_attention(p, qh, maximum, sum);
  }
  __syncthreads();
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float result = 0.f;
    for (int split = 0; split < p.splits; ++split)
      result = fmaf(weights[split], partials[split * (dim + 2) + d], result);
    p.out[qh * dim + d] = __float2bfloat16_rn(result * inverse);
  }
}

void check_count(int64_t n) {
  TORCH_CHECK(n >= 64 && n <= 448 && n % 64 == 0, "Remnant keep count must be 64 through 448 in steps of 64, got ", n);
}

void check_device(const Tensor& primary, const Tensor& other, const char* name) {
  TORCH_CHECK(other.device() == primary.device(), name, " must reside on ", primary.device());
}

void check_sm90(const Tensor& tensor) {
  TORCH_CHECK(tensor.is_cuda(), "Remnant FlashMLA requires CUDA");
  const auto* properties = at::cuda::getDeviceProperties(tensor.get_device());
  TORCH_CHECK(properties->major == 9 && properties->minor == 0, "Remnant FlashMLA requires SM90");
}

void check_locations(const Tensor& primary, const Tensor& loc) {
  check_device(primary, loc, "cache locations");
  TORCH_CHECK(
      loc.dim() == 1 && loc.is_contiguous() && (loc.scalar_type() == at::kInt || loc.scalar_type() == at::kLong),
      "cache locations must be a contiguous int32/int64 vector");
}

void check_grid(int64_t blocks) {
  TORCH_CHECK(blocks <= std::numeric_limits<int>::max(), "Remnant launch exceeds grid.x limit");
}

void check_c4_planes(
    const Tensor& primary, const Tensor& values, const Tensor& bitmap, const Tensor& scales, int64_t n) {
  check_device(primary, values, "C4 values");
  check_device(primary, bitmap, "C4 bitmap");
  check_device(primary, scales, "C4 scales");
  TORCH_CHECK(
      values.dim() == 3 && values.size(1) > 0 && values.size(2) == n && values.scalar_type() == at::kByte &&
          values.is_contiguous(),
      "C4 values must be contiguous uint8 [pages,page_size,keep_count]");
  const int64_t plane_shape[] = {values.size(0), values.size(1), words};
  TORCH_CHECK(
      bitmap.sizes().equals(plane_shape) && bitmap.scalar_type() == at::kUInt64 && bitmap.is_contiguous(),
      "C4 bitmaps must be contiguous uint64 [pages,page_size,8]");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(bitmap.data_ptr()) % alignof(uint64_t) == 0,
      "C4 bitmap storage must be aligned for uint64 loads and stores");
  TORCH_CHECK(
      scales.sizes().equals(plane_shape) && scales.scalar_type() == at::kByte && scales.is_contiguous(),
      "C4 scales must be contiguous uint8 [pages,page_size,8]");
}

void store_c4(
    const Tensor& latent,
    const Tensor& weight,
    double eps,
    const Tensor& plan,
    const Tensor& loc,
    bool decode,
    const Tensor& values,
    const Tensor& bitmap,
    const Tensor& scales) {
  check_sm90(latent);
  const c10::cuda::CUDAGuard guard(latent.device());
  check_device(latent, weight, "norm weights");
  check_device(latent, plan, "compressor plan");
  check_locations(latent, loc);
  TORCH_CHECK(
      latent.dim() == 2 && latent.size(1) == dim && latent.scalar_type() == at::kFloat && latent.is_contiguous(),
      "C4 latents must be contiguous float32 [rows,512]");
  TORCH_CHECK(
      weight.numel() == dim && weight.scalar_type() == at::kFloat && weight.is_contiguous(),
      "C4 norm weights must contain 512 contiguous float32 values");
  TORCH_CHECK(std::isfinite(eps) && eps > 0, "C4 RMSNorm epsilon must be positive and finite");
  flashmla::remnant::check_c4_destination_count(latent, loc, decode);
  const int64_t rows = latent.size(0);
  TORCH_CHECK(
      plan.scalar_type() == at::kInt && plan.is_contiguous() && plan.numel() == rows * 4,
      "C4 compressor plan must contain four contiguous int32 words per row");
  TORCH_CHECK(values.dim() == 3, "C4 values must have three dimensions");
  const int64_t n = values.size(2);
  check_count(n);
  check_c4_planes(latent, values, bitmap, scales, n);
  check_grid(rows);
  if (rows == 0) return;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t slots = values.numel() / n;
  AT_DISPATCH_INDEX_TYPES(loc.scalar_type(), "flashmla_remnant_store_c4", [&] {
    store_c4_kernel<<<rows, dim, 0, stream>>>(
        latent.data_ptr<float>(),
        weight.data_ptr<float>(),
        float(eps),
        plan.data_ptr<int>(),
        loc.data_ptr<index_t>(),
        loc.numel(),
        decode,
        values.data_ptr<uint8_t>(),
        bitmap.data_ptr<uint64_t>(),
        scales.data_ptr<uint8_t>(),
        slots,
        int(n));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void check_row_store(
    const Tensor& x, const Tensor& loc, const Tensor& cache, int64_t page_size, int64_t row_bytes) {
  check_locations(x, loc);
  check_device(x, cache, "V4.1 pages");
  TORCH_CHECK(
      x.dim() == 2 && x.size(1) == dim && x.scalar_type() == at::kBFloat16 && x.stride(1) == 1 &&
          x.size(0) == loc.numel(),
      "V4.1 input must be BF16 [locations,512] with contiguous coordinates");
  TORCH_CHECK(
      page_size > 0 && page_size <= std::numeric_limits<int>::max() && cache.dim() == 2 &&
          cache.scalar_type() == at::kByte && cache.stride(1) == 1 && cache.size(1) >= page_size * row_bytes &&
          cache.stride(0) >= cache.size(1) && cache.stride(0) % 8 == 0 &&
          reinterpret_cast<uintptr_t>(cache.data_ptr()) % 8 == 0,
      "V4.1 storage must contain aligned padded uint8 pages");
  check_grid(x.size(0));
}

void store_fp4(
    const Tensor& x,
    const Tensor& loc,
    const Tensor& cache,
    int64_t page_size,
    int64_t n,
    const OptionalTensor& freqs) {
  check_sm90(x);
  const c10::cuda::CUDAGuard guard(x.device());
  check_count(n);
  check_row_store(x, loc, cache, page_size, n / 2 + 96);
  if (freqs) {
    check_device(x, *freqs, "FP4 RoPE frequencies");
    TORCH_CHECK(
        freqs->scalar_type() == at::kFloat && freqs->is_contiguous() && freqs->numel() == x.size(0) * 64,
        "FP4 RoPE requires 32 float32 pairs per row");
  }
  if (!x.size(0)) return;
  const auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_INDEX_TYPES(loc.scalar_type(), "flashmla_remnant_store_fp4", [&] {
    store_fp4_kernel<<<x.size(0), dim, 0, stream>>>(
        reinterpret_cast<const bf16*>(x.data_ptr()),
        x.stride(0),
        loc.data_ptr<index_t>(),
        cache.data_ptr<uint8_t>(),
        int(page_size),
        cache.stride(0),
        cache.size(0) * page_size,
        int(n),
        freqs ? freqs->data_ptr<float>() : nullptr);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void store_fp8(const Tensor& x, const Tensor& loc, const Tensor& cache, int64_t page_size, int64_t n) {
  check_sm90(x);
  const c10::cuda::CUDAGuard guard(x.device());
  check_count(n);
  check_row_store(x, loc, cache, page_size, n + 72);
  if (!x.size(0)) return;
  const auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_INDEX_TYPES(loc.scalar_type(), "flashmla_remnant_store_fp8", [&] {
    store_fp8_kernel<<<x.size(0), dim, 0, stream>>>(
        reinterpret_cast<const bf16*>(x.data_ptr()),
        x.stride(0),
        loc.data_ptr<index_t>(),
        cache.data_ptr<uint8_t>(),
        int(page_size),
        cache.stride(0),
        cache.size(0) * page_size,
        int(n));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

Indices indices(const Tensor& q, const Tensor& ids, const OptionalTensor& lengths) {
  check_device(q, ids, "sparse indices");
  TORCH_CHECK(
      ids.dim() == 3 && ids.size(0) == q.size(0) && ids.size(1) == q.size(1) && ids.stride(2) == 1 &&
          ids.scalar_type() == at::kInt,
      "sparse indices must be int32 [batch,queries,width] with contiguous coordinates");
  Indices result{ids.data_ptr<int>(), nullptr, ids.size(2), ids.stride(0), ids.stride(1), 0, 0};
  if (lengths) {
    check_device(q, *lengths, "sparse lengths");
    TORCH_CHECK(
        lengths->scalar_type() == at::kInt && (lengths->dim() == 1 || lengths->dim() == 2) &&
            lengths->size(0) == q.size(0) && (lengths->dim() == 1 || lengths->size(1) == q.size(1)),
        "sparse lengths must be int32 [batch] or [batch,queries]");
    result.lengths = lengths->data_ptr<int>();
    result.length_batch_stride = lengths->stride(0);
    result.length_query_stride = lengths->dim() == 2 ? lengths->stride(1) : 0;
  }
  return result;
}

Region byte_region(const Tensor& q, const Tensor& x, int64_t row_bytes) {
  check_device(q, x, "cache pages");
  TORCH_CHECK(
      x.dim() == 4 && x.size(1) > 0 && x.size(2) == 1 && x.size(3) == row_bytes && x.element_size() == 1 &&
          x.stride(3) == 1 && x.stride(1) == row_bytes && x.stride(0) >= x.size(1) * row_bytes,
      "cache must have shape [pages,page_size,1,",
      row_bytes,
      "] and unit byte stride");
  return {static_cast<const uint8_t*>(x.data_ptr()), x.size(0), x.size(1), x.stride(0)};
}

std::tuple<Tensor, Tensor> attention(
    const Tensor& q,
    const Tensor& swa,
    const Tensor& swa_ids,
    const OptionalTensor& swa_lengths,
    const Tensor& extra_ids,
    const OptionalTensor& extra_lengths,
    const Tensor& extra,
    const OptionalTensor& bitmap,
    const OptionalTensor& scales,
    const OptionalTensor& raw,
    const OptionalTensor& freqs,
    const OptionalTensor& sink,
    double scale,
    int64_t n) {
  check_sm90(q);
  const c10::cuda::CUDAGuard guard(q.device());
  check_count(n);
  flashmla::remnant::check_query(q);
  TORCH_CHECK(std::isfinite(scale), "attention scale must be finite");
  Attention p{};
  p.q = reinterpret_cast<const bf16*>(q.data_ptr());
  p.queries = q.size(1);
  p.heads = q.size(2);
  p.batch_stride = q.stride(0);
  p.query_stride = q.stride(1);
  p.head_stride = q.stride(2);
  p.swa = byte_region(q, swa, 584);
  p.local = indices(q, swa_ids, swa_lengths);
  p.selected = indices(q, extra_ids, extra_lengths);
  p.scale_log2e = float(scale) * attention_math::log2e;
  p.keep = int(n);
  const bool c4 = bitmap.has_value();
  // The two V4.1 row widths never coincide for the same keep count.
  const bool fp8_rows = !c4 && extra.dim() == 4 && extra.size(3) == n + 72;
  TORCH_CHECK(
      c4 == scales.has_value() && c4 == raw.has_value() && c4 == freqs.has_value(),
      "C4 attention requires bitmap, scales, raw indices and RoPE frequencies together");
  if (c4) {
    check_c4_planes(q, extra, *bitmap, *scales, n);
    p.extra = {extra.data_ptr<uint8_t>(), extra.size(0), extra.size(1), extra.stride(0)};
    p.bitmap = bitmap->data_ptr<uint64_t>();
    p.scales = scales->data_ptr<uint8_t>();
    p.raw = indices(q, *raw, std::nullopt);
    TORCH_CHECK(raw->sizes() == extra_ids.sizes(), "raw and physical C4 indices must share geometry");
    check_device(q, *freqs, "C4 RoPE frequencies");
    TORCH_CHECK(
        freqs->scalar_type() == at::kFloat && freqs->is_contiguous() && freqs->numel() % 64 == 0,
        "C4 RoPE requires 32 contiguous float32 pairs per position");
    p.freqs = freqs->data_ptr<float>();
    p.frequency_rows = freqs->numel() / 64;
  } else {
    p.extra = byte_region(q, extra, fp8_rows ? n + 72 : n / 2 + 96);
    TORCH_CHECK(
        p.extra.page_stride % 8 == 0 && reinterpret_cast<uintptr_t>(p.extra.data) % 8 == 0,
        "V4.1 pages must be uint64-aligned");
  }
  if (sink) {
    check_device(q, *sink, "attention sink");
    TORCH_CHECK(
        sink->dim() == 1 && sink->numel() == p.heads && sink->scalar_type() == at::kFloat && sink->is_contiguous(),
        "attention sink must be a contiguous float32 vector per head");
    p.sink = sink->data_ptr<float>();
  }
  auto [out, lse] = flashmla::remnant::attention_outputs(q);
  p.out = reinterpret_cast<bf16*>(out.data_ptr());
  p.lse = lse.data_ptr<float>();
  const int64_t blocks = q.numel() / dim;
  check_grid(blocks);
  if (blocks) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int sm_count = at::cuda::getDeviceProperties(q.get_device())->multiProcessorCount;
    p.splits = attention_math::attention_splits(blocks, p.local.width, p.selected.width, sm_count);
    Tensor partials;
    if (p.splits > 1) {
      // Only underfilled launches split. At most one FP32 partial row per SM is allocated.
      partials = at::empty({blocks, p.splits, dim + 2}, q.options().dtype(at::kFloat));
      p.partials = partials.data_ptr<float>();
    }
    const dim3 grid(static_cast<unsigned>(blocks), p.splits);
    if (c4)
      attention_kernel<RowFormat::C4><<<grid, attention_warps * 32, 0, stream>>>(p);
    else if (fp8_rows)
      attention_kernel<RowFormat::V41_FP8><<<grid, attention_warps * 32, 0, stream>>>(p);
    else
      attention_kernel<RowFormat::V41_FP4><<<grid, attention_warps * 32, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (p.splits > 1) {
      attention_combine_kernel<<<blocks, 256, 0, stream>>>(p);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
  return {out, lse};
}
}  // namespace

TORCH_LIBRARY_IMPL(FLASHMLA_REMNANT_NAMESPACE, CUDA, m) {
  m.impl("remnant_store_c4", TORCH_FN(store_c4));
  m.impl("remnant_store_fp4", TORCH_FN(store_fp4));
  m.impl("remnant_store_fp8", TORCH_FN(store_fp8));
  m.impl("remnant_attention", TORCH_FN(attention));
}
