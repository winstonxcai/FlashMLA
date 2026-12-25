// Author: Winston Cai.
// Arithmetic and launch geometry shared by the SM90 attention kernel and CPU contract tests.
#pragma once

#include <c10/util/BFloat16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace flashmla::remnant {
constexpr int attention_tile = 64;  // Stock SM90 TOPK_BLOCK_SIZE.
constexpr int max_attention_splits = 32;
constexpr float log2e = 1.4426950408889634f;

C10_HOST_DEVICE inline int64_t tile_count(int64_t length) {
  return length / attention_tile + (length % attention_tile != 0);
}

// The launch depends only on tensor shapes; live query lengths can change under graph replay.
inline int attention_splits(int64_t query_heads, int64_t local_width, int64_t selected_width, int sm_count) {
  if (query_heads == 0 || query_heads >= sm_count) return 1;
  const int64_t tiles = tile_count(local_width) + tile_count(selected_width);
  const int64_t splits = std::min({tiles, sm_count / query_heads, int64_t(max_attention_splits)});
  return static_cast<int>(std::max<int64_t>(1, splits));
}

// Contiguous partitions. The first remainder partitions each own one additional whole tile.
C10_HOST_DEVICE inline int64_t split_begin(int64_t tiles, int split, int splits) {
  const int64_t remainder = tiles % splits;
  return (tiles / splits) * split + (split < remainder ? split : remainder);
}

// V4.1 history slot zero is reserved by the writers. C4 and SWA accept zero.
C10_HOST_DEVICE inline bool valid_slot(int64_t slot, int64_t pages, int64_t page_size, bool v41_history) {
  return slot >= (v41_history ? 1 : 0) && slot / page_size < pages;
}

// An empty tile/split has a maximum of -inf and an exact zero weight, even when all splits are empty.
C10_HOST_DEVICE inline float exponent_weight(float score, float maximum) {
  return score == -INFINITY ? 0.f : exp2f(score - maximum);
}

struct AttentionProbability {
  float normalizer;
  float value_operand;
};

C10_HOST_DEVICE inline AttentionProbability attention_probability(float score, float maximum) {
  const float probability = exponent_weight(score, maximum);
  return {probability, static_cast<float>(c10::BFloat16(probability))};
}
}  // namespace flashmla::remnant
