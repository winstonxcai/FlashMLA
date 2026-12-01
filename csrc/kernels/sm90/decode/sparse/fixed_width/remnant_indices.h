// Author: Winston Cai.
#pragma once

#include <cstdint>

namespace sm90::decode::sparse::fixed_width {

struct RemnantIndex {
  int slot;
  int64_t rope_position;
};

// Callers use slot >= 0 for both row loads and softmax. Check the two
// independent index-array bounds before touching either array: the final tile
// may extend beyond the allocation, and a live tensor may have a shorter prefix.
template <bool C4>
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr RemnantIndex load_remnant_index(
    const int *physical, const int *logical, int64_t column, int width,
    int length, int64_t num_slots, int64_t frequency_rows) {
  if (column < 0 || column >= width || column >= length) return {-1, 0};
  const int slot = physical[column];
  if (slot < 0 || slot >= num_slots) return {-1, 0};
  if constexpr (C4) {
    const int64_t position = int64_t(logical[column]) * 4;
    if (position < 0 || position >= frequency_rows) return {-1, 0};
    return {slot, position};
  }
  return {slot, 0};
}

}  // namespace sm90::decode::sparse::fixed_width
