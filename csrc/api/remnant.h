// Author: Winston Cai.
#pragma once

#include <ATen/ops/empty.h>
#include <tuple>

// The standalone and SGLang extensions can coexist in one process. Each
// registers in its own package's namespace, including its Meta kernels.
#ifdef FLASH_MLA_LIBTORCH_ONLY
#define FLASHMLA_REMNANT_NAMESPACE sgl_kernel
#else
#define FLASHMLA_REMNANT_NAMESPACE flash_mla
#endif

namespace flashmla::remnant {

inline void check_c4_destination_count(const at::Tensor& latent, const at::Tensor& locations, bool decode) {
  const auto rows = latent.sym_size(0);
  // Decode indexes destinations by row. Extend uses the plan's ragged token
  // ID, so the compressed row count is only a lower bound on its token array.
  if (decode) {
    TORCH_CHECK(locations.sym_numel() == rows, "C4 decode needs exactly one location per compressor row");
  } else {
    TORCH_CHECK(locations.sym_numel() >= rows, "C4 prefill needs at least one location per compressor row");
  }
}

inline void check_query(const at::Tensor& q) {
  TORCH_CHECK(
      q.dim() == 4 && q.sym_size(3) == 512 && q.sym_stride(3) == 1 && q.scalar_type() == at::kBFloat16,
      "queries must be BF16 [batch,queries,heads,512] with contiguous coordinates");
}

inline std::tuple<at::Tensor, at::Tensor> attention_outputs(const at::Tensor& q) {
  return {
      at::empty_symint(q.sym_sizes(), q.options()),
      at::empty_symint({q.sym_size(0), q.sym_size(2), q.sym_size(1)}, q.options().dtype(at::kFloat)),
  };
}

}  // namespace flashmla::remnant
