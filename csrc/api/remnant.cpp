// Author: Winston Cai.
#include "remnant.h"

#include <torch/library.h>

namespace {
using at::Tensor;
using OptionalTensor = std::optional<Tensor>;

std::tuple<Tensor, Tensor> attention_meta(
    const Tensor& q, const Tensor&, const Tensor&, const OptionalTensor&, const Tensor&, const OptionalTensor&,
    const Tensor&, const OptionalTensor&, const OptionalTensor&, const OptionalTensor&, const OptionalTensor&,
    const OptionalTensor&, double, int64_t) {
  flashmla::remnant::check_query(q);
  return flashmla::remnant::attention_outputs(q);
}

void store_c4_meta(
    const Tensor& latent, const Tensor&, double, const Tensor&, const Tensor& locations, bool decode,
    const Tensor&, const Tensor&, const Tensor&) {
  flashmla::remnant::check_c4_destination_count(latent, locations, decode);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(FLASHMLA_REMNANT_NAMESPACE, m) {
  m.def(
      "remnant_store_c4(Tensor latent, Tensor weight, float eps, Tensor plan, Tensor locations, bool decode, "
      "Tensor(a!) values, Tensor(b!) bitmap, Tensor(c!) scales) -> ()");
  m.def(
      "remnant_store_fp4(Tensor x, Tensor locations, Tensor(a!) cache, int page_size, int keep_count, "
      "Tensor? freqs) -> ()");
  m.def(
      "remnant_store_fp8(Tensor x, Tensor locations, Tensor(a!) cache, int page_size, int keep_count) -> ()");
  m.def(
      "remnant_attention(Tensor q, Tensor swa, Tensor swa_ids, Tensor? swa_lengths, Tensor extra_ids, "
      "Tensor? extra_lengths, Tensor extra, Tensor? bitmap, Tensor? scales, Tensor? raw_ids, "
      "Tensor? freqs, Tensor? sink, float scale, int keep_count) -> (Tensor, Tensor)");
  m.impl("remnant_attention", c10::DispatchKey::Meta, TORCH_FN(attention_meta));
  m.impl("remnant_store_c4", c10::DispatchKey::Meta, TORCH_FN(store_c4_meta));
}
