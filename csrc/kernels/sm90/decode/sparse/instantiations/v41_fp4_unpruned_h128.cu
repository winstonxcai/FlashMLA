// Author: Winston Cai. SM90 post-RoPE FP4 Direct.
#include "../fixed_width/splitkv_mla.cuh"
namespace sm90::decode::sparse::fixed_width {
template void
run_flash_splitkv_mla_fp8_sparse_kernel<ModelType::V4, 128, false,
                                      FP4DecodeMode::Unpruned>(
    const SparseAttnDecodeParams &params);
}
