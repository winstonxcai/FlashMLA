// Authored by Winston Cai.

#pragma once

#include <type_traits>
#include <cutlass/numeric_types.h>
#include <cutlass/arch/barrier.h>
#include <cute/tensor.hpp>
#include <kerutils/kerutils.cuh>

#include "kernels/defines.h"
#include "kernels/kv_cache_format.h"
#include "kernels/params.h"

using namespace cute;

namespace sm90::decode::sparse::fixed_width {

template <bool ENABLED, int NUM_K_BUFS, int ROWS, int PREFIX_STRIDE = 9>
struct RemnantScratchStorage {};

template <int NUM_K_BUFS, int ROWS, int PREFIX_STRIDE>
struct RemnantScratchStorage<true, NUM_K_BUFS, ROWS, PREFIX_STRIDE> {
    CUTE_ALIGNAS(16) uint8_t values[NUM_K_BUFS][ROWS * 272];
    CUTE_ALIGNAS(8) uint64_t bitmaps[NUM_K_BUFS][ROWS * 8];
    uint16_t rank_prefix[NUM_K_BUFS][ROWS * PREFIX_STRIDE];
    uint8_t scales[NUM_K_BUFS][ROWS * 8];
};

// Author: Winston Cai. Transient staging only; persistent Packed FP4 stays224
// B.
template <bool ENABLED, int BUFS, int ROWS> struct FP4ScratchStorage {};

template <int BUFS, int ROWS> struct FP4ScratchStorage<true, BUFS, ROWS> {
  CUTE_ALIGNAS(16)
  uint8_t
      codes[BUFS]
           [ROWS * PackedFP4CacheFormat::GUARDED_VALUE_BYTES]; // 128 payload
                                                               // +16 zero guard
  CUTE_ALIGNAS(8) uint64_t bitmaps[BUFS][ROWS * 8];
  uint16_t prefixes[BUFS][ROWS * PackedFP4CacheFormat::PREFIX_COUNT];
  uint8_t scales[BUFS][ROWS * PackedFP4CacheFormat::SCALE_BYTES];
};

template <ModelType MODEL_TYPE, int NUM_HEADS, bool REMNANT = false,
          FP4DecodeMode FP4_MODE = FP4DecodeMode::Stock>
class KernelTemplate {
public:

static_assert(NUM_HEADS == 64 || NUM_HEADS == 128);
static_assert(FP4_MODE == FP4DecodeMode::Stock ||
              FP4_MODE == FP4DecodeMode::Unpruned ||
              FP4_MODE == FP4DecodeMode::Packed);
static_assert(FP4_MODE == FP4DecodeMode::Stock ||
              (MODEL_TYPE == ModelType::V4 && !REMNANT));
static constexpr int NUM_M_BLOCKS = NUM_HEADS / 64;
static constexpr int CLUSTER_SIZE = NUM_M_BLOCKS;

// V3.2 and V3.2-no-RoPE share a KV cache layout: fp8 NoPE dims followed by 4 inline fp32 scales (then, for V3.2, the bf16 RoPE part)
static constexpr bool IS_V32_LIKE = MODEL_TYPE == ModelType::V32 || MODEL_TYPE == ModelType::V32_NO_ROPE;

static constexpr int HEAD_DIM_K = MODEL_TYPE == ModelType::V32 ? 576 : 512;
static constexpr int HEAD_DIM_V = 512;
static constexpr int HEAD_DIM_ROPE = MODEL_TYPE == ModelType::V32_NO_ROPE ? 0 : 64;
static constexpr int HEAD_DIM_NOPE = HEAD_DIM_K - HEAD_DIM_ROPE;

static constexpr int QUANT_TILE_SIZE = IS_V32_LIKE ? 128 : 64;
static constexpr int NUM_SCALES = IS_V32_LIKE ? 4 : 8;  // For DeepSeek-V4: 7 fp8_e4m3 + 1 padding

static constexpr bool WIDE_PRODUCER = REMNANT && NUM_HEADS == 64 && MODEL_TYPE == ModelType::V4;
static constexpr int NUM_THREADS = WIDE_PRODUCER ? 512 : 128*3;
static constexpr int BLOCK_M = 64;
// E009 isolated experiment: allow H64 WG0 to consume one 32-token producer round.
static constexpr int TOPK_BLOCK_SIZE = REMNANT && NUM_HEADS == 64 ? 32 : 64;
static constexpr int NUM_K_BUFS = 2;
static constexpr int REMNANT_ROWS = 32;
static constexpr int REMNANT_PREFIX_STRIDE = REMNANT ? 10 : 9;

using SmemLayoutQTile = decltype(tile_to_shape(
    GMMA::Layout_SW128_Atom<bf16, GMMA::Major::K>{},
    Shape<Int<BLOCK_M>, Int<64>>{}
));

template<int NUM_TILES>
using SmemLayoutQTiles = decltype(tile_to_shape(
    SmemLayoutQTile{},
    Shape<Int<BLOCK_M>, Int<64*NUM_TILES>>{},
    Step<_1, _2>{}
));

using SmemLayoutQ = SmemLayoutQTiles<HEAD_DIM_K/64>;

using SmemLayoutKTile = decltype(tile_to_shape(
    GMMA::Layout_INTER_Atom<bf16, GMMA::Major::K>{},
    Shape<Int<TOPK_BLOCK_SIZE>, _64>{},
    Step<_1, _2>{}
));

template<int NUM_TILES>
using SmemLayoutKTiles = decltype(tile_to_shape(
    SmemLayoutKTile{},
    Shape<Int<TOPK_BLOCK_SIZE>, Int<64*NUM_TILES>>{},
    Step<_1, _2>{}
));

template<int NUM_TILES>
using SmemLayoutKTilesTransposed = decltype(composition(
	SmemLayoutKTiles<NUM_TILES>{},
	Layout<Shape<Int<64*NUM_TILES>, Int<TOPK_BLOCK_SIZE>>, Stride<Int<TOPK_BLOCK_SIZE>, _1>>{}
));

static constexpr int OBUF_SW = 64;
using SmemLayoutOBufAtom = GMMA::Layout_K_SW128_Atom<bf16>;
using SmemLayoutOBuf = decltype(tile_to_shape(
    SmemLayoutOBufAtom{},
    Shape<Int<BLOCK_M>, Int<HEAD_DIM_V>>{},
    Step<_1, _2>{}
));

using SmemLayoutOAccumBuf = Layout<
    Shape<Int<BLOCK_M>, Int<HEAD_DIM_V>>,
    Stride<Int<520>, _1>	// We use stride = 520 here to avoid bank conflict
>;

using SmemLayoutK = SmemLayoutKTiles<HEAD_DIM_K/64>;
using SmemLayoutV = SmemLayoutKTilesTransposed<HEAD_DIM_V/64>;
using SmemLayoutHalfV = SmemLayoutKTilesTransposed<HEAD_DIM_V/64/2>;

using SmemLayoutS = decltype(tile_to_shape(
    std::conditional_t<TOPK_BLOCK_SIZE == 32,
        GMMA::Layout_K_SW64_Atom<bf16>, GMMA::Layout_K_SW128_Atom<bf16>>{},
    Shape<Int<BLOCK_M>, Int<TOPK_BLOCK_SIZE>>{}
));

struct SharedMemoryPlan {
    static constexpr int PREFIX_STRIDE = REMNANT_PREFIX_STRIDE;
    array_aligned<bf16, cosize_v<SmemLayoutQ>> q;
    union {
        array_aligned<bf16, cosize_v<SmemLayoutK>> k[NUM_K_BUFS];
        array_aligned<bf16, cosize_v<SmemLayoutOBuf>> oBuf;
        array_aligned<float, cosize_v<SmemLayoutOAccumBuf>> oAccumBuf;
    } u;
    CUTE_ALIGNAS(1024) array_aligned<bf16, cosize_v<SmemLayoutS>> s;
    bool is_kv_valid[NUM_K_BUFS][TOPK_BLOCK_SIZE];

    float sM[BLOCK_M], sL[BLOCK_M], sScale[BLOCK_M], sOScale[BLOCK_M];
    // This storage is present only in Remnant instantiations. Stock decode keeps
    // the stock shared-memory footprint and occupancy constraints.
    RemnantScratchStorage<REMNANT, NUM_K_BUFS, REMNANT_ROWS, REMNANT_PREFIX_STRIDE> remnant;
    FP4ScratchStorage<FP4_MODE == FP4DecodeMode::Packed, NUM_K_BUFS,
                      REMNANT_ROWS> fp4;
    transac_bar_t bar_q, bar_k_local_ready[NUM_K_BUFS], bar_k_remote_ready[NUM_K_BUFS], bar_k_avail[NUM_K_BUFS];
};

template<
    typename Shape_Q, typename TMA_Q
>
struct TmaParams {
    Shape_Q shape_Q; TMA_Q tma_Q;
    CUtensorMap tensor_map_o;
};

using TiledMMA_QK = decltype(make_tiled_mma(
    std::conditional_t<TOPK_BLOCK_SIZE == 32,
        GMMA::MMA_64x32x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::K>,
        GMMA::MMA_64x64x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::K>>{},
    Layout<Shape<_1, _1, _1>>{}
));

using TiledMMA_QK_rQ = decltype(make_tiled_mma(
    std::conditional_t<TOPK_BLOCK_SIZE == 32,
        GMMA::MMA_64x32x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::K>,
        GMMA::MMA_64x64x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::K>>{},
    Layout<Shape<_1, _1, _1>>{}
));

using TiledMMA_PV_LocalP = decltype(make_tiled_mma(
    std::conditional_t<WIDE_PRODUCER, GMMA::MMA_64x128x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::MN>, GMMA::MMA_64x256x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::MN>>{},
    Layout<Shape<_1, _1, _1>>{}
));

using TiledMMA_PV_RemoteP = decltype(make_tiled_mma(
    std::conditional_t<WIDE_PRODUCER, GMMA::MMA_64x128x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::MN>, GMMA::MMA_64x256x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::MN>>{},
    Layout<Shape<_1, _1, _1>>{}
));


enum NamedBarriers : uint32_t {
    sScale_and_sS_ready = 0,
    sScale_and_sS_free = 1,
    oBuf_free_and_sL_ready = 2,
    epilogue_r2s_ready = 3,
    batch_loop_sync = 4,
    warpgroup0_sync = 5
};


// V4 consumers reach these barriers through separate warpgroup branches.
// bar.sync/bar.arrive imply .aligned, which requires CTA-uniform control flow;
// explicit unaligned barriers preserve the same 256-thread rendezvous.
// https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-bar
template<uint32_t ID>
static __forceinline__ __device__ void consumer_barrier_sync() {
    if constexpr (MODEL_TYPE == ModelType::V4) {
        asm volatile("barrier.sync %0, 256;" :: "n"(ID + static_cast<uint32_t>(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier)) : "memory");
    } else {
        cutlass::arch::NamedBarrier::arrive_and_wait(256, ID);
    }
}
template<uint32_t ID>
static __forceinline__ __device__ void consumer_barrier_arrive() {
    if constexpr (MODEL_TYPE == ModelType::V4) {
        asm volatile("barrier.arrive %0, 256;" :: "n"(ID + static_cast<uint32_t>(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier)) : "memory");
    } else {
        cutlass::arch::NamedBarrier::arrive(256, ID);
    }
}

// Synchronize all threads within the cluster (which processes one q token)
static __forceinline__ __device__ void sync_all_threads_in_cluster() {
    if constexpr (CLUSTER_SIZE == 1) {
        if constexpr (MODEL_TYPE == ModelType::V4) {
            // Every CTA thread participates, through separate warpgroup paths.
            asm volatile("barrier.sync 0, %0;" :: "n"(NUM_THREADS) : "memory");
        } else {
            __syncthreads();
        }
    } else {
        // The next request reuses the KV/output shared-memory union. Publish
        // preceding ordinary accesses before another CTA starts reusing it;
        // the existing WGMMA/TMA completion waits remain necessary separately.
        if constexpr (MODEL_TYPE == ModelType::V4) {
            ku::barrier_cluster_arrive_release();
        } else {
            ku::barrier_cluster_arrive_relaxed();
        }
        ku::barrier_cluster_wait_acquire();
    }
}

// Save rPb (64 x TOPK_BLOCK_SIZE, bfloat16) using the stmatrix instruction
template<
    typename Tensor0,
    typename Tensor1
>
static __forceinline__ __device__ void save_rPb_to_sP(
    Tensor0 const &rPb,
    Tensor1 const &sP,
    int idx_in_warpgroup
) {
    auto r2s_copy = make_tiled_copy_C(
        Copy_Atom<SM90_U32x4_STSM_N, bf16>{},
        TiledMMA_QK{}
    );
    ThrCopy thr_copy = r2s_copy.get_slice(idx_in_warpgroup);
    Tensor thr_copy_rPb = thr_copy.retile_S(rPb);
    Tensor thr_copy_sP = thr_copy.partition_D(sP);
    cute::copy(r2s_copy, thr_copy_rPb, thr_copy_sP);
}


template<
    bool IS_NO_SPLIT,
    typename TMAParams,
    typename Tensor0,
    typename Tensor1,
    typename Tensor2,
    typename Tensor3
>
static __forceinline__ __device__ void store_o(
    Tensor0 &rO,	// ((2, 2, 32), 1, 1)
    Tensor1 &gOorAccum,	// (BLOCK_SIZE_M, HEAD_DIM_V)
    Tensor2 &sOutputBuf,
    Tensor3 &sOutputAccumBuf,
    SharedMemoryPlan &plan,
    float o_scales[2],
    TMAParams &tma_params,
    int batch_idx,
    int s_q_idx,
    int head_block_idx,
    int num_valid_seq_q,
    int warpgroup_idx,
    int idx_in_warpgroup
) {
    using cutlass::arch::NamedBarrier;
    if constexpr (IS_NO_SPLIT) {
        // Should convert the output to bfloat16 / float16, and save it to O
        // Here we don't pipeline STSM and tma store because it's slower
        Tensor sMyOutputBuf = local_tile(sOutputBuf, Shape<_64, _256>{}, make_coord(_0{}, warpgroup_idx));

        // Calculate "base" ptrs in advance
        // Each STSM fills a chunk of shape 16x16, while we are using SW-OBUF_SW, so we need OBUF_SW/16 base pointers
        constexpr int NUM_CHUNKS_IN_SW_ATOM = OBUF_SW/16;
        bf16* base_output_buf_ptrs[NUM_CHUNKS_IN_SW_ATOM];
        CUTE_UNROLL
        for (int i = 0; i < NUM_CHUNKS_IN_SW_ATOM; ++i) {
            base_output_buf_ptrs[i] = &sMyOutputBuf((idx_in_warpgroup/32)*16+idx_in_warpgroup%16, idx_in_warpgroup%32/16*8 + i*16);
        }

        CUTE_UNROLL
        for (int idx = 0; idx < (HEAD_DIM_V/2)/16; idx += 1) {
            // In each iteration we deal with a chunk of shape 16x16
            using bf16x2 = __nv_bfloat162;
            bf16x2 a01 = __float22bfloat162_rn(float2{rO(idx*8+0)*o_scales[0], rO(idx*8+1)*o_scales[0]});
            bf16x2 a23 = __float22bfloat162_rn(float2{rO(idx*8+2)*o_scales[1], rO(idx*8+3)*o_scales[1]});
            bf16x2 a45 = __float22bfloat162_rn(float2{rO(idx*8+4)*o_scales[0], rO(idx*8+5)*o_scales[0]});
            bf16x2 a67 = __float22bfloat162_rn(float2{rO(idx*8+6)*o_scales[1], rO(idx*8+7)*o_scales[1]});
            SM90_U32x4_STSM_N::copy(
                *reinterpret_cast<uint32_t*>(&a01),
                *reinterpret_cast<uint32_t*>(&a23),
                *reinterpret_cast<uint32_t*>(&a45),
                *reinterpret_cast<uint32_t*>(&a67),
                *reinterpret_cast<uint128_t*>(base_output_buf_ptrs[idx%4] + (idx/4*4)*16*64)
            );
        }

        cutlass::arch::fence_view_async_shared();
        consumer_barrier_sync<NamedBarriers::epilogue_r2s_ready>();

        if (threadIdx.x == 0) {
            SM90_TMA_STORE_5D::copy(
                &tma_params.tensor_map_o,
                plan.u.oBuf.data(),
                0, head_block_idx*64, 0,
                s_q_idx, batch_idx
            );
            cute::tma_store_arrive();
        }
    } else {
        // Should save the result to OAccum
        CUTLASS_PRAGMA_UNROLL
        for (int idx = 0; idx < size(rO); idx += 2) {
            int row = (idx_in_warpgroup/32)*16 + (idx_in_warpgroup%32/4) + (idx%4 >= 2 ? 8 : 0);
            int col = warpgroup_idx*256 + (idx_in_warpgroup%4)*2 + idx/4*8;
            *(float2*)(&(sOutputAccumBuf(row, col))) = float2 {
                rO(idx) * o_scales[idx%4>=2],
                rO(idx+1) * o_scales[idx%4>=2],
            };
        }
        cutlass::arch::fence_view_async_shared();

        consumer_barrier_sync<NamedBarriers::epilogue_r2s_ready>();

        if (elect_one_sync()) {
            CUTLASS_PRAGMA_UNROLL
            for (int local_row = 0; local_row < BLOCK_M / (256/32); ++local_row) {
                int row = local_row * (256/32) + (threadIdx.x / 32);
                if (row < num_valid_seq_q) {
                    SM90_BULK_COPY_S2G::copy(&sOutputAccumBuf(row, _0{}), &gOorAccum(row, _0{}), HEAD_DIM_V*sizeof(float));
                }
            }
            cute::tma_store_arrive();
        }
    }
}


template<typename TMAParams>
static __device__ __forceinline__ void
devfunc(const SparseAttnDecodeParams &params, const TMAParams &tma_params);

static void run(const SparseAttnDecodeParams &params);
};
}
