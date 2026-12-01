// Author: Winston Cai. Model-free FP4 prefill specialization.
#include "../fixed_width/phase1.cuh"
#include "../fixed_width/phase1.h"

namespace sm90::prefill::sparse_fwd::fixed_width {
template void
run_fwd_phase1_kernel<512, false, true>(const SparseAttnFwdParams &params);
}
