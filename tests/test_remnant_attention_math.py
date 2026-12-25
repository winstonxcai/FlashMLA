"""CPU contracts and focused SM90 regressions for packed paged attention.

Author: Winston Cai.
"""

import importlib.util
import math
import os
from pathlib import Path
import shlex
import subprocess

import pytest


def test_attention_cpu_contract(tmp_path):
    """Exercise the production arithmetic, partition planner and address predicate on CPU."""
    torch_include = Path(importlib.util.find_spec("torch").origin).parent / "include"
    source = Path(__file__).resolve().parents[1] / "csrc/kernels/sm90"
    executable = tmp_path / "attention_contract"
    program = """
#include "remnant_attention.h"
#include <cassert>
#include <limits>
using namespace flashmla::remnant;

int main() {
  // Two SWA rows in a single tile with V = [64,-64]. Rounding the denominator
  // or rounding only the final FP32 result gives a different answer.
  const auto a = attention_probability(0.f, 0.f);
  const auto b = attention_probability(-0.125f * (log2e / std::sqrt(512.f)), 0.f);
  assert(b.normalizer > 0.99448f && b.normalizer < 0.99451f);
  assert(b.value_operand == 0.99609375f);
  assert(float(c10::BFloat16((64.f*a.value_operand - 64.f*b.value_operand) /
                             (a.normalizer + b.normalizer))) == 0.125f);
  const auto empty = attention_probability(-INFINITY, -INFINITY);
  assert(empty.normalizer == 0.f && empty.value_operand == 0.f);
  assert(exponent_weight(-INFINITY, 0.f) == 0.f && exponent_weight(0.f, 1.f) == 0.5f);
  assert(!valid_slot(0, 1, 16, true) && valid_slot(0, 1, 16, false));
  assert(valid_slot(15, 1, 16, true) && !valid_slot(16, 1, 16, true));
  assert(!valid_slot(-1, 1, 16, true) && !valid_slot(INT64_MAX, 1, 16, true));

  assert(attention_splits(8, 0, 2048, 132) == 16);
  assert(attention_splits(8, 1, 1, 132) == 2);  // SWA/history tiles stay separate.
  assert(attention_splits(8, 0, 63, 132) == 1);
  assert(attention_splits(8, 0, 0, 132) == 1);
  assert(attention_splits(0, 0, 2048, 132) == 1);
  assert(attention_splits(256, 1, 2048, 132) == 1);
  assert(attention_splits(1, INT64_MAX, 0, 132) == 32);

  // The same launch has 16 partitions even if replay supplies fewer live tiles.
  for (int64_t tiles : {0LL, 1LL, 17LL, 32LL, (1LL << 40)}) {
    assert(split_begin(tiles, 0, 16) == 0 && split_begin(tiles, 16, 16) == tiles);
    for (int split = 0; split < 16; ++split) {
      const auto count = split_begin(tiles, split + 1, 16) - split_begin(tiles, split, 16);
      assert(count == tiles / 16 + (split < tiles % 16));
    }
  }
}
"""
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    subprocess.run(
        [*compiler, "-std=c++17", "-O2", "-I", str(torch_include), "-I", str(source),
         "-x", "c++", "-", "-o", str(executable)],
        input=program, text=True, check=True, timeout=60,
    )
    subprocess.run([str(executable)], check=True, timeout=5)


@pytest.fixture
def sm90_attention():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    if os.environ.get("REMNANT_TEST_SGL_KERNEL") == "1":
        from sgl_kernel import flash_mla
    else:
        import flash_mla
    return torch, flash_mla


@pytest.mark.parametrize("width", [64, 128, 2048], ids=["one_tile", "online_rescale", "split_history"])
def test_shared_attention_bf16_probabilities(sm90_attention, width):
    torch, flash_mla = sm90_attention
    device = "cuda"
    keep, page_size = 64, 4
    scale = 512 ** -0.5
    # Force both execution paths independently of the SM count on an H100 MIG slice.
    sm_count = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if width == 2048 and sm_count < 2:
        pytest.skip("split-K requires at least two SMs")
    heads = sm_count if width == 128 else min(8, max(1, sm_count // 2))
    q = torch.zeros((1, 1, heads, 512), device=device, dtype=torch.bfloat16)
    q[..., 448] = 1
    swa = torch.zeros((1, page_size, 1, 584), device=device, dtype=torch.uint8)
    row_bytes = swa.view(-1)[:page_size * 576].view(page_size, 576)
    rope = row_bytes[:, 448:].view(torch.bfloat16)
    rope[:, 0] = torch.tensor([0, -0.125, 0.25, 0.125], device=device)
    rope[:, 1] = torch.tensor([64, -64, 128, -128], device=device)
    ids = torch.full((1, 1, width), -1, device=device, dtype=torch.int32)
    ids[..., 0], ids[..., 63] = 0, 1
    if width > 64:
        ids[..., -64], ids[..., -1] = 2, 3
    extra = torch.zeros((1, page_size, 1, keep // 2 + 96), device=device, dtype=torch.uint8)
    no_history = torch.empty((1, 1, 0), device=device, dtype=torch.int32)
    out, lse = flash_mla.remnant_attention(
        q, swa, ids, None, no_history, None, extra, None, None, None, None, None, scale, keep,
    )
    # The within-tile probability is the same in both tiles, while the
    # second tile has a larger maximum and twice the cancelling value.
    p = math.exp(-0.125 * scale)
    denominator = 1 + p
    numerator = 64 * (1 - 0.99609375)
    if width > 64:
        old_scale = math.exp(-0.25 * scale)
        expected = numerator * (old_scale + 2) / (denominator * (old_scale + 1))
        expected_lse = 0.25 * scale + math.log(denominator * (old_scale + 1))
    else:
        expected = 0.125
        expected_lse = math.log(denominator)
    torch.testing.assert_close(out[..., 449], torch.full_like(out[..., 449], expected), rtol=0, atol=0)
    torch.testing.assert_close(lse, torch.full_like(lse, expected_lse), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("fp8", [False, True], ids=["fp4", "fp8"])
def test_shared_attention_v41_padding(sm90_attention, fp8):
    torch, flash_mla = sm90_attention
    device = "cuda"
    keep, page_size = 64, 4
    width = keep + 72 if fp8 else keep // 2 + 96
    store = flash_mla.remnant_store_fp8 if fp8 else flash_mla.remnant_store_fp4
    page = torch.full((1, page_size * width), 0xff, device=device, dtype=torch.uint8)
    x = torch.ones((1, 512), device=device, dtype=torch.bfloat16)
    store(x, torch.tensor([1], device=device, dtype=torch.int32), page, page_size, keep)
    q = torch.zeros((1, 1, 8, 512), device=device, dtype=torch.bfloat16)
    swa = torch.zeros((1, page_size, 1, 584), device=device, dtype=torch.uint8)
    no_swa = torch.empty((1, 1, 0), device=device, dtype=torch.int32)

    def run(slots):
        ids = torch.tensor([[slots]], device=device, dtype=torch.int32)
        return flash_mla.remnant_attention(
            q, swa, no_swa, None, ids, None, page.view(1, page_size, 1, width),
            None, None, None, None, None, 1.0, keep,
        )

    one, one_lse = run([1])
    assert one.abs().sum() > 0 and one_lse.eq(0).all()
    padded, padded_lse = run([0, 1, 0])
    torch.testing.assert_close(padded, one, rtol=0, atol=0)
    torch.testing.assert_close(padded_lse, one_lse, rtol=0, atol=0)
    empty, empty_lse = run([0])
    assert empty.eq(0).all() and torch.isposinf(empty_lse).all()
