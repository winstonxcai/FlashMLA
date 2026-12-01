"""CPU contract for the fixed-width SM90 reader's index bounds. Author: Winston Cai."""

import os
from pathlib import Path
import shlex
import subprocess


def test_c4_index_bounds_and_rope_positions(tmp_path):
    # Compile-time evaluation makes an out-of-range array read a hard failure.
    # Exercise the same helper used for both kernel loads and probability masks.
    source = """
#include "kernels/sm90/decode/sparse/fixed_width/remnant_indices.h"
#include <climits>
using sm90::decode::sparse::fixed_width::load_remnant_index;
constexpr int ids[] = {0, 3, 3, -2, 4, 2, 1};
constexpr int raw[] = {0, 1, 1, 0, 0, -1, 2};
constexpr auto row(int i, int length = 7) {
    return load_remnant_index<true>(ids, raw, i, 7, length, 4, 8);
}
static_assert(row(0).slot == 0 && row(0).rope_position == 0);
static_assert(row(1).slot == 3 && row(1).rope_position == 4);
static_assert(row(2).slot == 3 && row(2).rope_position == 4);
static_assert(row(3).slot == -1 && row(4).slot == -1);
static_assert(row(5).slot == -1 && row(6).slot == -1);
static_assert(row(-1).slot == -1 && row(7, 10).slot == -1);
static_assert(row(1, 1).slot == -1);
static_assert(load_remnant_index<true>(nullptr, nullptr, 0, 1, 0, 1, 8).slot == -1);
static_assert(load_remnant_index<false>(ids, nullptr, 2, 7, 7, 4, 0).slot == 3);
constexpr int large[] = {INT_MAX};
constexpr auto high = load_remnant_index<true>(large, large, 0, 1, 1, 1LL<<31, 1LL<<33);
static_assert(high.slot == INT_MAX && high.rope_position == 8589934588LL);
static_assert(load_remnant_index<true>(ids, large, 0, 1, 1, 4, 8).slot == -1);
"""
    include = Path(__file__).resolve().parents[1] / "csrc"
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    subprocess.run(
        [*compiler, "-std=c++17", "-fsyntax-only", "-I", str(include), "-x", "c++", "-"],
        input=source, text=True, cwd=tmp_path, check=True, timeout=30,
    )



def test_fixed_width_alignment_fixture_preserves_paged_bytes():
    import torch

    from test_flash_mla_remnant_decoding import _copy_at_byte_offset

    # Ordinary dtype conversions reject a non-word-aligned storage offset.
    # Verify the fixture really supplies the misaligned addresses to FlashMLA.
    original = torch.arange(96, dtype=torch.uint8).view(3, 4, 8)
    words = original.view(torch.uint64)
    copy = _copy_at_byte_offset(words, 5)
    assert copy.is_contiguous() and copy.data_ptr() % 8 == 5
    torch.testing.assert_close(copy.view(torch.uint8), original)
    for offset in (0, 3):
        view = _copy_at_byte_offset(original, offset, page_gap=1)
        assert [view[i].data_ptr() % 16 for i in range(3)] == [offset + i for i in range(3)]
        torch.testing.assert_close(view, original)
