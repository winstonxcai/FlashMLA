"""CPU regressions for the two public decode bindings and their reference checks.

Author: Winston Cai.
"""

from types import SimpleNamespace
from unittest.mock import Mock, sentinel

import pytest
import torch

import test_flash_mla_remnant_decoding as decoding


@pytest.mark.parametrize("sglang", [False, True], ids=["standalone", "sglang"])
def test_fixed_width_helpers_bind_cache_and_sink(sglang, monkeypatch):
    stock = Mock()
    packed = Mock()
    binding = SimpleNamespace(flash_mla_with_kvcache=stock)
    if not sglang:
        binding.flash_mla_with_remnant_kvcache = packed
    monkeypatch.setattr(decoding, "flash_mla", binding, raising=False)
    monkeypatch.setattr(decoding, "USE_SGL_KERNEL", sglang)
    common = dict(
        block_table=None, cache_seqlens=None, head_dim_v=512,
        tile_scheduler_metadata=sentinel.meta, softmax_scale=sentinel.sm_scale,
        is_fp8_kvcache=True, indices=sentinel.swa_indices, attn_sink=sentinel.sink,
        topk_length=sentinel.swa_length, extra_topk_length=sentinel.extra_length,
    )
    decoding._run_reconstructed_reference(sentinel, metadata=sentinel.meta)
    stock.assert_called_once_with(
        sentinel.q, sentinel.swa_cache, **common, extra_k_cache=sentinel.reference_cache,
        extra_indices_in_kvcache=sentinel.reference_indices,
    )
    stock.reset_mock()
    decoding._run_remnant(sentinel, metadata=sentinel.meta)
    if sglang:
        stock.assert_called_once_with(
            sentinel.q, sentinel.swa_cache, **common,
            extra_indices_in_kvcache=sentinel.packed_indices,
            remnant_buffers=sentinel.packed_buffers, remnant_raw_indices=sentinel.raw_indices,
            remnant_freqs=sentinel.freqs,
        )
    else:
        packed.assert_called_once_with(
            sentinel.q, sentinel.swa_cache, sentinel.swa_indices, sentinel.packed_buffers,
            sentinel.raw_indices, sentinel.freqs, sentinel.meta, topk_length=sentinel.swa_length,
            extra_topk_length=sentinel.extra_length, attn_sink=sentinel.sink,
            sm_scale=sentinel.sm_scale, extra_indices_in_kvcache=sentinel.packed_indices,
        )
        stock.assert_not_called()


def test_bitmap_qualification_detects_error_against_torch_oracle(monkeypatch):
    # Both CUDA implementations and the tiled reference agree. Only the independent
    # Torch result differs, at a coordinate outside the historical exception.
    out = torch.zeros(8, 1, 1, 1)
    lse = torch.zeros(8, 1, 1)
    independent = out.clone()
    independent[0] = 1
    meta = SimpleNamespace(tile_scheduler_metadata=torch.zeros(1))
    scope = SimpleNamespace(
        blocked_k=torch.zeros(1, 512), indices_in_kvcache=torch.zeros(8, 1, 1, dtype=torch.int32),
        topk_length=None,
    )
    case = SimpleNamespace(q=out, sink=torch.zeros(1), sm_scale=1.0)
    monkeypatch.setattr(decoding, "make_remnant_case", lambda *a, **kw: case, raising=False)
    monkeypatch.setattr(decoding, "_install_bitmap_edge_patterns", lambda _: None)
    monkeypatch.setattr(decoding, "flash_mla", SimpleNamespace(get_mla_metadata=lambda: (meta, None)), raising=False)
    for name in ("_run_remnant", "_run_reconstructed_reference"):
        monkeypatch.setattr(decoding, name, lambda *a, **kw: (out, lse))
    monkeypatch.setattr(decoding, "make_remnant_reference_case", lambda _: (
        None, SimpleNamespace(kv_scope=scope, extra_kv_scope=scope)
    ), raising=False)
    monkeypatch.setattr(decoding, "ref", SimpleNamespace(
        ref_sparse_attn_decode=lambda *a: (independent, lse)
    ), raising=False)
    monkeypatch.setattr(decoding, "_bitmap_attention_references", lambda *a: {
        "bf16_probability_operand": out.squeeze(1)
    })
    with pytest.raises(AssertionError, match="original_gpu_fp32"):
        decoding.test_remnant_decode_bitmap_expansion_edge_patterns(64, lambda *a: None)
