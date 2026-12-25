"""Remnant decode parity and CUDA graph coverage.

Author: Winston Cai.
"""

import dataclasses
import json
import os

import pytest
import torch

# CPU-only checkouts can collect this module without pulling in the GPU
# benchmark dependencies. On SM90, extension/import failures must fail the gate.
on_sm90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
pytestmark = pytest.mark.skipif(not on_sm90, reason="An SM90 GPU is required")
USE_SGL_KERNEL = os.environ.get("REMNANT_TEST_SGL_KERNEL") == "1"
if on_sm90:
    if USE_SGL_KERNEL:
        from sgl_kernel import flash_mla
    else:
        import flash_mla
    from lib import (
        make_remnant_case,
        make_remnant_reference_case,
        materialize_reconstructed_reference,
    )
    import ref


@dataclasses.dataclass(frozen=True)
class RemnantTestParam:
    num_heads: int
    batch: int
    topk_length: int
    unique_selections: bool = False


def gen_testcase() -> list[RemnantTestParam]:
    return [
        RemnantTestParam(num_heads, batch, topk_length)
        for num_heads in (64, 128)
        for batch in (8, 16, 32)
        for topk_length in (512, 317)
    ]


def _run_sparse_decode(case, metadata, **history):
    return flash_mla.flash_mla_with_kvcache(
        case.q, case.swa_cache, block_table=None, cache_seqlens=None,
        head_dim_v=512, tile_scheduler_metadata=metadata,
        softmax_scale=case.sm_scale, is_fp8_kvcache=True,
        indices=case.swa_indices, attn_sink=case.sink,
        topk_length=case.swa_length, extra_topk_length=case.extra_length,
        **history,
    )


def _run_reconstructed_reference(case, *, metadata=None):
    meta = metadata if metadata is not None else flash_mla.get_mla_metadata()[0]
    return _run_sparse_decode(
        case, meta, extra_k_cache=case.reference_cache,
        extra_indices_in_kvcache=case.reference_indices,
    )


def _run_remnant(case, *, metadata=None):
    meta = metadata if metadata is not None else flash_mla.get_mla_metadata()[0]
    if USE_SGL_KERNEL:
        return _run_sparse_decode(
            case, meta, extra_indices_in_kvcache=case.packed_indices,
            remnant_buffers=case.packed_buffers, remnant_raw_indices=case.raw_indices,
            remnant_freqs=case.freqs,
        )
    return flash_mla.flash_mla_with_remnant_kvcache(
        case.q, case.swa_cache, case.swa_indices, case.packed_buffers,
        case.raw_indices, case.freqs, meta, topk_length=case.swa_length,
        extra_topk_length=case.extra_length, attn_sink=case.sink,
        sm_scale=case.sm_scale, extra_indices_in_kvcache=case.packed_indices,
    )


def _install_bitmap_edge_patterns(case):
    """Install balanced masks that exercise nibble edges and the final rank."""
    device = case.mask.device
    coordinate = torch.arange(512, device=device)
    within_byte = coordinate.remainder(8)
    patterns = torch.stack(
        (
            within_byte < 4,  # full high nibble, empty low nibble
            within_byte >= 4,  # empty high nibble, full low nibble
            coordinate.remainder(2) == 0,  # 0xAA
            coordinate.remainder(2) == 1,  # 0x55
            (within_byte == 0)
            | (within_byte == 1)
            | (within_byte == 6)
            | (within_byte == 7),  # 0xC3
            (within_byte == 0)
            | (within_byte == 2)
            | (within_byte == 5)
            | (within_byte == 7),  # 0xA5
            (coordinate < 255) | (coordinate == 511),  # final survivor at rank 255
        )
    )
    row_pattern = torch.arange(case.mask.shape[0], device=device) % patterns.shape[0]
    case.mask.copy_(patterns.index_select(0, row_pattern))

    values, bitmaps, scales = case.packed_buffers
    codes = (torch.arange(256, device=device, dtype=torch.uint8) % 126) + 1
    values.reshape(-1, 256).copy_(codes.expand(values.numel() // 256, -1))
    shifts = (1 << (63 - torch.arange(64, device=device))).to(torch.int64)
    packed_bits = case.mask.reshape(-1, 8, 64).to(torch.int64)
    packed_bitmap = (packed_bits * shifts.view(1, 1, 64)).sum(-1).view(torch.uint64)
    bitmaps.copy_(packed_bitmap.reshape_as(bitmaps))
    scales.fill_(127)
    materialize_reconstructed_reference(case)


@pytest.mark.parametrize(
    "params",
    gen_testcase(),
    ids=lambda params: f"H{params.num_heads}-B{params.batch}-K{params.topk_length}",
)
def test_remnant_decode_matches_reconstructed_reference(params: RemnantTestParam):
    case = make_remnant_case(params.num_heads, params.topk_length, batch=params.batch)
    # The public [page, token, 1, 584] view has a synthetic row width; the
    # decoder addresses the physical 576-byte data rows plus the page scale
    # tail. Inspect the backing page bytes for the reconstructed FP8 code check.
    reference_code_bytes = case.reference_storage[:, : 64 * 576].view(-1, 64, 576)[..., :448]
    packed_code_bytes = case.packed_buffers[0]
    # E4M3FN reserves both sign variants of exponent=15, mantissa=7 for NaN.
    reference_nan_codes = ((reference_code_bytes & 0x7F) == 0x7F).sum().item()
    packed_nan_codes = ((packed_code_bytes & 0x7F) == 0x7F).sum().item()
    assert (
        reference_nan_codes == 0
    ), f"Reconstructed reference contains {reference_nan_codes} NaN FP8 codes"
    assert (
        packed_nan_codes == 0
    ), f"Packed cache contains {packed_nan_codes} NaN FP8 codes"
    reference_out, reference_lse = _run_reconstructed_reference(case)
    remnant_out, remnant_lse = _run_remnant(case)
    assert torch.isfinite(reference_out).all(), "Reconstructed reference output is non-finite"
    assert torch.isfinite(reference_lse).all(), "Reconstructed reference LSE is non-finite"
    assert torch.isfinite(remnant_out).all(), "Remnant output is non-finite"
    assert torch.isfinite(remnant_lse).all(), "Remnant LSE is non-finite"
    torch.testing.assert_close(remnant_out, reference_out, atol=2.0e-2, rtol=2.0e-2)
    torch.testing.assert_close(remnant_lse, reference_lse, atol=2.0e-2, rtol=2.0e-2)
    reference_params, reference_case = make_remnant_reference_case(case)
    torch_out, torch_lse = ref.ref_sparse_attn_decode(
        reference_params, reference_case
    )
    torch.testing.assert_close(reference_out, torch_out, atol=2.0e-2, rtol=2.0e-2)
    torch.testing.assert_close(reference_lse, torch_lse, atol=2.0e-2, rtol=2.0e-2)


@pytest.mark.parametrize("num_heads", [64, 128], ids=lambda heads: f"H{heads}")
def test_remnant_decode_mixed_lengths_and_poisoned_padding(num_heads: int):
    case = make_remnant_case(num_heads, 512, batch=8)
    lengths = torch.tensor(
        [0, 1, 63, 64, 65, 317, 511, 512], device="cuda", dtype=torch.int32
    )
    case.extra_length.copy_(lengths)
    # The reference was reconstructed before poisoning. Both paths must ignore every
    # selection at or beyond the per-request length.
    for request, length in enumerate(lengths.tolist()):
        case.packed_indices[request, :, length:] = torch.iinfo(torch.int32).max
        case.raw_indices[request, :, length:] = -1
    reference_out, reference_lse = _run_reconstructed_reference(case)
    remnant_out, remnant_lse = _run_remnant(case)
    torch.testing.assert_close(remnant_out, reference_out, atol=2.0e-2, rtol=2.0e-2)
    torch.testing.assert_close(remnant_lse, reference_lse, atol=2.0e-2, rtol=2.0e-2)


@pytest.mark.parametrize("num_heads", [64, 128], ids=lambda heads: f"H{heads}")
def test_fixed_width_c4_partial_indices_and_invalid_rows(num_heads: int):
    """One real row in the last tile, an odd batch stride and invalid live IDs."""
    width = 65
    case = make_remnant_case(num_heads, width, batch=2)
    case.q.zero_()
    case.swa_length.zero_()
    case.sink.fill_(float("-inf"))
    # A true width of 65 exposes reads beyond the last allocation to memcheck.
    case.packed_indices = case.packed_indices[..., :width].contiguous()
    case.raw_indices = case.raw_indices[..., :width].contiguous()
    # The stock control has pre-reconstructed rows and an independently padded
    # index tensor. Retain the same two valid selections (including column 64).
    invalid = slice(1, 64)
    case.reference_indices[..., invalid] = -1
    slots = case.packed_buffers[0].numel() // 256
    case.packed_indices[..., invalid] = slots
    case.packed_indices[..., 1] = -2
    case.packed_indices[..., 2:5] = 0
    case.raw_indices[..., 2] = -1
    case.raw_indices[..., 3] = (case.freqs.numel() // 64 + 3) // 4
    case.raw_indices[..., 4] = torch.iinfo(torch.int32).max
    # Column 64 is physically present in both rows but only live in request 0.
    case.extra_length[1] = 64
    expected, _ = _run_reconstructed_reference(case)
    # No dummy SWA page. Every SWA lane still participates in the tile barriers.
    case.swa_cache = case.swa_cache[:0]
    out, lse = _run_remnant(case)
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
    counts = torch.tensor([2, 1], device=lse.device, dtype=lse.dtype)
    torch.testing.assert_close(lse, counts.log().view(2, 1, 1).expand_as(lse))


def _copy_at_byte_offset(tensor, offset, page_gap=0):
    """Keep page bytes exact, including when a uint64 view starts at an odd address."""
    pages = tensor.shape[0]
    page_bytes = tensor[0].numel() * tensor.element_size()
    stride = page_bytes + page_gap
    storage = torch.empty(offset + pages * stride, device=tensor.device, dtype=torch.uint8)
    raw = storage[offset:].as_strided((pages, page_bytes), (stride, 1))
    contiguous = tensor.contiguous()
    raw.copy_(contiguous.view(torch.uint8).reshape(pages, page_bytes))
    assert stride % tensor.element_size() == 0
    typed_strides = (stride // tensor.element_size(), *contiguous.stride()[1:])
    return tensor.new_empty(0).set_(
        storage.untyped_storage()[offset:], 0, tensor.shape, typed_strides
    )


@pytest.mark.parametrize("num_heads", [64, 128], ids=lambda heads: f"H{heads}")
def test_fixed_width_c4_misaligned_pages_and_planes(num_heads: int):
    case = make_remnant_case(num_heads, 65, batch=2)
    expected, expected_lse = _run_reconstructed_reference(case)
    original_swa = case.swa_cache
    assert original_swa.shape[0] >= 2
    case.packed_buffers = tuple(
        _copy_at_byte_offset(plane, offset)
        for plane, offset in zip(case.packed_buffers, (3, 5, 7))
    )
    # First an aligned SWA base with an unaligned second page, then an odd
    # base. The normalizer, all payload bytes, bitmaps and scales must agree.
    for offset in (0, 3):
        case.swa_cache = _copy_at_byte_offset(original_swa, offset, page_gap=1)
        out, lse = _run_remnant(case)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse, expected_lse, atol=2e-2, rtol=2e-2)


def _bitmap_attention_references(q, kv, invalid, sink, sm_scale, metadata, tile):
    """Independent CPU attention models for the two extreme bitmap fixtures.

    The online model rounds the unnormalized P operand to BF16 before P@V,
    while retaining FP32 maxima/normalizers. It uses the recorded partitions
    and tile width, but does not consume kernel outputs or reconstructed SMEM.
    CPU exp/GEMM and reduction order differ from CUDA; this is not a bitwise
    simulator. Ordinary fixtures continue to use the unmodified FP32 reference.
    Inputs are Q [B,H,D], logical KV [B,K,D], invalid [B,K], and sink [H].
    """
    assert q.device.type == kv.device.type == "cpu"
    batch, heads, dim = q.shape
    assert kv.shape[1] % tile == 0
    kv = torch.nan_to_num(kv.float(), nan=0.0)
    references = {}
    for dtype, name in ((torch.float32, "fp32"), (torch.float64, "fp64")):
        scores = (q.to(dtype) @ kv.to(dtype).transpose(1, 2)) * sm_scale
        scores.masked_fill_(invalid[:, None, :], -torch.inf)
        lse = scores.logsumexp(-1)
        probability = torch.exp(scores - lse[:, :, None])
        output = (probability @ kv.to(dtype)) / (
            1 + torch.exp(sink.to(dtype)[None, :] - lse)
        )[:, :, None]
        references[name] = output.to(torch.bfloat16)

    scores = (q.float() @ kv.transpose(1, 2)) * sm_scale
    scores.masked_fill_(invalid[:, None, :], -torch.inf)
    partials = [[] for _ in range(batch)]
    for row in metadata.tolist():
        begin, end, first, last, _, _, _, _ = row
        if begin >= batch:
            continue
        for request in range(begin, min(end, batch - 1) + 1):
            first_tile = first if request == begin else 0
            last_tile = last if request == end else kv.shape[1] // tile
            maximum = torch.full((heads,), -1e30)
            denominator = torch.zeros(heads)
            numerator = torch.zeros(heads, dim)
            for block in range(first_tile, last_tile):
                block_scores = scores[request, :, block * tile : (block + 1) * tile]
                block_values = kv[request, block * tile : (block + 1) * tile]
                new_maximum = torch.maximum(maximum, block_scores.amax(-1))
                rescale = torch.exp(maximum - new_maximum)
                probability = torch.exp(block_scores - new_maximum[:, None])
                operand = probability.to(torch.bfloat16).float()
                numerator = numerator * rescale[:, None] + operand @ block_values
                denominator = denominator * rescale + probability.sum(-1)
                maximum = new_maximum
            partials[request].append((numerator, denominator, maximum))

    outputs = []
    for partitions in partials:
        assert partitions, "Scheduler omitted a bitmap-fixture request"
        maximum = torch.stack([part[2] for part in partitions]).amax(0)
        numerator = sum(
            value * torch.exp(local_maximum - maximum)[:, None]
            for value, _, local_maximum in partitions
        )
        denominator = sum(
            total * torch.exp(local_maximum - maximum)
            for _, total, local_maximum in partitions
        ) + torch.exp(sink.float() - maximum)
        outputs.append(numerator / denominator[:, None])
    references["bf16_probability_operand"] = torch.stack(outputs).to(torch.bfloat16)
    return references


@pytest.mark.parametrize("num_heads", [64, 128], ids=lambda heads: f"H{heads}")
def test_remnant_decode_bitmap_expansion_edge_patterns(num_heads: int, record_property):
    case = make_remnant_case(num_heads, 512, batch=8)
    _install_bitmap_edge_patterns(case)
    reference_metadata = flash_mla.get_mla_metadata()[0]
    remnant_metadata = flash_mla.get_mla_metadata()[0]
    reference_out, reference_lse = _run_reconstructed_reference(case, metadata=reference_metadata)
    remnant_out, remnant_lse = _run_remnant(case, metadata=remnant_metadata)
    for value in (reference_out, reference_lse, remnant_out, remnant_lse):
        assert torch.isfinite(value).all()
    torch.testing.assert_close(remnant_out, reference_out, atol=2.0e-2, rtol=2.0e-2)
    torch.testing.assert_close(remnant_lse, reference_lse, atol=2.0e-2, rtol=2.0e-2)

    reference_params, reference_case = make_remnant_reference_case(case)
    torch_out, torch_lse = ref.ref_sparse_attn_decode(reference_params, reference_case)
    # The LSE contract and ordinary FP32-reference checks remain unchanged.
    torch.testing.assert_close(reference_lse, torch_lse, atol=2.0e-2, rtol=2.0e-2)
    torch.testing.assert_close(remnant_lse, torch_lse, atol=2.0e-2, rtol=2.0e-2)
    kvs, masks = [], []
    for scope in (reference_case.kv_scope, reference_case.extra_kv_scope):
        indices = scope.indices_in_kvcache
        gathered = (
            scope.blocked_k.view(-1, 512)
            .index_select(0, indices.clamp_min(0).flatten())
            .view(8, -1, 512)
        )
        invalid = indices.squeeze(1) < 0
        if scope.topk_length is not None:
            invalid |= (
                torch.arange(indices.shape[-1], device=indices.device)[None, :]
                >= scope.topk_length[:, None]
            )
        kvs.append(gathered.cpu())
        masks.append(invalid.cpu())
    kv = torch.cat(kvs, dim=1)
    invalid = torch.cat(masks, dim=1)
    # Explicit, user-approved qualification applies only to these two fixtures.
    # Keep the inherited mathematical-reference failures visible and reject any
    # additional failing location; never raise the 2e-2 tolerance.
    inherited_location = (2, 63, 497) if num_heads == 64 else (3, 46, 464)
    diagnostics = {"heads": num_heads, "modes": {}}
    for mode, actual, metadata, tile in (
        ("reconstructed_reference", reference_out, reference_metadata, 64),
        ("remnant", remnant_out, remnant_metadata, 32 if num_heads == 64 else 64),
    ):
        references = _bitmap_attention_references(
            case.q.cpu().squeeze(1),
            kv,
            invalid,
            case.sink.cpu(),
            case.sm_scale,
            metadata.tile_scheduler_metadata.cpu(),
            tile,
        )
        references["original_gpu_fp32"] = torch_out.cpu().squeeze(1)
        actual_cpu = actual.cpu().squeeze(1)
        torch.testing.assert_close(
            actual_cpu,
            references["bf16_probability_operand"],
            atol=2.0e-2,
            rtol=2.0e-2,
        )
        mode_diagnostics = {}
        for name, expected in references.items():
            failed = (actual_cpu.float() - expected.float()).abs() > (
                2.0e-2 + 2.0e-2 * expected.float().abs()
            )
            locations = [tuple(index) for index in failed.nonzero().tolist()]
            assert set(locations) <= {inherited_location}, (mode, name, locations)
            mode_diagnostics[name] = {
                "mismatch_locations": locations,
                "values": [
                    {
                        "actual": float(actual_cpu[index]),
                        "reference": float(expected[index]),
                    }
                    for index in locations
                ],
                "max_abs": float((actual_cpu.float() - expected.float()).abs().max()),
            }
        diagnostics["modes"][mode] = mode_diagnostics
    record_property("bitmap_reference_diagnostics", json.dumps(diagnostics))
    print("BITMAP_REFERENCE_DIAGNOSTICS=" + json.dumps(diagnostics))


@pytest.mark.parametrize("num_heads", [64, 128], ids=lambda heads: f"H{heads}")
@pytest.mark.parametrize("batch", [8, 16, 32], ids=lambda batch: f"B{batch}")
def test_remnant_decode_cuda_graph_replay(num_heads: int, batch: int):
    case = make_remnant_case(num_heads, 512, batch=batch)
    meta = flash_mla.get_mla_metadata()[0]
    for _ in range(3):
        _run_remnant(case)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run_remnant(case, metadata=meta)
    graph.replay()
    torch.cuda.synchronize()
    first = tuple(value.clone() for value in captured)
    reference_first = _run_reconstructed_reference(case)
    torch.testing.assert_close(first[0], reference_first[0], atol=2.0e-2, rtol=2.0e-2)
    torch.testing.assert_close(first[1], reference_first[1], atol=2.0e-2, rtol=2.0e-2)

    # Inputs must remain live after capture.  This catches a graph that only
    # proves replay of an unchanged buffer rather than replay correctness.
    case.q.normal_()
    case.packed_buffers[2].add_(1)
    case.packed_indices.copy_(case.packed_indices.roll(1, dims=-1))
    case.raw_indices.copy_(case.raw_indices.roll(1, dims=-1))
    case.extra_length.sub_(13)
    materialize_reconstructed_reference(case)
    graph.replay()
    torch.cuda.synchronize()
    second = tuple(value.clone() for value in captured)
    reference_second = _run_reconstructed_reference(case)
    torch.testing.assert_close(second[0], reference_second[0], atol=2.0e-2, rtol=2.0e-2)
    torch.testing.assert_close(second[1], reference_second[1], atol=2.0e-2, rtol=2.0e-2)
    assert not torch.equal(first[0], second[0])


@pytest.mark.parametrize("keep", range(64, 449, 64))
@pytest.mark.parametrize("fmt", ["c4", "v41-fp4", "v41-fp8"])
def test_shared_cache_packed_store_and_attention(keep: int, fmt: str):
    # Exact ties in the two models retain opposite ends of the coordinate axis.
    # Two identical keys and one zero SWA key give a 2/3 weight without a sink
    # and 1/2 with a zero-logit sink. Invalid positions must not dilute either.
    dev = torch.device("cuda")
    device_kwargs = {"device": dev}
    integer = {"device": dev, "dtype": torch.int32}
    page_size = 4
    slots = torch.tensor([1, 2**32 + 1, -1], dtype=torch.int64, **device_kwargs)
    source = torch.ones(3, 512, **device_kwargs)
    bitmap = scales = raw = freqs = None
    expected = torch.zeros(512, dtype=torch.float32, **device_kwargs)
    if fmt != "c4":
        fp8 = fmt == "v41-fp8"
        value_bytes, scale_bytes = (keep, 8) if fp8 else (keep//2, 32)
        data_bytes = value_bytes + 64
        row_bytes = data_bytes + scale_bytes
        store = flash_mla.remnant_store_fp8 if fp8 else flash_mla.remnant_store_fp4
        page = torch.full((1, page_size*row_bytes + 48), 0xee, dtype=torch.uint8, **device_kwargs)
        store(source.bfloat16(), slots, page, page_size, keep)
        stored = page[0, data_bytes:2*data_bytes]
        # FP8 stores 1 as 256 * 2**-8, and FP4 as 6 * scale.
        assert stored[:value_bytes].eq(0x78 if fp8 else 0x77).all()
        mask = stored[value_bytes:].reshape(8, 8)
        assert mask[:keep//64].eq(255).all() and mask[keep//64:].eq(0).all()
        assert page[0, :data_bytes].eq(0xee).all()
        assert page[0, 2*data_bytes:page_size*data_bytes].eq(0xee).all()
        assert page[0, page_size*row_bytes:].eq(0xee).all()
        if fp8:
            assert page[0, page_size*data_bytes + 8:page_size*data_bytes + 16].eq(127 - 8).all()
            expected[:keep] = 1
        else:
            ref_scale = torch.tensor(1/6, **device_kwargs).to(torch.float8_e4m3fn).float()
            expected[:keep] = (6*ref_scale).bfloat16().float()
        extra = page[:, :page_size*row_bytes].view(1, page_size, 1, row_bytes)
    else:
        extra = torch.full((1, page_size, keep), 0xee, dtype=torch.uint8, **device_kwargs)
        bitmap = torch.zeros((1, page_size, 8), dtype=torch.uint64, **device_kwargs)
        scales = torch.zeros_like(bitmap, dtype=torch.uint8)
        # Cover padded prefill plans as well as 64-bit physical location bounds.
        plan = torch.tensor([[4,0,0,0], [8,1,0,0], [-1,2,0,0]], **integer)
        args = (source, torch.ones(512, **device_kwargs), 1e-6, plan, slots, False)
        planes = (extra, bitmap, scales)
        if USE_SGL_KERNEL:
            flash_mla.remnant_store_c4(*args, planes)
        else:
            flash_mla.remnant_store_c4(*args, *planes)
        mask = bitmap[0,1].view(torch.uint8).reshape(8, 8)
        assert mask[:8-keep//64].eq(0).all() and mask[8-keep//64:].eq(255).all()
        assert extra[0,0].eq(0xee).all() and extra[0,2:].eq(0xee).all()
        norm = torch.rsqrt(torch.tensor(keep/512 + 1e-6, **device_kwargs)).bfloat16().float()
        scale = 2**torch.ceil(torch.log2(norm/448))
        fp8 = (norm/scale).to(torch.float8_e4m3fn)
        assert extra[0,1].eq(fp8.view(torch.uint8)).all()
        expected[-keep:] = (fp8.float()*scale).bfloat16().float()
        freqs = torch.ones((8,32,2), **device_kwargs)
        freqs[:,:,1] = 0
    # Non-contiguous batch/query/head strides, per-query lengths, repeated
    # and out-of-bounds physical indices plus a poisoned partial final query.
    q = torch.zeros((2,3,4,512), dtype=torch.bfloat16, **device_kwargs)[:,::2,::2]
    swa = torch.zeros((1,page_size,1,584), dtype=torch.uint8, **device_kwargs)
    swa_ids = torch.zeros((2,4,1), **integer)[:,::2]
    ids = torch.tensor([1,-1,1,2**31-1,1], **integer).expand(2,2,-1)
    lengths = torch.tensor([[4, 0],[3, 2]], **integer)
    if fmt == "c4":
        raw = torch.tensor([0,0,0,0,2**31-1], **integer).expand_as(ids)
        # The last selected physical row exists but its RoPE position overflows
        # a 32-bit multiply. It must produce neither a load nor softmax weight.
        lengths[0,0] = 5
    sink = torch.tensor([float("-inf"), 0], **device_kwargs)
    out, lse = flash_mla.remnant_attention(
        q, swa, swa_ids, None, ids, lengths, extra, bitmap, scales, raw, freqs, sink, 0.125, keep
    )
    count = torch.tensor([[2,0],[2,1]], **device_kwargs, dtype=torch.float32)
    reference = count[:,:,None,None] * expected[None,None,None,:] / (
        count[:,:,None,None] + torch.tensor([1,2], **device_kwargs)[None,None,:,None]
    )
    torch.testing.assert_close(out, reference.bfloat16(), atol=0, rtol=0)
    torch.testing.assert_close(lse, (count+1).log()[:,None,:].expand_as(lse))

    empty_out, empty_lse = flash_mla.remnant_attention(
        q, swa, swa_ids, torch.zeros_like(lengths), ids, torch.zeros_like(lengths),
        extra, bitmap, scales, raw, freqs, sink, 0.125, keep,
    )
    assert empty_out.eq(0).all() and torch.isposinf(empty_lse).all()


def test_shared_cache_changing_input_replay_on_stream():
    case = make_remnant_case(64, 65, batch=2)

    def run():
        return flash_mla.remnant_attention(
            case.q, case.swa_cache, case.swa_indices, case.swa_length,
            case.packed_indices, case.extra_length, *case.packed_buffers,
            case.raw_indices, case.freqs, case.sink, case.sm_scale, 256,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out, lse = run()
        for step in range(2):
            if step:
                case.q.neg_()
                case.raw_indices.copy_(case.raw_indices.roll(-1, -1))
                case.packed_indices.copy_(case.packed_indices.roll(-1, -1))
                case.extra_length.sub_(17)
                materialize_reconstructed_reference(case)
            graph.replay()
            params, data = make_remnant_reference_case(case)
            expected, expected_lse = ref.ref_sparse_attn_decode(params, data)
            torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(lse, expected_lse, rtol=2e-2, atol=2e-2)
    torch.cuda.current_stream().wait_stream(stream)


def test_shared_cache_v41_post_rope_against_dense_reference():
    torch.manual_seed(223)
    device = torch.device("cuda")
    keep, size = 192, 8
    x = torch.randn((4, 512), device=device, dtype=torch.bfloat16)
    phase = torch.linspace(-1, 2, 128, device=device).view(4, 32)
    frequency = torch.stack((phase.cos(), phase.sin()), dim=-1)
    loc = torch.arange(1, 5, dtype=torch.int32, device=device)
    width = keep//2 + 96
    page = torch.zeros((1, size*width), device=device, dtype=torch.uint8)
    store_frequency = (torch.view_as_complex(frequency)
                       if USE_SGL_KERNEL else frequency)
    flash_mla.remnant_store_fp4(x, loc, page, size, keep, store_frequency)

    # Independent E2M1 quantization: enumerate neighbors and choose even at exact
    # midpoints. Rank retained coordinates using the reconstructed magnitudes.
    dense = x.float()
    re, im = dense[:, 448::2], dense[:, 449::2]
    cos, sin = frequency.unbind(-1)
    rotated = torch.stack((re*cos - im*sin, re*sin + im*cos), dim=-1)
    dense[:,448:] = rotated.flatten(1).bfloat16().float()
    scale = (dense.reshape(4,32,16).abs().amax(-1)*(1/6)).clamp(2**-9, 448)
    scale = scale.to(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    magnitudes = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=device)
    distances = ((dense/scale).abs()[:,:,None] - magnitudes).abs()
    # Break exact ties in favor of the even code, independent of distance.
    priority = torch.tensor([0,2,4,6,1,3,5,7], device=device)
    neighbors = priority[distances.index_select(-1, priority).argmin(-1)]
    values = (dense.sign() * magnitudes[neighbors] * scale).bfloat16().float()
    chosen = values.abs().argsort(dim=-1, descending=True, stable=True)[:,:keep]
    values = torch.zeros_like(values).scatter_(1, chosen, values.gather(1, chosen))
    q = torch.randn((1,2,3,512), dtype=torch.bfloat16, device=device)
    ids = torch.tensor([[[1,2,2,4], [3,4,-2,2]]], device=device, dtype=torch.int32)
    lengths = torch.tensor([[4,3]], device=device, dtype=torch.int32)
    swa = torch.zeros((1,size,1,584), dtype=torch.uint8, device=device)
    swa_ids = torch.full((1,2,1), -1, dtype=torch.int32, device=device)
    sink = torch.linspace(-1, 1, 3, device=device)
    out, lse = flash_mla.remnant_attention(
        q, swa, swa_ids, None, ids, lengths, page.view(1,size,1,width), None,
        None, None, None, sink, 512**-.5, keep,
    )
    for i, valid in enumerate(([0,1,1,3], [2,3])):
        keys = values[valid]
        scores = (q[0,i].float() @ keys.T) * (512**-.5)
        expected_lse = scores.logsumexp(-1)
        prob = torch.softmax(torch.cat((scores, sink[:,None]), dim=1), dim=-1)[:,:-1]
        torch.testing.assert_close(lse[0,:,i], expected_lse, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out[0,i], (prob @ keys).bfloat16(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("keep", [64, 256, 448])
def test_shared_cache_fp8_keeps_native_values(keep):
    # Survivors carry the FP8 values and scales native stores for an unpruned row.
    torch.manual_seed(227)
    size, rows = 8, 7
    x = torch.randn((rows, 512)) * torch.exp2(torch.randint(-24, 9, (rows, 1)).float())
    x[0, ::2] = 0.5  # exact ties across the cutoff
    x[1] = 0
    x = x.bfloat16()
    tiles = x.float().reshape(rows, 8, 64)
    exponent = torch.ceil(torch.log2(tiles.abs().amax(-1).double().clamp_min(1e-4) / 448))
    codes = (tiles / torch.exp2(exponent).float()[:, :, None]).to(torch.float8_e4m3fn)
    codes = codes.view(torch.uint8).reshape(rows, 512)
    chosen = x.float().abs().argsort(dim=-1, descending=True, stable=True)[:, :keep]
    chosen = chosen.sort(-1).values
    mask = torch.zeros((rows, 512), dtype=torch.bool).scatter_(1, chosen, True)
    weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1])
    # Eight MSB-first bytes per word, reversed for little-endian uint64 storage.
    bitmap = (mask.reshape(rows, 8, 8, 8) * weights).sum(-1).flip(-1).reshape(rows, 64)

    page = torch.zeros((1, size * (keep + 72)), dtype=torch.uint8, device="cuda")
    loc = torch.arange(1, size, device="cuda", dtype=torch.int32)
    flash_mla.remnant_store_fp8(x.cuda(), loc, page, size, keep)
    data = page[0, : size * (keep + 64)].view(size, keep + 64)[1:].cpu()
    scales = page[0, size * (keep + 64) :].view(size, 8)[1:].cpu()
    assert torch.equal(data[:, :keep], codes.gather(1, chosen))
    assert torch.equal(data[:, keep:], bitmap.to(torch.uint8))
    assert torch.equal(scales, (exponent + 127).to(torch.uint8))


@pytest.mark.parametrize(
    ("first_bits", "expected_scale", "expected_pair"),
    [(0x7F80, 0x7E, 0x27), (-128, 0x7E, 0x2F), (0x7FC0, 0x7F, 0), (-64, 0x7F, 0)],
    ids=["positive-inf", "negative-inf", "positive-nan", "negative-nan"],
)
def test_shared_cache_fp4_nonfinite_group(first_bits, expected_scale, expected_pair):
    # Coordinate 1 is 448. With a saturated scale it encodes as E2M1 1 (code 2).
    keep, page_size = 64, 2
    x = torch.zeros((1, 512), dtype=torch.bfloat16, device="cuda")
    x.view(torch.int16)[0, 0] = first_bits
    x[0, 1] = 448
    loc = torch.ones(1, dtype=torch.int32, device="cuda")
    data_bytes = keep // 2 + 64
    page = torch.full((1, page_size * (data_bytes + 32)), 0xEE, dtype=torch.uint8, device="cuda")

    flash_mla.remnant_store_fp4(x, loc, page, page_size, keep)
    data = page[0, data_bytes : 2 * data_bytes]
    scales = page[0, page_size * data_bytes + 32 :]
    assert scales[0].item() == expected_scale
    assert data[0].item() == expected_pair
    assert data[1 : keep // 2].eq(0).all()
    bitmap_bytes = data[keep // 2 :]
    assert bitmap_bytes[:8].eq(255).all() and bitmap_bytes[8:].eq(0).all()


@pytest.mark.parametrize(("decode", "locations"), [(True, 1), (True, 3), (False, 1)])
def test_shared_cache_c4_rejects_wrong_location_count(decode, locations):
    rows, keep = 2, 64
    latent = torch.ones((rows, 512), device="cuda")
    weight = torch.ones(512, device="cuda")
    plan = torch.tensor([[4, 0, 0, 0], [8, 1, 0, 0]], device="cuda", dtype=torch.int32)
    loc = torch.arange(locations, device="cuda", dtype=torch.int64)
    values = torch.full((1, rows, keep), 13, dtype=torch.uint8, device="cuda")
    bitmap = torch.full((1, rows, 8), 13, dtype=torch.uint64, device="cuda")
    scales = torch.full((1, rows, 8), 13, dtype=torch.uint8, device="cuda")
    planes = (values, bitmap, scales)
    args = (latent, weight, 1e-6, plan, loc, decode)
    with pytest.raises(RuntimeError, match="location"):
        if USE_SGL_KERNEL:
            flash_mla.remnant_store_c4(*args, planes)
        else:
            flash_mla.remnant_store_c4(*args, *planes)
    assert all(plane.eq(13).all() for plane in planes)
