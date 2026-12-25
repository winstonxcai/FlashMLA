"""CPU test for the two extension ABIs and symbolic attention outputs.

Only the production host registration source is built. CUDA registration and
execution stay in the SM90 suite.

Author: Winston Cai.
"""

import os
import platform
from pathlib import Path
import shlex
import subprocess
import sys

import pytest
import torch


@pytest.fixture(scope="module")
def host_libraries(tmp_path_factory):
    from torch.utils.cpp_extension import include_paths, library_paths

    source = Path(__file__).resolve().parents[1] / "csrc/api/remnant.cpp"
    build = tmp_path_factory.mktemp("remnant-dispatch")
    libraries = []
    for owner in ("flash_mla", "sgl_kernel"):
        library = build / f"{owner}.so"
        flags = ["-DFLASH_MLA_LIBTORCH_ONLY"] if owner == "sgl_kernel" else []
        if sys.platform == "darwin":
            flags += ["-arch", platform.machine()]
        subprocess.run(
            [
                *shlex.split(os.environ.get("CXX", "c++")), "-std=c++20", "-shared", "-fPIC",
                f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
                *flags, *(f"-I{p}" for p in include_paths()), str(source),
                *(f"-L{p}" for p in library_paths()), "-ltorch_cpu", "-lc10", "-o", str(library),
            ],
            check=True,
            timeout=120,
        )
        libraries.append(library)
    return libraries


@pytest.mark.parametrize("reverse", [False, True], ids=["standalone-first", "serving-first"])
def test_package_dispatch(host_libraries, reverse):
    # Registrations are process-global. Each import order needs a fresh process.
    libraries = host_libraries[::-1] if reverse else host_libraries
    subprocess.run([sys.executable, __file__, *libraries], check=True, timeout=120)


class Attention(torch.nn.Module):
    def __init__(self, owner):
        super().__init__()
        self.op = getattr(torch.ops, owner).remnant_attention.default

    def forward(self, q, pages, ids):
        return self.op(q, pages, ids, None, ids, None, pages, None, None, None, None, None, 0.125, 256)


def check_bindings(libraries):
    from torch._subclasses.fake_tensor import FakeTensorMode

    owners = [Path(library).stem for library in libraries]
    for index, (library, owner) in enumerate(zip(libraries, owners)):
        torch.ops.load_library(library)
        ops = getattr(torch.ops, owner)
        for name in ("remnant_store_c4", "remnant_store_fp4", "remnant_store_fp8", "remnant_attention"):
            assert getattr(ops, name).default._schema.name == f"{owner}::{name}"
            if index == 0:
                assert not hasattr(getattr(torch.ops, owners[1]), name)

    # Distinct CPU doubles make incorrect cross-package dispatch observable.
    libraries = [torch.library.Library(owner, "IMPL", "CPU") for owner in owners]
    for tag, library in enumerate(libraries):
        def attention_cpu(q, *args, tag=tag):
            return torch.full_like(q, tag), q.new_zeros(q.shape[:3]).transpose(1, 2).float()

        library.impl("remnant_attention", attention_cpu)

    q = torch.empty(2, 3, 8, 512, dtype=torch.bfloat16)
    pages = torch.empty(1, 2, 1, 584, dtype=torch.uint8)
    ids = torch.zeros(2, 3, 1, dtype=torch.int32)
    for tag, owner in enumerate(owners):
        model = Attention(owner)
        out, _ = torch.compile(model, fullgraph=True, backend="eager")(q, pages, ids)
        assert torch.all(out == tag)
        with FakeTensorMode() as mode:
            out, lse = model(*(mode.from_tensor(x) for x in (q, pages, ids)))
            assert out.shape == q.shape and out.dtype == torch.bfloat16
            assert lse.shape == (2, 8, 3) and lse.dtype == torch.float32
            assert out.is_contiguous() and lse.is_contiguous()

        batch, query = torch.export.Dim("batch"), torch.export.Dim("query")
        shape = {0: batch, 1: query}
        program = torch.export.export(model, (q, pages, ids), dynamic_shapes=(shape, {}, shape))
        assert any(node.target == model.op for node in program.graph.nodes)

        latent = torch.empty(2, 512, device="meta")
        weight = latent[0]
        plan = torch.empty(2, 4, dtype=torch.int32, device="meta")
        values = torch.empty(1, 2, 256, dtype=torch.uint8, device="meta")
        bitmap = torch.empty(1, 2, 8, dtype=torch.uint64, device="meta")
        scales = torch.empty_like(bitmap, dtype=torch.uint8)
        for decode, count, valid in [(True, 1, False), (True, 2, True), (True, 3, False),
                                     (False, 1, False), (False, 2, True), (False, 3, True)]:
            locations = torch.empty(count, dtype=torch.int64, device="meta")
            args = (latent, weight, 1e-6, plan, locations, decode, values, bitmap, scales)
            if valid:
                assert getattr(torch.ops, owner).remnant_store_c4(*args) is None
            else:
                with pytest.raises(RuntimeError, match="location per compressor row"):
                    getattr(torch.ops, owner).remnant_store_c4(*args)


if __name__ == "__main__":
    check_bindings(sys.argv[1:])
