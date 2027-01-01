"""GPU & CPU tests for compressed PCIe DMA streaming codecs, fused Add+RMSNorm, and DCP nanosleep."""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie import _dma_kernels as dk
from b12x.comm.pcie import pcie_dma


def _ref_add_rms_norm(
    res: torch.Tensor,
    delta_bf16: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    round_before_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    res_new = (res.float() + delta_bf16.float()).to(torch.bfloat16)
    rf = res_new.float()
    inv_rms = torch.rsqrt((rf * rf).mean(dim=-1, keepdim=True) + eps)
    normed = rf * inv_rms
    if round_before_weight:
        normed = normed.to(torch.bfloat16).float()
    norm_out = (normed * weight.float()).to(torch.bfloat16)
    return res_new, norm_out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("wire_mode", "codec"),
    [("i8_ring", "i8"), ("ring", "e4m3"), ("mx_ring", "mx")],
)
def test_dma_codec_streaming_and_fused_add_rms_norm_gpu(
    wire_mode: str, codec: str
) -> None:
    pytest.importorskip("cutlass")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    launchers = dk.compile_launchers(world_size=4, wire_mode=wire_mode)
    kernels = dk.DmaKernels(ipc=None)
    kernels.install(launchers)
    suffix = "" if codec == "e4m3" else f"_{codec}"
    q_fn = getattr(kernels, f"dma_quant{suffix}")
    dq_fn = getattr(kernels, f"dma_dequant_store{suffix}")
    daq_fn = getattr(kernels, f"dma_dequant_add_quant{suffix}")
    rms_fn = getattr(kernels, f"dma_dequant_add_rms_norm{suffix}")

    for rows, hidden, pad_bytes in [
        (1, 128, 0),
        (3, 128, 4),
        (7, 384, 4),
        (16, 6144, 0),
        (128, 6144, 0),
    ]:
        elems = rows * hidden
        blocks = elems // 128
        gen = torch.Generator(device=device).manual_seed(100 + rows + hidden)
        src = (
            torch.randn(
                rows, hidden, dtype=torch.bfloat16, device=device, generator=gen
            )
            * 2.5
        )
        if rows >= 3:
            src[0].zero_()
            src[1, 17] = 311.0
            src[2, 5] = -0.0002
        local = (
            torch.randn(
                rows, hidden, dtype=torch.bfloat16, device=device, generator=gen
            )
            * 1.5
        )
        res = (
            torch.randn(
                rows, hidden, dtype=torch.bfloat16, device=device, generator=gen
            )
            * 3.0
        )
        weight = (
            torch.randn(hidden, dtype=torch.bfloat16, device=device, generator=gen)
            * 0.5
            + 1.0
        )

        p_buf = torch.empty(elems + pad_bytes + 16, dtype=torch.uint8, device=device)
        p_in = p_buf[pad_bytes : pad_bytes + elems]
        s_dtype = torch.uint8 if codec == "mx" else torch.float32
        s_len = blocks * (4 if codec == "mx" else 1)
        s_in = torch.empty(s_len, dtype=s_dtype, device=device)
        p_buf2 = torch.empty(elems + pad_bytes + 16, dtype=torch.uint8, device=device)
        p_out = p_buf2[pad_bytes : pad_bytes + elems]
        s_out = torch.empty_like(s_in)
        dq_out = torch.empty_like(src)
        daq_bf16 = torch.empty_like(src)
        dq_sum = torch.empty_like(src)

        q_fn(src.data_ptr(), p_in.data_ptr(), s_in.data_ptr(), elems)
        dq_fn(dq_out.data_ptr(), p_in.data_ptr(), s_in.data_ptr(), elems)
        daq_fn(
            daq_bf16.data_ptr(),
            local.data_ptr(),
            p_in.data_ptr(),
            s_in.data_ptr(),
            p_out.data_ptr(),
            s_out.data_ptr(),
            elems,
            True,
        )
        dq_fn(dq_sum.data_ptr(), p_out.data_ptr(), s_out.data_ptr(), elems)
        torch.cuda.synchronize(device)

        assert torch.isfinite(dq_out).all()
        if rows >= 3:
            assert (dq_out[0] == 0).all()
        # Verify bit-exact decode parity for dequant_store and <=1 BF16 ULP
        # (from FP32 FMA contraction on BF16 halfway ties) for dequant_add_quant.
        if codec == "i8":
            decoded_f32 = (
                p_in.view(torch.int8).float().view(-1, 128) * s_in.view(-1, 1)
            ).view(rows, hidden)
        elif codec == "e4m3":
            decoded_f32 = (
                p_in.view(torch.float8_e4m3fn).float().view(-1, 128) * s_in.view(-1, 1)
            ).view(rows, hidden)
        else:
            sc_f32 = torch.ldexp(
                torch.ones_like(s_in, dtype=torch.float32), s_in.to(torch.int32) - 127
            )
            decoded_f32 = (
                p_in.view(torch.float8_e4m3fn).float().view(-1, 32) * sc_f32.view(-1, 1)
            ).view(rows, hidden)
        assert torch.equal(dq_out, decoded_f32.to(torch.bfloat16))
        ref_sum = (local.float() + decoded_f32).to(torch.bfloat16)
        max_bf16_ulp = (
            (
                daq_bf16.view(torch.int16).to(torch.int32)
                - ref_sum.view(torch.int16).to(torch.int32)
            )
            .abs()
            .max()
            .item()
        )
        assert max_bf16_ulp <= 1, f"{codec} pad={pad_bytes} max_bf16_ulp={max_bf16_ulp}"

        for rbw in (True, False):
            res_out = torch.empty_like(res)
            norm_out = torch.empty_like(res)
            rms_fn(
                res_out.data_ptr(),
                norm_out.data_ptr(),
                res.data_ptr(),
                weight.data_ptr(),
                p_out.data_ptr(),
                s_out.data_ptr(),
                rows,
                hidden,
                1e-5,
                rbw,
            )
            torch.cuda.synchronize(device)
            ref_res, ref_norm = _ref_add_rms_norm(res, dq_sum, weight, 1e-5, rbw)
            assert torch.equal(res_out, ref_res)
            max_abs = (norm_out.float() - ref_norm.float()).abs().max().item()
            assert max_abs <= 0.03125, f"{codec} rbw={rbw} max_abs={max_abs}"
            torch.testing.assert_close(norm_out, ref_norm, atol=0.03125, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dma_codec_and_fused_rms_zero_local_spills_cuobjdump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("cutlass")
    from b12x._lib import compiler as b12x_compiler
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    with tempfile.TemporaryDirectory() as td:
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", td)
        b12x_compiler.clear_compile_cache()
        for fn in (
            dk._compiled_quant,
            dk._compiled_dequant_store,
            dk._compiled_dequant_add_quant,
            dk._compiled_dequant_add_rms_norm,
        ):
            fn.cache_clear()
        torch.cuda.set_device(0)
        dk.compile_launchers(world_size=4, wire_mode="i8_ring")

        checked = 0
        for obj_path in sorted(pathlib.Path(td).rglob("*.o")):
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                cp = pathlib.Path(td) / f"{obj_path.stem}_{idx}.cubin"
                cp.write_bytes(cubin)
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cp)], text=True
                )
                if any(
                    k in res
                    for k in (
                        "QuantLaunch",
                        "DequantStoreLaunch",
                        "DequantAddQuantLaunch",
                        "DequantAddRmsNormLaunch",
                    )
                ):
                    checked += 1
                    m_local = re.search(r"LOCAL:(\d+)", res)
                    assert m_local is not None and int(m_local.group(1)) == 0, res
        assert checked >= 5, f"expected >=5 codec cubins checked, got {checked}"


@pytest.mark.parametrize(
    "fp8_mode,expected_waits", [("i8_ring", []), ("i8", [0, 1, 2])]
)
def test_memop_compressed_ring_ag_wait_relaxation_and_fused_rms_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    fp8_mode: str,
    expected_waits: list[int],
) -> None:
    waited_events: list[int] = []
    ops: list[tuple[str, int]] = []

    class _FakeEvent:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def record(self, stream) -> None:
            del stream

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, ev) -> None:
            if self.name == "main":
                waited_events.append(ev.idx)

        def wait_stream(self, other) -> None:
            del other

    main_stream = _FakeStream("main")
    copy_stream = _FakeStream("copy")
    flag_stream = _FakeStream("flag")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev=None: None)

    ch = object.__new__(pcie_dma.PCIeDmaAllReduce)
    ch.world_size = 4
    ch.rank = 1
    ch.device = torch.device("cpu")
    ch._closed = False
    ch.all_reduce_capable = True
    ch.half_slot_all_reduce = False
    ch.max_bytes = 64 << 20
    ch.min_bytes = 0
    ch.all_reduce_max_bytes = 64 << 20
    ch.shard_capacity = 16 << 20
    ch._fp8 = fp8_mode
    ch._fp8_stage = torch.empty(4 * 8192, dtype=torch.uint8)
    ch._fp8_stage_stride = 8192
    ch._pieces_override = 1
    ch._use_memop_sync = True
    ch._copy_stream = copy_stream
    ch._flag_stream = flag_stream
    ch._input_ready = _FakeEvent(-1)
    ch._ag_ready = _FakeEvent(-2)
    ch._piece_events = [_FakeEvent(2000 + i) for i in range(pcie_dma.MAX_PIECES)]
    ch._a2a_qdone = [_FakeEvent(3000 + i) for i in range(pcie_dma.MAX_PIECES)]
    ch._sent_events = [_FakeEvent(i) for i in range(pcie_dma.FLAG_SLOTS)]
    ch._copied_events = [_FakeEvent(1000 + i) for i in range(pcie_dma.FLAG_SLOTS)]
    ch._scratch_slots = 6
    ch._const_one = torch.ones(1, dtype=torch.int32)
    ch._ar_scratch_ptr = lambda owner, step: 0x100000 + owner * 0x10000 + step * 0x1000
    ch._flag_ptr = lambda r, s: 0x200000 + r * 0x1000 + s * 128
    ch._wait_flags = lambda slots, use_memop: ops.append(("wait_flags", slots[0]))
    ch._finish_done_barrier = lambda *a, **k: ops.append(("done_barrier", 0))
    ch._kernels = SimpleNamespace(
        dma_copy=lambda dst, src, nbytes: ops.append(("copy", nbytes)),
        dma_add=lambda dst, a, b, n, dc: ops.append(("add", n)),
        dma_sm_copy=lambda dst, src, nbytes: ops.append(("sm_copy", nbytes)),
        dma_quant_i8=lambda *a: ops.append(("quant_i8", a[3])),
        dma_dequant_store_i8=lambda *a: ops.append(("dequant_store_i8", a[3])),
        dma_dequant_add_quant_i8=lambda *a: ops.append(("dequant_add_quant_i8", a[6])),
        dma_dequant_add_rms_norm_i8=lambda *a: ops.append(
            ("dequant_add_rms_norm_i8", a[6])
        ),
    )

    inp = torch.empty((8, 128), dtype=torch.bfloat16)
    out = torch.empty_like(inp)
    ch._run_prepared_ring(inp, out)
    assert waited_events == expected_waits

    # Verify supports_fused_add_rms_norm and fused epilogue dispatch on i8_ring.
    if fp8_mode == "i8_ring":
        assert ch.supports_fused_add_rms_norm(inp) is True
        assert (
            ch.supports_fused_add_rms_norm(torch.empty((6, 128), dtype=torch.bfloat16))
            is False
        )
        ops.clear()
        res = torch.empty_like(inp)
        weight = torch.empty((128,), dtype=torch.bfloat16)
        res_out = torch.empty_like(inp)
        norm_out = torch.empty_like(inp)
        state = SimpleNamespace(require_runtime=lambda _r: None)
        ch._run_prepared_fused_add_rms_norm(
            inp,
            res,
            weight,
            eps=1e-5,
            res_out=res_out,
            norm_out=norm_out,
            round_before_weight=True,
            state=state,
        )
        fused_calls = [op for op in ops if op[0] == "dequant_add_rms_norm_i8"]
        assert len(fused_calls) == 4  # 1 owner + 3 remote AG shards
        assert all(rows == 2 for _, rows in fused_calls)
        assert not any(op[0] == "dequant_store_i8" for op in ops)
    else:
        assert ch.supports_fused_add_rms_norm(inp) is False


def test_dcp_block_pair_barrier_contains_nanosleep() -> None:
    import inspect
    from b12x.comm.pcie import _dcp_cute_common as common

    src = inspect.getsource(common.block_pair_barrier)
    assert "_nanosleep(Uint32(1000))" in src


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dcp_kv_reconstruct_emits_nanosleep_and_zero_local_cuobjdump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("cutlass")
    from b12x._lib import compiler as b12x_compiler
    from b12x.comm.pcie import _dcp_kv_reconstruct_cute as recon
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    with tempfile.TemporaryDirectory() as td:
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", td)
        b12x_compiler.clear_compile_cache()
        recon._get_compiled_dcp_kv_reconstruct.cache_clear()
        torch.cuda.set_device(0)
        recon._get_compiled_dcp_kv_reconstruct(world_size=4, rank=0)

        checked = 0
        for obj_path in sorted(pathlib.Path(td).rglob("*.o")):
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                cp = pathlib.Path(td) / f"{obj_path.stem}_{idx}.cubin"
                cp.write_bytes(cubin)
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cp)], text=True
                )
                if "DCPKVReconstructLaunch" in res:
                    checked += 1
                    m_local = re.search(r"LOCAL:(\d+)", res)
                    assert m_local is not None and int(m_local.group(1)) == 0, res
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cp)], text=True
                    )
                    assert "NANOSLEEP" in sass, (
                        "expected NANOSLEEP in DCPKVReconstruct SASS"
                    )
        assert checked >= 1, "expected DCPKVReconstructLaunch cubin"
