#!/usr/bin/env python3
"""Standalone Triton NVLS ``multimem.st`` symmetric-memory AllGather harness.

Self-contained PyTorch + Triton implementation, correctness suite, CUDA Graph
microbenchmark (vs NCCL ``dist.all_gather``), PTX/SASS dumper, and Nsight
Compute (NCU) target for a single-buffered, entry/exit-barriered NVLink Switch
(NVLS) multicast AllGather over ``torch.distributed._symmetric_memory``.

Why entry + exit blockwise barriers on a single symmetric buffer:
- A single buffer avoids double-buffer parity inversion when CUDA Graphs with
  an odd number of collective calls are replayed repeatedly.
- The entry barrier guarantees all peers finished reading the previous call's
  output before any rank overwrites the multicast buffer; the exit barrier
  publishes all writes with acquire-release visibility.

Usage (requires >= 2 SM90+ NVLS-capable GPUs, power-of-two world size):
  torchrun --standalone --nproc_per_node=8 \\
    experiments/ops/triton/nvls_symm_mem_allgather_profile.py --mode verify

  torchrun --standalone --nproc_per_node=8 \\
    experiments/ops/triton/nvls_symm_mem_allgather_profile.py --mode bench

  torchrun --standalone --nproc_per_node=8 \\
    experiments/ops/triton/nvls_symm_mem_allgather_profile.py --mode dump \\
    --out-dir /tmp/poiesis/nvls_ag/ptx_sass

  ncu --target-processes all --replay-mode application \\
    --profile-from-start off --kernel-name _nvls_symm_mem_allgather_kernel \\
    -o /tmp/poiesis/nvls_ag/ncu_report \\
    torchrun --standalone --nproc_per_node=8 \\
      experiments/ops/triton/nvls_symm_mem_allgather_profile.py \\
      --mode ncu --ncu-rows 256 --cols 4096
"""

from __future__ import annotations

import argparse
import logging
import os
import pathlib
import socket
import statistics
import subprocess
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK_THREADS = 1024
_MIN_BLOCKS = 4
_MAX_BLOCKS = 128
_UNROLL = 4
_DEFAULT_MAX_BYTES = 160 * 1024 * 1024

_NVLS_AG_STATES: dict[tuple[object, int], object] = {}
_LAST_COMPILED_KERNEL: Any = None


# ---------------------------------------------------------------------------
# Low-level PTX helpers for NVLS multicast stores and cross-GPU spin barriers
# ---------------------------------------------------------------------------


@triton.jit
def _local_cached_ld_128(in_ptr, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $5, 1;
            @!%p0 bra zero;
            ld.global.v4.b32 {$0, $1, $2, $3}, [$4];
            bra end;
            zero:
            mov.b32 $0, 0;
            mov.b32 $1, 0;
            mov.b32 $2, 0;
            mov.b32 $3, 0;
            end:
        }
        """,
        "=r,=r,=r,=r,l,r",
        args=[in_ptr, mask.to(tl.int32)],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _multimem_st_128(multicast_ptrs, x, y, z, w, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $6, 1;
            @!%p0 bra end;
            multimem.st.relaxed.sys.global.v4.f32 [$1], {$2, $3, $4, $5};
            end:
        }
        """,
        "=r,l,r,r,r,r,r",
        args=[multicast_ptrs, x, y, z, w, mask.to(tl.int32)],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _get_tid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %tid.x;
        mov.u32 $1, %tid.y;
        mov.u32 $2, %tid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_ntid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %ntid.x;
        mov.u32 $1, %ntid.y;
        mov.u32 $2, %ntid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_flat_tid():
    tid_x, tid_y, tid_z = _get_tid()
    ntid_x, ntid_y, _ = _get_ntid()
    return tid_z * ntid_y * ntid_x + tid_y * ntid_x + tid_x


@triton.jit
def _sync_threads():
    tl.inline_asm_elementwise(
        "bar.sync 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _send_signal(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            send_signal:
                atom.global.relaxed.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                setp.eq.u32 %p0, %tmp32_0, 0;
                @!%p0 bra send_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _send_signal_release(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            send_signal:
                atom.global.release.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                setp.eq.u32 %p0, %tmp32_0, 0;
                @!%p0 bra send_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_signal(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            wait_signal:
                atom.global.sys.relaxed.cas.b32 %tmp32_0, [$1], 1, 0;
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_signal_acquire(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            wait_signal:
                atom.global.sys.acquire.cas.b32 %tmp32_0, [$1], 1, 0;
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _blockwise_barrier(
    signal_pad_ptrs,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    sem: tl.constexpr,
):
    block_id = (
        tl.program_id(2) * tl.num_programs(1) * tl.num_programs(0)
        + tl.program_id(1) * tl.num_programs(0)
        + tl.program_id(0)
    )
    flat_tid = _get_flat_tid()

    remote_ranks = tl.arange(0, world_size)
    signal_pad_ptrs = signal_pad_ptrs.to(tl.pointer_type(tl.uint64))
    remote_signal_pad_addrs = tl.load(signal_pad_ptrs + remote_ranks).to(
        tl.pointer_type(tl.uint32)
    )
    send_addrs = remote_signal_pad_addrs + block_id * world_size + rank

    local_signal_pad_addr = tl.load(signal_pad_ptrs + rank).to(
        tl.pointer_type(tl.uint32)
    )
    wait_addrs = local_signal_pad_addr + block_id * world_size + remote_ranks

    if flat_tid < world_size:
        if sem == "relaxed":
            _send_signal(send_addrs)
            _wait_signal(wait_addrs)
        else:
            _send_signal_release(send_addrs)
            _wait_signal_acquire(wait_addrs)


@triton.jit
def _nvls_symm_mem_allgather_kernel(
    input_ptr,
    multicast_ptr,
    signal_pad_ptr,
    local_chunks,
    chunk_offset,
    BLOCK_SIZE: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
):
    """Single-buffered, entry/exit-barriered NVLS multicast AllGather kernel.

    Copies ``local_chunks`` 16-byte chunks from ``input_ptr`` to
    ``multicast_ptr[chunk_offset : chunk_offset + local_chunks]`` across all
    ranks in one NVLink Switch multicast pass using 64-bit chunk addressing.
    """
    _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="relaxed")
    _sync_threads()

    pid = tl.program_id(axis=0).to(tl.int64)
    tid = _get_flat_tid().to(tl.int64)
    num_progs = tl.num_programs(axis=0).to(tl.int64)
    local_chunks_i64 = tl.cast(local_chunks, tl.int64)
    chunk_offset_i64 = tl.cast(chunk_offset, tl.int64)
    stride = num_progs * (BLOCK_SIZE * 4)
    in_u64 = input_ptr.to(tl.pointer_type(tl.uint64))
    mc_u64 = multicast_ptr.to(tl.int64).to(tl.pointer_type(tl.uint64))
    block_start = pid * (BLOCK_SIZE * 4)
    while block_start < local_chunks_i64:
        c0 = block_start + tid
        c1 = c0 + BLOCK_SIZE
        c2 = c0 + 2 * BLOCK_SIZE
        c3 = c0 + 3 * BLOCK_SIZE
        m0 = c0 < local_chunks_i64
        m1 = c1 < local_chunks_i64
        m2 = c2 < local_chunks_i64
        m3 = c3 < local_chunks_i64
        x0, y0, z0, w0 = _local_cached_ld_128(in_u64 + c0 * 2, m0)
        x1, y1, z1, w1 = _local_cached_ld_128(in_u64 + c1 * 2, m1)
        x2, y2, z2, w2 = _local_cached_ld_128(in_u64 + c2 * 2, m2)
        x3, y3, z3, w3 = _local_cached_ld_128(in_u64 + c3 * 2, m3)
        _multimem_st_128(mc_u64 + (chunk_offset_i64 + c0) * 2, x0, y0, z0, w0, m0)
        _multimem_st_128(mc_u64 + (chunk_offset_i64 + c1) * 2, x1, y1, z1, w1, m1)
        _multimem_st_128(mc_u64 + (chunk_offset_i64 + c2) * 2, x2, y2, z2, w2, m2)
        _multimem_st_128(mc_u64 + (chunk_offset_i64 + c3) * 2, x3, y3, z3, w3, m3)
        block_start += stride

    _sync_threads()
    _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="acq_rel")


# ---------------------------------------------------------------------------
# Consensus-validated symmetric memory state management
# ---------------------------------------------------------------------------


@dataclass
class NvlsSymmMemAllGatherState:
    rank: int
    world_size: int
    max_bytes: int
    max_blocks: int
    buf: torch.Tensor
    hdl: Any


def _num_blocks(chunks: int, max_blocks: int = _MAX_BLOCKS) -> int:
    return max(
        min(_MIN_BLOCKS, max_blocks),
        min(max_blocks, triton.cdiv(chunks, _BLOCK_THREADS * _UNROLL)),
    )


def _state_key(dev_group: Any, device_index: int) -> tuple[object, int]:
    group_name = getattr(dev_group, "group_name", None)
    return (group_name if group_name is not None else id(dev_group), device_index)


def clear_nvls_allgather_states() -> None:
    """Release all cached symmetric-memory states."""
    _NVLS_AG_STATES.clear()


def _local_host_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id", "r", encoding="utf-8") as f:
            boot_id = f.read().strip()
            if boot_id:
                return boot_id
    except OSError:
        pass
    return socket.gethostname()


def _all_gather_object(cpu_group: Any, world_size: int, obj: Any) -> list[Any]:
    objs = [None] * world_size
    dist.all_gather_object(objs, obj, group=cpu_group)
    return objs


def _init_nvls_state(
    dev_group: Any,
    cpu_group: Any,
    rank: int,
    world_size: int,
    device: torch.device,
    max_bytes: int,
) -> NvlsSymmMemAllGatherState | bool:
    """Collectively verify hardware, allocate symmetric memory, and rendezvous."""
    import torch.distributed._symmetric_memory as symm_mem

    local_capable = False
    local_sms = 0
    try:
        if torch.version.cuda is not None and torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(device)
            if major >= 9:
                has_mc = getattr(
                    getattr(symm_mem, "_SymmetricMemory", None),
                    "has_multicast_support",
                    None,
                )
                if has_mc is not None:
                    from torch._C._autograd import DeviceType

                    mc_ok = bool(has_mc(DeviceType.CUDA, device.index))
                else:
                    mc_ok = True
                if mc_ok:
                    local_capable = True
                    local_sms = int(
                        torch.cuda.get_device_properties(device).multi_processor_count
                    )
    except Exception as exc:
        logger.debug("NVLS multicast capability probe failed: %s", exc)

    infos = _all_gather_object(
        cpu_group, world_size, (local_capable, local_sms, max_bytes, _local_host_id())
    )
    if not all(info[0] and info[1] > 0 and info[2] > 0 for info in infos):
        return False
    if len({info[3] for info in infos}) != 1:
        logger.warning(
            "NVLS AllGather disabled: ranks span multiple hosts without MNNVL fabric"
        )
        return False

    agreed_sms = min(info[1] for info in infos)
    agreed_max_bytes = min(info[2] for info in infos)

    buf = None
    try:
        pad_bytes = _MAX_BLOCKS * world_size * 4
        symm_mem.set_signal_pad_size(max(symm_mem.get_signal_pad_size(), pad_bytes))
        with torch.inference_mode(False), torch.no_grad():
            buf = symm_mem.empty((agreed_max_bytes,), dtype=torch.uint8, device=device)
    except Exception as exc:
        logger.warning("NVLS AllGather buffer allocation failed: %s", exc)
        buf = None

    if not all(_all_gather_object(cpu_group, world_size, buf is not None)):
        buf = None
        return False

    try:
        hdl = symm_mem.rendezvous(buf, group=dev_group)
    except Exception as exc:
        logger.warning("NVLS AllGather rendezvous failed: %s", exc)
        buf = None
        return False

    eff_pad = getattr(hdl, "signal_pad_size", symm_mem.get_signal_pad_size())
    local_max_blocks = min(_MAX_BLOCKS, agreed_sms, eff_pad // (world_size * 4))
    local_valid = (
        getattr(hdl, "multicast_ptr", 0) != 0
        and getattr(hdl, "rank", -1) == rank
        and getattr(hdl, "world_size", -1) == world_size
        and local_max_blocks >= 1
    )
    post_votes = _all_gather_object(
        cpu_group, world_size, (local_valid, local_max_blocks)
    )
    if not all(v for v, _ in post_votes):
        buf = None
        hdl = None
        return False

    agreed_max_blocks = min(mb for _, mb in post_votes)
    return NvlsSymmMemAllGatherState(
        rank=rank,
        world_size=world_size,
        max_bytes=agreed_max_bytes,
        max_blocks=agreed_max_blocks,
        buf=buf,
        hdl=hdl,
    )


def try_nvls_all_gather(
    tensor: torch.Tensor,
    dev_group: Any,
    cpu_group: Any,
    rank: int,
    world_size: int,
    *,
    max_bytes: int = _DEFAULT_MAX_BYTES,
) -> torch.Tensor | None:
    """Execute NVLS ``multimem.st`` AllGather along dim 0, or return ``None``."""
    if (
        world_size <= 1
        or (world_size & (world_size - 1)) != 0
        or not tensor.is_cuda
        or tensor.dtype != torch.int32
    ):
        return None
    local_bytes = tensor.nbytes
    total_bytes = local_bytes * world_size
    if local_bytes == 0 or local_bytes % 16 != 0 or total_bytes > max_bytes:
        return None

    key = _state_key(dev_group, tensor.device.index)
    state = _NVLS_AG_STATES.get(key)
    if state is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        state = _init_nvls_state(
            dev_group, cpu_group, rank, world_size, tensor.device, max_bytes
        )
        _NVLS_AG_STATES[key] = state
        try:
            weakref.finalize(dev_group, _NVLS_AG_STATES.pop, key, None)
        except TypeError:
            pass
    if not state or total_bytes > state.max_bytes:
        return None

    # Enforce contiguity and 16-byte alignment locally so ranks never diverge
    # into different collectives based on rank-local virtual addresses.
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if tensor.data_ptr() % 16 != 0:
        tensor = tensor.clone()

    local_chunks = local_bytes // 16
    grid = (_num_blocks(local_chunks, state.max_blocks),)
    global _LAST_COMPILED_KERNEL
    _LAST_COMPILED_KERNEL = _nvls_symm_mem_allgather_kernel[grid](
        input_ptr=tensor,
        multicast_ptr=state.hdl.multicast_ptr,
        signal_pad_ptr=state.hdl.signal_pad_ptrs_dev,
        local_chunks=local_chunks,
        chunk_offset=state.rank * local_chunks,
        BLOCK_SIZE=_BLOCK_THREADS,
        RANK=state.rank,
        WORLD_SIZE=state.world_size,
        num_warps=_BLOCK_THREADS // 32,
    )
    return (
        state.buf[:total_bytes]
        .view(torch.int32)
        .view(world_size * tensor.shape[0], *tensor.shape[1:])
    )


# ---------------------------------------------------------------------------
# Verification, microbenchmark, PTX/SASS dump, and NCU profiling harness
# ---------------------------------------------------------------------------


def _nccl_all_gather(
    tensor: torch.Tensor, dev_group: Any, world_size: int, out: torch.Tensor
) -> torch.Tensor:
    dist.all_gather_into_tensor(out, tensor, group=dev_group)
    return out


def run_verify(
    dev_group: Any,
    cpu_group: Any,
    rank: int,
    world_size: int,
    rows_list: list[int],
    cols: int,
    max_bytes: int,
) -> None:
    device = torch.device(f"cuda:{rank}")
    # 1. Bit-exact parity across shapes (including int32 bit patterns / -1 / sign bits)
    for rows in rows_list:
        local_bytes = rows * cols * 4
        if local_bytes * world_size > max_bytes:
            continue
        inp = torch.randint(
            -(2**31), 2**31 - 1, (rows, cols), dtype=torch.int32, device=device
        )
        ref = torch.empty((world_size * rows, cols), dtype=torch.int32, device=device)
        _nccl_all_gather(inp, dev_group, world_size, ref)
        got = try_nvls_all_gather(
            inp, dev_group, cpu_group, rank, world_size, max_bytes=max_bytes
        )
        assert got is not None, f"NVLS AllGather unavailable for rows={rows}"
        assert torch.equal(got, ref), f"Bit-exact mismatch for rows={rows}"

    # 2. Single-rank 8-byte misaligned tensor (must clone locally without deadlock)
    mis_rows = 16
    if rank == 0:
        raw = torch.randint(
            -(2**31),
            2**31 - 1,
            (mis_rows * cols + 2,),
            dtype=torch.int32,
            device=device,
        )
        inp_m = raw[2:].view(mis_rows, cols)
        assert inp_m.is_contiguous() and inp_m.data_ptr() % 16 == 8
    else:
        inp_m = torch.randint(
            -(2**31), 2**31 - 1, (mis_rows, cols), dtype=torch.int32, device=device
        )
    ref_m = torch.empty((world_size * mis_rows, cols), dtype=torch.int32, device=device)
    _nccl_all_gather(inp_m, dev_group, world_size, ref_m)
    got_m = try_nvls_all_gather(
        inp_m, dev_group, cpu_group, rank, world_size, max_bytes=max_bytes
    )
    assert got_m is not None and torch.equal(got_m, ref_m), "Misaligned test failed"

    # 3. Odd-layer CUDA Graph replay (7 consecutive calls x 10 replays)
    cg_rows = rows_list[min(1, len(rows_list) - 1)]
    inp_cg = torch.randint(
        -(2**31), 2**31 - 1, (cg_rows, cols), dtype=torch.int32, device=device
    )
    outs = [
        torch.empty((world_size * cg_rows, cols), dtype=torch.int32, device=device)
        for _ in range(7)
    ]
    for i in range(7):
        got = try_nvls_all_gather(
            inp_cg, dev_group, cpu_group, rank, world_size, max_bytes=max_bytes
        )
        assert got is not None
        outs[i].copy_(got)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(7):
            got = try_nvls_all_gather(
                inp_cg, dev_group, cpu_group, rank, world_size, max_bytes=max_bytes
            )
            assert got is not None
            outs[i].copy_(got)

    ref_cg = torch.empty((world_size * cg_rows, cols), dtype=torch.int32, device=device)
    for step in range(10):
        inp_cg.fill_(rank * 1000 + step)
        graph.replay()
        torch.cuda.synchronize()
        _nccl_all_gather(inp_cg, dev_group, world_size, ref_cg)
        for i in range(7):
            assert torch.equal(outs[i], ref_cg), f"CG mismatch step={step} layer={i}"

    key = _state_key(dev_group, rank)
    st = _NVLS_AG_STATES[key]
    if rank == 0:
        print(
            f"[verify] PASS | world_size={world_size} cols={cols} rows={rows_list} "
            f"| max_bytes={st.max_bytes // (1024 * 1024)} MiB "
            f"| max_blocks={st.max_blocks} | odd-layer CG (7x10) + misaligned OK"
        )


def _time_cuda_graph(fn, warmup: int, iters: int, repeats: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()

    times_us = []
    for _ in range(repeats):
        dist.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times_us.append(start.elapsed_time(end) * 1000.0 / iters)
    return times_us


def run_bench(
    dev_group: Any,
    cpu_group: Any,
    rank: int,
    world_size: int,
    rows_list: list[int],
    cols: int,
    max_bytes: int,
    warmup: int,
    iters: int,
    repeats: int,
) -> None:
    device = torch.device(f"cuda:{rank}")
    if rank == 0:
        print(
            f"{'rows':>6} | {'total_MiB':>9} | {'NCCL_p50_us':>11} | "
            f"{'NVLS_p50_us':>11} | {'speedup':>7} | {'NVLS_algBW':>11} | {'NVLS_busBW':>11}"
        )
        print("-" * 86)

    for rows in rows_list:
        local_bytes = rows * cols * 4
        total_bytes = local_bytes * world_size
        if total_bytes > max_bytes:
            continue
        inp = torch.randint(
            -(2**31), 2**31 - 1, (rows, cols), dtype=torch.int32, device=device
        )
        nccl_out = torch.empty(
            (world_size * rows, cols), dtype=torch.int32, device=device
        )

        # Warmup symmetric state eagerly before CUDA Graph capture.
        got = try_nvls_all_gather(
            inp, dev_group, cpu_group, rank, world_size, max_bytes=max_bytes
        )
        assert got is not None

        nccl_us = _time_cuda_graph(
            lambda: _nccl_all_gather(inp, dev_group, world_size, nccl_out),
            warmup=warmup,
            iters=iters,
            repeats=repeats,
        )
        nvls_us = _time_cuda_graph(
            lambda: try_nvls_all_gather(
                inp, dev_group, cpu_group, rank, world_size, max_bytes=max_bytes
            ),
            warmup=warmup,
            iters=iters,
            repeats=repeats,
        )
        nccl_p50 = statistics.median(nccl_us)
        nvls_p50 = statistics.median(nvls_us)
        speedup = nccl_p50 / nvls_p50
        alg_bw = (total_bytes / 1e9) / (nvls_p50 * 1e-6)
        bus_bw = ((world_size - 1) * local_bytes / 1e9) / (nvls_p50 * 1e-6)
        if rank == 0:
            print(
                f"{rows:6d} | {total_bytes / (1024 * 1024):9.2f} | "
                f"{nccl_p50:11.2f} | {nvls_p50:11.2f} | {speedup:6.2f}x | "
                f"{alg_bw:8.1f} GB/s | {bus_bw:8.1f} GB/s"
            )


def run_dump(
    dev_group: Any,
    cpu_group: Any,
    rank: int,
    world_size: int,
    rows: int,
    cols: int,
    max_bytes: int,
    out_dir: str,
) -> None:
    device = torch.device(f"cuda:{rank}")
    inp = torch.randint(
        -(2**31), 2**31 - 1, (rows, cols), dtype=torch.int32, device=device
    )
    got = try_nvls_all_gather(
        inp, dev_group, cpu_group, rank, world_size, max_bytes=max_bytes
    )
    assert got is not None
    torch.cuda.synchronize()

    if rank != 0:
        return

    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    compiled = _LAST_COMPILED_KERNEL
    if compiled is None or not hasattr(compiled, "asm"):
        print("[dump] No compiled Triton kernel captured.")
        return

    ptx = compiled.asm.get("ptx", "")
    cubin = compiled.asm.get("cubin", b"")
    ptx_file = out_path / "nvls_symm_mem_allgather.ptx"
    ptx_file.write_text(ptx, encoding="utf-8")

    n_regs = getattr(compiled, "n_regs", "?")
    n_spills = getattr(compiled, "n_spills", "?")
    shared = getattr(compiled.metadata, "shared", "?")
    print(
        f"[dump] PTX written to {ptx_file} | n_regs={n_regs} "
        f"n_spills={n_spills} shared={shared}B"
    )
    for token in ("multimem.st", "ld.global.v4", "atom.global", "bar.sync"):
        cnt = ptx.count(token)
        print(f"  PTX count({token!r}) = {cnt}")

    if cubin:
        cubin_file = out_path / "nvls_symm_mem_allgather.cubin"
        cubin_file.write_bytes(cubin)
        try:
            sass = subprocess.check_output(
                ["cuobjdump", "--dump-sass", str(cubin_file)], text=True
            )
            sass_file = out_path / "nvls_symm_mem_allgather.sass"
            sass_file.write_text(sass, encoding="utf-8")
            print(
                f"[dump] SASS written to {sass_file} ({len(sass.splitlines())} lines)"
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            print(f"[dump] cuobjdump skipped: {exc}")


def run_ncu_target(
    dev_group: Any,
    cpu_group: Any,
    rank: int,
    world_size: int,
    rows: int,
    cols: int,
    max_bytes: int,
) -> None:
    """Minimal deterministic target for multi-GPU NCU ``--replay-mode application``."""
    device = torch.device(f"cuda:{rank}")
    inp = torch.randint(
        -(2**31), 2**31 - 1, (rows, cols), dtype=torch.int32, device=device
    )
    # Warmup outside profiler range to initialize symmetric memory & JIT cache.
    for _ in range(3):
        got = try_nvls_all_gather(
            inp, dev_group, cpu_group, rank, world_size, max_bytes=max_bytes
        )
        assert got is not None
    torch.cuda.synchronize()
    dist.barrier()

    torch.cuda.cudart().cudaProfilerStart()
    got = try_nvls_all_gather(
        inp, dev_group, cpu_group, rank, world_size, max_bytes=max_bytes
    )
    assert got is not None
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    dist.barrier()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Standalone Triton NVLS multimem.st AllGather harness"
    )
    ap.add_argument(
        "--mode",
        choices=["verify", "bench", "dump", "ncu"],
        default="verify",
    )
    ap.add_argument(
        "--rows",
        default="16,64,160,256,512,1024",
        help="Comma-separated row counts per rank (int32 matrix [rows, cols]).",
    )
    ap.add_argument("--ncu-rows", type=int, default=256)
    ap.add_argument("--cols", type=int, default=4096)
    ap.add_argument("--max-mb", type=int, default=160)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--out-dir", default="/tmp/poiesis/nvls_ag/ptx_sass")
    args = ap.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    dev_group = dist.new_group(backend="nccl")
    cpu_group = dist.new_group(backend="gloo")

    rows_list = [int(x.strip()) for x in args.rows.split(",") if x.strip()]
    max_bytes = args.max_mb * 1024 * 1024

    try:
        if args.mode == "verify":
            run_verify(
                dev_group, cpu_group, rank, world_size, rows_list, args.cols, max_bytes
            )
        elif args.mode == "bench":
            run_bench(
                dev_group,
                cpu_group,
                rank,
                world_size,
                rows_list,
                args.cols,
                max_bytes,
                warmup=args.warmup,
                iters=args.iters,
                repeats=args.repeats,
            )
        elif args.mode == "dump":
            run_dump(
                dev_group,
                cpu_group,
                rank,
                world_size,
                args.ncu_rows,
                args.cols,
                max_bytes,
                args.out_dir,
            )
        elif args.mode == "ncu":
            run_ncu_target(
                dev_group,
                cpu_group,
                rank,
                world_size,
                args.ncu_rows,
                args.cols,
                max_bytes,
            )
    finally:
        clear_nvls_allgather_states()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
