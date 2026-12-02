"""PTX, SASS, NCU, and Cold-HBM profiling harness for Inkling-2 Blackwell QKV3.

Compares four paths on Blackwell datacenter GPUs (SM100/SM103, e.g. 148-SM B300):

  1. Baseline (`3x linear`): three separate BF16 projections (Q, K, V) matching
     vLLM's `Inkling2Attention._project` baseline:
     - `M <= 32`: `flashinfer.mm_bf16(..., pdl=True, backend="cute-dsl")`
       (falls back to `F.linear` if FlashInfer is unavailable)
     - `M > 32`: cuBLAS (`torch.nn.functional.linear`)
  2. `qkv_bmm`: vLLM's existing SM12x/SM90 Triton fused QKV kernel (`M <= 16`,
     `BN=32, BK=128`, non-TMA `tl.load`, double-`tl.dot` boundary handling).
  3. `tma4_lowm`: ablation shrinking the mid-M 4-TMA warp-specialized kernel
     (`_separate_qkv_tcgen05_kernel`) down to `BM=16/32` for `M <= 32`.
  4. Ours (`qkv_linear`, `vllm/models/inkling2/nvidia/ops/qkv_sm100.py`):
     split-free segment-aligned 2D SM-wave Triton kernel pair:
     - `1 <= M <= 32`: `_separate_qkv_low_m_kernel` (TMA weights + `tl.load` activations,
       `BN` wave-scaled `64 -> 32 -> 16`, `BK = 128` multi-wave / `256` narrow)
     - `33 <= M <= 128`: `_separate_qkv_tcgen05_kernel` (4 TMA descriptors, `warp_specialize=True`,
       Blackwell `tcgen05` `UTCHMMA`, `BN = 64` or `128`)

Subcommands (`--mode`):
  - `manifest`       : Print expected NCU launch manifest (CPU-only).
  - `dump`           : Compile all Triton kernels for representative cases, verify
                       fp64 rounding accuracy (`<= 2e-4 + rounding`), dump PTX/SASS,
                       and print `cuobjdump --dump-resource-usage` + PTX/SASS tables.
  - `ncu`            : Warm up outside profiler range, then launch all cases/variants
                       inside `cudaProfilerStart` / `cudaProfilerStop` for NCU.
  - `parse-ncu`      : Parse an `ncu --page raw --csv` export (CPU-only) into
                       per-launch, combined 3x-linear vs fused, and stall CPI tables.
  - `bench`          : Full 8-shape x 11-M Cold-HBM rotating-ring CUDA-Graph
                       benchmark (ring >= 420 MB, 6 interleaved ABBA rounds).
  - `bench-ablation` : 4-TMA low-M ablation (`M <= 32`), cold JIT compile time,
                       and eager-mode (non-CUDA-Graph) latency comparison.

Example usage:
    python experiments/ops/triton/inkling2_qkv_sm100_profile.py --mode manifest
    python experiments/ops/triton/inkling2_qkv_sm100_profile.py \
        --mode parse-ncu --csv profile/ncu/inkling2_qkv_sm100_sm103_raw.csv
    PYTHON_BIN=/path/to/python bash profile/ncu/run_inkling2_qkv_sm100_ncu.sh
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from collections import Counter

_LOW_M_MAX_TOKENS = 32
QKV_MAX_TOKENS = 128
_QKV_BMM_MAX_M = 16

# 8 representative cases covering all 4 low-M BN/BK tiers, BM=16/32, unaligned
# q_side=819, and both mid-M BN=64/warps=4 and BN=128/warps=8 tcgen05 tiers:
#   (case_name, K, q_side, kv_size, M)
PROFILE_CASES: list[tuple[str, int, int, int, int]] = [
    ("mini_tp1_m1", 2304, 6552, 1024, 1),
    ("mini_tp1_m32", 2304, 6552, 1024, 32),
    ("small_tp1_m1", 4608, 13104, 1024, 1),
    ("mini_tp2_m8", 2304, 3276, 512, 8),
    ("mini_tp8_m8", 2304, 819, 128, 8),
    ("mini_tp1_m64", 2304, 6552, 1024, 64),
    ("mini_tp1_m128", 2304, 6552, 1024, 128),
    ("small_tp1_m64", 4608, 13104, 1024, 64),
]

# Full 8 Inkling-2 shapes for --mode bench:
#   (shape_name, K, q_side, kv_size)
ALL_SHAPES: list[tuple[str, int, int, int]] = [
    ("Mini-TP1", 2304, 6552, 1024),
    ("Mini-TP2", 2304, 3276, 512),
    ("Mini-TP4", 2304, 1638, 256),
    ("Mini-TP8", 2304, 819, 128),
    ("Small-TP1", 4608, 13104, 1024),
    ("Small-TP2", 4608, 6552, 512),
    ("Small-TP4", 4608, 3276, 256),
    ("Small-TP8", 4608, 1638, 128),
]

QKV_BMM_CASES = {"mini_tp1_m1", "small_tp1_m1"}
TMA4_ABLATION_CASES = {"mini_tp1_m1", "mini_tp1_m32", "small_tp1_m1"}


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length() if x > 1 else 1


def _segment_tiles(
    k_start: int, v_start: int, out_features: int, block_n: int
) -> tuple[int, int, int]:
    return (
        _cdiv(k_start, block_n),
        _cdiv(v_start - k_start, block_n),
        _cdiv(out_features - v_start, block_n),
    )


def _pad8(n: int) -> int:
    return n + (-n % 8)


def plan_qkv_linear(
    num_tokens: int,
    hidden_size: int,
    k_start: int,
    v_start: int,
    out_features: int,
    num_sms: int,
) -> dict:
    """Exact tile/schedule plan matching `vllm/models/inkling2/nvidia/ops/qkv_sm100.py`."""
    total_tiles_bn64 = sum(_segment_tiles(k_start, v_start, out_features, 64))
    if num_tokens <= _LOW_M_MAX_TOKENS:
        block_m = 16 if num_tokens <= 16 else 32
        if total_tiles_bn64 > num_sms:
            block_n, target_block_k, max_stages = 64, 128, 5
        elif total_tiles_bn64 >= num_sms // 2:
            block_n, target_block_k, max_stages = 64, 256, 4
        elif total_tiles_bn64 >= num_sms // 4:
            block_n, target_block_k, max_stages = 32, 256, 4
        else:
            block_n, target_block_k, max_stages = 16, 256, 4
        block_k = (
            target_block_k
            if hidden_size >= target_block_k
            else (
                128
                if hidden_size >= 128
                else max(16, _next_pow2(hidden_size))
            )
        )
        num_q_tiles, num_k_tiles, num_v_tiles = _segment_tiles(
            k_start, v_start, out_features, block_n
        )
        num_stages = min(max_stages, max(2, _cdiv(hidden_size, block_k)))
        return {
            "kernel": "tma_w",
            "bm": block_m,
            "bn": block_n,
            "bk": block_k,
            "tq": num_q_tiles,
            "tk": num_k_tiles,
            "tv": num_v_tiles,
            "grid": (
                num_q_tiles + num_k_tiles + num_v_tiles,
                _cdiv(num_tokens, block_m),
            ),
            "num_warps": 4,
            "num_stages": num_stages,
            "desc": f"tma_w_m{block_m}n{block_n}k{block_k}_s{num_stages}",
        }

    block_m = 64 if num_tokens <= 64 else 128
    block_n = 128 if total_tiles_bn64 > num_sms else 64
    block_k = (
        128 if hidden_size >= 128 else max(16, _next_pow2(hidden_size))
    )
    num_q_tiles, num_k_tiles, num_v_tiles = _segment_tiles(
        k_start, v_start, out_features, block_n
    )
    num_warps = 8 if block_n == 128 else 4
    max_stages = (
        (4 if block_m == 64 else 3)
        if block_n == 128
        else (5 if block_m == 64 else 4)
    )
    num_stages = min(max_stages, max(2, _cdiv(hidden_size, block_k)))
    return {
        "kernel": "tma4",
        "bm": block_m,
        "bn": block_n,
        "bk": block_k,
        "tq": num_q_tiles,
        "tk": num_k_tiles,
        "tv": num_v_tiles,
        "grid": (
            num_q_tiles + num_k_tiles + num_v_tiles,
            _cdiv(num_tokens, block_m),
        ),
        "num_warps": num_warps,
        "num_stages": num_stages,
        "desc": f"tma4_m{block_m}n{block_n}k{block_k}_w{num_warps}s{num_stages}",
    }


def plan_tma4_ablation(
    m: int, k: int, k_start: int, v_start: int, n: int, num_sms: int
) -> dict:
    """Ablation: force `_separate_qkv_tcgen05_kernel` (4-TMA warp_specialize) down to BM=16/32."""
    n_tiles_64 = sum(_segment_tiles(k_start, v_start, n, 64))
    bm = 16 if m <= 16 else 32
    bn = 64
    bk = 128 if k >= 128 else max(16, _next_pow2(k))
    tq, tk, tv = _segment_tiles(k_start, v_start, n, bn)
    num_warps = 4
    num_stages = min(5 if n_tiles_64 <= num_sms else 4, max(2, _cdiv(k, bk)))
    return {
        "kernel": "tma4",
        "bm": bm,
        "bn": bn,
        "bk": bk,
        "tq": tq,
        "tk": tk,
        "tv": tv,
        "grid": (tq + tk + tv, _cdiv(m, bm)),
        "num_warps": num_warps,
        "num_stages": num_stages,
        "desc": f"tma4_abl_m{bm}n{bn}k{bk}_s{num_stages}",
    }


def expected_ncu_launches(num_sms: int = 148) -> list[dict]:
    """Deterministic NCU launch manifest for `--mode ncu`."""
    launches: list[dict] = []
    for case_name, k, q_side, kv_size, m in PROFILE_CASES:
        total = q_side + 2 * kv_size
        n = _pad8(total)
        k_end = q_side + kv_size
        base_tag = "cutedsl" if m <= _LOW_M_MAX_TOKENS else "cublas"
        for seg, seg_n in (("Q", _pad8(q_side)), ("K", kv_size), ("V", kv_size)):
            launches.append(
                {
                    "case": case_name,
                    "variant": "Baseline",
                    "role": f"base_{seg.lower()}",
                    "desc": f"3x_{base_tag}_{seg}({seg_n})",
                    "M": m,
                    "N": n,
                    "K": k,
                }
            )
        plan = plan_qkv_linear(m, k, q_side, k_end, n, num_sms)
        launches.append(
            {
                "case": case_name,
                "variant": "Ours",
                "role": "fused",
                "desc": plan["desc"],
                "M": m,
                "N": n,
                "K": k,
            }
        )
        if case_name in QKV_BMM_CASES:
            launches.append(
                {
                    "case": case_name,
                    "variant": "qkv_bmm",
                    "role": "fused",
                    "desc": "qkv_bmm_m16n32k128_s4",
                    "M": m,
                    "N": n,
                    "K": k,
                }
            )
        if case_name in TMA4_ABLATION_CASES:
            ap = plan_tma4_ablation(m, k, q_side, k_end, n, num_sms)
            launches.append(
                {
                    "case": case_name,
                    "variant": "tma4_abl",
                    "role": "fused",
                    "desc": ap["desc"],
                    "M": m,
                    "N": n,
                    "K": k,
                }
            )
    return launches


# ---------------------------------------------------------------------------
# Static PTX / SASS parsers (CPU-only, Blackwell SM100/SM103 aware)
# ---------------------------------------------------------------------------


def parse_ptx_stats(path: str) -> tuple[int, Counter[str]]:
    with open(path) as f:
        text = f.read()
    m = re.search(r"\.visible\s+\.entry\s+\S+.*?\{(.*)\}", text, re.S)
    body = m.group(1) if m else text
    counts: Counter[str] = Counter()
    total = 0
    for raw in body.splitlines():
        line = raw.split("//")[0].strip()
        if not line or line.startswith((".", "{", "}")) or line.endswith(":"):
            continue
        line = re.sub(r"^@!?\S+\s+", "", line)
        tok = line.split()[0].rstrip(";")
        if not tok:
            continue
        total += 1
        if tok.startswith("tcgen05.mma"):
            counts["tcgen05.mma"] += 1
        elif tok.startswith("tcgen05."):
            counts["tcgen05.op"] += 1
        elif tok.startswith("mma.sync"):
            counts["mma.sync"] += 1
        elif tok.startswith("cp.async.bulk"):
            counts["tma.bulk"] += 1
        elif tok.startswith("cp.async.cg") or tok.startswith("cp.async.ca"):
            counts["cp.async"] += 1
        elif tok.startswith("mbarrier."):
            counts["mbarrier"] += 1
        elif tok.startswith(("bar.sync", "barrier.sync", "bar.warp")):
            counts["bar.sync"] += 1
        elif tok.startswith("griddepcontrol."):
            counts["gdc"] += 1
        elif tok.startswith("ld.global"):
            counts["ld.g"] += 1
        elif tok.startswith("st.global"):
            counts["st.g"] += 1
        elif tok.startswith("ld.shared"):
            counts["ld.s"] += 1
        elif tok.startswith("st.shared"):
            counts["st.s"] += 1
        elif tok.startswith(("ld.local", "st.local")):
            counts["local"] += 1
    return total, counts


def parse_sass_stats(path: str) -> tuple[int, Counter[str]]:
    with open(path) as f:
        text = f.read()
    counts: Counter[str] = Counter()
    total = 0
    for line in text.splitlines():
        m = re.match(
            r"\s*/\*[0-9a-f]+\*/\s+(?:@!?\S+\s+)?([A-Z0-9_]+(?:\.[A-Z0-9_]+)*)",
            line,
        )
        if not m:
            continue
        base = m.group(1).split(".")[0]
        total += 1
        if base.startswith("UTCHMMA") or base.startswith("UTCQMMA") or base.startswith("UTCOMMA"):
            counts["UTCHMMA"] += 1
        elif base.startswith("UTTC") or base.startswith("TTLD") or base.startswith("TTST"):
            counts["TMEM"] += 1
        elif base in ("HMMA", "IMMA", "QMMA"):
            counts["HMMA"] += 1
        elif base.startswith("UTMALDG") or base.startswith("UTMACP"):
            counts["UTMALDG"] += 1
        elif base == "LDGSTS":
            counts["LDGSTS"] += 1
        elif base == "LDSM":
            counts["LDSM"] += 1
        elif base == "LDG":
            counts["LDG"] += 1
        elif base == "STG":
            counts["STG"] += 1
        elif base == "LDS":
            counts["LDS"] += 1
        elif base == "STS":
            counts["STS"] += 1
        elif base in ("LDL", "STL"):
            counts["SPILL"] += 1
        elif base == "USETMAXREG":
            counts["SETMAXREG"] += 1
        elif base in ("BAR", "BSYNC", "BSSY", "WARPSYNC", "SYNCS"):
            counts["BAR/SYNC"] += 1
        elif base in ("ACQBULK", "PREEXIT", "GRIDDEPCONTROL"):
            counts["GDC"] += 1
    return total, counts


def parse_resource_usage(res_text: str) -> dict[str, int]:
    out = {"reg": 0, "stack": 0, "shared": 0, "local": 0}
    m = re.search(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", res_text)
    if m:
        out["reg"] = int(m.group(1))
        out["stack"] = int(m.group(2))
        out["shared"] = int(m.group(3))
        out["local"] = int(m.group(4))
    return out


# ---------------------------------------------------------------------------
# NCU raw CSV parser (CPU-only, NCU 2025.3 SM103 compatible)
# ---------------------------------------------------------------------------


def map_ncu_rows(data_rows: list[list[str]], col: dict[str, int], num_sms: int) -> list[dict]:
    """Align raw NCU CSV rows with the deterministic manifest, handling extra
    `cublasLt::splitKreduce` launches emitted by cuBLAS on narrow-N deep-K shapes."""
    manifest = expected_ncu_launches(num_sms)
    mapped: list[dict] = []
    m_idx = 0
    for idx, r in enumerate(data_rows):
        kname = r[col["Kernel Name"]]
        if "splitKreduce" in kname and mapped and mapped[-1]["variant"] == "Baseline":
            prev = mapped[-1]
            mapped.append(
                {
                    "case": prev["case"],
                    "variant": "Baseline",
                    "role": "base_red",
                    "desc": f"{prev['desc']}_red",
                    "M": prev["M"],
                    "N": prev["N"],
                    "K": prev["K"],
                }
            )
            continue
        if m_idx < len(manifest):
            mapped.append(manifest[m_idx])
            m_idx += 1
        else:
            mapped.append(
                {
                    "case": f"launch#{idx}",
                    "variant": "Unknown",
                    "role": "fused",
                    "desc": kname[:24],
                }
            )
    return mapped


def parse_ncu_csv(csv_path: str, num_sms: int = 148) -> None:
    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))
    headers, units, data_rows = rows[0], rows[1], rows[2:]
    col = {h: i for i, h in enumerate(headers)}
    mapped_meta = map_ncu_rows(data_rows, col, num_sms)

    def getf(r: list[str], *keys: str, default: float = 0.0) -> float:
        for key in keys:
            if key in col:
                v = r[col[key]].replace(",", "").strip()
                if v and v not in ("n/a", "nan"):
                    return float(v)
        return default

    def scale_dur_us(r: list[str]) -> float:
        key = "gpu__time_duration.sum"
        if key not in col:
            return 0.0
        dur = getf(r, key)
        unit = units[col[key]]
        if unit in ("nsecond", "ns"):
            return dur / 1000.0
        if unit in ("msecond", "ms"):
            return dur * 1000.0
        return dur

    def scale_dram_gbs(r: list[str]) -> float:
        key = "dram__bytes.sum.per_second"
        if key not in col:
            return 0.0
        val = getf(r, key)
        unit = units[col[key]]
        if unit in ("byte/second", "byte/s"):
            return val / 1e9
        if unit in ("Kbyte/second", "Kbyte/s"):
            return val / 1e6
        if unit in ("Mbyte/second", "Mbyte/s"):
            return val / 1e3
        if unit in ("Tbyte/second", "Tbyte/s"):
            return val * 1e3
        return val

    def scale_bytes_mb(r: list[str], key: str) -> float:
        if key not in col:
            return 0.0
        val = getf(r, key)
        unit = units[col[key]]
        if unit.startswith("byte"):
            return val / 1e6
        if unit.startswith("Kbyte"):
            return val / 1e3
        if unit.startswith("Gbyte"):
            return val * 1e3
        return val

    def scale_bytes_kb(r: list[str], key: str) -> float:
        if key not in col:
            return 0.0
        val = getf(r, key)
        unit = units[col[key]]
        if unit.startswith("byte"):
            return val / 1024.0
        if unit.startswith("Mbyte"):
            return val * 1024.0
        if unit.startswith("Gbyte"):
            return val * 1024.0 * 1024.0
        return val

    cc_raw = data_rows[0][col["CC"]].strip() if data_rows and "CC" in col else "10.3"
    sm_label = "SM" + cc_raw.replace(".", "")
    print(f"=== NCU REPORT ({sm_label}, SMs={num_sms}, {len(data_rows)} launches) ===")
    print("\n=== TABLE 1: PER-LAUNCH OVERVIEW, OCCUPANCY & PIPES ===")
    hdr1 = (
        f"{'ID':>2} | {'Case':<13} | {'Var':<8} | {'Config':<25} | {'Grid':<11} | "
        f"{'Dur(us)':>7} | {'Cyc':>6} | {'SM%':>5} | {'TC%':>5} | {'LSU%':>5} | "
        f"{'DRAM GB/s':>9} | {'Reg':>3} | {'SMEM KB':>7} | {'ThOcc':>5} | {'AchOcc':>6} | {'Iss%':>5}"
    )
    print(hdr1)
    print("-" * len(hdr1))

    combined: dict[str, dict[str, float]] = {}
    fused_rows: list[tuple[int, dict, list[str]]] = []

    for idx, r in enumerate(data_rows):
        meta = mapped_meta[idx]
        dur = scale_dur_us(r)
        cyc = int(getf(r, "gpc__cycles_elapsed.avg", "sm__cycles_elapsed.avg"))
        grid = r[col["Grid Size"]].replace(" ", "")
        sm_pct = getf(r, "sm__throughput.avg.pct_of_peak_sustained_elapsed")
        tc_pct = getf(
            r,
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
            "TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed",
            "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
        )
        lsu_pct = getf(r, "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active")
        dram_gbs = scale_dram_gbs(r)
        reg = int(getf(r, "launch__registers_per_thread"))
        smem_kb = scale_bytes_kb(r, "launch__shared_mem_per_block_allocated") or (
            scale_bytes_kb(r, "launch__shared_mem_per_block_static")
            + scale_bytes_kb(r, "launch__shared_mem_per_block_dynamic")
        )
        th_occ = getf(r, "sm__maximum_warps_per_active_cycle_pct")
        ach_occ = getf(r, "sm__warps_active.avg.pct_of_peak_sustained_active")
        iss_pct = getf(r, "smsp__issue_active.avg.pct_of_peak_sustained_active")
        print(
            f"{idx:>2} | {meta['case']:<13} | {meta['variant']:<8} | {meta['desc']:<25} | "
            f"{grid:<11} | {dur:>7.2f} | {cyc:>6} | {sm_pct:>5.1f} | {tc_pct:>5.1f} | "
            f"{lsu_pct:>5.1f} | {dram_gbs:>9.1f} | {reg:>3} | {smem_kb:>7.1f} | "
            f"{th_occ:>5.1f} | {ach_occ:>6.1f} | {iss_pct:>5.1f}"
        )
        c_ent = combined.setdefault(meta["case"], {})
        c_ent[meta["variant"]] = c_ent.get(meta["variant"], 0.0) + dur
        if meta["role"] in ("base_q", "fused"):
            fused_rows.append((idx, meta, r))

    print("\n=== TABLE 2: COMBINED 3x LINEAR vs FUSED LATENCY (NCU BASE CLOCK, us) ===")
    hdr2 = (
        f"{'Case':<13} | {'3x Base(us)':>11} | {'Ours(us)':>9} | {'vsBase':>7} | "
        f"{'qkv_bmm(us)':>11} | {'vsBMM':>7} | {'tma4_abl(us)':>12} | {'vsAbl':>7}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for case_name, *_ in PROFILE_CASES:
        e = combined.get(case_name, {})
        b = e.get("Baseline", 0.0)
        o = e.get("Ours", 0.0)
        bmm = e.get("qkv_bmm", 0.0)
        abl = e.get("tma4_abl", 0.0)
        vs_b = f"{b / o:.2f}x" if o > 0 and b > 0 else "-"
        bmm_s = f"{bmm:11.2f}" if bmm > 0 else f"{'-':>11}"
        vs_bmm = f"{bmm / o:.2f}x" if o > 0 and bmm > 0 else "-"
        abl_s = f"{abl:12.2f}" if abl > 0 else f"{'-':>12}"
        vs_abl = f"{abl / o:.2f}x" if o > 0 and abl > 0 else "-"
        print(
            f"{case_name:<13} | {b:>11.2f} | {o:>9.2f} | {vs_b:>7} | "
            f"{bmm_s} | {vs_bmm:>7} | {abl_s} | {vs_abl:>7}"
        )

    print("\n=== TABLE 3: MEMORY TRAFFIC & WARP STALL CPI (Q-BASE & FUSED LAUNCHES) ===")
    hdr3 = (
        f"{'ID':>2} | {'Case':<13} | {'Var':<8} | {'Inst(K)':>8} | {'TMA(MB)':>7} | "
        f"{'DRAM(MB)':>8} | {'L1Hit%':>6} | {'L2Hit%':>6} | {'long_sb':>7} | "
        f"{'short_sb':>8} | {'barrier':>7} | {'wait':>6} | {'not_sel':>7} | {'drain':>6}"
    )
    print(hdr3)
    print("-" * len(hdr3))
    for idx, meta, r in fused_rows:
        inst_k = getf(r, "smsp__inst_executed.sum", "inst_executed") / 1e3
        tma_mb = scale_bytes_mb(r, "l1tex__m_xbar2l1tex_read_bytes_mem_global_op_tma_ld.sum")
        dram_mb = (
            scale_bytes_mb(r, "dram__bytes_read.sum")
            + scale_bytes_mb(r, "dram__bytes_write.sum")
        )
        l1_hit = getf(
            r,
            "l1tex__t_sector_hit_rate.pct",
            "SM_B.TriageCompute.l1tex__t_sector_hit_rate.pct",
        )
        l2_hit = getf(
            r,
            "lts__t_sector_hit_rate.pct",
            "LTS.TriageCompute.lts__average_t_sector_hit_rate_realtime.pct",
        )
        long_sb = getf(r, "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio")
        short_sb = getf(r, "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio")
        barrier = getf(r, "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio")
        wait = getf(r, "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio")
        not_sel = getf(r, "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio")
        drain = getf(r, "smsp__average_warps_issue_stalled_drain_per_issue_active.ratio")
        print(
            f"{idx:>2} | {meta['case']:<13} | {meta['variant']:<8} | {inst_k:>8.1f} | "
            f"{tma_mb:>7.2f} | {dram_mb:>8.2f} | {l1_hit:>6.1f} | {l2_hit:>6.1f} | "
            f"{long_sb:>7.2f} | {short_sb:>8.2f} | {barrier:>7.2f} | {wait:>6.2f} | "
            f"{not_sel:>7.2f} | {drain:>6.2f}"
        )


# ---------------------------------------------------------------------------
# GPU kernels & runtime module (lazy imported so CPU-only modes need no CUDA)
# ---------------------------------------------------------------------------


def _build_gpu_module():
    import torch
    import torch.nn.functional as F
    import triton
    import triton.language as tl
    from triton.tools.tensor_descriptor import TensorDescriptor

    try:
        from flashinfer import mm_bf16

        has_flashinfer = True
    except Exception:
        mm_bf16 = None
        has_flashinfer = False

    # Exact kernels from vllm/models/inkling2/nvidia/ops/qkv_sm100.py
    @triton.jit(
        do_not_specialize=["M", "N", "k_start", "v_start", "num_q_tiles", "num_k_tiles"]
    )
    def _separate_qkv_low_m_kernel(
        x_q_ptr,
        x_k_ptr,
        x_v_ptr,
        weight_desc,
        out_ptr,
        M,
        N,
        K: tl.constexpr,
        k_start,
        v_start,
        stride_xq_m,
        stride_xk_m,
        stride_xv_m,
        num_q_tiles,
        num_k_tiles,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
    ):
        """Low-M (`1 <= M <= 32`) separate-input QKV with TMA weight loads."""
        tl.extra.cuda.gdc_wait()
        pid_n = tl.program_id(axis=0)
        pid_m = tl.program_id(axis=1)
        if pid_n < num_q_tiles:
            seg_col_offset = pid_n * BLOCK_SIZE_N
            seg_col_start = 0
            seg_num_cols = k_start
            x_ptr = x_q_ptr
            stride_x_m = stride_xq_m
        elif pid_n < num_q_tiles + num_k_tiles:
            seg_col_offset = (pid_n - num_q_tiles) * BLOCK_SIZE_N
            seg_col_start = k_start
            seg_num_cols = v_start - k_start
            x_ptr = x_k_ptr
            stride_x_m = stride_xk_m
        else:
            seg_col_offset = (pid_n - num_q_tiles - num_k_tiles) * BLOCK_SIZE_N
            seg_col_start = v_start
            seg_num_cols = N - v_start
            x_ptr = x_v_ptr
            stride_x_m = stride_xv_m

        row_start = pid_m * BLOCK_SIZE_M
        weight_row_start = seg_col_start + seg_col_offset
        offs_m = row_start + tl.arange(0, BLOCK_SIZE_M)
        seg_offs_n = seg_col_offset + tl.arange(0, BLOCK_SIZE_N)
        row_mask = offs_m[:, None] < M
        col_mask = seg_offs_n[None, :] < seg_num_cols
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

        for k_offset in range(0, K, BLOCK_SIZE_K):
            offs_k = k_offset + tl.arange(0, BLOCK_SIZE_K)
            weight_tile = weight_desc.load([weight_row_start, k_offset])
            x_tile = tl.load(
                x_ptr + offs_m[:, None].to(tl.int64) * stride_x_m + offs_k[None, :],
                mask=row_mask & (offs_k[None, :] < K),
                other=0.0,
            )
            accumulator = tl.dot(x_tile, weight_tile.T, accumulator)

        tl.store(
            out_ptr
            + offs_m[:, None].to(tl.int64) * N
            + (seg_col_start + seg_offs_n)[None, :],
            accumulator.to(out_ptr.dtype.element_ty),
            mask=row_mask & col_mask,
        )
        tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(
        do_not_specialize=["M", "N", "k_start", "v_start", "num_q_tiles", "num_k_tiles"]
    )
    def _separate_qkv_tcgen05_kernel(
        x_q_desc,
        x_k_desc,
        x_v_desc,
        weight_desc,
        out_ptr,
        M,
        N,
        K: tl.constexpr,
        k_start,
        v_start,
        num_q_tiles,
        num_k_tiles,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
    ):
        """Mid-M (`33 <= M <= 128`) separate-input QKV with 4 TMA descriptors."""
        tl.extra.cuda.gdc_wait()
        pid_n = tl.program_id(axis=0)
        pid_m = tl.program_id(axis=1)
        row_start = pid_m * BLOCK_SIZE_M
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        NUM_K_TILES: tl.constexpr = (K + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
        if pid_n < num_q_tiles:
            seg_col_offset = pid_n * BLOCK_SIZE_N
            seg_col_start = 0
            seg_num_cols = k_start
            for k_tile_idx in tl.range(NUM_K_TILES, warp_specialize=True):
                k_offset = k_tile_idx * BLOCK_SIZE_K
                x_tile = x_q_desc.load([row_start, k_offset])
                weight_tile = weight_desc.load([seg_col_offset, k_offset])
                accumulator = tl.dot(x_tile, weight_tile.T, accumulator)
        elif pid_n < num_q_tiles + num_k_tiles:
            seg_col_offset = (pid_n - num_q_tiles) * BLOCK_SIZE_N
            seg_col_start = k_start
            seg_num_cols = v_start - k_start
            weight_row_start = k_start + seg_col_offset
            for k_tile_idx in tl.range(NUM_K_TILES, warp_specialize=True):
                k_offset = k_tile_idx * BLOCK_SIZE_K
                x_tile = x_k_desc.load([row_start, k_offset])
                weight_tile = weight_desc.load([weight_row_start, k_offset])
                accumulator = tl.dot(x_tile, weight_tile.T, accumulator)
        else:
            seg_col_offset = (pid_n - num_q_tiles - num_k_tiles) * BLOCK_SIZE_N
            seg_col_start = v_start
            seg_num_cols = N - v_start
            weight_row_start = v_start + seg_col_offset
            for k_tile_idx in tl.range(NUM_K_TILES, warp_specialize=True):
                k_offset = k_tile_idx * BLOCK_SIZE_K
                x_tile = x_v_desc.load([row_start, k_offset])
                weight_tile = weight_desc.load([weight_row_start, k_offset])
                accumulator = tl.dot(x_tile, weight_tile.T, accumulator)

        offs_m = row_start + tl.arange(0, BLOCK_SIZE_M)[:, None]
        seg_offs_n = seg_col_offset + tl.arange(0, BLOCK_SIZE_N)[None, :]
        tl.store(
            out_ptr + offs_m.to(tl.int64) * N + (seg_col_start + seg_offs_n),
            accumulator.to(out_ptr.dtype.element_ty),
            mask=(offs_m < M) & (seg_offs_n < seg_num_cols),
        )
        tl.extra.cuda.gdc_launch_dependents()

    # Exact SM12x/SM90 `qkv_bmm` baseline from vllm/models/inkling2/nvidia/ops/ll_gemm_sm120.py
    @triton.jit
    def _segment_input(b, XQ, XK, XV, SXQ, SXK, SXV):
        if b == 0:
            x, stride = XQ, SXQ
        elif b == 1:
            x, stride = XK, SXK
        else:
            x, stride = XV, SXV
        return x, stride

    @triton.jit
    def _qkv_bmm_kernel(
        XQ,
        XK,
        XV,
        W,
        Y,
        M,
        N,
        K,
        S1,
        S2,
        SXQ,
        SXK,
        SXV,
        SWN,
        SYM,
        BN: tl.constexpr,
        BK: tl.constexpr,
        MP: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        n0 = tl.program_id(0) * BN
        n1 = tl.minimum(n0 + BN, N) - 1
        b_lo = (n0 >= S1).to(tl.int32) + (n0 >= S2).to(tl.int32)
        b_hi = (n1 >= S1).to(tl.int32) + (n1 >= S2).to(tl.int32)
        x_lo, sx_lo = _segment_input(b_lo, XQ, XK, XV, SXQ, SXK, SXV)
        x_hi, sx_hi = _segment_input(b_hi, XQ, XK, XV, SXQ, SXK, SXV)
        rows = tl.arange(0, MP)
        cols = n0 + tl.arange(0, BN)
        ks = tl.arange(0, BK)
        x_lo += rows[:, None] * sx_lo + ks[None, :]
        x_hi += rows[:, None] * sx_hi + ks[None, :]
        w_ptrs = W + (cols[None, :] * SWN + ks[:, None])
        acc_lo = tl.zeros((MP, BN), tl.float32)
        acc_hi = tl.zeros((MP, BN), tl.float32)
        for _ in range(0, K, BK):
            x_mask = (rows[:, None] < M) & (ks[None, :] < K)
            w = tl.load(w_ptrs, (cols[None, :] < N) & (ks[:, None] < K), other=0)
            acc_lo += tl.dot(tl.load(x_lo, x_mask, other=0), w)
            acc_hi += tl.dot(tl.load(x_hi, x_mask, other=0), w)
            x_lo += BK
            x_hi += BK
            w_ptrs += BK
            ks += BK
        segment = (cols >= S1).to(tl.int32) + (cols >= S2).to(tl.int32)
        acc = tl.where((segment == b_lo)[None, :], acc_lo, acc_hi)
        tl.store(
            Y + (rows[:, None] * SYM + cols[None, :]),
            acc.to(Y.dtype.element_ty),
            (rows[:, None] < M) & (cols[None, :] < N),
        )
        tl.extra.cuda.gdc_launch_dependents()

    def base_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if x.shape[0] <= _LOW_M_MAX_TOKENS and has_flashinfer:
            return mm_bf16(x, w.t(), pdl=True, backend="cute-dsl")
        return F.linear(x, w)

    def launch_baseline(xq, xk, xv, w, q_side, k_end, kv_size):
        q_pad = _pad8(q_side)
        yq = base_linear(xq, w[:q_pad])[:, :q_side]
        yk = base_linear(xk, w[q_side:k_end])
        yv = base_linear(xv, w[k_end : k_end + kv_size])
        return yq, yk, yv

    def use_qkv_linear(x_q, x_k, x_v, weight, k_start, v_start, num_sms):
        num_tokens, hidden_size = x_q.shape
        out_features = weight.shape[0]
        if not (
            0 < num_tokens <= QKV_MAX_TOKENS
            and hidden_size >= 16
            and hidden_size % 8 == 0
        ):
            return False
        if num_tokens <= 2:
            total_tiles_bn64 = sum(_segment_tiles(k_start, v_start, out_features, 64))
            if (num_tokens == 1 and total_tiles_bn64 < num_sms // 2) or (
                num_tokens == 2 and total_tiles_bn64 < num_sms // 4
            ):
                return False
        return True

    def launch_plan(x_q, x_k, x_v, weight, k_start, v_start, plan, out=None):
        num_tokens, hidden_size = x_q.shape
        out_features = weight.shape[0]
        if out is None:
            out = torch.empty(
                (num_tokens, out_features), dtype=x_q.dtype, device=x_q.device
            )
        if plan["kernel"] == "tma_w":
            compiled = _separate_qkv_low_m_kernel[plan["grid"]](
                x_q,
                x_k,
                x_v,
                TensorDescriptor.from_tensor(weight, [plan["bn"], plan["bk"]]),
                out,
                num_tokens,
                out_features,
                hidden_size,
                k_start,
                v_start,
                x_q.stride(0),
                x_k.stride(0),
                x_v.stride(0),
                plan["tq"],
                plan["tk"],
                BLOCK_SIZE_M=plan["bm"],
                BLOCK_SIZE_N=plan["bn"],
                BLOCK_SIZE_K=plan["bk"],
                num_warps=plan["num_warps"],
                num_stages=plan["num_stages"],
                launch_pdl=True,
            )
            return out, compiled
        compiled = _separate_qkv_tcgen05_kernel[plan["grid"]](
            TensorDescriptor.from_tensor(x_q, [plan["bm"], plan["bk"]]),
            TensorDescriptor.from_tensor(x_k, [plan["bm"], plan["bk"]]),
            TensorDescriptor.from_tensor(x_v, [plan["bm"], plan["bk"]]),
            TensorDescriptor.from_tensor(weight, [plan["bn"], plan["bk"]]),
            out,
            num_tokens,
            out_features,
            hidden_size,
            k_start,
            v_start,
            plan["tq"],
            plan["tk"],
            BLOCK_SIZE_M=plan["bm"],
            BLOCK_SIZE_N=plan["bn"],
            BLOCK_SIZE_K=plan["bk"],
            num_warps=plan["num_warps"],
            num_stages=plan["num_stages"],
            launch_pdl=True,
        )
        return out, compiled

    def launch_qkv_bmm(xq, xk, xv, w, k_start, v_start, out=None):
        m, k = xq.shape
        n = w.shape[0]
        if out is None:
            out = torch.empty((m, n), dtype=xq.dtype, device=xq.device)
        bn = 32
        compiled = _qkv_bmm_kernel[(_cdiv(n, bn),)](
            xq,
            xk,
            xv,
            w,
            out,
            m,
            n,
            k,
            k_start,
            v_start,
            xq.stride(0),
            xk.stride(0),
            xv.stride(0),
            w.stride(0),
            out.stride(0),
            BN=bn,
            BK=128,
            MP=_QKV_BMM_MAX_M,
            num_warps=4,
            num_stages=4,
            launch_pdl=True,
        )
        return out, compiled

    def fp64_ref(xq, xk, xv, w, k_start, v_start):
        return torch.cat(
            [
                xq.double() @ w[:k_start].double().T,
                xk.double() @ w[k_start:v_start].double().T,
                xv.double() @ w[v_start:].double().T,
            ],
            dim=-1,
        )

    return {
        "torch": torch,
        "triton": triton,
        "has_flashinfer": has_flashinfer,
        "launch_baseline": launch_baseline,
        "use_qkv_linear": use_qkv_linear,
        "launch_plan": launch_plan,
        "launch_qkv_bmm": launch_qkv_bmm,
        "fp64_ref": fp64_ref,
        "_separate_qkv_low_m_kernel": _separate_qkv_low_m_kernel,
        "_separate_qkv_tcgen05_kernel": _separate_qkv_tcgen05_kernel,
    }


def _mode_dump(out_dir: str) -> None:
    gpu = _build_gpu_module()
    torch = gpu["torch"]
    triton = gpu["triton"]
    props = torch.cuda.get_device_properties(0)
    num_sms = props.multi_processor_count
    sm_tag = f"sm{props.major}{props.minor}"
    os.makedirs(out_dir, exist_ok=True)
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    print(
        f"=== Static PTX / SASS Dump | arch={sm_tag} | SMs={num_sms} "
        f"| torch={torch.__version__} | triton={triton.__version__} "
        f"| flashinfer={gpu['has_flashinfer']} ==="
    )

    records = []
    for case_name, k, q_side, kv_size, m in PROFILE_CASES:
        total = q_side + 2 * kv_size
        n = _pad8(total)
        k_end = q_side + kv_size
        torch.manual_seed(100 + m + q_side)
        xq = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        xk = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        xv = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02
        ref = gpu["fp64_ref"](xq, xk, xv, w, q_side, k_end)
        rounding = (ref.to(torch.bfloat16).double() - ref).abs()

        to_dump: list[tuple[str, str, object, torch.Tensor]] = []
        plan = plan_qkv_linear(m, k, q_side, k_end, n, num_sms)
        out_ours, c_ours = gpu["launch_plan"](xq, xk, xv, w, q_side, k_end, plan)
        to_dump.append(("ours", plan["desc"], c_ours, out_ours))

        if case_name in QKV_BMM_CASES:
            out_bmm, c_bmm = gpu["launch_qkv_bmm"](xq, xk, xv, w, q_side, k_end)
            to_dump.append(("qkv_bmm", "qkv_bmm_m16n32k128_s4", c_bmm, out_bmm))

        if case_name in TMA4_ABLATION_CASES:
            ap = plan_tma4_ablation(m, k, q_side, k_end, n, num_sms)
            out_abl, c_abl = gpu["launch_plan"](xq, xk, xv, w, q_side, k_end, ap)
            to_dump.append(("tma4_abl", ap["desc"], c_abl, out_abl))

        torch.cuda.synchronize()
        for var, desc, compiled, out in to_dump:
            max_ex = ((out.double() - ref).abs() - rounding).max().item()
            assert max_ex <= 2e-4, f"{case_name}/{var} excess={max_ex:.3e} > 2e-4"
            stem = f"{sm_tag}_{var}_{case_name}"
            ptx_path = os.path.join(out_dir, f"{stem}.ptx")
            cubin_path = os.path.join(out_dir, f"{stem}.cubin")
            sass_path = os.path.join(out_dir, f"{stem}_cuobjdump.sass")
            ptx_text = compiled.asm["ptx"]
            if isinstance(ptx_text, bytes):
                ptx_text = ptx_text.decode("utf-8", errors="replace")
            with open(ptx_path, "w") as f:
                f.write(ptx_text)
            with open(cubin_path, "wb") as f:
                f.write(compiled.asm["cubin"])
            sass = subprocess.check_output([cuobjdump, "--dump-sass", cubin_path], text=True)
            with open(sass_path, "w") as f:
                f.write(sass)
            res_text = subprocess.check_output(
                [cuobjdump, "--dump-resource-usage", cubin_path], text=True
            )
            os.remove(cubin_path)
            res = parse_resource_usage(res_text)
            ptx_tot, ptx_cnt = parse_ptx_stats(ptx_path)
            sass_tot, sass_cnt = parse_sass_stats(sass_path)
            records.append(
                {
                    "case": case_name,
                    "variant": var,
                    "desc": desc,
                    "max_ex": max_ex,
                    "res": res,
                    "ptx_tot": ptx_tot,
                    "ptx": ptx_cnt,
                    "sass_tot": sass_tot,
                    "sass": sass_cnt,
                }
            )

    print("\n=== STATIC RESOURCE USAGE & BLACKWELL SASS BREAKDOWN ===")
    hdr = (
        f"{'Case':<13} | {'Var':<8} | {'Config':<25} | {'REG':>3} | {'LOC':>3} | "
        f"{'PTX':>5} | {'SASS':>5} | {'UTCHM':>5} | {'HMMA':>4} | {'UTMA':>4} | "
        f"{'LDGSTS':>6} | {'LDSM':>4} | {'BAR/S':>5} | {'SETMX':>5} | {'GDC':>3}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in records:
        s = r["sass"]
        print(
            f"{r['case']:<13} | {r['variant']:<8} | {r['desc']:<25} | "
            f"{r['res']['reg']:>3} | {r['res']['local']:>3} | {r['ptx_tot']:>5} | "
            f"{r['sass_tot']:>5} | {s['UTCHMMA']:>5} | {s['HMMA']:>4} | "
            f"{s['UTMALDG']:>4} | {s['LDGSTS']:>6} | {s['LDSM']:>4} | "
            f"{s['BAR/SYNC']:>5} | {s['SETMAXREG']:>5} | {s['GDC']:>3}"
        )

    print("\n=== STATIC PTX BREAKDOWN ===")
    pcols = [
        "tcgen05.mma",
        "tcgen05.op",
        "mma.sync",
        "tma.bulk",
        "cp.async",
        "mbarrier",
        "bar.sync",
        "gdc",
        "st.g",
        "local",
    ]
    phdr = f"{'Case':<13} | {'Var':<8} | {'Total':>5} | " + " | ".join(
        f"{c:>11}" for c in pcols
    )
    print(phdr)
    print("-" * len(phdr))
    for r in records:
        p = r["ptx"]
        print(
            f"{r['case']:<13} | {r['variant']:<8} | {r['ptx_tot']:>5} | "
            + " | ".join(f"{p[c]:>11}" for c in pcols)
        )

    summary_path = os.path.join(out_dir, f"{sm_tag}_dump_summary.json")
    with open(summary_path, "w") as f:
        json.dump(
            {
                "arch": sm_tag,
                "num_sms": num_sms,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "triton": triton.__version__,
                "records": [
                    {
                        **{k: v for k, v in r.items() if k not in ("ptx", "sass")},
                        "ptx": dict(r["ptx"]),
                        "sass": dict(r["sass"]),
                    }
                    for r in records
                ],
            },
            f,
            indent=2,
        )
    print(f"\nWrote static dump summary to {summary_path}")


def _mode_ncu() -> None:
    gpu = _build_gpu_module()
    torch = gpu["torch"]
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count

    prepared = []
    for case_name, k, q_side, kv_size, m in PROFILE_CASES:
        total = q_side + 2 * kv_size
        n = _pad8(total)
        k_end = q_side + kv_size
        torch.manual_seed(200 + m + q_side)
        xq = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        xk = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        xv = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        plan = plan_qkv_linear(m, k, q_side, k_end, n, num_sms)
        ap = (
            plan_tma4_ablation(m, k, q_side, k_end, n, num_sms)
            if case_name in TMA4_ABLATION_CASES
            else None
        )
        # Warm up outside profiler range so JIT compilation is excluded from NCU.
        gpu["launch_baseline"](xq, xk, xv, w, q_side, k_end, kv_size)
        gpu["launch_plan"](xq, xk, xv, w, q_side, k_end, plan, out=out)
        if case_name in QKV_BMM_CASES:
            gpu["launch_qkv_bmm"](xq, xk, xv, w, q_side, k_end, out=out)
        if ap is not None:
            gpu["launch_plan"](xq, xk, xv, w, q_side, k_end, ap, out=out)
        prepared.append((case_name, xq, xk, xv, w, q_side, k_end, kv_size, out, plan, ap))
    torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStart()
    for case_name, xq, xk, xv, w, q_side, k_end, kv_size, out, plan, ap in prepared:
        gpu["launch_baseline"](xq, xk, xv, w, q_side, k_end, kv_size)
        gpu["launch_plan"](xq, xk, xv, w, q_side, k_end, plan, out=out)
        if case_name in QKV_BMM_CASES:
            gpu["launch_qkv_bmm"](xq, xk, xv, w, q_side, k_end, out=out)
        if ap is not None:
            gpu["launch_plan"](xq, xk, xv, w, q_side, k_end, ap, out=out)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def _mode_bench() -> None:
    gpu = _build_gpu_module()
    torch = gpu["torch"]
    props = torch.cuda.get_device_properties(0)
    num_sms = props.multi_processor_count
    min_ring_bytes = max(420 * 1024 * 1024, int(props.L2_cache_size * 3.2))

    def capture(fn, copies):
        for i in range(copies):
            fn(i)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for i in range(copies):
                fn(i)
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        return g

    def abba(graphs, copies, repeats=30, rounds=6):
        names = list(graphs)
        samples = {k: [] for k in names}
        for r in range(rounds):
            order = names if r % 2 == 0 else list(reversed(names))
            for name in order:
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(repeats):
                    graphs[name].replay()
                e.record()
                torch.cuda.synchronize()
                samples[name].append(s.elapsed_time(e) * 1000.0 / (repeats * copies))
        return {k: statistics.median(v) for k, v in samples.items()}

    print(
        f"=== Cold-HBM 3-Way Rotating-Ring CUDA Graph Bench "
        f"(SM{props.major}{props.minor}, SMs={num_sms}, ring >= {min_ring_bytes // (1024*1024)} MB) ==="
    )
    for name, k, q_side, kv_size in ALL_SHAPES:
        total = q_side + 2 * kv_size
        n = _pad8(total)
        k_end = q_side + kv_size
        copies = max(4, math.ceil(min_ring_bytes / (n * k * 2)))
        torch.manual_seed(0)
        ws = [
            torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02
            for _ in range(copies)
        ]
        print(f"\n### {name} (K={k}, q_side={q_side}, kv={kv_size}, N={n}, copies={copies})")
        for m in (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256):
            xqs = [torch.randn((m, k), dtype=torch.bfloat16, device="cuda") for _ in range(copies)]
            xks = [torch.randn((m, k), dtype=torch.bfloat16, device="cuda") for _ in range(copies)]
            xvs = [torch.randn((m, k), dtype=torch.bfloat16, device="cuda") for _ in range(copies)]
            use_pr = gpu["use_qkv_linear"](xqs[0], xks[0], xvs[0], ws[0], q_side, k_end, num_sms)
            plan = plan_qkv_linear(m, k, q_side, k_end, n, num_sms) if use_pr else None

            def run_pr(i, _use=use_pr, _plan=plan):
                if _use:
                    return gpu["launch_plan"](xqs[i], xks[i], xvs[i], ws[i], q_side, k_end, _plan)[0]
                return gpu["launch_baseline"](xqs[i], xks[i], xvs[i], ws[i], q_side, k_end, kv_size)

            gs = {
                "base": capture(
                    lambda i: gpu["launch_baseline"](xqs[i], xks[i], xvs[i], ws[i], q_side, k_end, kv_size),
                    copies,
                ),
                "pr": capture(run_pr, copies),
            }
            if m in (1, 8, 16):
                gs["bmm"] = capture(
                    lambda i: gpu["launch_qkv_bmm"](xqs[i], xks[i], xvs[i], ws[i], q_side, k_end)[0],
                    copies,
                )
            res = abba(gs, copies)
            bw = (n * k * 2 + 3 * m * k * 2 + m * n * 2) / (res["pr"] * 1e-6) / 1e12
            tag = plan["desc"] if plan else "fallback"
            bmm_s = f" | bmm={res['bmm']:.2f}us ({res['base']/res['bmm']:.2f}x)" if "bmm" in res else ""
            print(
                f"  M={m:3d}: base={res['base']:6.2f}us | pr={res['pr']:6.2f}us "
                f"({res['base']/res['pr']:.2f}x, {bw:.2f} TB/s, {tag}){bmm_s}"
            )
            del gs
        del ws
        torch.cuda.empty_cache()


def _mode_bench_ablation() -> None:
    gpu = _build_gpu_module()
    torch = gpu["torch"]
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count

    print("=== 1. 4-TMA Low-M Ablation (BM=16/32/64 vs _separate_qkv_low_m_kernel, Cold-HBM) ===")
    for name, k, q_side, kv_size in (("Mini-TP1", 2304, 6552, 1024), ("Small-TP1", 4608, 13104, 1024)):
        n = _pad8(q_side + 2 * kv_size)
        k_end = q_side + kv_size
        copies = max(4, math.ceil(420e6 / (n * k * 2)))
        ws = [torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02 for _ in range(copies)]
        print(f"\n### {name} (K={k}, N={n}, copies={copies})")
        for m in (1, 8, 16, 32):
            xqs = [torch.randn((m, k), dtype=torch.bfloat16, device="cuda") for _ in range(copies)]
            xks = [torch.randn((m, k), dtype=torch.bfloat16, device="cuda") for _ in range(copies)]
            xvs = [torch.randn((m, k), dtype=torch.bfloat16, device="cuda") for _ in range(copies)]
            plan_w = plan_qkv_linear(m, k, q_side, k_end, n, num_sms)

            def time_fn(fn):
                for i in range(copies):
                    fn(i)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for i in range(copies):
                        fn(i)
                for _ in range(5):
                    g.replay()
                torch.cuda.synchronize()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(30):
                    g.replay()
                e.record()
                torch.cuda.synchronize()
                return s.elapsed_time(e) * 1000.0 / (30 * copies)

            t_base = time_fn(
                lambda i: gpu["launch_baseline"](xqs[i], xks[i], xvs[i], ws[i], q_side, k_end, kv_size)
            )
            t_w = time_fn(
                lambda i: gpu["launch_plan"](xqs[i], xks[i], xvs[i], ws[i], q_side, k_end, plan_w)[0]
            )
            tma4_parts = []
            for bm in (16, 32, 64):
                tq, tk, tv = _segment_tiles(q_side, k_end, n, 64)
                p4 = {
                    "kernel": "tma4",
                    "bm": bm,
                    "bn": 64,
                    "bk": 128,
                    "tq": tq,
                    "tk": tk,
                    "tv": tv,
                    "grid": (tq + tk + tv, _cdiv(m, bm)),
                    "num_warps": 4,
                    "num_stages": 5 if (tq + tk + tv) <= num_sms else 4,
                }
                t4 = time_fn(
                    lambda i, _p=p4: gpu["launch_plan"](xqs[i], xks[i], xvs[i], ws[i], q_side, k_end, _p)[0]
                )
                tma4_parts.append(f"tma4(BM={bm})={t4:.2f}us({t_base/t4:.2f}x)")
            print(
                f"  M={m:2d}: 3x_lin={t_base:.2f}us | tma_w={t_w:.2f}us({t_base/t_w:.2f}x) | "
                + " | ".join(tma4_parts)
            )

    print("\n=== 2. Eager-Mode (Non-CUDA-Graph) Wall-Clock Latency ===")
    for name, k, q_side, kv_size in (("Mini-TP1", 2304, 6552, 1024), ("Small-TP1", 4608, 13104, 1024)):
        n = _pad8(q_side + 2 * kv_size)
        k_end = q_side + kv_size
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02
        print(f"\n### {name}")
        for m in (1, 16, 32, 64, 128):
            xq = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            xk = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            xv = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            plan = plan_qkv_linear(m, k, q_side, k_end, n, num_sms)
            for _ in range(20):
                gpu["launch_baseline"](xq, xk, xv, w, q_side, k_end, kv_size)
                gpu["launch_plan"](xq, xk, xv, w, q_side, k_end, plan)
            torch.cuda.synchronize()
            iters = 200
            t0 = time.perf_counter()
            for _ in range(iters):
                gpu["launch_baseline"](xq, xk, xv, w, q_side, k_end, kv_size)
            torch.cuda.synchronize()
            b_us = (time.perf_counter() - t0) * 1e6 / iters
            t0 = time.perf_counter()
            for _ in range(iters):
                gpu["launch_plan"](xq, xk, xv, w, q_side, k_end, plan)
            torch.cuda.synchronize()
            p_us = (time.perf_counter() - t0) * 1e6 / iters
            print(f"  M={m:3d}: 3x_lin={b_us:6.1f}us -> qkv_linear={p_us:5.1f}us ({b_us/p_us:.2f}x)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PTX, SASS, NCU, and Cold-HBM profiling harness for Inkling-2 SM100/SM103 QKV3."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("manifest", "export-map", "dump", "ncu", "parse-ncu", "bench", "bench-ablation"),
    )
    parser.add_argument("--num-sms", type=int, default=148)
    parser.add_argument("--out-dir", default="/tmp/poiesis/inkling2_qkv_sm100/ptx_sass")
    parser.add_argument("--csv", default="")
    args = parser.parse_args()

    if args.mode == "manifest":
        for idx, item in enumerate(expected_ncu_launches(args.num_sms)):
            print(
                f"{idx:2d} | {item['case']:<13} | {item['variant']:<8} | "
                f"{item['role']:<6} | {item['desc']}"
            )
        return

    if args.mode == "export-map":
        if not args.csv:
            raise SystemExit("--mode export-map requires --csv <path>")
        with open(args.csv, newline="") as f:
            rows = list(csv.reader(f))
        col = {h: i for i, h in enumerate(rows[0])}
        for idx, item in enumerate(map_ncu_rows(rows[2:], col, args.num_sms)):
            print(
                f"{idx:2d} | {item['case']:<13} | {item['variant']:<8} | "
                f"{item['role']:<8} | {item['desc']}"
            )
        return

    if args.mode == "parse-ncu":
        if not args.csv:
            raise SystemExit("--mode parse-ncu requires --csv <path>")
        parse_ncu_csv(args.csv, args.num_sms)
        return

    if args.mode == "dump":
        _mode_dump(args.out_dir)
    elif args.mode == "ncu":
        _mode_ncu()
    elif args.mode == "bench":
        _mode_bench()
    elif args.mode == "bench-ablation":
        _mode_bench_ablation()


if __name__ == "__main__":
    main()
