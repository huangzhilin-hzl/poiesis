"""PTX, SASS, NCU, and Cold-L2 profiling harness for SM90 block-32x32 FP8 dense GEMM.

Compares two Triton implementations on SM90 (78-SM H20 vs 132-SM H200-class GPUs):

  1. Baseline (`upstream`): SGLang upstream `_w8a8_block_fp8_matmul_hopper` /
     `_w8a8_block_fp8_matmul` + `_reduce_block_fp8_split_k` using the exact
     checked-in per-shape H20 / H200 tuned JSON configs.
  2. Ours (`sm90_b32`): 3-regime SM-count-aware Triton family (`fp8_block32_sm90`):
     - H20-only `M == 1` direct-store GEMV (`BLOCK_N=32`) for wide-N short-K
     - Swap-AB Hopper WGMMA (`1 <= M <= 32`, `BLOCK_M in {16, 32}`,
       `BLOCK_N in {64, 128}`) with 2x K-group unrolling (`EXACT_EVEN_K`),
       scalar-combined block-32 scale promotion (single FFMA), and wave-balanced
       power-of-2 Split-K
     - Larger-M Hopper WGMMA (`M > 32`, `BLOCK_M=64`, `BLOCK_N in {32, 64, 128}`)
       with zero-`tl.where` `BLOCK_N=32` short-K path and automatic Split-K
     - Dynamic SM-aware streaming Split-K reduction (`_fp8_block32_splitk_reduce_kernel`)

Subcommands (`--mode`):
  - `dump`      : Compile Baseline and Ours for all representative cases, verify
                  accuracy vs FP32 dequant reference, dump PTX/SASS, and print
                  `cuobjdump --dump-resource-usage` + PTX/SASS instruction tables.
  - `ncu`       : Warm up & verify, then launch Baseline and Ours pairs inside
                  `cudaProfilerStart` / `cudaProfilerStop` for Nsight Compute.
  - `parse-ncu` : Parse an `ncu --page raw --csv` export (CPU-only) into combined
                  duration, compute pipe, memory/cache, and warp-stall CPI tables.
  - `bench`     : Measure Cold-L2 latency via rotating >=160 MB weight-ring CUDA
                  Graphs (Baseline vs Ours vs BF16 cuBLAS).

Example usage:
    python experiments/ops/triton/fp8_block32_sm90_profile.py --mode dump --out-dir /tmp/out
    ncu --profile-from-start off --set full --cache-control all --clock-control base \\
        -f -o /tmp/fp8_block32_sm90 \\
        python experiments/ops/triton/fp8_block32_sm90_profile.py --mode ncu
    python experiments/ops/triton/fp8_block32_sm90_profile.py \\
        --mode parse-ncu --sku h20 --csv profile/ncu/fp8_block32_sm90_h20_raw.csv
    python experiments/ops/triton/fp8_block32_sm90_profile.py --mode bench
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
import sys
from collections import Counter

_SPLIT_K_CANDIDATES = (1, 2, 4, 8, 16)

# 7 representative cases covering all 3 regimes + H20 vs H200 dispatch differences:
#   (case_name, N, K, M)
PROFILE_CASES: list[tuple[str, int, int, int]] = [
    ("shared_w2_m1", 5120, 288, 1),
    ("wo_b_m1", 5120, 1024, 1),
    ("qkv_a_m16", 1792, 5120, 16),
    ("qkv_a_m32", 1792, 5120, 32),
    ("lm_head_m16", 25600, 6144, 16),
    ("shared_w2_m64", 5120, 288, 64),
    ("qkv_a_m128", 1792, 5120, 128),
]

# Exact upstream SGLang per-shape JSON configs for H20 and H200 on the 7 cases.
UPSTREAM_CONFIGS: dict[str, dict[str, dict[str, int | bool]]] = {
    "h20": {
        "shared_w2_m1": {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 4,
            "SWAP_AB": True,
        },
        "wo_b_m1": {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 3,
            "SPLIT_K": 4,
        },
        "qkv_a_m16": {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 3,
            "SPLIT_K": 8,
        },
        "qkv_a_m32": {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 3,
            "SPLIT_K": 8,
        },
        "lm_head_m16": {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 4,
            "SWAP_AB": True,
        },
        "shared_w2_m64": {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 3,
        },
        "qkv_a_m128": {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 32,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 3,
            "SPLIT_K": 8,
        },
    },
    "h200": {
        "shared_w2_m1": {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 3,
            "SWAP_AB": True,
            "SPLIT_K": 4,
        },
        "wo_b_m1": {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 3,
            "SWAP_AB": True,
            "SPLIT_K": 8,
        },
        "qkv_a_m16": {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 3,
            "SWAP_AB": True,
            "SPLIT_K": 16,
        },
        "qkv_a_m32": {
            "BLOCK_SIZE_M": 32,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 3,
            "SWAP_AB": True,
            "SPLIT_K": 16,
        },
        "lm_head_m16": {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 3,
            "SWAP_AB": True,
            "SPLIT_K": 4,
        },
        "shared_w2_m64": {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 32,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 3,
        },
        "qkv_a_m128": {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 32,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 3,
        },
    },
}


# ---------------------------------------------------------------------------
# CPU-only dispatch helpers (shared between GPU execution and NCU parser)
# ---------------------------------------------------------------------------


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def reduce_block_n(m: int, n: int, sm_count: int) -> int:
    for block_n in (1024, 512, 256, 128, 64):
        if n >= block_n and m * _cdiv(n, block_n) >= sm_count:
            return block_n
    return 64


def choose_split_k(
    num_tiles: int,
    num_k_groups: int,
    sm_count: int,
    *,
    allow_overwave: bool = True,
    prefer_even_k_pairs: bool = True,
) -> int:
    if num_k_groups <= 1 or sm_count <= 0:
        return 1
    if num_k_groups <= 12 and num_tiles >= sm_count // 2:
        return 1
    if not allow_overwave and num_tiles >= sm_count:
        return 1

    target_resident_ctas = 2 * sm_count
    best_split_k = 1
    best_cost = float("inf")
    for split_k in _SPLIT_K_CANDIDATES:
        if split_k > 1:
            if split_k > num_k_groups or num_k_groups // split_k < 4:
                continue
            if num_tiles >= sm_count:
                if num_k_groups // split_k < 16:
                    continue
            else:
                if not allow_overwave and num_tiles * split_k > 3 * sm_count:
                    continue
                if (
                    allow_overwave
                    and num_tiles * split_k > 3 * sm_count
                    and num_k_groups // split_k < 8
                ):
                    continue
        total_ctas = num_tiles * split_k
        sm_waves = math.ceil(total_ctas / sm_count)
        effective_waves = 0.45 * sm_waves + 0.55 * max(1.0, total_ctas / sm_count)
        k_groups_per_split = math.ceil(num_k_groups / split_k)
        unroll_factor = (
            1.0
            if (not prefer_even_k_pairs or num_k_groups % (2 * split_k) == 0)
            else 1.12
        )
        reduce_overhead = 0.0 if split_k == 1 else (1.2 + 0.15 * split_k)
        underfill_penalty = (
            0.0
            if total_ctas >= target_resident_ctas
            else 2.5 * (target_resident_ctas - total_ctas) / target_resident_ctas
        )
        cost = (
            effective_waves * (k_groups_per_split * unroll_factor + 0.5)
            + reduce_overhead
            + underfill_penalty
        )
        if cost < best_cost:
            best_cost = cost
            best_split_k = split_k
    return best_split_k


def plan_ours(m: int, n: int, k: int, sm_count: int, is_h20: bool) -> dict:
    num_k_groups = k // 32
    if is_h20 and m == 1 and (n // 32) >= (sm_count * 6) // 5 and num_k_groups <= 32:
        return {
            "regime": "gemv",
            "block_m": 1,
            "block_n": 32,
            "split_k": 1,
            "num_stages": 3,
            "num_warps": 4,
            "desc": "gemv_bn32",
        }
    if m <= 32:
        block_m = 16 if m <= 16 else 32
        use_bn128 = n % 128 == 0 and num_k_groups >= 40 and (n // 128) * 16 >= sm_count
        block_n = 128 if use_bn128 else 64
        split_k = choose_split_k(
            n // block_n,
            num_k_groups,
            sm_count,
            allow_overwave=True,
            prefer_even_k_pairs=True,
        )
        return {
            "regime": "swapab",
            "block_m": block_m,
            "block_n": block_n,
            "split_k": split_k,
            "exact_even_k": num_k_groups % (split_k * 2) == 0,
            "full_m": m == block_m,
            "num_stages": 3 if block_n == 128 else 4,
            "num_warps": 4,
            "reduce_bn": reduce_block_n(m, n, sm_count) if split_k > 1 else 0,
            "desc": f"swapab_m{block_m}n{block_n}_sk{split_k}",
        }
    block_m = 64
    num_pid_m = _cdiv(m, block_m)
    if n % 128 == 0 and (
        num_pid_m * (n // 128) >= sm_count or (n >= 1024 and num_k_groups >= 32)
    ):
        block_n = 128
    elif num_k_groups <= 20 and num_pid_m * (n // 64) < (sm_count * 3) // 2:
        block_n = 32
    else:
        block_n = 64
    num_tiles = num_pid_m * (n // block_n)
    split_k = (
        choose_split_k(
            num_tiles,
            num_k_groups,
            sm_count,
            allow_overwave=False,
            prefer_even_k_pairs=False,
        )
        if num_tiles < sm_count
        else 1
    )
    return {
        "regime": "largem",
        "block_m": block_m,
        "block_n": block_n,
        "split_k": split_k,
        "num_stages": 3,
        "num_warps": 4,
        "reduce_bn": reduce_block_n(m, n, sm_count) if split_k > 1 else 0,
        "desc": f"largem_m64n{block_n}_sk{split_k}",
    }


def expected_ncu_launches(sku: str) -> list[dict]:
    sm_count = 78 if sku == "h20" else 132
    is_h20 = sku == "h20"
    launches = []
    for case_name, n, k, m in PROFILE_CASES:
        # 1) Baseline (upstream H20/H200 JSON)
        cfg = UPSTREAM_CONFIGS[sku][case_name]
        hopper = bool(cfg.get("SWAP_AB", False) or cfg.get("SPLIT_K", 1) > 1)
        sk_base = int(cfg.get("SPLIT_K", 1)) if hopper else 1
        desc_base = (
            f"up_{'swap' if cfg.get('SWAP_AB') else 'hop' if hopper else 'std'}"
            f"_m{cfg['BLOCK_SIZE_M']}n{cfg['BLOCK_SIZE_N']}_sk{sk_base}"
        )
        launches.append(
            {
                "case": case_name,
                "variant": "Baseline",
                "role": "gemm",
                "desc": desc_base,
                "M": m,
                "N": n,
                "K": k,
            }
        )
        if sk_base > 1:
            launches.append(
                {
                    "case": case_name,
                    "variant": "Baseline",
                    "role": "reduce",
                    "desc": f"up_reduce_sk{sk_base}",
                    "M": m,
                    "N": n,
                    "K": k,
                }
            )
        # 2) Ours
        plan = plan_ours(m, n, k, sm_count, is_h20)
        launches.append(
            {
                "case": case_name,
                "variant": "Ours",
                "role": "gemm",
                "desc": plan["desc"],
                "M": m,
                "N": n,
                "K": k,
            }
        )
        if plan["split_k"] > 1:
            launches.append(
                {
                    "case": case_name,
                    "variant": "Ours",
                    "role": "reduce",
                    "desc": f"ours_reduce_bn{plan['reduce_bn']}_sk{plan['split_k']}",
                    "M": m,
                    "N": n,
                    "K": k,
                }
            )
    return launches


# ---------------------------------------------------------------------------
# Static PTX / SASS parsers (CPU-only, no CUDA import needed)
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
        if tok.startswith("wgmma.mma_async"):
            counts["wgmma"] += 1
        elif tok.startswith("wgmma."):
            counts["wgmma.sync"] += 1
        elif tok.startswith("mma.sync"):
            counts["mma.sync"] += 1
        elif tok.startswith("cp.async.wait_group"):
            counts["cp.wait"] += 1
        elif tok.startswith("cp.async.commit_group"):
            counts["cp.commit"] += 1
        elif tok.startswith("cp.async"):
            counts["cp.async"] += 1
        elif tok.startswith(("bar.sync", "barrier.")):
            counts["bar.sync"] += 1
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
        elif tok.startswith(("fma.rn.f32", "mul.f32", "add.f32")):
            counts["fp32"] += 1
        elif tok.startswith("selp."):
            counts["selp"] += 1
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
        full = m.group(1)
        base = full.split(".")[0]
        total += 1
        if base in ("QGMMA", "GMMA", "HGMMA", "IGMMA"):
            counts["QGMMA"] += 1
        elif base in ("HMMA", "IMMA", "QMMA"):
            counts["MMA"] += 1
        elif base == "WARPGROUP":
            counts["WARPGROUP"] += 1
        elif base == "LDGSTS":
            counts["LDGSTS"] += 1
        elif base == "LDGDEPBAR":
            counts["LDGDEPBAR"] += 1
        elif base == "LDG":
            counts["LDG"] += 1
        elif base == "STG":
            counts["STG"] += 1
        elif base == "LDS":
            counts["LDS"] += 1
        elif base == "STS":
            counts["STS"] += 1
        elif base in ("LDL", "STL"):
            counts["LDL/STL"] += 1
        elif base in ("BAR", "BSYNC", "BSSY", "WARPSYNC", "DEPBAR"):
            counts["BAR/SYNC"] += 1
        elif base in ("FFMA", "FMUL", "FADD"):
            counts["FP32"] += 1
        elif base in ("SEL", "FSEL"):
            counts["SEL"] += 1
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
# NCU raw CSV parser (CPU-only, supports both NCU 2024.1 and NCU 2025.3)
# ---------------------------------------------------------------------------


def parse_ncu_csv(csv_path: str, sku: str) -> None:
    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))
    headers, units, data_rows = rows[0], rows[1], rows[2:]
    col = {h: i for i, h in enumerate(headers)}
    manifest = expected_ncu_launches(sku)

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

    def meta_for(idx: int, kname: str) -> dict:
        if idx < len(manifest):
            return manifest[idx]
        return {
            "case": f"launch#{idx}",
            "variant": "Ours" if "fp8_block32" in kname else "Baseline",
            "role": "reduce" if "reduce" in kname else "gemm",
            "desc": kname[:22],
        }

    print(f"=== NCU REPORT ({sku.upper()}, {len(data_rows)} launches) ===")
    print("\n=== TABLE 1: PER-LAUNCH OVERVIEW, OCCUPANCY & COMPUTE PIPES ===")
    hdr1 = (
        f"{'ID':>2} | {'Case':<13} | {'Var':<8} | {'Config':<22} | {'Grid':<11} | "
        f"{'Dur(us)':>7} | {'SM%':>5} | {'TC%':>5} | {'FMA%':>5} | {'LSU%':>5} | "
        f"{'DRAM GB/s':>9} | {'Reg':>3} | {'SMEM KB':>7} | {'ThOcc':>5} | {'AchOcc':>6} | {'Iss%':>5}"
    )
    print(hdr1)
    print("-" * len(hdr1))

    totals: dict[tuple[str, str], dict[str, float | str]] = {}
    for idx, r in enumerate(data_rows):
        kname = r[col["Kernel Name"]]
        meta = meta_for(idx, kname)
        dur = scale_dur_us(r)
        grid = r[col["Grid Size"]].replace(" ", "")
        sm_pct = getf(r, "sm__throughput.avg.pct_of_peak_sustained_elapsed")
        tc_pct = getf(
            r,
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
            "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
        )
        fma_pct = getf(
            r,
            "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active",
            "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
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
            f"{idx:>2} | {meta['case']:<13} | {meta['variant']:<8} | {meta['desc']:<22} | "
            f"{grid:<11} | {dur:>7.2f} | {sm_pct:>5.1f} | {tc_pct:>5.1f} | {fma_pct:>5.1f} | "
            f"{lsu_pct:>5.1f} | {dram_gbs:>9.1f} | {reg:>3} | {smem_kb:>7.1f} | "
            f"{th_occ:>5.1f} | {ach_occ:>6.1f} | {iss_pct:>5.1f}"
        )
        key = (meta["case"], meta["variant"])
        entry = totals.setdefault(key, {"gemm": 0.0, "reduce": 0.0, "desc": ""})
        if meta["role"] == "gemm":
            entry["gemm"] = float(entry["gemm"]) + dur
            entry["desc"] = meta["desc"]
        else:
            entry["reduce"] = float(entry["reduce"]) + dur

    print("\n=== TABLE 2: COMBINED GEMM + REDUCE LATENCY (NCU BASE CLOCK, us) ===")
    hdr_c = (
        f"{'Case':<13} | {'Base Config':<22} | {'Base(G+R)':>15} | "
        f"{'Ours Config':<22} | {'Ours(G+R)':>15} | {'Speedup':>7}"
    )
    print(hdr_c)
    print("-" * len(hdr_c))
    for case_name, _, _, _ in PROFILE_CASES:
        b = totals.get((case_name, "Baseline"))
        o = totals.get((case_name, "Ours"))
        if not b or not o:
            continue
        bt = float(b["gemm"]) + float(b["reduce"])
        ot = float(o["gemm"]) + float(o["reduce"])
        spd = bt / ot if ot > 0 else 0.0
        b_str = f"{float(b['gemm']):6.2f}+{float(b['reduce']):5.2f}"
        o_str = f"{float(o['gemm']):6.2f}+{float(o['reduce']):5.2f}"
        print(
            f"{case_name:<13} | {str(b['desc']):<22} | {b_str:>15} | "
            f"{str(o['desc']):<22} | {o_str:>15} | {spd:>6.2f}x"
        )

    print("\n=== TABLE 3: MEMORY OPS, CACHE HIT & LOCAL SPILLS (GEMM LAUNCHES) ===")
    hdr2 = (
        f"{'ID':>2} | {'Case':<13} | {'Var':<8} | {'Inst(K)':>8} | {'Gld':>8} | "
        f"{'Ldgsts':>8} | {'Wgmma':>7} | {'Sld':>7} | {'Sst':>7} | {'Loc':>4} | "
        f"{'FMUL/FMA':>8} | {'L1Hit%':>6} | {'L2Hit%':>6} | {'DRAM MB':>7}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for idx, r in enumerate(data_rows):
        meta = meta_for(idx, r[col["Kernel Name"]])
        if meta["role"] != "gemm":
            continue
        inst_k = getf(r, "smsp__inst_executed.sum") / 1e3
        gld = getf(r, "smsp__sass_inst_executed_op_global_ld.sum")
        ldgsts = getf(
            r,
            "smsp__inst_executed_op_ldgsts.sum",
            "smsp__sass_inst_executed_op_ldgsts.sum",
        )
        wgmma = getf(r, "smsp__sass_inst_executed_op_shared_gmma.sum")
        sld = getf(r, "smsp__sass_inst_executed_op_shared_ld.sum")
        sst = getf(r, "smsp__sass_inst_executed_op_shared_st.sum")
        loc = getf(r, "smsp__sass_inst_executed_op_local_ld.sum") + getf(
            r, "smsp__sass_inst_executed_op_local_st.sum"
        )
        ffma = getf(
            r, "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum.per_cycle_elapsed"
        )
        fmul = getf(
            r, "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum.per_cycle_elapsed"
        )
        fmul_ratio = (fmul / ffma) if ffma > 0 else 0.0
        l1hit = getf(r, "l1tex__t_sector_hit_rate.pct")
        l2hit = getf(r, "lts__t_sector_hit_rate.pct")
        dram_mb = scale_bytes_mb(r, "dram__bytes.sum") or (
            scale_bytes_mb(r, "dram__bytes_read.sum")
            + scale_bytes_mb(r, "dram__bytes_write.sum")
        )
        print(
            f"{idx:>2} | {meta['case']:<13} | {meta['variant']:<8} | {inst_k:>8.1f} | "
            f"{gld:>8.0f} | {ldgsts:>8.0f} | {wgmma:>7.0f} | {sld:>7.0f} | "
            f"{sst:>7.0f} | {loc:>4.0f} | {fmul_ratio:>8.2f} | "
            f"{l1hit:>6.1f} | {l2hit:>6.1f} | {dram_mb:>7.2f}"
        )

    stalls = [
        ("long_sb", "long_scoreboard"),
        ("short_sb", "short_scoreboard"),
        ("wait", "wait"),
        ("barrier", "barrier"),
        ("lg_thr", "lg_throttle"),
        ("mio_thr", "mio_throttle"),
        ("math_thr", "math_pipe_throttle"),
        ("not_sel", "not_selected"),
        ("selected", "selected"),
    ]
    print("\n=== TABLE 4: WARP STALL REASONS (Cycles / Issued Inst, GEMM LAUNCHES) ===")
    hdr3 = f"{'ID':>2} | {'Case':<13} | {'Var':<8} | " + " | ".join(
        f"{lbl:>8}" for lbl, _ in stalls
    )
    print(hdr3)
    print("-" * len(hdr3))
    for idx, r in enumerate(data_rows):
        meta = meta_for(idx, r[col["Kernel Name"]])
        if meta["role"] != "gemm":
            continue
        vals = [
            getf(r, f"smsp__average_warps_issue_stalled_{name}_per_issue_active.ratio")
            for _, name in stalls
        ]
        print(
            f"{idx:>2} | {meta['case']:<13} | {meta['variant']:<8} | "
            + " | ".join(f"{v:>8.2f}" for v in vals)
        )


# ---------------------------------------------------------------------------
# GPU Kernels (lazy-imported so parse-ncu runs on CPU-only hosts)
# ---------------------------------------------------------------------------


def _build_gpu_module():
    global triton, tl
    import torch
    import torch.nn.functional as F
    import triton as _triton
    import triton.language as _tl

    # Triton 3.0 resolves `tl` in module globals when compiling `@triton.jit`
    # functions defined inside a helper.
    triton = _triton
    tl = _tl

    # ----- Upstream SGLang baseline Triton kernels -----
    @triton.jit
    def _w8a8_block_fp8_matmul(
        A,
        B,
        C,
        As,
        Bs,
        M,
        N,
        K,
        group_n,
        group_k,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        stride_As_m,
        stride_As_k,
        stride_Bs_k,
        stride_Bs_n,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        needs_masking: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = B + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
        As_ptrs = As + offs_am * stride_As_m
        offs_bsn = offs_bn // group_n
        Bs_ptrs = Bs + offs_bsn * stride_Bs_n
        n_tiles_k_per_group_k = group_k // BLOCK_SIZE_K

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            if needs_masking:
                a = tl.load(
                    a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0
                )
                b = tl.load(
                    b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0
                )
            else:
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
            a_s = tl.load(As_ptrs)
            b_s = tl.load(Bs_ptrs)
            scale_step_k = tl.where((k + 1) % n_tiles_k_per_group_k == 0, 1, 0)
            accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk
            As_ptrs += scale_step_k * stride_As_k
            Bs_ptrs += scale_step_k * stride_Bs_k

        c = accumulator.to(tl.bfloat16)
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)

    @triton.jit
    def _w8a8_block_fp8_matmul_hopper(
        A,
        B,
        C,
        As,
        Bs,
        M,
        N,
        K,
        group_n,
        group_k,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        stride_As_m,
        stride_As_k,
        stride_Bs_k,
        stride_Bs_n,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        needs_masking: tl.constexpr,
        SWAP_AB: tl.constexpr = False,
        SPLIT_K: tl.constexpr = 1,
    ):
        pid = tl.program_id(axis=0)
        split = tl.program_id(axis=1)
        tiles_per_split = tl.cdiv(tl.cdiv(K, BLOCK_SIZE_K), SPLIT_K)
        first_tile = split * tiles_per_split
        C += split * M * N
        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = B + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
        As_ptrs = As + offs_am * stride_As_m
        offs_bsn = offs_bn // group_n
        Bs_ptrs = Bs + offs_bsn * stride_Bs_n
        n_tiles_k_per_group_k = group_k // BLOCK_SIZE_K

        a_ptrs += first_tile * BLOCK_SIZE_K * stride_ak
        b_ptrs += first_tile * BLOCK_SIZE_K * stride_bk
        As_ptrs += (first_tile // n_tiles_k_per_group_k) * stride_As_k
        Bs_ptrs += (first_tile // n_tiles_k_per_group_k) * stride_Bs_k

        if SWAP_AB:
            accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
        else:
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(
            first_tile,
            tl.minimum(first_tile + tiles_per_split, tl.cdiv(K, BLOCK_SIZE_K)),
        ):
            if needs_masking:
                a = tl.load(
                    a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0
                )
                b = tl.load(
                    b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0
                )
            else:
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
            a_s = tl.load(As_ptrs)
            b_s = tl.load(Bs_ptrs)
            scale_step_k = tl.where((k + 1) % n_tiles_k_per_group_k == 0, 1, 0)
            if SWAP_AB:
                accumulator += (
                    tl.dot(tl.trans(b), tl.trans(a)) * b_s[:, None] * a_s[None, :]
                )
            else:
                accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk
            As_ptrs += scale_step_k * stride_As_k
            Bs_ptrs += scale_step_k * stride_Bs_k

        if SWAP_AB:
            accumulator = tl.trans(accumulator)
        if C.dtype.element_ty == tl.bfloat16:
            c = accumulator.to(tl.bfloat16)
        else:
            c = accumulator.to(tl.float32)
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)

    @triton.jit
    def _reduce_block_fp8_split_k(
        Parts, Out, ELEMENTS: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        splits = tl.arange(0, SPLITS)
        values = tl.load(
            Parts + splits[:, None] * ELEMENTS + offsets[None, :],
            offsets[None, :] < ELEMENTS,
            0.0,
        )
        tl.store(Out + offsets, tl.sum(values, axis=0), offsets < ELEMENTS)

    # ----- Ours: PR #1 v2 SM90 block-32x32 FP8 kernel family -----
    @triton.jit
    def _fp8_block32_gemv_kernel(
        a_ptr,
        b_ptr,
        a_scale_ptr,
        b_scale_ptr,
        out_ptr,
        K: tl.constexpr,
        NUM_K_GROUPS: tl.constexpr,
        stride_b_scale_n,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, 32)
        accumulator = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b_row_ptrs = b_ptr + offs_n.to(tl.int64)[:, None] * K
        b_scale_row_ptr = b_scale_ptr + pid_n.to(tl.int64) * stride_b_scale_n
        for k_group in range(0, NUM_K_GROUPS):
            offs_k_group = k_group * 32 + offs_k
            a_tile = tl.load(a_ptr + offs_k_group, eviction_policy="evict_last").to(
                tl.float32
            )
            b_tile = tl.load(
                b_row_ptrs + offs_k_group[None, :], eviction_policy="evict_first"
            ).to(tl.float32)
            a_scale = tl.load(a_scale_ptr + k_group)
            b_scale = tl.load(b_scale_row_ptr + k_group)
            accumulator += tl.sum(b_tile * a_tile[None, :], axis=1) * a_scale * b_scale
        tl.store(out_ptr + offs_n, accumulator.to(tl.bfloat16))

    @triton.jit
    def _fp8_block32_swapab_wgmma_kernel(
        a_ptr,
        b_ptr,
        a_scale_ptr,
        b_scale_ptr,
        out_ptr,
        M,
        stride_split_k,
        N: tl.constexpr,
        K: tl.constexpr,
        NUM_K_GROUPS: tl.constexpr,
        stride_a_m,
        stride_a_scale_m,
        stride_b_scale_n,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        DIRECT_STORE: tl.constexpr,
        EXACT_EVEN_K: tl.constexpr,
        FULL_M: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, 32)
        if not FULL_M:
            m_mask = offs_m < M

        stride_a_m_aligned = tl.multiple_of(stride_a_m, 32)
        offs_m_int64 = offs_m.to(tl.int64)
        a_row_ptrs = a_ptr + offs_m_int64[:, None] * stride_a_m_aligned
        b_row_ptrs = b_ptr + offs_n.to(tl.int64)[:, None] * K
        a_scale_row_ptrs = a_scale_ptr + offs_m_int64 * stride_a_scale_m

        offs_n_local = tl.arange(0, BLOCK_N)
        if BLOCK_N == 128:
            n_scale_group_base = pid_n.to(tl.int64) * 4
            b_scale_row_ptr_0 = (
                b_scale_ptr + (n_scale_group_base + 0) * stride_b_scale_n
            )
            b_scale_row_ptr_1 = (
                b_scale_ptr + (n_scale_group_base + 1) * stride_b_scale_n
            )
            b_scale_row_ptr_2 = (
                b_scale_ptr + (n_scale_group_base + 2) * stride_b_scale_n
            )
            b_scale_row_ptr_3 = (
                b_scale_ptr + (n_scale_group_base + 3) * stride_b_scale_n
            )
            is_n_lt_32 = offs_n_local[:, None] < 32
            is_n_lt_64 = offs_n_local[:, None] < 64
            is_n_lt_96 = offs_n_local[:, None] < 96
        else:
            n_scale_group_base = pid_n.to(tl.int64) * 2
            b_scale_row_ptr_0 = (
                b_scale_ptr + (n_scale_group_base + 0) * stride_b_scale_n
            )
            b_scale_row_ptr_1 = (
                b_scale_ptr + (n_scale_group_base + 1) * stride_b_scale_n
            )
            is_n_lt_32 = offs_n_local[:, None] < 32

        accumulator = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)

        if EXACT_EVEN_K:
            K_GROUPS_PER_SPLIT: tl.constexpr = NUM_K_GROUPS // SPLIT_K
            k_group_start = pid_k * K_GROUPS_PER_SPLIT
            for pair_idx in range(0, K_GROUPS_PER_SPLIT // 2):
                k_group_0 = k_group_start + pair_idx * 2
                offs_k_0 = tl.multiple_of(k_group_0 * 32, 32) + offs_k
                b_tile_0 = tl.load(b_row_ptrs + offs_k_0[None, :])
                if FULL_M:
                    a_tile_0 = tl.load(a_row_ptrs + offs_k_0[None, :])
                    a_scale_0 = tl.load(a_scale_row_ptrs + k_group_0)
                else:
                    a_tile_0 = tl.load(
                        a_row_ptrs + offs_k_0[None, :], mask=m_mask[:, None], other=0.0
                    )
                    a_scale_0 = tl.load(
                        a_scale_row_ptrs + k_group_0, mask=m_mask, other=0.0
                    )
                dot_0 = tl.dot(b_tile_0, tl.trans(a_tile_0))
                b_scale_0_group_0 = tl.load(b_scale_row_ptr_0 + k_group_0)
                b_scale_0_group_1 = tl.load(b_scale_row_ptr_1 + k_group_0)
                if BLOCK_N == 128:
                    b_scale_0_group_2 = tl.load(b_scale_row_ptr_2 + k_group_0)
                    b_scale_0_group_3 = tl.load(b_scale_row_ptr_3 + k_group_0)

                k_group_1 = k_group_0 + 1
                offs_k_1 = tl.multiple_of(k_group_1 * 32, 32) + offs_k
                b_tile_1 = tl.load(b_row_ptrs + offs_k_1[None, :])
                if FULL_M:
                    a_tile_1 = tl.load(a_row_ptrs + offs_k_1[None, :])
                    a_scale_1 = tl.load(a_scale_row_ptrs + k_group_1)
                else:
                    a_tile_1 = tl.load(
                        a_row_ptrs + offs_k_1[None, :], mask=m_mask[:, None], other=0.0
                    )
                    a_scale_1 = tl.load(
                        a_scale_row_ptrs + k_group_1, mask=m_mask, other=0.0
                    )
                dot_1 = tl.dot(b_tile_1, tl.trans(a_tile_1))
                b_scale_1_group_0 = tl.load(b_scale_row_ptr_0 + k_group_1)
                b_scale_1_group_1 = tl.load(b_scale_row_ptr_1 + k_group_1)

                scale_0_group_0 = b_scale_0_group_0 * a_scale_0
                scale_0_group_1 = b_scale_0_group_1 * a_scale_0
                scale_1_group_0 = b_scale_1_group_0 * a_scale_1
                scale_1_group_1 = b_scale_1_group_1 * a_scale_1
                if BLOCK_N == 128:
                    b_scale_1_group_2 = tl.load(b_scale_row_ptr_2 + k_group_1)
                    b_scale_1_group_3 = tl.load(b_scale_row_ptr_3 + k_group_1)
                    scale_0_lower = tl.where(
                        is_n_lt_32, scale_0_group_0[None, :], scale_0_group_1[None, :]
                    )
                    scale_0_upper = tl.where(
                        is_n_lt_96,
                        (b_scale_0_group_2 * a_scale_0)[None, :],
                        (b_scale_0_group_3 * a_scale_0)[None, :],
                    )
                    accumulator += dot_0 * tl.where(
                        is_n_lt_64, scale_0_lower, scale_0_upper
                    )
                    scale_1_lower = tl.where(
                        is_n_lt_32, scale_1_group_0[None, :], scale_1_group_1[None, :]
                    )
                    scale_1_upper = tl.where(
                        is_n_lt_96,
                        (b_scale_1_group_2 * a_scale_1)[None, :],
                        (b_scale_1_group_3 * a_scale_1)[None, :],
                    )
                    accumulator += dot_1 * tl.where(
                        is_n_lt_64, scale_1_lower, scale_1_upper
                    )
                else:
                    accumulator += dot_0 * tl.where(
                        is_n_lt_32, scale_0_group_0[None, :], scale_0_group_1[None, :]
                    )
                    accumulator += dot_1 * tl.where(
                        is_n_lt_32, scale_1_group_0[None, :], scale_1_group_1[None, :]
                    )
        else:
            k_groups_per_split = (NUM_K_GROUPS + SPLIT_K - 1) // SPLIT_K
            k_group_start = pid_k * k_groups_per_split
            k_group_end = tl.minimum(k_group_start + k_groups_per_split, NUM_K_GROUPS)
            for k_group in range(k_group_start, k_group_end):
                offs_k_group = tl.multiple_of(k_group * 32, 32) + offs_k
                b_tile = tl.load(b_row_ptrs + offs_k_group[None, :])
                if FULL_M:
                    a_tile = tl.load(a_row_ptrs + offs_k_group[None, :])
                    a_scale = tl.load(a_scale_row_ptrs + k_group)
                else:
                    a_tile = tl.load(
                        a_row_ptrs + offs_k_group[None, :],
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    a_scale = tl.load(
                        a_scale_row_ptrs + k_group, mask=m_mask, other=0.0
                    )
                dot = tl.dot(b_tile, tl.trans(a_tile))
                scale_group_0 = tl.load(b_scale_row_ptr_0 + k_group) * a_scale
                scale_group_1 = tl.load(b_scale_row_ptr_1 + k_group) * a_scale
                if BLOCK_N == 128:
                    scale_group_2 = tl.load(b_scale_row_ptr_2 + k_group) * a_scale
                    scale_group_3 = tl.load(b_scale_row_ptr_3 + k_group) * a_scale
                    scale_lower = tl.where(
                        is_n_lt_32, scale_group_0[None, :], scale_group_1[None, :]
                    )
                    scale_upper = tl.where(
                        is_n_lt_96, scale_group_2[None, :], scale_group_3[None, :]
                    )
                    accumulator += dot * tl.where(is_n_lt_64, scale_lower, scale_upper)
                else:
                    accumulator += dot * tl.where(
                        is_n_lt_32, scale_group_0[None, :], scale_group_1[None, :]
                    )

        out_tile = tl.trans(accumulator)
        offs_out = offs_m_int64[:, None] * N + offs_n[None, :]
        if DIRECT_STORE:
            if FULL_M:
                tl.store(out_ptr + offs_out, out_tile.to(tl.bfloat16))
            else:
                tl.store(
                    out_ptr + offs_out, out_tile.to(tl.bfloat16), mask=m_mask[:, None]
                )
        else:
            partial_base_ptr = out_ptr + pid_k.to(tl.int64) * tl.cast(
                stride_split_k, tl.int64
            )
            if FULL_M:
                tl.store(partial_base_ptr + offs_out, out_tile)
            else:
                tl.store(partial_base_ptr + offs_out, out_tile, mask=m_mask[:, None])

    @triton.jit
    def _fp8_block32_splitk_reduce_kernel(
        partials_ptr,
        out_ptr,
        stride_split_k,
        N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row_idx = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        partials_row_ptrs = partials_ptr + row_idx * N + offs_n
        stride_split_k_int64 = tl.cast(stride_split_k, tl.int64)
        accumulator = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for split_idx in tl.static_range(SPLIT_K):
            accumulator += tl.load(
                partials_row_ptrs + split_idx * stride_split_k_int64,
                mask=n_mask,
                other=0.0,
            )
        tl.store(
            out_ptr + row_idx * N + offs_n, accumulator.to(tl.bfloat16), mask=n_mask
        )

    @triton.jit
    def _fp8_block32_large_m_wgmma_kernel(
        a_ptr,
        b_ptr,
        a_scale_ptr,
        b_scale_ptr,
        out_ptr,
        M,
        stride_split_k,
        N: tl.constexpr,
        K: tl.constexpr,
        NUM_K_GROUPS: tl.constexpr,
        stride_a_m,
        stride_a_scale_m,
        stride_b_scale_n,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        DIRECT_STORE: tl.constexpr,
        USE_INT64_OFFSETS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pid_k = tl.program_id(1)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = N // BLOCK_N
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_a_m = offs_m % M
        if USE_INT64_OFFSETS:
            offs_a_m = offs_a_m.to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, 32)
        a_row_ptrs = a_ptr + offs_a_m[:, None] * stride_a_m
        b_row_ptrs = b_ptr + offs_n.to(tl.int64)[:, None] * K
        a_scale_row_ptrs = a_scale_ptr + offs_a_m * stride_a_scale_m

        offs_n_local = tl.arange(0, BLOCK_N)
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        k_groups_per_split = (NUM_K_GROUPS + SPLIT_K - 1) // SPLIT_K
        k_group_start = pid_k * k_groups_per_split
        k_group_end = tl.minimum(k_group_start + k_groups_per_split, NUM_K_GROUPS)

        if BLOCK_N == 128:
            n_scale_group_base = pid_n.to(tl.int64) * 4
            b_scale_row_ptr_0 = (
                b_scale_ptr + (n_scale_group_base + 0) * stride_b_scale_n
            )
            b_scale_row_ptr_1 = (
                b_scale_ptr + (n_scale_group_base + 1) * stride_b_scale_n
            )
            b_scale_row_ptr_2 = (
                b_scale_ptr + (n_scale_group_base + 2) * stride_b_scale_n
            )
            b_scale_row_ptr_3 = (
                b_scale_ptr + (n_scale_group_base + 3) * stride_b_scale_n
            )
            for k_group in range(k_group_start, k_group_end):
                offs_k_group = k_group * 32 + offs_k
                a_tile = tl.load(a_row_ptrs + offs_k_group[None, :])
                b_tile = tl.load(b_row_ptrs + offs_k_group[None, :])
                dot = tl.dot(a_tile, tl.trans(b_tile))
                a_scale = tl.load(a_scale_row_ptrs + k_group)
                b_scale_0 = tl.load(b_scale_row_ptr_0 + k_group)
                b_scale_1 = tl.load(b_scale_row_ptr_1 + k_group)
                b_scale_2 = tl.load(b_scale_row_ptr_2 + k_group)
                b_scale_3 = tl.load(b_scale_row_ptr_3 + k_group)
                scale_lower_half = tl.where(
                    offs_n_local[None, :] < 32,
                    (a_scale * b_scale_0)[:, None],
                    (a_scale * b_scale_1)[:, None],
                )
                scale_upper_half = tl.where(
                    offs_n_local[None, :] < 96,
                    (a_scale * b_scale_2)[:, None],
                    (a_scale * b_scale_3)[:, None],
                )
                accumulator += dot * tl.where(
                    offs_n_local[None, :] < 64, scale_lower_half, scale_upper_half
                )
        elif BLOCK_N == 64:
            n_scale_group_base = pid_n.to(tl.int64) * 2
            b_scale_row_ptr_0 = (
                b_scale_ptr + (n_scale_group_base + 0) * stride_b_scale_n
            )
            b_scale_row_ptr_1 = (
                b_scale_ptr + (n_scale_group_base + 1) * stride_b_scale_n
            )
            for k_group in range(k_group_start, k_group_end):
                offs_k_group = k_group * 32 + offs_k
                a_tile = tl.load(a_row_ptrs + offs_k_group[None, :])
                b_tile = tl.load(b_row_ptrs + offs_k_group[None, :])
                dot = tl.dot(a_tile, tl.trans(b_tile))
                a_scale = tl.load(a_scale_row_ptrs + k_group)
                b_scale_0 = tl.load(b_scale_row_ptr_0 + k_group)
                b_scale_1 = tl.load(b_scale_row_ptr_1 + k_group)
                accumulator += dot * tl.where(
                    offs_n_local[None, :] < 32,
                    (a_scale * b_scale_0)[:, None],
                    (a_scale * b_scale_1)[:, None],
                )
        else:
            b_scale_row_ptr = b_scale_ptr + pid_n.to(tl.int64) * stride_b_scale_n
            for k_group in range(k_group_start, k_group_end):
                offs_k_group = k_group * 32 + offs_k
                a_tile = tl.load(a_row_ptrs + offs_k_group[None, :])
                b_tile = tl.load(b_row_ptrs + offs_k_group[None, :])
                dot = tl.dot(a_tile, tl.trans(b_tile))
                a_scale = tl.load(a_scale_row_ptrs + k_group)
                b_scale = tl.load(b_scale_row_ptr + k_group)
                accumulator += dot * (a_scale * b_scale)[:, None]

        offs_out_m = offs_m.to(tl.int64) if USE_INT64_OFFSETS else offs_m
        m_mask = offs_m < M
        offs_out = offs_out_m[:, None] * N + offs_n[None, :]
        if DIRECT_STORE:
            tl.store(
                out_ptr + offs_out, accumulator.to(tl.bfloat16), mask=m_mask[:, None]
            )
        else:
            partial_base_ptr = out_ptr + pid_k.to(tl.int64) * tl.cast(
                stride_split_k, tl.int64
            )
            tl.store(partial_base_ptr + offs_out, accumulator, mask=m_mask[:, None])

    def quantize_act(x):
        m, k = x.shape
        xv = x.float().view(m, k // 32, 32)
        scale = xv.abs().amax(dim=-1).clamp(min=1e-4) / 448.0
        q = (xv / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q.view(m, k).contiguous(), scale.contiguous()

    def quantize_weight(w):
        n, k = w.shape
        wv = w.float().view(n // 32, 32, k // 32, 32)
        scale = wv.abs().amax(dim=(1, 3)).clamp(min=1e-4) / 448.0
        q = (wv / scale[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q.view(n, k).contiguous(), scale.contiguous()

    def dequant_ref(A, B, As, Bs):
        m, k = A.shape
        n = B.shape[0]
        af = (A.float().view(m, k // 32, 32) * As.unsqueeze(-1)).view(m, k)
        bf = (B.float().view(n // 32, 32, k // 32, 32) * Bs[:, None, :, None]).view(
            n, k
        )
        return (af @ bf.t()).to(torch.bfloat16)

    def launch_baseline(A, B, As, Bs, out, cfg, partials=None):
        m, k = A.shape
        n = B.shape[0]
        hopper = bool(cfg.get("SWAP_AB", False) or cfg.get("SPLIT_K", 1) > 1)
        kernel = _w8a8_block_fp8_matmul_hopper if hopper else _w8a8_block_fp8_matmul
        sk = int(cfg.get("SPLIT_K", 1)) if hopper else 1
        if sk > 1:
            target = (
                partials
                if partials is not None
                else torch.empty((sk, m, n), device=A.device, dtype=torch.float32)
            )
        else:
            target = out
        grid_blocks = triton.cdiv(m, cfg["BLOCK_SIZE_M"]) * triton.cdiv(
            n, cfg["BLOCK_SIZE_N"]
        )
        grid = (grid_blocks, sk) if hopper else (grid_blocks,)
        compiled_gemm = kernel[grid](
            A,
            B,
            target,
            As,
            Bs,
            m,
            n,
            k,
            32,
            32,
            A.stride(-2),
            A.stride(-1),
            B.stride(1),
            B.stride(0),
            out.stride(-2),
            out.stride(-1),
            As.stride(-2),
            As.stride(-1),
            Bs.stride(1),
            Bs.stride(0),
            **cfg,
            needs_masking=bool(k % cfg["BLOCK_SIZE_K"] != 0),
        )
        compiled_red = None
        if sk > 1:
            compiled_red = _reduce_block_fp8_split_k[(triton.cdiv(m * n, 256),)](
                target, out, m * n, sk, 256
            )
        return compiled_gemm, compiled_red

    def launch_ours(A, B, As, Bs, out, plan, partials=None):
        m, k = A.shape
        n = B.shape[0]
        kg = k // 32
        if plan["regime"] == "gemv":
            cg = _fp8_block32_gemv_kernel[(n // 32,)](
                A,
                B,
                As,
                Bs,
                out,
                K=k,
                NUM_K_GROUPS=kg,
                stride_b_scale_n=Bs.stride(0),
                BLOCK_N=32,
                num_warps=4,
                num_stages=3,
            )
            return cg, None

        sk = plan["split_k"]
        direct = sk == 1
        if direct:
            target = out
        else:
            target = (
                partials
                if partials is not None
                else torch.empty((sk, m, n), device=A.device, dtype=torch.float32)
            )

        if plan["regime"] == "swapab":
            bn = plan["block_n"]
            bm = plan["block_m"]
            cg = _fp8_block32_swapab_wgmma_kernel[(n // bn, sk)](
                A,
                B,
                As,
                Bs,
                target,
                m,
                m * n,
                N=n,
                K=k,
                NUM_K_GROUPS=kg,
                stride_a_m=A.stride(0),
                stride_a_scale_m=As.stride(0),
                stride_b_scale_n=Bs.stride(0),
                SPLIT_K=sk,
                BLOCK_M=bm,
                BLOCK_N=bn,
                DIRECT_STORE=direct,
                EXACT_EVEN_K=plan["exact_even_k"],
                FULL_M=plan["full_m"],
                num_warps=plan["num_warps"],
                num_stages=plan["num_stages"],
            )
        else:
            bn = plan["block_n"]
            bm = plan["block_m"]
            num_tiles = triton.cdiv(m, bm) * (n // bn)
            cg = _fp8_block32_large_m_wgmma_kernel[(num_tiles, sk)](
                A,
                B,
                As,
                Bs,
                target,
                m,
                m * n,
                N=n,
                K=k,
                NUM_K_GROUPS=kg,
                stride_a_m=A.stride(0),
                stride_a_scale_m=As.stride(0),
                stride_b_scale_n=Bs.stride(0),
                SPLIT_K=sk,
                BLOCK_M=bm,
                BLOCK_N=bn,
                GROUP_SIZE_M=32,
                DIRECT_STORE=direct,
                USE_INT64_OFFSETS=False,
                num_warps=plan["num_warps"],
                num_stages=plan["num_stages"],
            )

        cr = None
        if not direct:
            rbn = plan["reduce_bn"]
            cr = _fp8_block32_splitk_reduce_kernel[(m, triton.cdiv(n, rbn))](
                target,
                out,
                m * n,
                N=n,
                SPLIT_K=sk,
                BLOCK_N=rbn,
                num_warps=4 if rbn >= 256 else 2,
            )
        return cg, cr

    return {
        "torch": torch,
        "F": F,
        "triton": triton,
        "quantize_act": quantize_act,
        "quantize_weight": quantize_weight,
        "dequant_ref": dequant_ref,
        "launch_baseline": launch_baseline,
        "launch_ours": launch_ours,
    }


def _detect_sku(torch_mod, sku_arg: str) -> tuple[str, int, bool]:
    props = torch_mod.cuda.get_device_properties(0)
    sm_count = props.multi_processor_count
    if sku_arg == "auto":
        sku = "h20" if sm_count <= 96 else "h200"
    else:
        sku = sku_arg
    is_h20 = sku == "h20"
    return sku, sm_count, is_h20


def _mode_dump(out_dir: str, sku_arg: str) -> None:
    gpu = _build_gpu_module()
    torch = gpu["torch"]
    triton = gpu["triton"]
    sku, sm_count, is_h20 = _detect_sku(torch, sku_arg)
    props = torch.cuda.get_device_properties(0)
    os.makedirs(out_dir, exist_ok=True)
    print(
        f"=== Static PTX / SASS Dump | sku={sku} | SM=({props.major},{props.minor}) "
        f"| SMs={sm_count} | torch={torch.__version__} | triton={triton.__version__} ==="
    )

    records = []
    for case_name, n, k, m in PROFILE_CASES:
        g = torch.Generator(device="cuda").manual_seed(100 + m + n)
        a_bf = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
        b_bf = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
        A, As = gpu["quantize_act"](a_bf)
        B, Bs = gpu["quantize_weight"](b_bf)
        ref = gpu["dequant_ref"](A, B, As, Bs)

        out_base = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        out_ours = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        cfg_base = UPSTREAM_CONFIGS[sku][case_name]
        plan = plan_ours(m, n, k, sm_count, is_h20)

        cg_base, _ = gpu["launch_baseline"](A, B, As, Bs, out_base, cfg_base)
        cg_ours, _ = gpu["launch_ours"](A, B, As, Bs, out_ours, plan)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_ours, ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out_base, ref, rtol=2e-2, atol=2e-2)

        hopper = bool(cfg_base.get("SWAP_AB", False) or cfg_base.get("SPLIT_K", 1) > 1)
        sk_base = int(cfg_base.get("SPLIT_K", 1)) if hopper else 1
        base_desc = (
            f"{'swap' if cfg_base.get('SWAP_AB') else 'hop' if hopper else 'std'}"
            f"_m{cfg_base['BLOCK_SIZE_M']}n{cfg_base['BLOCK_SIZE_N']}_sk{sk_base}"
        )

        for var, compiled, desc in (
            ("baseline", cg_base, base_desc),
            ("ours", cg_ours, plan["desc"]),
        ):
            stem = f"{sku}_{var}_{case_name}"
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
            cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
            sass = subprocess.check_output(
                [cuobjdump, "--dump-sass", cubin_path], text=True
            )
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
                    "res": res,
                    "ptx_tot": ptx_tot,
                    "ptx": ptx_cnt,
                    "sass_tot": sass_tot,
                    "sass": sass_cnt,
                }
            )

    print("\n=== STATIC RESOURCE USAGE & SASS INSTRUCTION BREAKDOWN ===")
    hdr = (
        f"{'Case':<13} | {'Var':<8} | {'Config':<22} | {'REG':>3} | {'LOC':>4} | "
        f"{'SMEM':>6} | {'PTX':>5} | {'SASS':>5} | {'QGMMA':>5} | {'MMA':>4} | "
        f"{'WGRP':>4} | {'LDGSTS':>6} | {'LDG':>4} | {'LDS':>4} | {'FFMA':>5} | {'SEL':>4}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in records:
        s = r["sass"]
        print(
            f"{r['case']:<13} | {r['variant']:<8} | {r['desc']:<22} | "
            f"{r['res']['reg']:>3} | {r['res']['local']:>4} | {r['res']['shared']:>6} | "
            f"{r['ptx_tot']:>5} | {r['sass_tot']:>5} | {s['QGMMA']:>5} | {s['MMA']:>4} | "
            f"{s['WARPGROUP']:>4} | {s['LDGSTS']:>6} | {s['LDG']:>4} | {s['LDS']:>4} | "
            f"{s['FP32']:>5} | {s['SEL']:>4}"
        )

    print("\n=== STATIC PTX INSTRUCTION BREAKDOWN ===")
    pcols = [
        "wgmma",
        "wgmma.sync",
        "mma.sync",
        "cp.async",
        "bar.sync",
        "ld.g",
        "st.g",
        "ld.s",
        "st.s",
        "local",
        "fp32",
        "selp",
    ]
    phdr = f"{'Case':<13} | {'Var':<8} | {'Total':>5} | " + " | ".join(
        f"{c:>10}" for c in pcols
    )
    print(phdr)
    print("-" * len(phdr))
    for r in records:
        p = r["ptx"]
        print(
            f"{r['case']:<13} | {r['variant']:<8} | {r['ptx_tot']:>5} | "
            + " | ".join(f"{p[c]:>10}" for c in pcols)
        )

    # Save JSON summary for offline comparison scripts
    summary_path = os.path.join(out_dir, f"{sku}_dump_summary.json")
    with open(summary_path, "w") as f:
        json.dump(
            {
                "sku": sku,
                "sm": [props.major, props.minor],
                "num_sms": sm_count,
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


def _mode_ncu(sku_arg: str) -> None:
    gpu = _build_gpu_module()
    torch = gpu["torch"]
    sku, sm_count, is_h20 = _detect_sku(torch, sku_arg)

    prepared = []
    for case_name, n, k, m in PROFILE_CASES:
        g = torch.Generator(device="cuda").manual_seed(200 + m + n)
        a_bf = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
        b_bf = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
        A, As = gpu["quantize_act"](a_bf)
        B, Bs = gpu["quantize_weight"](b_bf)
        out_base = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        out_ours = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        cfg_base = UPSTREAM_CONFIGS[sku][case_name]
        plan = plan_ours(m, n, k, sm_count, is_h20)
        hopper = bool(cfg_base.get("SWAP_AB", False) or cfg_base.get("SPLIT_K", 1) > 1)
        sk_base = int(cfg_base.get("SPLIT_K", 1)) if hopper else 1
        p_base = (
            torch.empty((sk_base, m, n), device="cuda", dtype=torch.float32)
            if sk_base > 1
            else None
        )
        p_ours = (
            torch.empty((plan["split_k"], m, n), device="cuda", dtype=torch.float32)
            if plan["split_k"] > 1
            else None
        )
        # Warm up outside profiler range so JIT compilation is excluded from NCU.
        gpu["launch_baseline"](A, B, As, Bs, out_base, cfg_base, partials=p_base)
        gpu["launch_ours"](A, B, As, Bs, out_ours, plan, partials=p_ours)
        prepared.append(
            (case_name, A, B, As, Bs, out_base, out_ours, cfg_base, plan, p_base, p_ours)
        )
    torch.cuda.synchronize()

    # Profile ONLY the target GEMM (+ split-K reduce) launches in deterministic order.
    torch.cuda.cudart().cudaProfilerStart()
    for (
        _,
        A,
        B,
        As,
        Bs,
        out_base,
        out_ours,
        cfg_base,
        plan,
        p_base,
        p_ours,
    ) in prepared:
        gpu["launch_baseline"](A, B, As, Bs, out_base, cfg_base, partials=p_base)
        gpu["launch_ours"](A, B, As, Bs, out_ours, plan, partials=p_ours)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def _mode_bench(sku_arg: str) -> None:
    gpu = _build_gpu_module()
    torch = gpu["torch"]
    F = gpu["F"]
    sku, sm_count, is_h20 = _detect_sku(torch, sku_arg)
    stream = torch.cuda.Stream()
    min_ring_bytes = 160 * 1024 * 1024

    def cold_us(call_slot, ring_len: int) -> float:
        steps = ring_len if ring_len >= 16 else ring_len * math.ceil(16 / ring_len)
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            for i in range(min(steps, 4)):
                call_slot(i % ring_len)
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                for i in range(steps):
                    call_slot(i % ring_len)
            stream.synchronize()
            for _ in range(5):
                g.replay()
            stream.synchronize()
            times = []
            for _ in range(20):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record(stream)
                g.replay()
                e.record(stream)
                e.synchronize()
                times.append(s.elapsed_time(e))
        del g
        return statistics.median(times) * 1000.0 / steps

    print(
        f"=== Cold-L2 Ring CUDA Graph Bench ({sku.upper()}, SMs={sm_count}, ring >= 160 MB) ==="
    )
    hdr = (
        f"{'Case':<13} | {'Shape (M,N,K)':<18} | {'Base(us)':>8} | {'Ours(us)':>8} | "
        f"{'BF16(us)':>8} | {'vsBase':>7} | {'vsBF16':>7} | {'Ours Config':<22}"
    )
    print(hdr)
    print("-" * len(hdr))
    for case_name, n, k, m in PROFILE_CASES:
        ring_len = max(2, min(128, math.ceil(min_ring_bytes / (n * k))))
        B_r, Bs_r, W_r = [], [], []
        for slot in range(ring_len):
            g = torch.Generator(device="cuda").manual_seed(300 + slot)
            w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
            B, Bs = gpu["quantize_weight"](w)
            B_r.append(B)
            Bs_r.append(Bs)
            W_r.append(w)
        g = torch.Generator(device="cuda").manual_seed(42 + m)
        a_bf = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
        A, As = gpu["quantize_act"](a_bf)
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        cfg_base = UPSTREAM_CONFIGS[sku][case_name]
        plan = plan_ours(m, n, k, sm_count, is_h20)
        hopper = bool(cfg_base.get("SWAP_AB", False) or cfg_base.get("SPLIT_K", 1) > 1)
        sk_base = int(cfg_base.get("SPLIT_K", 1)) if hopper else 1
        p_base = (
            torch.empty((sk_base, m, n), device="cuda", dtype=torch.float32)
            if sk_base > 1
            else None
        )
        p_ours = (
            torch.empty((plan["split_k"], m, n), device="cuda", dtype=torch.float32)
            if plan["split_k"] > 1
            else None
        )
        us_base = cold_us(
            lambda s: gpu["launch_baseline"](
                A, B_r[s], As, Bs_r[s], out, cfg_base, partials=p_base
            ),
            ring_len,
        )
        us_ours = cold_us(
            lambda s: gpu["launch_ours"](
                A, B_r[s], As, Bs_r[s], out, plan, partials=p_ours
            ),
            ring_len,
        )
        us_bf16 = cold_us(lambda s: F.linear(a_bf, W_r[s]), ring_len)
        print(
            f"{case_name:<13} | {f'({m},{n},{k})':<18} | {us_base:>8.2f} | "
            f"{us_ours:>8.2f} | {us_bf16:>8.2f} | {us_base / us_ours:>6.2f}x | "
            f"{us_bf16 / us_ours:>6.2f}x | {plan['desc']:<22}"
        )
        del B_r, Bs_r, W_r
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PTX, SASS, NCU, and Cold-L2 profiling harness for fp8_block32_sm90."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("dump", "ncu", "parse-ncu", "bench", "manifest"),
    )
    parser.add_argument(
        "--sku",
        default="auto",
        choices=("auto", "h20", "h200"),
        help="Target SM90 SKU profile (auto selects h20 for <=96 SMs else h200).",
    )
    parser.add_argument("--out-dir", default="/tmp/poiesis/fp8_block32_sm90/ptx_sass")
    parser.add_argument("--csv", default="")
    args = parser.parse_args()

    if args.mode == "manifest":
        if args.sku == "auto":
            raise SystemExit("--mode manifest requires --sku h20|h200")
        for idx, item in enumerate(expected_ncu_launches(args.sku)):
            print(
                f"{idx:2d} | {item['case']:<13} | {item['variant']:<8} | "
                f"{item['role']:<6} | {item['desc']}"
            )
        return

    if args.mode == "parse-ncu":
        if not args.csv or args.sku == "auto":
            raise SystemExit("--mode parse-ncu requires --csv <path> and --sku h20|h200")
        parse_ncu_csv(args.csv, args.sku)
        return

    if args.mode == "dump":
        _mode_dump(args.out_dir, args.sku)
    elif args.mode == "ncu":
        _mode_ncu(args.sku)
    elif args.mode == "bench":
        _mode_bench(args.sku)


if __name__ == "__main__":
    main()
