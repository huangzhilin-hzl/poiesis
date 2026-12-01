"""Run Inkling-2 QKV3 correctness, PTX/SASS/NCU, and Cold-HBM benchmarks on Modal B200 (SM100).

Usage (from Poiesis root):
    uvx --from 'modal[api-proxy-support]' modal run \
        experiments/ops/triton/modal_b200_qkv_sm100.py \
        --out-tar /tmp/b200_sm100_out.tar.gz
    # Fast NCU + tile sensitivity check only:
    uvx --from 'modal[api-proxy-support]' modal run \
        experiments/ops/triton/modal_b200_qkv_sm100.py \
        --ncu-only --out-tar /tmp/b200_sm100_ncu.tar.gz
"""

from __future__ import annotations

from pathlib import Path

import modal

FLASHINFER_VERSION = "0.6.18.post1"
REMOTE_SCRIPT = "/root/inkling2_qkv_sm100_profile.py"

app = modal.App("poiesis-inkling2-qkv-sm100-b200")

image = (
    modal.Image.from_registry("nvidia/cuda:13.2.1-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("build-essential", "ninja-build")
    .pip_install("torch==2.12.0", index_url="https://download.pytorch.org/whl/cu132")
    .pip_install(
        f"flashinfer-python[cu13]=={FLASHINFER_VERSION}",
        "numpy==2.2.6",
    )
    .pip_install(
        f"flashinfer-cubin=={FLASHINFER_VERSION}",
        index_url="https://flashinfer.ai/whl",
    )
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_file(
        Path(__file__).with_name("inkling2_qkv_sm100_profile.py"), REMOTE_SCRIPT
    )
)


@app.function(image=image, gpu="B200", cpu=4, memory=16384, timeout=1800)
def run_b200(ncu_only: bool = False) -> bytes:
    import io
    import math
    import os
    import shutil
    import statistics
    import subprocess
    import sys
    import tarfile
    import tempfile
    import time

    import flashinfer
    import torch
    import triton

    out_root = Path("/tmp/b200_sm100_out")
    if out_root.exists():
        shutil.rmtree(out_root)
    (out_root / "ptx_sass").mkdir(parents=True)
    (out_root / "ncu").mkdir(parents=True)
    (out_root / "export").mkdir(parents=True)

    props = torch.cuda.get_device_properties(0)
    cap = (props.major, props.minor)
    num_sms = props.multi_processor_count
    sm_tag = f"sm{props.major}{props.minor}"
    info_lines = [
        f"GPU: {torch.cuda.get_device_name(0)}",
        f"Capability: {cap} ({sm_tag})",
        f"SMs: {num_sms}, L2: {props.L2_cache_size / (1024 * 1024):.1f} MB",
        f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}",
        f"Triton: {triton.__version__}, FlashInfer: {flashinfer.__version__}",
    ]
    for line in info_lines:
        print(line, flush=True)
    (out_root / "env_info.txt").write_text("\n".join(info_lines) + "\n")

    sys.path.insert(0, "/root")
    import inkling2_qkv_sm100_profile as prof

    def run_sub(args: list[str], out_name: str, env_extra: dict[str, str] | None = None) -> int:
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        proc = subprocess.run(
            [sys.executable, "-u", REMOTE_SCRIPT, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        print(proc.stdout, flush=True)
        (out_root / out_name).write_text(proc.stdout)
        return proc.returncode

    if not ncu_only:
        # 1. Exact vLLM test_core_ops.py projection + CUDA Graph accuracy checks on SM100
        print("\n=== 1. SM100 Projection + CUDA Graph Accuracy Tests ===", flush=True)
        gpu = prof._build_gpu_module()
        test_shapes = [
            (2304, 6552, 1024),
            (2304, 3276, 512),
            (2304, 819, 128),
            (4608, 13104, 1024),
            (136, 131, 40),
        ]
        passed = 0
        max_excess_all = 0.0
        t_tests = time.perf_counter()
        for shape in test_shapes:
            k, q_side, kv_size = shape
            total = q_side + 2 * kv_size
            n = total + (-total % 8)
            k_end = q_side + kv_size
            for tokens in (1, 16, 32, 64, 128):
                torch.manual_seed(0)
                xq = torch.randn(tokens, k + 8, device="cuda").bfloat16()[:, :k]
                xk = torch.randn(tokens, k + 8, device="cuda").bfloat16()[:, :k]
                xv = torch.randn(tokens, k + 8, device="cuda").bfloat16()[:, :k]
                w = (torch.randn(n, k + 8, device="cuda") * 0.02).bfloat16()[:, :k]
                plan = prof.plan_qkv_linear(tokens, k, q_side, k_end, n, num_sms)

                def check(out_t):
                    nonlocal max_excess_all
                    ref = gpu["fp64_ref"](xq, xk, xv, w, q_side, k_end)
                    rounding = (ref.to(torch.bfloat16).double() - ref).abs()
                    excess = ((out_t.double() - ref).abs() - rounding).max().item()
                    max_excess_all = max(max_excess_all, excess)
                    assert excess <= 2e-4, f"{shape} M={tokens}: excess={excess:.3e}"

                out_eager, _ = gpu["launch_plan"](xq, xk, xv, w, q_side, k_end, plan)
                torch.cuda.synchronize()
                check(out_eager)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out_g, _ = gpu["launch_plan"](xq, xk, xv, w, q_side, k_end, plan)
                for _ in range(3):
                    xq.copy_(torch.randn_like(xq))
                    xk.copy_(torch.randn_like(xk))
                    xv.copy_(torch.randn_like(xv))
                    g.replay()
                    torch.cuda.synchronize()
                    check(out_g)
                passed += 1
        test_summary = (
            f"SM100 unit accuracy + CUDA Graph replay: {passed}/25 PASSED in "
            f"{time.perf_counter() - t_tests:.2f}s (max_excess_over_bf16_rounding={max_excess_all:.2e})"
        )
        print(test_summary, flush=True)
        (out_root / "unit_tests.txt").write_text(test_summary + "\n")

        print("\n=== 2. Static SM100 PTX / SASS Dump ===", flush=True)
        rc = run_sub(["--mode", "dump", "--out-dir", str(out_root / "ptx_sass")], "dump_summary.txt")
        if rc != 0:
            raise RuntimeError(f"dump failed with rc={rc}")

    # B200 Tile-Sensitivity Check (verify B300 heuristics are not overfit!)
    print("\n=== B200 (SM100) Tile-Heuristic Sensitivity Check ===", flush=True)
    gpu = prof._build_gpu_module()

    def time_cold_plan(k, q_side, kv_size, m, plan):
        n = prof._pad8(q_side + 2 * kv_size)
        k_end = q_side + kv_size
        copies = max(4, math.ceil(420e6 / (n * k * 2)))
        torch.manual_seed(0)
        ws = [torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02 for _ in range(copies)]
        xqs = [torch.randn((m, k), dtype=torch.bfloat16, device="cuda") for _ in range(copies)]
        xks = [torch.randn((m, k), dtype=torch.bfloat16, device="cuda") for _ in range(copies)]
        xvs = [torch.randn((m, k), dtype=torch.bfloat16, device="cuda") for _ in range(copies)]
        for i in range(copies):
            gpu["launch_plan"](xqs[i], xks[i], xvs[i], ws[i], q_side, k_end, plan)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for i in range(copies):
                gpu["launch_plan"](xqs[i], xks[i], xvs[i], ws[i], q_side, k_end, plan)
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        vals = []
        for _ in range(6):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(30):
                g.replay()
            e.record()
            torch.cuda.synchronize()
            vals.append(s.elapsed_time(e) * 1000.0 / (30 * copies))
        del g, ws
        torch.cuda.empty_cache()
        return statistics.median(vals)

    def mk_plan(kernel, k, q_side, kv_size, m, bm, bn, bk, warps, stages):
        n = prof._pad8(q_side + 2 * kv_size)
        tq, tk, tv = prof._segment_tiles(q_side, q_side + kv_size, n, bn)
        return {
            "kernel": kernel,
            "bm": bm,
            "bn": bn,
            "bk": bk,
            "tq": tq,
            "tk": tk,
            "tv": tv,
            "grid": (tq + tk + tv, prof._cdiv(m, bm)),
            "num_warps": warps,
            "num_stages": stages,
            "desc": f"{kernel}_m{bm}n{bn}k{bk}_w{warps}s{stages}",
        }

    sens_lines = []
    checks = [
        ("Mini-TP1 M=1 (default BN=64 BK=256 s=4)", 2304, 6552, 1024, 1, [
            ("default(BN=64,BK=256,s=4)", mk_plan("tma_w", 2304, 6552, 1024, 1, 16, 64, 256, 4, 4)),
            ("alt(BN=64,BK=128,s=5)",     mk_plan("tma_w", 2304, 6552, 1024, 1, 16, 64, 128, 4, 5)),
            ("alt(BN=32,BK=256,s=4)",     mk_plan("tma_w", 2304, 6552, 1024, 1, 16, 32, 256, 4, 4)),
        ]),
        ("Small-TP1 M=1 (default BN=64 BK=128 s=5)", 4608, 13104, 1024, 1, [
            ("default(BN=64,BK=128,s=5)", mk_plan("tma_w", 4608, 13104, 1024, 1, 16, 64, 128, 4, 5)),
            ("alt(BN=64,BK=256,s=4)",     mk_plan("tma_w", 4608, 13104, 1024, 1, 16, 64, 256, 4, 4)),
        ]),
        ("Mini-TP2 M=8 (default BN=32 BK=256 s=4)", 2304, 3276, 512, 8, [
            ("default(BN=32,BK=256,s=4)", mk_plan("tma_w", 2304, 3276, 512, 8, 16, 32, 256, 4, 4)),
            ("alt(BN=64,BK=256,s=4)",     mk_plan("tma_w", 2304, 3276, 512, 8, 16, 64, 256, 4, 4)),
            ("alt(BN=16,BK=256,s=4)",     mk_plan("tma_w", 2304, 3276, 512, 8, 16, 16, 256, 4, 4)),
        ]),
        ("Mini-TP4 M=8 (default BN=16 BK=256 s=4)", 2304, 1638, 256, 8, [
            ("default(BN=16,BK=256,s=4)", mk_plan("tma_w", 2304, 1638, 256, 8, 16, 16, 256, 4, 4)),
            ("alt(BN=32,BK=256,s=4)",     mk_plan("tma_w", 2304, 1638, 256, 8, 16, 32, 256, 4, 4)),
        ]),
        ("Mini-TP1 M=64 (default BN=64 w=4 s=5)", 2304, 6552, 1024, 64, [
            ("default(BN=64,w=4,s=5)",    mk_plan("tma4", 2304, 6552, 1024, 64, 64, 64, 128, 4, 5)),
            ("alt(BN=128,w=8,s=4)",       mk_plan("tma4", 2304, 6552, 1024, 64, 64, 128, 128, 8, 4)),
        ]),
        ("Small-TP1 M=64 (default BN=128 w=8 s=4)", 4608, 13104, 1024, 64, [
            ("default(BN=128,w=8,s=4)",   mk_plan("tma4", 4608, 13104, 1024, 64, 64, 128, 128, 8, 4)),
            ("alt(BN=64,w=4,s=5)",        mk_plan("tma4", 4608, 13104, 1024, 64, 64, 64, 128, 4, 5)),
        ]),
    ]
    for title, k, qs, kv, m, variants in checks:
        parts = []
        for lbl, p in variants:
            us = time_cold_plan(k, qs, kv, m, p)
            parts.append(f"{lbl}={us:.2f}us")
        line = f"  {title}: " + " | ".join(parts)
        print(line, flush=True)
        sens_lines.append(line)
    (out_root / "b200_tile_sensitivity.txt").write_text("\n".join(sens_lines) + "\n")

    # NCU Capture on Modal B200 using --clock-control none
    print("\n=== NCU Capture on Modal B200 (--clock-control none) ===", flush=True)
    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    if Path(ncu_bin).exists():
        smoke = subprocess.run(
            [
                ncu_bin,
                "--clock-control",
                "none",
                "--metrics",
                "gpu__time_duration.sum",
                "--csv",
                sys.executable,
                "-c",
                "import torch; x=torch.randn(16,16,device='cuda'); y=x@x; torch.cuda.synchronize()",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        print("NCU smoke (--clock-control none) rc=", smoke.returncode, flush=True)
        (out_root / "ncu_smoke.txt").write_text(smoke.stdout)
        if smoke.returncode == 0 and "gpu__time_duration.sum" in smoke.stdout:
            rep = str(out_root / "ncu" / f"inkling2_qkv_sm100_{sm_tag}")
            raw_csv = str(out_root / "ncu" / f"inkling2_qkv_sm100_{sm_tag}_raw.csv")
            subprocess.run(
                [
                    ncu_bin,
                    "--profile-from-start",
                    "off",
                    "--set",
                    "full",
                    "--cache-control",
                    "all",
                    "--clock-control",
                    "none",
                    "--force-overwrite",
                    "-o",
                    rep,
                    sys.executable,
                    REMOTE_SCRIPT,
                    "--mode",
                    "ncu",
                ],
                check=True,
            )
            csv_out = subprocess.check_output(
                [ncu_bin, "--import", f"{rep}.ncu-rep", "--page", "raw", "--csv"], text=True
            )
            Path(raw_csv).write_text(csv_out)
            run_sub(
                ["--mode", "parse-ncu", "--num-sms", str(num_sms), "--csv", raw_csv],
                "ncu_summary.txt",
            )
            # Export key launch details + annotated SASS using dynamic export-map
            emap = subprocess.check_output(
                [sys.executable, REMOTE_SCRIPT, "--mode", "export-map", "--num-sms", str(num_sms), "--csv", raw_csv],
                text=True,
            )
            (out_root / "manifest.txt").write_text(emap)
            for line in emap.splitlines():
                parts = [p.strip() for p in line.split("|")]
                if len(parts) < 5:
                    continue
                lid, cname, var, role = parts[0], parts[1], parts[2].lower(), parts[3]
                base = None
                if role == "fused":
                    base = f"{sm_tag}_{var}_{cname}"
                elif role == "base_q" and cname in ("mini_tp1_m1", "mini_tp1_m64", "small_tp1_m64"):
                    base = f"{sm_tag}_base_q_{cname}"
                if base:
                    d_txt = subprocess.check_output(
                        [ncu_bin, "--import", f"{rep}.ncu-rep", "--launch-skip", lid, "--launch-count", "1", "--page", "details", "--print-details", "all"],
                        text=True,
                    )
                    (out_root / "export" / f"{base}.txt").write_text(d_txt)
                    s_proc = subprocess.run(
                        [ncu_bin, "--import", f"{rep}.ncu-rep", "--launch-skip", lid, "--launch-count", "1", "--page", "source", "--print-source", "sass"],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    if s_proc.returncode == 0:
                        (out_root / "export" / f"{base}_sass.txt").write_text(s_proc.stdout)
            Path(f"{rep}.ncu-rep").unlink(missing_ok=True)
        else:
            print("NCU unavailable on Modal container:", smoke.stdout[-500:], flush=True)
    else:
        print(f"ncu binary not found at {ncu_bin}; skipping NCU.", flush=True)

    if not ncu_only:
        print("\n=== Cold-HBM 8-Shape x 11-M Benchmark ===", flush=True)
        if run_sub(["--mode", "bench"], "bench_summary.txt") != 0:
            raise RuntimeError("bench failed")
        print("\n=== 4-TMA Low-M Ablation & Eager-Mode Latency ===", flush=True)
        if run_sub(["--mode", "bench-ablation"], "ablation_summary.txt") != 0:
            raise RuntimeError("bench-ablation failed")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(out_root, arcname="b200_sm100_out")
    return buf.getvalue()


@app.local_entrypoint()
def main(out_tar: str = "/tmp/b200_sm100_out.tar.gz", ncu_only: bool = False):
    data = run_b200.remote(ncu_only=ncu_only)
    dest = Path(out_tar)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"\nDownloaded B200 SM100 bundle ({len(data) / 1024:.1f} KiB) to {dest}")
