#!/usr/bin/env python3
"""
End-to-end parity & benchmark verification suite comparing:
  - build-baseline (/home/ubuntu/PolyStrata/engine/build-baseline)
  - build-h100     (/home/ubuntu/PolyStrata/engine/build-h100)
on the full-width synthetic RED-SNOW-5.3-FLASH UD-Q4_K_XL GGUF test model
(/opt/dlami/nvme/test_glm5_udq4kxl.gguf) and golden baseline dumps
(/opt/dlami/nvme/baseline_test_logits/).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

MODEL = Path("/opt/dlami/nvme/test_glm5_udq4kxl.gguf")
BASE_DIR = Path("/opt/dlami/nvme/baseline_test_logits")
H100_OUT = Path("/opt/dlami/nvme/h100_test_logits")
BIN_BASE = Path("/home/ubuntu/PolyStrata/engine/build-baseline")
BIN_H100 = Path("/home/ubuntu/PolyStrata/engine/build-h100")

PROMPT_256 = BASE_DIR / "prompt_256.txt"
PROMPT_512 = BASE_DIR / "prompt_512.txt"
GOLDEN_DECODE = BASE_DIR / "golden_decode_32.txt"
VOCAB = 8192


def load_f32(path: Path) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.float32)
    return arr


def compare_logits(ref: np.ndarray, test: np.ndarray, vocab: int = VOCAB) -> dict:
    assert ref.shape == test.shape, f"Shape mismatch: {ref.shape} vs {test.shape}"
    n_nan = int(np.isnan(test).sum())
    n_inf = int(np.isinf(test).sum())
    if n_nan or n_inf:
        return {"n_nan": n_nan, "n_inf": n_inf, "ok": False}

    diff = test - ref
    max_abs = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(ref) + 1e-12))

    rows_ref = ref.reshape(-1, vocab)
    rows_test = test.reshape(-1, vocab)
    n_rows = rows_ref.shape[0]

    cos_list = []
    kl_list = []
    top1_match = 0
    for i in range(n_rows):
        r = rows_ref[i].astype(np.float64)
        t = rows_test[i].astype(np.float64)
        cos = float(np.dot(r, t) / (np.linalg.norm(r) * np.linalg.norm(t) + 1e-12))
        cos_list.append(cos)
        if int(np.argmax(r)) == int(np.argmax(t)):
            top1_match += 1
        # KL(p_ref || p_test)
        pr = np.exp(r - np.max(r))
        pr /= pr.sum()
        pt = np.exp(t - np.max(t))
        pt /= pt.sum()
        kl = float(np.sum(pr * (np.log(pr + 1e-30) - np.log(pt + 1e-30))))
        kl_list.append(kl)

    return {
        "n_rows": n_rows,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "max_abs": max_abs,
        "rmse": rmse,
        "rel_l2": rel_l2,
        "cos_mean": float(np.mean(cos_list)),
        "cos_min": float(np.min(cos_list)),
        "kl_mean": float(np.mean(kl_list)),
        "kl_max": float(np.max(kl_list)),
        "top1_match": top1_match,
        "top1_total": n_rows,
    }


def run_cmd(cmd, env=None, timeout=300):
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    t0 = time.time()
    p = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=full_env,
        timeout=timeout,
    )
    dt = time.time() - t0
    return p.returncode, p.stdout, p.stderr, dt


def parse_perf(stderr: str) -> dict:
    res = {}
    m = re.search(
        r"prompt\s+(\d+)\s+tokens\s+([\d.]+)\s+tok/s,\s+generated\s+(\d+)\s+tokens\s+([\d.]+)\s+tok/s",
        stderr,
    )
    if m:
        res["prompt_tok"] = int(m.group(1))
        res["prefill_tps"] = float(m.group(2))
        res["gen_tok"] = int(m.group(3))
        res["decode_tps"] = float(m.group(4))
    m2 = re.search(r"experts from VRAM\s+([\d.]+)%", stderr)
    if m2:
        res["vram_hit_pct"] = float(m2.group(1))
    m3 = re.search(r"CPU experts\s+([\d.]+)\s+ms/token", stderr)
    if m3:
        res["cpu_ms_tok"] = float(m3.group(1))
    m4 = re.search(r"(\d+)\s+of\s+(\d+)\s+guessed tokens right", stderr)
    if m4:
        res["draft_acc"] = int(m4.group(1))
        res["draft_try"] = int(m4.group(2))
    return res


def run_logits_parity(mode_name: str, extra_args, env=None):
    out_dir = H100_OUT / mode_name
    out_dir.mkdir(parents=True, exist_ok=True)
    p_out = out_dir / "prompt_logits.f32"
    d_out = out_dir / "decode_logits.f32"

    cmd = [
        str(BIN_H100 / "poly_logits_dump"),
        str(MODEL),
        "--tokens", f"@{PROMPT_256}",
        "--decode", f"@{GOLDEN_DECODE}",
        "--out", str(out_dir),
        *extra_args,
    ]
    rc, out, err, dt = run_cmd(cmd, env=env)
    (out_dir / "stdout.txt").write_text(out)
    (out_dir / "stderr.txt").write_text(err)
    if rc != 0:
        print(f"[FAIL] poly_logits_dump ({mode_name}) exited {rc}:\n{err}")
        return {"ok": False, "rc": rc, "stderr": err}

    ref_dir = BASE_DIR / mode_name
    if not (ref_dir / "prompt_logits.f32").exists():
        ref_dir = BASE_DIR / "all_gpu"

    p_cmp = compare_logits(load_f32(ref_dir / "prompt_logits.f32"), load_f32(p_out))
    d_cmp = compare_logits(load_f32(ref_dir / "decode_logits.f32"), load_f32(d_out))
    print(
        f"[LOGITS {mode_name:16s}] ({dt:5.1f}s) "
        f"prompt: cos={p_cmp['cos_mean']:.6f} relL2={p_cmp['rel_l2']:.2e} maxAbs={p_cmp['max_abs']:.2e} KL={p_cmp['kl_mean']:.2e} | "
        f"decode: cos={d_cmp['cos_mean']:.6f} relL2={d_cmp['rel_l2']:.2e} KL={d_cmp['kl_mean']:.2e} top1={d_cmp['top1_match']}/{d_cmp['top1_total']}"
    )
    return {"ok": True, "prompt": p_cmp, "decode": d_cmp, "time_s": dt}


def run_strata_poly(name: str, bin_dir: Path, prompt_file: Path, extra_args, env=None):
    cmd = [
        str(bin_dir / "strata-poly"),
        "--model", str(MODEL),
        "--tokens", f"@{prompt_file}",
        "--max-new", "32",
        *extra_args,
    ]
    rc, out, err, dt = run_cmd(cmd, env=env)
    perf = parse_perf(err)
    # Extract generated token ids from stdout (strata-poly prints comma-separated or space-separated ids)
    toks = ""
    for line in out.strip().splitlines():
        s = line.strip()
        if s and re.fullmatch(r"[\d,\s]+", s):
            toks = ",".join(re.findall(r"\d+", s))
    return {
        "name": name,
        "rc": rc,
        "tokens": toks,
        "perf": perf,
        "stderr": err,
        "stdout": out,
        "time_s": dt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-logits", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()

    H100_OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BASE_DIR / "manifest.json").read_text())
    results = {"logits": {}, "runs": {}}

    print("=" * 88)
    print("1) Checking build-h100 binaries & --help flags")
    print("=" * 88)
    for b in ["strata-poly", "poly_logits_dump", "poly_expert_parity"]:
        p = BIN_H100 / b
        print(f"  {b:20s}: {'EXISTS' if p.exists() else 'MISSING'} ({p})")
    rc, out, err, _ = run_cmd([str(BIN_H100 / "strata-poly"), "--help"])
    for flag in ["--moe-budget", "--relaxed-accept", "--fast", "--window", "--stage-read-mib"]:
        present = (flag in out) or (flag in err)
        print(f"  CLI flag {flag:18s}: {'OK' if present else 'NOT FOUND'}")

    if not args.skip_logits:
        print("\n" + "=" * 88)
        print("2) End-to-End Logit Parity (build-h100 vs build-baseline)")
        print("=" * 88)
        results["logits"]["all_gpu"] = run_logits_parity("all_gpu", [])
        results["logits"]["all_gpu_nograph"] = run_logits_parity("all_gpu_nograph", ["--no-graphs"])
        # Check graph vs no-graph consistency on build-h100
        if results["logits"]["all_gpu"].get("ok") and results["logits"]["all_gpu_nograph"].get("ok"):
            g_vs_ng = compare_logits(
                load_f32(H100_OUT / "all_gpu_nograph" / "decode_logits.f32"),
                load_f32(H100_OUT / "all_gpu" / "decode_logits.f32"),
            )
            print(
                f"  [GRAPH vs NO-GRAPH] maxAbs={g_vs_ng['max_abs']:.2e} relL2={g_vs_ng['rel_l2']:.2e} top1={g_vs_ng['top1_match']}/{g_vs_ng['top1_total']}"
            )
            results["logits"]["graph_vs_nograph"] = g_vs_ng

        results["logits"]["gpu_exp_16"] = run_logits_parity(
            "gpu_exp_16", [], env={"STRATA_GPU_EXPERTS": "16"}
        )
        results["logits"]["gpu_exp_80"] = run_logits_parity(
            "gpu_exp_80", [], env={"STRATA_GPU_EXPERTS": "80"}
        )
        results["logits"]["all_cpu"] = run_logits_parity("all_cpu", ["--no-gpu-experts"])

    if not args.skip_bench:
        print("\n" + "=" * 88)
        print("3) strata-poly Functional & Speed Suite (build-h100 vs build-baseline)")
        print("=" * 88)
        cases = [
            ("256tok_all_gpu_nodraft", PROMPT_256, ["--no-draft"], None),
            ("256tok_all_gpu_draft", PROMPT_256, [], None),
            ("256tok_all_gpu_draft_w8", PROMPT_256, ["--window", "8"], None),
            ("512tok_all_gpu_nodraft", PROMPT_512, ["--no-draft"], None),
            ("512tok_all_gpu_draft", PROMPT_512, [], None),
            ("256tok_gpu_exp_16_draft", PROMPT_256, [], {"STRATA_GPU_EXPERTS": "16"}),
            ("256tok_gpu_exp_16_draft_far", PROMPT_256, [], {"STRATA_GPU_EXPERTS": "16", "STRATA_POLY_CARD_FAR": "1"}),
            ("256tok_gpu_exp_80_nodraft", PROMPT_256, ["--no-draft"], {"STRATA_GPU_EXPERTS": "80"}),
            ("256tok_gpu_exp_80_draft", PROMPT_256, [], {"STRATA_GPU_EXPERTS": "80"}),
            ("256tok_gpu_exp_80_fast", PROMPT_256, ["--fast"], {"STRATA_GPU_EXPERTS": "80"}),
            ("256tok_all_cpu_nodraft", PROMPT_256, ["--no-gpu-experts", "--no-draft"], None),
            ("256tok_batch2_check", PROMPT_256, ["--batch", "2", "--check-batch", "2", "--no-draft"], None),
        ]
        print(f"{'Case':28s} | {'RC':>2s} | {'Prefill':>10s} | {'Decode':>10s} | {'VRAM%':>6s} | {'CPUms':>6s} | {'TokMatch':>10s}")
        print("-" * 88)
        for name, pfile, extra, env in cases:
            r = run_strata_poly(name, BIN_H100, pfile, extra, env)
            results["runs"][name] = r
            pf = r["perf"]
            pref = f"{pf.get('prefill_tps', 0):8.1f}" if "prefill_tps" in pf else "     n/a"
            dec = f"{pf.get('decode_tps', 0):8.2f}" if "decode_tps" in pf else "     n/a"
            vh = f"{pf.get('vram_hit_pct', 0):5.1f}%" if "vram_hit_pct" in pf else "   n/a"
            cm = f"{pf.get('cpu_ms_tok', 0):5.2f}" if "cpu_ms_tok" in pf else "  n/a"

            # Token match vs baseline when exact case exists
            base_key = name
            if base_key == "256tok_all_gpu_draft_w8":
                base_key = "256tok_all_gpu_draft"
            tok_info = "-"
            if base_key in manifest.get("strata_poly_runs", {}):
                bt = manifest["strata_poly_runs"][base_key]["tokens"].split(",")
                ht = r["tokens"].split(",") if r["tokens"] else []
                m = sum(1 for a, b in zip(bt, ht) if a == b)
                tok_info = f"{m}/{len(bt)}"
                # Print speedup vs baseline
                b_stderr = "\n".join(manifest["strata_poly_runs"][base_key]["stderr"])
                bp = parse_perf(b_stderr)
                if "prefill_tps" in bp and "prefill_tps" in pf:
                    pref += f"({pf['prefill_tps']/bp['prefill_tps']:.2f}x)"
                if "decode_tps" in bp and "decode_tps" in pf:
                    dec += f"({pf['decode_tps']/bp['decode_tps']:.2f}x)"

            print(f"{name:28s} | {r['rc']:>2d} | {pref:>15s} | {dec:>15s} | {vh:>6s} | {cm:>6s} | {tok_info:>10s}")
            if r["rc"] != 0:
                print(f"  STDERR: {r['stderr'].strip()[:400]}")

    (H100_OUT / "e2e_report.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved full report to {H100_OUT / 'e2e_report.json'}")


if __name__ == "__main__":
    main()
