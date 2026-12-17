#!/usr/bin/env python3
import argparse, hashlib, json, math, pathlib, time

VERSION = "0.3.0"

def canonical_sha256(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def audit_tensor(rows: int, cols: int, sparsity: float = 0.0) -> dict:
    bf16_bytes = rows * cols * 2
    eff = max(0.0, min(0.95, sparsity))
    xeno_bytes = int(math.ceil(rows * cols * 0.5 * (1.0 - 0.35 * eff))) + rows * 4
    ratio = round(bf16_bytes / max(1, xeno_bytes), 2)
    return {"shape": [rows, cols], "bf16_bytes": bf16_bytes, "xeno_v7_bytes": xeno_bytes, "compression_ratio": ratio}

def run_bench(iters: int = 200) -> dict:
    t0 = time.perf_counter()
    acc = 0.0
    for i in range(1, iters + 1):
        acc += math.sin(i * 0.001) * 0.5
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {"iters": iters, "elapsed_ms": dt_ms, "checksum": round(acc, 6)}

def compute_info_budget(info_ref: float, alpha_quant: float, alpha_prune: float, alpha_hw: float, eta_kernel: float) -> dict:
    ceil_val = info_ref * alpha_quant * alpha_prune * alpha_hw
    achieved = ceil_val * eta_kernel
    factors = {"H1_HARDWARE_BW": alpha_hw, "H2_QUANT_LOSS": alpha_quant, "H3_PRUNE_LOSS": alpha_prune, "H4_KERNEL_EFF": eta_kernel}
    bottleneck = min(factors, key=factors.get)
    return {
        "model": "multiplicative_link_budget_v1",
        "I_ref": round(info_ref, 6),
        "alpha_quant": round(alpha_quant, 6),
        "alpha_prune": round(alpha_prune, 6),
        "alpha_hw": round(alpha_hw, 6),
        "ceiling": round(ceil_val, 6),
        "eta_kernel": round(eta_kernel, 6),
        "achieved": round(achieved, 6),
        "dpi_exact_weights": alpha_quant >= 1.0,
        "dominant_bottleneck": bottleneck,
    }

def sign_receipt(report: dict) -> dict:
    body = {k: v for k, v in report.items() if k != "receipt_sha256"}
    out = dict(body)
    out["receipt_sha256"] = canonical_sha256(body)
    return out

def verify_receipt(json_path: str) -> dict:
    p = pathlib.Path(json_path)
    if not p.exists():
        return {"valid": False, "error": f"File not found: {json_path}"}
    data = json.loads(p.read_text(encoding="utf-8"))
    claimed = data.get("receipt_sha256", "")
    body = {k: v for k, v in data.items() if k != "receipt_sha256"}
    computed = canonical_sha256(body)
    return {"valid": bool(claimed) and claimed == computed, "claimed_sha256": claimed, "computed_sha256": computed}

def summarize_bridge(json_path: str) -> dict:
    p = pathlib.Path(json_path)
    if not p.exists():
        return {"error": f"File not found: {json_path}"}
    data = json.loads(p.read_text(encoding="utf-8"))
    jobs = data if isinstance(data, list) else data.get("jobs", [])
    counts = {}
    for j in jobs:
        st = str(j.get("Status", j.get("status", "UNKNOWN"))).upper()
        counts[st] = counts.get(st, 0) + 1
    return {"tool": "xeno-audit-cli", "version": VERSION, "total_jobs": len(jobs), "status_counts": counts}

def main():
    p = argparse.ArgumentParser(description="XENO & XPv4 Readiness Audit CLI")
    p.add_argument("--rows", type=int, default=4096)
    p.add_argument("--cols", type=int, default=4096)
    p.add_argument("--sparsity", type=float, default=0.25)
    p.add_argument("--bench-iters", type=int, default=500)
    p.add_argument("--bridge-json", type=str, default="")
    p.add_argument("--budget", action="store_true", help="Include multiplicative Information Budget (H1-H4)")
    p.add_argument("--alpha-quant", type=float, default=1.0)
    p.add_argument("--alpha-prune", type=float, default=1.0)
    p.add_argument("--alpha-hw", type=float, default=1.0)
    p.add_argument("--eta-kernel", type=float, default=1.0)
    p.add_argument("--sign", action="store_true", help="Attach deterministic SHA-256 receipt")
    p.add_argument("--verify-receipt", type=str, default="", help="Verify a signed JSON receipt offline")
    a = p.parse_args()
    if a.verify_receipt:
        print(json.dumps(verify_receipt(a.verify_receipt), indent=2))
        return
    if a.bridge_json:
        rep = summarize_bridge(a.bridge_json)
        print(json.dumps(sign_receipt(rep) if a.sign else rep, indent=2))
        return
    report = {"tool": "xeno-audit-cli", "version": VERSION, "audit": audit_tensor(a.rows, a.cols, a.sparsity), "bench": run_bench(a.bench_iters)}
    if a.budget:
        report["information_budget"] = compute_info_budget(1.0, a.alpha_quant, a.alpha_prune, a.alpha_hw, a.eta_kernel)
    if a.sign or a.budget:
        report = sign_receipt(report)
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
