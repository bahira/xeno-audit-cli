#!/usr/bin/env python3
import argparse, hashlib, json, math, pathlib, sys, time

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
    if not p.is_file():
        return {"valid": False, "error": f"Not a file: {json_path}"}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"valid": False, "error": f"Invalid JSON: {exc}"}
    if not isinstance(data, dict):
        return {"valid": False, "error": "Receipt JSON root must be an object"}
    claimed = data.get("receipt_sha256", "")
    body = {k: v for k, v in data.items() if k != "receipt_sha256"}
    computed = canonical_sha256(body)
    valid = isinstance(claimed, str) and bool(claimed) and claimed == computed
    return {"valid": valid, "claimed_sha256": claimed, "computed_sha256": computed}

def _is_numeric(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)

def _is_finite_numeric(value) -> bool:
    if not _is_numeric(value):
        return False
    if isinstance(value, int):
        return True
    return math.isfinite(value)

def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value

def _same_scalar(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if a is None or b is None:
        return a is None and b is None
    if _is_numeric(a) and _is_numeric(b):
        if not (_is_finite_numeric(a) and _is_finite_numeric(b)):
            return False
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        try:
            fa, fb = float(a), float(b)
        except OverflowError:
            return False
        return math.isfinite(fa) and math.isfinite(fb) and fa == fb
    return False

def _record_value(store: dict, conflicts: set, key: str, value) -> None:
    if key in conflicts:
        return
    if key not in store:
        store[key] = value
    elif not _same_scalar(store[key], value):
        conflicts.add(key)
        store.pop(key, None)

def _flatten_receipt(obj: dict, dotted: dict, dotted_conflicts: set, leaf: dict, leaf_conflicts: set, prefix: str = "") -> None:
    for k, v in obj.items():
        key_str = str(k)
        full_key = f"{prefix}.{key_str}" if prefix else key_str
        if isinstance(v, dict):
            _flatten_receipt(v, dotted, dotted_conflicts, leaf, leaf_conflicts, full_key)
        elif v is None or isinstance(v, (bool, int, float, str)):
            _record_value(dotted, dotted_conflicts, full_key, v)
            _record_value(leaf, leaf_conflicts, key_str, v)

def _match_claim(claimed, observed, tol: float) -> tuple[bool, str, float | None]:
    if not (claimed is None or isinstance(claimed, (bool, int, float, str))):
        return False, "unsupported_claim_type", None
    if isinstance(claimed, bool):
        if isinstance(observed, bool) and claimed is observed:
            return True, "", None
        return False, "type_mismatch" if not isinstance(observed, bool) else "bool_mismatch", None
    if isinstance(observed, bool):
        return False, "type_mismatch", None
    if isinstance(claimed, str):
        if isinstance(observed, str) and claimed == observed:
            return True, "", None
        return False, "type_mismatch" if not isinstance(observed, str) else "string_mismatch", None
    if claimed is None:
        if observed is None:
            return True, "", None
        return False, "type_mismatch", None
    if _is_numeric(claimed):
        if not _is_numeric(observed):
            return False, "type_mismatch", None
        if not _is_finite_numeric(claimed):
            return False, "non_finite_claim", None
        if not _is_finite_numeric(observed):
            return False, "non_finite_receipt_value", None
        if isinstance(claimed, int) and isinstance(observed, int):
            diff = abs(claimed - observed)
            if diff <= tol:
                return True, "", float(diff) if diff <= sys.float_info.max else None
            return False, "numeric_mismatch", float(diff) if diff <= sys.float_info.max else None
        try:
            fa, fb = float(claimed), float(observed)
        except OverflowError:
            return False, "non_finite_numeric", None
        if not math.isfinite(fa):
            return False, "non_finite_claim", None
        if not math.isfinite(fb):
            return False, "non_finite_receipt_value", None
        diff = abs(fa - fb)
        if not math.isfinite(diff):
            return False, "numeric_mismatch", None
        if diff <= tol:
            return True, "", diff
        return False, "numeric_mismatch", diff
    return False, "unsupported_claim_type", None

def ground_claims_against_receipts(claims: dict, receipt_paths: list[str], *, tol: float = 1e-6) -> dict:
    if not isinstance(claims, dict):
        raise TypeError("claims must be a dict")
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol < 0:
        raise ValueError("tol must be a finite non-negative number")

    tampered_receipts: list[dict] = []
    verified_receipts: list[str] = []
    dotted: dict = {}
    dotted_conflicts: set = set()
    leaf: dict = {}
    leaf_conflicts: set = set()

    for rp in receipt_paths:
        vr = verify_receipt(rp)
        if not vr.get("valid"):
            if "error" in vr:
                reason = vr["error"]
            elif not isinstance(vr.get("claimed_sha256"), str) or not vr.get("claimed_sha256"):
                reason = "unsigned_receipt"
            else:
                reason = "sha256_mismatch"
            tampered_receipts.append({"path": rp, "reason": reason})
            continue
        try:
            data = json.loads(pathlib.Path(rp).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            tampered_receipts.append({"path": rp, "reason": f"Invalid JSON: {exc}"})
            continue
        if not isinstance(data, dict):
            tampered_receipts.append({"path": rp, "reason": "Receipt JSON root must be an object"})
            continue
        body = {k: v for k, v in data.items() if k != "receipt_sha256"}
        if canonical_sha256(body) != vr.get("computed_sha256"):
            tampered_receipts.append({"path": rp, "reason": "sha256_changed_during_read"})
            continue
        verified_receipts.append(rp)
        _flatten_receipt(data, dotted, dotted_conflicts, leaf, leaf_conflicts)

    ungrounded_claims: list[dict] = []
    grounded_count = 0

    for key, claimed_val in claims.items():
        if key in dotted:
            observed_val = dotted[key]
        elif key in dotted_conflicts:
            ungrounded_claims.append({"key": key, "claimed": _json_safe(claimed_val), "reason": "ambiguous_key"})
            continue
        elif key in leaf:
            observed_val = leaf[key]
        elif key in leaf_conflicts:
            ungrounded_claims.append({"key": key, "claimed": _json_safe(claimed_val), "reason": "ambiguous_key"})
            continue
        else:
            ungrounded_claims.append({"key": key, "claimed": _json_safe(claimed_val), "reason": "missing_key"})
            continue

        ok, reason, diff = _match_claim(claimed_val, observed_val, tol)
        if ok:
            grounded_count += 1
        else:
            entry = {
                "key": key,
                "claimed": _json_safe(claimed_val),
                "observed": _json_safe(observed_val),
                "reason": reason,
            }
            if diff is not None:
                entry["abs_diff"] = diff
                entry["tol"] = tol
            ungrounded_claims.append(entry)

    passed = (len(tampered_receipts) == 0) and (len(ungrounded_claims) == 0)
    return {
        "tool": "xeno-audit-cli",
        "version": VERSION,
        "passed": passed,
        "grounded_count": grounded_count,
        "total_claims": len(claims),
        "ungrounded_claims": ungrounded_claims,
        "tampered_receipts": tampered_receipts,
        "verified_receipts": verified_receipts,
    }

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
    p.add_argument("--ground-claims", type=str, default="", help="Verify claims JSON against signed receipt JSON files")
    p.add_argument("--receipts", nargs="+", default=[], help="Signed receipt JSON files for --ground-claims")
    p.add_argument("--tol", type=float, default=1e-6, help="Absolute numeric tolerance for --ground-claims")
    a = p.parse_args()
    if a.ground_claims:
        try:
            claims_path = pathlib.Path(a.ground_claims)
            if not claims_path.is_file():
                raise ValueError(f"Claims file not found: {a.ground_claims}")
            claims = json.loads(claims_path.read_text(encoding="utf-8"))
            if not isinstance(claims, dict):
                raise ValueError("Claims JSON root must be an object")
            if not a.receipts:
                raise ValueError("--receipts is required with --ground-claims")
            rep = ground_claims_against_receipts(claims, a.receipts, tol=a.tol)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            rep = {
                "tool": "xeno-audit-cli",
                "version": VERSION,
                "passed": False,
                "grounded_count": 0,
                "total_claims": 0,
                "ungrounded_claims": [],
                "tampered_receipts": [],
                "verified_receipts": [],
                "error": str(exc),
            }
        print(json.dumps(sign_receipt(rep) if a.sign else rep, indent=2))
        sys.exit(0 if rep["passed"] else 1)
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
