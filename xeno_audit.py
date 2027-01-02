#!/usr/bin/env python3
import argparse, hashlib, hmac, json, math, os, pathlib, re, stat, sys, time

VERSION = "0.5.0"

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")

# Pure-stdlib RFC 8032 Ed25519 (zero dependencies; matches xeno-lang/xlc_core/ed25519.py).
_ED_Q = 2**255 - 19
_ED_L = 2**252 + 27742317777372353535851937790883648493

def _ed_inv(x: int) -> int:
    return pow(x, _ED_Q - 2, _ED_Q)

_ED_D = (-121665 * _ed_inv(121666)) % _ED_Q
_ED_I = pow(2, (_ED_Q - 1) // 4, _ED_Q)

def _ed_xrecover(y: int) -> int:
    xx = (y * y - 1) * _ed_inv(_ED_D * y * y + 1) % _ED_Q
    x = pow(xx, (_ED_Q + 3) // 8, _ED_Q)
    if (x * x - xx) % _ED_Q != 0:
        x = (x * _ED_I) % _ED_Q
    if x % 2 != 0:
        x = _ED_Q - x
    return x

_ED_BY = (4 * _ed_inv(5)) % _ED_Q
_ED_BX = _ed_xrecover(_ED_BY)
_ED_BASE = (_ED_BX, _ED_BY, 1, (_ED_BX * _ED_BY) % _ED_Q)
_ED_NEUTRAL = (0, 1, 1, 0)

def _ed_add(p: tuple[int, int, int, int], q: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = ((y1 - x1) * (y2 - x2)) % _ED_Q
    b = ((y1 + x1) * (y2 + x2)) % _ED_Q
    c = (t1 * 2 * _ED_D * t2) % _ED_Q
    d = (z1 * 2 * z2) % _ED_Q
    e = (b - a) % _ED_Q
    f = (d - c) % _ED_Q
    g = (d + c) % _ED_Q
    h = (b + a) % _ED_Q
    return ((e * f) % _ED_Q, (g * h) % _ED_Q, (f * g) % _ED_Q, (e * h) % _ED_Q)

def _ed_scalarmult(p: tuple[int, int, int, int], e: int) -> tuple[int, int, int, int]:
    res = _ED_NEUTRAL
    cur = p
    k = e
    while k > 0:
        if k & 1:
            res = _ed_add(res, cur)
        cur = _ed_add(cur, cur)
        k >>= 1
    return res

def _ed_encode_point(p: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = p
    zi = _ed_inv(z)
    xp = (x * zi) % _ED_Q
    yp = (y * zi) % _ED_Q
    return (yp | ((xp & 1) << 255)).to_bytes(32, "little")

def _ed_decode_point(s: bytes) -> tuple[int, int, int, int] | None:
    if len(s) != 32:
        return None
    val = int.from_bytes(s, "little")
    y = val & ((1 << 255) - 1)
    if y >= _ED_Q:
        return None
    x_sign = (val >> 255) & 1
    x2 = ((y * y - 1) * _ed_inv(_ED_D * y * y + 1)) % _ED_Q
    if x2 == 0:
        return None if x_sign else (0, y, 1, 0)
    x = pow(x2, (_ED_Q + 3) // 8, _ED_Q)
    if (x * x - x2) % _ED_Q != 0:
        x = (x * _ED_I) % _ED_Q
    if (x * x - x2) % _ED_Q != 0:
        return None
    if (x & 1) != x_sign:
        x = _ED_Q - x
    return (x, y, 1, (x * y) % _ED_Q)

def _ed_clamp_scalar(digest_low32: bytes) -> int:
    a = bytearray(digest_low32)
    a[0] &= 248
    a[31] &= 127
    a[31] |= 64
    return int.from_bytes(a, "little")

def ed25519_public_key_from_seed(seed: bytes) -> bytes:
    if len(seed) != 32:
        raise ValueError(f"Ed25519 seed must be 32 bytes, got {len(seed)}")
    h = hashlib.sha512(seed).digest()
    return _ed_encode_point(_ed_scalarmult(_ED_BASE, _ed_clamp_scalar(h[:32])))

def ed25519_sign(seed: bytes, message: bytes) -> bytes:
    if len(seed) != 32:
        raise ValueError(f"Ed25519 seed must be 32 bytes, got {len(seed)}")
    h = hashlib.sha512(seed).digest()
    a = _ed_clamp_scalar(h[:32])
    pub = _ed_encode_point(_ed_scalarmult(_ED_BASE, a))
    r = int.from_bytes(hashlib.sha512(h[32:] + message).digest(), "little") % _ED_L
    r_bytes = _ed_encode_point(_ed_scalarmult(_ED_BASE, r))
    k = int.from_bytes(hashlib.sha512(r_bytes + pub + message).digest(), "little") % _ED_L
    s = (r + k * a) % _ED_L
    return r_bytes + s.to_bytes(32, "little")

def ed25519_verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    if len(public_key) != 32 or len(signature) != 64:
        return False
    a_pt = _ed_decode_point(public_key)
    r_bytes = signature[:32]
    r_pt = _ed_decode_point(r_bytes)
    if a_pt is None or r_pt is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _ED_L:
        return False
    k = int.from_bytes(hashlib.sha512(r_bytes + public_key + message).digest(), "little") % _ED_L
    lhs = _ed_scalarmult(_ED_BASE, s)
    rhs = _ed_add(r_pt, _ed_scalarmult(a_pt, k))
    return _ed_encode_point(lhs) == _ed_encode_point(rhs)

def _is_hex_string(val, expected_len: int) -> bool:
    return isinstance(val, str) and len(val) == expected_len and all(ch in _HEX_CHARS for ch in val)

def _load_hex_arg(value: str, expected_len: int, label: str) -> str:
    if _is_hex_string(value, expected_len):
        return value.lower()
    p = pathlib.Path(value)
    if p.is_file():
        text = p.read_text(encoding="utf-8").strip()
        if _is_hex_string(text, expected_len):
            return text.lower()
        raise ValueError(f"{label} file must contain exactly {expected_len} hex chars: {value}")
    raise ValueError(f"{label} must be a {expected_len}-char hex string or a file containing one")

def _reject_json_constant(token: str):
    raise ValueError(f"Non-finite JSON constant rejected: {token}")

def _loads_strict_json(raw_text: str):
    return json.loads(raw_text, parse_constant=_reject_json_constant)

def _read_regular_text(path: str) -> tuple[str | None, str | None]:
    p = pathlib.Path(path)
    try:
        with p.open("r", encoding="utf-8") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                return None, f"Not a file: {path}"
            return fh.read(), None
    except FileNotFoundError:
        return None, f"File not found: {path}"
    except IsADirectoryError:
        return None, f"Not a file: {path}"
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"Invalid file: {exc}"

def canonical_sha256(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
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
    body = {k: v for k, v in report.items() if k not in ("receipt_sha256", "signature")}
    out = dict(body)
    out["receipt_sha256"] = canonical_sha256(body)
    return out

def sign_receipt_ed25519(report: dict, seed_hex_or_path: str) -> dict:
    seed_hex = _load_hex_arg(seed_hex_or_path, 64, "Ed25519 seed")
    seed = bytes.fromhex(seed_hex)
    body = {k: v for k, v in report.items() if k not in ("receipt_sha256", "signature")}
    digest_hex = canonical_sha256(body)
    pub = ed25519_public_key_from_seed(seed)
    sig = ed25519_sign(seed, bytes.fromhex(digest_hex))
    out = dict(body)
    out["receipt_sha256"] = digest_hex
    out["signature"] = {
        "alg": "ed25519",
        "public_key_hex": pub.hex(),
        "signature_hex": sig.hex(),
    }
    return out

def _verify_ed25519_receipt(
    data: dict,
    computed_hex: str,
    *,
    pubkey_hex: str | None = None,
    require_ed25519: bool = False,
) -> tuple[bool | None, str | None, str | None]:
    has_nested = "signature" in data
    has_flat = any(k in data for k in ("signature_alg", "public_key_hex", "signature_hex"))
    if has_nested and has_flat:
        return False, "ed25519_ambiguous_signature_format", None
    if not has_nested and not has_flat:
        if require_ed25519 or pubkey_hex is not None:
            return False, "missing_ed25519_signature", None
        return None, None, None
    if has_nested:
        sig_obj = data["signature"]
        if not isinstance(sig_obj, dict):
            return False, "ed25519_invalid_signature_block", None
        if sig_obj.get("alg") != "ed25519":
            return False, "ed25519_unsupported_alg", None
        pub_h = sig_obj.get("public_key_hex")
        sig_h = sig_obj.get("signature_hex")
    else:
        alg = data.get("signature_alg")
        if alg is not None and alg != "ed25519":
            return False, "ed25519_unsupported_alg", None
        pub_h = data.get("public_key_hex")
        sig_h = data.get("signature_hex")
    if not _is_hex_string(pub_h, 64):
        return False, "ed25519_invalid_pubkey", None
    if not _is_hex_string(sig_h, 128):
        return False, "ed25519_invalid_signature_hex", None
    if pubkey_hex is not None:
        if not _is_hex_string(pubkey_hex, 64):
            return False, "ed25519_invalid_expected_pubkey", None
        if not hmac.compare_digest(pub_h.lower(), pubkey_hex.lower()):
            return False, "ed25519_pubkey_mismatch", pub_h.lower()
    if not ed25519_verify(bytes.fromhex(pub_h), bytes.fromhex(computed_hex), bytes.fromhex(sig_h)):
        return False, "ed25519_signature_invalid", pub_h.lower()
    return True, None, pub_h.lower()

def _read_and_verify_receipt(
    json_path: str,
    *,
    pubkey_hex: str | None = None,
    require_ed25519: bool = False,
) -> tuple[dict, dict | None]:
    raw_text, read_err = _read_regular_text(json_path)
    if read_err is not None or raw_text is None:
        return {"valid": False, "error": read_err or f"Unreadable file: {json_path}"}, None
    try:
        data = _loads_strict_json(raw_text)
    except (json.JSONDecodeError, ValueError) as exc:
        return {"valid": False, "error": f"Invalid JSON: {exc}"}, None
    if not isinstance(data, dict):
        return {"valid": False, "error": "Receipt JSON root must be an object"}, None
    digest_key = "receipt_sha256"
    if digest_key not in data and "decision_sha256" in data:
        digest_key = "decision_sha256"
    has_flat = any(k in data for k in ("signature_alg", "public_key_hex", "signature_hex"))
    if "signature" in data and has_flat:
        return {"valid": False, "error": "ed25519_ambiguous_signature_format"}, None
    if has_flat and "signature" not in data:
        excluded = (digest_key, "signature_alg", "public_key_hex", "signature_hex")
    else:
        excluded = (digest_key, "signature")
    body = {k: v for k, v in data.items() if k not in excluded}
    try:
        computed = canonical_sha256(body)
    except (TypeError, ValueError) as exc:
        return {"valid": False, "error": f"Invalid receipt payload: {exc}"}, None
    claimed = data.get(digest_key, "")
    digest_valid = (
        isinstance(claimed, str)
        and _is_hex_string(claimed, 64)
        and hmac.compare_digest(claimed.lower(), computed)
    )
    res: dict = {
        "valid": digest_valid,
        "claimed_sha256": claimed,
        "computed_sha256": computed,
    }
    if digest_key != "receipt_sha256":
        res["digest_key"] = digest_key
    if not digest_valid:
        return res, None
    sig_ok, sig_err, sig_pub = _verify_ed25519_receipt(
        data,
        computed,
        pubkey_hex=pubkey_hex,
        require_ed25519=require_ed25519,
    )
    res["signature_valid"] = sig_ok
    if sig_pub is not None:
        res["public_key_hex"] = sig_pub
    if sig_ok is False:
        res["valid"] = False
        res["error"] = sig_err or "ed25519_signature_invalid"
        return res, None
    return res, data

def verify_receipt(
    json_path: str,
    *,
    pubkey_hex: str | None = None,
    require_ed25519: bool = False,
) -> dict:
    res, _ = _read_and_verify_receipt(
        json_path,
        pubkey_hex=pubkey_hex,
        require_ed25519=require_ed25519,
    )
    return res

def _is_numeric(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)

def _is_finite_numeric(value) -> bool:
    if not _is_numeric(value):
        return False
    if isinstance(value, int):
        return True
    return math.isfinite(value)

def _is_scalar(value) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))

def _is_scalar_list(value) -> bool:
    return isinstance(value, list) and all(_is_scalar(item) for item in value)

def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return value

def _same_scalar(a, b) -> bool:
    if isinstance(a, list) or isinstance(b, list):
        return (
            isinstance(a, list)
            and isinstance(b, list)
            and len(a) == len(b)
            and all(_same_scalar(x, y) for x, y in zip(a, b))
        )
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

def _flatten_list(items: list, dotted: dict, dotted_conflicts: set, leaf: dict, leaf_conflicts: set, prefix: str) -> None:
    if _is_scalar_list(items):
        _record_value(dotted, dotted_conflicts, prefix, items)
    for idx, item in enumerate(items):
        item_key = f"{prefix}.{idx}"
        if isinstance(item, dict):
            _flatten_receipt(item, dotted, dotted_conflicts, leaf, leaf_conflicts, item_key, in_list=True)
        elif isinstance(item, list):
            _flatten_list(item, dotted, dotted_conflicts, leaf, leaf_conflicts, item_key)
        elif _is_scalar(item):
            _record_value(dotted, dotted_conflicts, item_key, item)

def _flatten_receipt(
    obj: dict,
    dotted: dict,
    dotted_conflicts: set,
    leaf: dict,
    leaf_conflicts: set,
    prefix: str = "",
    in_list: bool = False,
) -> None:
    for k, v in obj.items():
        key_str = str(k)
        full_key = f"{prefix}.{key_str}" if prefix else key_str
        if isinstance(v, dict):
            _flatten_receipt(v, dotted, dotted_conflicts, leaf, leaf_conflicts, full_key, in_list=in_list)
        elif isinstance(v, list):
            _flatten_list(v, dotted, dotted_conflicts, leaf, leaf_conflicts, full_key)
        elif _is_scalar(v):
            _record_value(dotted, dotted_conflicts, full_key, v)
            if not in_list:
                _record_value(leaf, leaf_conflicts, key_str, v)

def _match_claim(claimed, observed, tol: float) -> tuple[bool, str, float | None]:
    if isinstance(claimed, list):
        if not all(_is_scalar(c) for c in claimed):
            return False, "unsupported_claim_type", None
        for c in claimed:
            if _is_numeric(c) and not _is_finite_numeric(c):
                return False, "non_finite_claim", None
        if not isinstance(observed, list):
            return False, "type_mismatch", None
        if not all(_is_scalar(o) for o in observed):
            return False, "unsupported_receipt_type", None
        for o in observed:
            if _is_numeric(o) and not _is_finite_numeric(o):
                return False, "non_finite_receipt_value", None
        if len(claimed) != len(observed):
            return False, "list_length_mismatch", None
        max_diff: float | None = None
        for c_item, o_item in zip(claimed, observed):
            ok, reason, diff = _match_claim(c_item, o_item, tol)
            if not ok:
                return False, reason, diff
            if diff is not None:
                max_diff = diff if max_diff is None else max(max_diff, diff)
        return True, "", max_diff
    if not _is_scalar(claimed):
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

def ground_claims_against_receipts(
    claims: dict,
    receipt_paths: list[str],
    *,
    tol: float = 1e-6,
    pubkey_hex: str | None = None,
    require_ed25519: bool = False,
) -> dict:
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
        vr, data = _read_and_verify_receipt(
            rp,
            pubkey_hex=pubkey_hex,
            require_ed25519=require_ed25519,
        )
        if not vr.get("valid") or data is None:
            if "error" in vr:
                reason = vr["error"]
            elif not isinstance(vr.get("claimed_sha256"), str) or not vr.get("claimed_sha256"):
                reason = "unsigned_receipt"
            else:
                reason = "sha256_mismatch"
            tampered_receipts.append({"path": rp, "reason": reason})
            continue
        verified_receipts.append(rp)
        _flatten_receipt(data, dotted, dotted_conflicts, leaf, leaf_conflicts)

    ungrounded_claims: list[dict] = []
    grounded_count = 0

    if not claims:
        ungrounded_claims.append({"key": "", "reason": "empty_claims"})

    for key, claimed_val in claims.items():
        norm_key = re.sub(r"\[(\d+)\]", r".\1", key)
        if key in dotted:
            observed_val = dotted[key]
        elif key in dotted_conflicts:
            ungrounded_claims.append({"key": key, "claimed": _json_safe(claimed_val), "reason": "ambiguous_key"})
            continue
        elif norm_key != key and norm_key in dotted:
            observed_val = dotted[norm_key]
        elif norm_key != key and norm_key in dotted_conflicts:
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
    raw_text, read_err = _read_regular_text(json_path)
    if read_err is not None or raw_text is None:
        return {"error": read_err or f"Unreadable file: {json_path}"}
    try:
        data = _loads_strict_json(raw_text)
    except (json.JSONDecodeError, ValueError) as exc:
        return {"error": f"Invalid JSON: {exc}"}
    if isinstance(data, list):
        jobs = data
    elif isinstance(data, dict) and isinstance(data.get("jobs", []), list):
        jobs = data.get("jobs", [])
    else:
        return {"error": "Bridge JSON must be a list or an object with a 'jobs' list"}
    counts = {}
    for j in jobs:
        if not isinstance(j, dict):
            return {"error": "Bridge job entries must be JSON objects"}
        st = str(j.get("Status", j.get("status", "UNKNOWN"))).upper()
        counts[st] = counts.get(st, 0) + 1
    return {"tool": "xeno-audit-cli", "version": VERSION, "total_jobs": len(jobs), "status_counts": counts}

_REPRO_HEADER = re.compile(r"^#\s+\S+\s+on\s+\S+.*$")
_REPRO_WALL = re.compile(r"^wall\s+[\d.]+\s*s,\s*max RSS\s+\d+\s*KB\s*$")
_REPRO_TIME = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?\s*(?:ns|us|µs|ms|s)\b")
_REPRO_NUM = re.compile(r"(?<![A-Za-z_])(?:[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|NaN|NAN|inf|Inf|INF))(?![A-Za-z_])")

def normalize_repro_output(text: str) -> list[str]:
    """Strip CI header, /usr/bin/time wall/RSS footer, and mask timing tokens as <T>."""
    lines: list[str] = []
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.rstrip()
        if _REPRO_HEADER.match(line) or _REPRO_WALL.match(line):
            continue
        lines.append(_REPRO_TIME.sub("<T>", line))
    while lines and not lines[-1]:
        lines.pop()
    return lines

def _repro_line_close(ref: str, cur: str, atol: float, rtol: float) -> bool:
    if ref == cur:
        return True
    if atol == 0.0 and rtol == 0.0:
        return False
    if _REPRO_NUM.split(ref) != _REPRO_NUM.split(cur):
        return False
    ref_nums = _REPRO_NUM.findall(ref)
    cur_nums = _REPRO_NUM.findall(cur)
    if len(ref_nums) != len(cur_nums):
        return False
    for r_tok, c_tok in zip(ref_nums, cur_nums):
        try:
            rf = float(r_tok)
            cf = float(c_tok)
        except ValueError:
            return False
        if not (math.isfinite(rf) and math.isfinite(cf)):
            return False
        if abs(cf - rf) > atol + rtol * abs(rf):
            return False
    return True

def compare_repro_outputs(
    ref_text: str,
    cur_text: str,
    atol: float = 0.0,
    rtol: float = 0.0,
    max_diffs: int = 20,
) -> dict:
    """Compare two benchmark stdout captures after timing/header normalization."""
    if not (math.isfinite(atol) and atol >= 0.0 and math.isfinite(rtol) and rtol >= 0.0):
        raise ValueError("atol and rtol must be finite and >= 0")
    ref_lines = normalize_repro_output(ref_text)
    cur_lines = normalize_repro_output(cur_text)
    total = max(len(ref_lines), len(cur_lines))
    tolerated = 0
    diff_count = 0
    diffs: list[dict] = []
    for i in range(total):
        r = ref_lines[i] if i < len(ref_lines) else "<absent>"
        c = cur_lines[i] if i < len(cur_lines) else "<absent>"
        if r == c:
            continue
        if r != "<absent>" and c != "<absent>" and _repro_line_close(r, c, atol, rtol):
            tolerated += 1
            continue
        diff_count += 1
        if len(diffs) < max_diffs:
            diffs.append({"line": i + 1, "ref": r, "cur": c})
    passed = diff_count == 0
    return {
        "tool": "xeno-audit-cli",
        "version": VERSION,
        "passed": passed,
        "status": "IDENTICAL" if passed else "DIFFERS",
        "lines_compared": total,
        "tolerated_lines": tolerated,
        "diff_count": diff_count,
        "atol": atol,
        "rtol": rtol,
        "diffs": diffs,
    }

def predict_bf16_ratio_analytic(
    entropy_bits: float,
    exc_rate: float = 0.0,
    padding: float = 1.0,
) -> dict:
    """Analytic N-09 XENO BF16 ratio predictor: ratio = P*(0.5 + H/16 + 0.0031 + 1.5*p_exc)."""
    if not (math.isfinite(entropy_bits) and 0.0 <= entropy_bits <= 8.0):
        raise ValueError("entropy_bits must be finite and in [0, 8]")
    if not (math.isfinite(exc_rate) and 0.0 <= exc_rate <= 1.0):
        raise ValueError("exc_rate must be finite and in [0, 1]")
    if not (math.isfinite(padding) and padding >= 1.0):
        raise ValueError("padding must be finite and >= 1.0")
    v6_ratio = padding * (0.5 + entropy_bits / 16.0 + 0.0031 + 1.5 * exc_rate)
    v7_ratio = padding * (0.75 + 0.0011 + 1.5 * exc_rate)
    raw_ratio = padding * (1.0 + 16.0 / 32768.0)
    mode, best_ratio = min(
        (("v6_rans", v6_ratio), ("v7_nibble", v7_ratio), ("raw", raw_ratio)),
        key=lambda item: item[1],
    )
    return {
        "tool": "xeno-audit-cli",
        "version": VERSION,
        "model": "xeno_bf16_n09_analytic_v1",
        "entropy_bits": round(entropy_bits, 6),
        "exc_rate": round(exc_rate, 6),
        "padding": round(padding, 6),
        "v6_ratio": round(v6_ratio, 6),
        "v7_ratio": round(v7_ratio, 6),
        "raw_ratio": round(raw_ratio, 6),
        "predicted_ratio": round(best_ratio, 6),
        "best_mode": mode,
    }

def _maybe_sign(report: dict, args) -> dict:
    if args.sign_ed25519:
        return sign_receipt_ed25519(report, args.sign_ed25519)
    if args.sign:
        return sign_receipt(report)
    return report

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
    p.add_argument("--sign-ed25519", type=str, default="", help="Sign emitted JSON receipt with RFC 8032 Ed25519 seed (64-char hex or file path)")
    p.add_argument("--verify-receipt", type=str, default="", help="Verify a signed JSON receipt offline")
    p.add_argument("--verify-ed25519", type=str, default="", help="Verify an Ed25519-signed JSON receipt offline")
    p.add_argument("--require-ed25519", action="store_true", help="Require valid RFC 8032 Ed25519 signature for --verify-receipt / --ground-claims")
    p.add_argument("--pubkey", type=str, default="", help="Expected Ed25519 public key (64-char hex or file path); implies --require-ed25519")
    p.add_argument("--ground-claims", type=str, default="", help="Verify claims JSON against signed receipt JSON files")
    p.add_argument("--receipts", nargs="+", default=[], help="Signed receipt JSON files for --ground-claims")
    p.add_argument("--tol", type=float, default=None, help="Absolute numeric tolerance (default: 1e-6 for --ground-claims, 0.0 for --repro-diff)")
    p.add_argument("--rtol", type=float, default=0.0, help="Relative numeric tolerance for --repro-diff")
    p.add_argument("--repro-diff", nargs=2, metavar=("REF", "CUR"), help="Normalize & diff two CI/local benchmark stdout captures")
    p.add_argument("--predict-bf16-ratio", action="store_true", help="Compute analytic N-09 XENO BF16 compression ratio")
    p.add_argument("--entropy-bits", type=float, default=2.62, help="Exponent-rank entropy H in [0, 8] for --predict-bf16-ratio")
    p.add_argument("--exc-rate", type=float, default=0.0, help="Exception fraction p_exc in [0, 1] for --predict-bf16-ratio")
    p.add_argument("--padding", type=float, default=1.0, help="Block padding factor P >= 1.0 for --predict-bf16-ratio")
    a = p.parse_args()

    def _emit_error(obj: dict, rc: int = 1):
        print(json.dumps(obj, indent=2, allow_nan=False))
        sys.exit(rc)

    if a.repro_diff:
        try:
            ref_text, ref_err = _read_regular_text(a.repro_diff[0])
            if ref_err is not None or ref_text is None:
                raise ValueError(ref_err or f"Reference file not found: {a.repro_diff[0]}")
            cur_text, cur_err = _read_regular_text(a.repro_diff[1])
            if cur_err is not None or cur_text is None:
                raise ValueError(cur_err or f"Current file not found: {a.repro_diff[1]}")
            atol = 0.0 if a.tol is None else a.tol
            rep = compare_repro_outputs(ref_text, cur_text, atol=atol, rtol=a.rtol)
            out = _maybe_sign(rep, a)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            out = {
                "tool": "xeno-audit-cli",
                "version": VERSION,
                "passed": False,
                "status": "ERROR",
                "error": str(exc),
            }
            _emit_error(out, 1)
        print(json.dumps(out, indent=2, allow_nan=False))
        sys.exit(0 if rep["passed"] else 1)
    if a.predict_bf16_ratio:
        try:
            rep = predict_bf16_ratio_analytic(a.entropy_bits, a.exc_rate, a.padding)
            out = _maybe_sign(rep, a)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            _emit_error({"tool": "xeno-audit-cli", "version": VERSION, "error": str(exc)}, 1)
        print(json.dumps(out, indent=2, allow_nan=False))
        return
    if a.ground_claims:
        try:
            claims_raw, claims_err = _read_regular_text(a.ground_claims)
            if claims_err is not None or claims_raw is None:
                raise ValueError(claims_err or f"Claims file not found: {a.ground_claims}")
            claims = _loads_strict_json(claims_raw)
            if not isinstance(claims, dict):
                raise ValueError("Claims JSON root must be an object")
            if not a.receipts:
                raise ValueError("--receipts is required with --ground-claims")
            pubkey_hex = _load_hex_arg(a.pubkey, 64, "Ed25519 public key") if a.pubkey else None
            tol = 1e-6 if a.tol is None else a.tol
            rep = ground_claims_against_receipts(
                claims,
                a.receipts,
                tol=tol,
                pubkey_hex=pubkey_hex,
                require_ed25519=a.require_ed25519 or (pubkey_hex is not None),
            )
            out = _maybe_sign(rep, a)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            out = {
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
            _emit_error(out, 1)
        print(json.dumps(out, indent=2, allow_nan=False))
        sys.exit(0 if rep["passed"] else 1)
    if a.verify_ed25519 or a.verify_receipt:
        target = a.verify_ed25519 or a.verify_receipt
        req_ed = bool(a.verify_ed25519) or a.require_ed25519 or bool(a.pubkey)
        try:
            pubkey_hex = _load_hex_arg(a.pubkey, 64, "Ed25519 public key") if a.pubkey else None
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            _emit_error({"valid": False, "error": str(exc)}, 1)
        res = verify_receipt(target, pubkey_hex=pubkey_hex, require_ed25519=req_ed)
        print(json.dumps(res, indent=2, allow_nan=False))
        sys.exit(0 if res.get("valid") else 1)
    if a.bridge_json:
        rep = summarize_bridge(a.bridge_json)
        try:
            out = _maybe_sign(rep, a)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            _emit_error({"tool": "xeno-audit-cli", "version": VERSION, "error": str(exc)}, 1)
        print(json.dumps(out, indent=2, allow_nan=False))
        sys.exit(1 if "error" in rep else 0)
    report = {"tool": "xeno-audit-cli", "version": VERSION, "audit": audit_tensor(a.rows, a.cols, a.sparsity), "bench": run_bench(a.bench_iters)}
    if a.budget:
        report["information_budget"] = compute_info_budget(1.0, a.alpha_quant, a.alpha_prune, a.alpha_hw, a.eta_kernel)
    try:
        if a.sign_ed25519:
            report = sign_receipt_ed25519(report, a.sign_ed25519)
        elif a.sign or a.budget:
            report = sign_receipt(report)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        _emit_error({"tool": "xeno-audit-cli", "version": VERSION, "error": str(exc)}, 1)
    print(json.dumps(report, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
