#!/usr/bin/env python3
"""Tests for deterministic receipt-grounding hard veto in xeno_audit.py."""
import json
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import xeno_audit  # noqa: E402


def _write_json(path: pathlib.Path, obj) -> pathlib.Path:
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def _make_signed_receipt(path: pathlib.Path, payload: dict) -> pathlib.Path:
    return _write_json(path, xeno_audit.sign_receipt(payload))


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "xeno_audit.py"), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_signed_receipt_grounding_pass_flat_dotted_and_tol(tmp_path: pathlib.Path):
    r1 = _make_signed_receipt(
        tmp_path / "r1.json",
        {
            "tool": "xeno-audit-cli",
            "version": "0.3.0",
            "audit": {"compression_ratio": 4.25, "xeno_v7_bytes": 1024},
            "information_budget": {
                "alpha_quant": 1.0,
                "dpi_exact_weights": True,
                "dominant_bottleneck": "H4_KERNEL_EFF",
            },
        },
    )
    r2 = _make_signed_receipt(
        tmp_path / "r2.json",
        {
            "tool": "xeno-audit-cli",
            "version": "0.3.0",
            "metrics": {"throughput_tps": 1234.5},
        },
    )
    claims = {
        "tool": "xeno-audit-cli",
        "version": "0.3.0",
        "compression_ratio": 4.25 + 5e-7,
        "audit.xeno_v7_bytes": 1024,
        "information_budget.alpha_quant": 1.0,
        "dpi_exact_weights": True,
        "dominant_bottleneck": "H4_KERNEL_EFF",
        "metrics.throughput_tps": 1234.5 - 5e-7,
    }
    res = xeno_audit.ground_claims_against_receipts(claims, [str(r1), str(r2)], tol=1e-6)
    assert res["tool"] == "xeno-audit-cli"
    assert res["version"] == xeno_audit.VERSION
    assert res["passed"] is True
    assert res["grounded_count"] == len(claims)
    assert res["total_claims"] == len(claims)
    assert res["ungrounded_claims"] == []
    assert res["tampered_receipts"] == []
    assert res["verified_receipts"] == [str(r1), str(r2)]


def test_tampered_receipt_one_bit_flip_hard_veto(tmp_path: pathlib.Path):
    r_sig = _make_signed_receipt(
        tmp_path / "sig_flip.json",
        {"audit": {"compression_ratio": 3.5}, "ok": True},
    )
    raw = json.loads(r_sig.read_text(encoding="utf-8"))
    sig = raw["receipt_sha256"]
    # Flip 1 bit in the least-significant hex nibble of the signature
    flipped_nibble = format(int(sig[-1], 16) ^ 0x1, "x")
    raw["receipt_sha256"] = sig[:-1] + flipped_nibble
    _write_json(r_sig, raw)

    res = xeno_audit.ground_claims_against_receipts({"compression_ratio": 3.5}, [str(r_sig)])
    assert res["passed"] is False
    assert res["verified_receipts"] == []
    assert len(res["tampered_receipts"]) == 1
    assert res["tampered_receipts"][0]["path"] == str(r_sig)
    assert res["tampered_receipts"][0]["reason"] == "sha256_mismatch"
    assert res["grounded_count"] == 0
    assert len(res["ungrounded_claims"]) == 1

    # Also test 1-bit flip in payload integer value
    r_pay = _make_signed_receipt(
        tmp_path / "payload_flip.json",
        {"score": 100},
    )
    pay = json.loads(r_pay.read_text(encoding="utf-8"))
    pay["score"] = 100 ^ 1
    _write_json(r_pay, pay)

    res_pay = xeno_audit.ground_claims_against_receipts({"score": 101}, [str(r_pay)])
    assert res_pay["passed"] is False
    assert len(res_pay["tampered_receipts"]) == 1
    assert res_pay["tampered_receipts"][0]["path"] == str(r_pay)

    # Even if another valid receipt covers the claim, tampered receipt still vetoes
    r_good = _make_signed_receipt(tmp_path / "good.json", {"score": 101})
    res_mix = xeno_audit.ground_claims_against_receipts({"score": 101}, [str(r_good), str(r_pay)])
    assert res_mix["passed"] is False
    assert res_mix["grounded_count"] == 1
    assert res_mix["verified_receipts"] == [str(r_good)]
    assert len(res_mix["tampered_receipts"]) == 1
    assert res_mix["tampered_receipts"][0]["path"] == str(r_pay)


def test_unsigned_missing_and_invalid_json_receipts_hard_veto(tmp_path: pathlib.Path):
    unsigned = _write_json(tmp_path / "unsigned.json", {"alpha_quant": 1.0})
    empty_sig = _write_json(tmp_path / "empty_sig.json", {"alpha_quant": 1.0, "receipt_sha256": ""})
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    non_dict = _write_json(tmp_path / "list.json", [1, 2, 3])
    missing = tmp_path / "does_not_exist.json"

    paths = [str(unsigned), str(empty_sig), str(bad_json), str(non_dict), str(missing)]
    res = xeno_audit.ground_claims_against_receipts({"alpha_quant": 1.0}, paths)
    assert res["passed"] is False
    assert res["verified_receipts"] == []
    assert len(res["tampered_receipts"]) == len(paths)
    tampered_paths = [t["path"] for t in res["tampered_receipts"]]
    assert tampered_paths == paths
    assert res["tampered_receipts"][0]["reason"] == "unsigned_receipt"
    assert res["tampered_receipts"][1]["reason"] == "unsigned_receipt"
    assert len(res["ungrounded_claims"]) == 1


def test_multiple_fabricated_and_mismatched_claims_all_collected(tmp_path: pathlib.Path):
    r1 = _make_signed_receipt(
        tmp_path / "r1.json",
        {
            "alpha_quant": 0.95,
            "dominant_bottleneck": "H4_KERNEL_EFF",
            "dpi_exact_weights": False,
            "iters": 500,
        },
    )
    claims = {
        "alpha_quant": 1.0,                  # numeric mismatch
        "dominant_bottleneck": "H1_HW",      # string mismatch
        "dpi_exact_weights": True,           # bool mismatch
        "fabricated_metric": 999.9,          # missing key
        "iters": 500,                        # valid (should still be counted)
        "another_fake": "claimed-ok",        # missing key
        "nested_obj": {"a": 1},              # missing / non-scalar
    }
    res = xeno_audit.ground_claims_against_receipts(claims, [str(r1)])
    assert res["passed"] is False
    assert res["total_claims"] == len(claims)
    assert res["grounded_count"] == 1
    failed_keys = {entry["key"] for entry in res["ungrounded_claims"]}
    assert failed_keys == {
        "alpha_quant",
        "dominant_bottleneck",
        "dpi_exact_weights",
        "fabricated_metric",
        "another_fake",
        "nested_obj",
    }


def test_bool_vs_int_and_non_finite_rejection(tmp_path: pathlib.Path):
    # canonical_sha256 / sign_receipt must reject NaN/Inf via allow_nan=False
    with pytest.raises(ValueError):
        xeno_audit.sign_receipt({"nan_val": float("nan")})
    with pytest.raises(ValueError):
        xeno_audit.sign_receipt({"inf_val": float("inf")})

    r1 = _make_signed_receipt(
        tmp_path / "r1.json",
        {
            "flag_true": True,
            "flag_false": False,
            "int_one": 1,
            "int_zero": 0,
            "valid_num": 2.5,
        },
    )
    claims = {
        "flag_true": 1,
        "flag_false": 0,
        "int_one": True,
        "int_zero": False,
        "valid_num": float("nan"),
        "missing_inf": float("inf"),
    }
    res = xeno_audit.ground_claims_against_receipts(claims, [str(r1)])
    assert res["passed"] is False
    assert res["grounded_count"] == 0
    assert res["total_claims"] == len(claims)
    reasons = {e["key"]: e["reason"] for e in res["ungrounded_claims"]}
    assert reasons["flag_true"] == "type_mismatch"
    assert reasons["flag_false"] == "type_mismatch"
    assert reasons["int_one"] == "type_mismatch"
    assert reasons["int_zero"] == "type_mismatch"
    assert reasons["valid_num"] == "non_finite_claim"
    assert reasons["missing_inf"] == "missing_key"

    # Receipt JSON files with bare NaN / Infinity / -Infinity must be rejected on parse
    for name, raw in (
        ("nan.json", '{"nan_val":NaN,"receipt_sha256":"' + "0" * 64 + '"}'),
        ("inf.json", '{"inf_val":Infinity,"receipt_sha256":"' + "0" * 64 + '"}'),
        ("ninf.json", '{"inf_val":-Infinity,"receipt_sha256":"' + "0" * 64 + '"}'),
    ):
        bad_rec = tmp_path / name
        bad_rec.write_text(raw, encoding="utf-8")
        vr = xeno_audit.verify_receipt(str(bad_rec))
        assert vr["valid"] is False
        assert "Non-finite" in vr["error"]
        res_rec = xeno_audit.ground_claims_against_receipts({"valid_num": 2.5}, [str(bad_rec)])
        assert res_rec["passed"] is False
        assert res_rec["verified_receipts"] == []
        assert len(res_rec["tampered_receipts"]) == 1
        json.dumps(res_rec, allow_nan=False)

    # Output must remain valid RFC 8259 JSON (no bare NaN/Infinity tokens)
    json.dumps(res, allow_nan=False)

    # Invalid tolerances rejected
    for bad_tol in (-1e-3, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            xeno_audit.ground_claims_against_receipts({"valid_num": 2.5}, [str(r1)], tol=bad_tol)


def test_ambiguous_leaf_and_conflicting_dotted_keys(tmp_path: pathlib.Path):
    r1 = _make_signed_receipt(
        tmp_path / "r1.json",
        {"a": {"score": 0.9}, "b": {"score": 0.5}},
    )
    # Leaf key "score" is ambiguous; dotted keys are unambiguous
    res_leaf = xeno_audit.ground_claims_against_receipts({"score": 0.9}, [str(r1)])
    assert res_leaf["passed"] is False
    assert res_leaf["ungrounded_claims"][0]["reason"] == "ambiguous_key"

    res_dotted = xeno_audit.ground_claims_against_receipts({"a.score": 0.9, "b.score": 0.5}, [str(r1)])
    assert res_dotted["passed"] is True
    assert res_dotted["grounded_count"] == 2

    # Conflicting dotted keys across two verified receipts
    r2 = _make_signed_receipt(tmp_path / "r2.json", {"a": {"score": 0.1}})
    res_conflict = xeno_audit.ground_claims_against_receipts({"a.score": 0.9}, [str(r1), str(r2)])
    assert res_conflict["passed"] is False
    assert res_conflict["ungrounded_claims"][0]["reason"] == "ambiguous_key"


def test_cli_end_to_end_exit_codes(tmp_path: pathlib.Path):
    r1 = _make_signed_receipt(
        tmp_path / "r1.json",
        {"audit": {"compression_ratio": 3.75}, "ok": True},
    )
    pass_claims = _write_json(
        tmp_path / "pass_claims.json",
        {"compression_ratio": 3.75 + 1e-4, "ok": True},
    )
    # Default tol=1e-6 should veto
    proc_tight = _run_cli("--ground-claims", str(pass_claims), "--receipts", str(r1))
    assert proc_tight.returncode == 1
    out_tight = json.loads(proc_tight.stdout)
    assert out_tight["passed"] is False
    assert out_tight["ungrounded_claims"][0]["key"] == "compression_ratio"

    # Relaxed tol=1e-3 should pass with exit code 0
    proc_ok = _run_cli("--ground-claims", str(pass_claims), "--receipts", str(r1), "--tol", "1e-3")
    assert proc_ok.returncode == 0
    out_ok = json.loads(proc_ok.stdout)
    assert out_ok["passed"] is True
    assert out_ok["grounded_count"] == 2
    assert out_ok["total_claims"] == 2

    # Tampered receipt via CLI -> exit code 1
    tampered = tmp_path / "tampered.json"
    data = json.loads(r1.read_text(encoding="utf-8"))
    data["audit"]["compression_ratio"] = 99.0
    _write_json(tampered, data)
    proc_tamp = _run_cli("--ground-claims", str(pass_claims), "--receipts", str(tampered), "--tol", "1e-3")
    assert proc_tamp.returncode == 1
    out_tamp = json.loads(proc_tamp.stdout)
    assert out_tamp["passed"] is False
    assert len(out_tamp["tampered_receipts"]) == 1

    # Missing --receipts -> exit code 1
    proc_norec = _run_cli("--ground-claims", str(pass_claims))
    assert proc_norec.returncode == 1
    assert json.loads(proc_norec.stdout)["passed"] is False

    # Existing --verify-receipt still works
    proc_vr = _run_cli("--verify-receipt", str(r1))
    assert proc_vr.returncode == 0
    assert json.loads(proc_vr.stdout)["valid"] is True


def test_verify_receipt_and_bridge_json_cli_exit_codes(tmp_path: pathlib.Path):
    valid_path = _make_signed_receipt(tmp_path / "valid.json", {"score": 42, "ok": True})
    proc_ok = _run_cli("--verify-receipt", str(valid_path))
    assert proc_ok.returncode == 0
    assert json.loads(proc_ok.stdout)["valid"] is True

    # 1-bit signature flip -> rc=1
    sig_flip = tmp_path / "sig_flip.json"
    raw = json.loads(valid_path.read_text(encoding="utf-8"))
    sig = raw["receipt_sha256"]
    raw["receipt_sha256"] = sig[:-1] + format(int(sig[-1], 16) ^ 1, "x")
    _write_json(sig_flip, raw)
    proc_sig = _run_cli("--verify-receipt", str(sig_flip))
    assert proc_sig.returncode == 1
    assert json.loads(proc_sig.stdout)["valid"] is False

    # Payload edit -> rc=1
    pay_edit = tmp_path / "pay_edit.json"
    raw2 = json.loads(valid_path.read_text(encoding="utf-8"))
    raw2["score"] = 43
    _write_json(pay_edit, raw2)
    proc_pay = _run_cli("--verify-receipt", str(pay_edit))
    assert proc_pay.returncode == 1
    assert json.loads(proc_pay.stdout)["valid"] is False

    # Unsigned, malformed JSON, non-dict JSON, missing file -> rc=1
    unsigned = _write_json(tmp_path / "unsigned.json", {"score": 42})
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken", encoding="utf-8")
    non_dict = _write_json(tmp_path / "arr.json", [1, 2])
    missing = tmp_path / "missing.json"
    for p in (unsigned, bad_json, non_dict, missing):
        proc = _run_cli("--verify-receipt", str(p))
        assert proc.returncode == 1, f"expected rc=1 for {p}"
        assert json.loads(proc.stdout)["valid"] is False

    # --bridge-json valid -> rc=0, missing/malformed -> rc=1
    bridge_ok = _write_json(tmp_path / "bridge.json", {"jobs": [{"status": "done"}, {"Status": "DONE"}]})
    p_bok = _run_cli("--bridge-json", str(bridge_ok))
    assert p_bok.returncode == 0
    assert json.loads(p_bok.stdout)["status_counts"] == {"DONE": 2}

    p_bmiss = _run_cli("--bridge-json", str(missing))
    assert p_bmiss.returncode == 1
    assert "error" in json.loads(p_bmiss.stdout)

    p_bbad = _run_cli("--bridge-json", str(bad_json))
    assert p_bbad.returncode == 1
    assert "error" in json.loads(p_bbad.stdout)


def test_list_and_bracket_grounding_xlc_facts_contract(tmp_path: pathlib.Path):
    # Matches xlc.facts.v1 + xeno_audit.py audit.shape structure
    facts_receipt = _make_signed_receipt(
        tmp_path / "facts.json",
        {
            "schema": "xlc.facts.v1",
            "xlc_version": "2.0.0",
            "target": "c",
            "cflags": ["-O3", "-mavx2", "-mfma"],
            "audit": {"shape": [4096, 4096]},
            "summary": {
                "total_functions": 2,
                "exported_functions": 2,
                "vectorized_loops": 3,
                "scalar_loops": 0,
            },
            "functions": [
                {
                    "name": "saxpy",
                    "exported": True,
                    "capabilities": {
                        "inferred_pure": True,
                        "inferred_zero_alloc": True,
                        "inferred_zero_io": True,
                    },
                    "allocates": [],
                    "simd": {
                        "vectorized_loops": 1,
                        "scalar_loops": 0,
                        "isas": ["avx512", "avx2", "neon"],
                    },
                },
                {
                    "name": "dot_f32",
                    "exported": True,
                    "capabilities": {
                        "inferred_pure": True,
                        "inferred_zero_alloc": True,
                        "inferred_zero_io": True,
                    },
                    "allocates": [],
                    "simd": {
                        "vectorized_loops": 2,
                        "scalar_loops": 0,
                        "isas": ["avx512", "avx2"],
                    },
                },
            ],
            "certificate": {"domain": [-1.0, 1.0]},
        },
    )

    # Flat leaf "vectorized_loops" MUST stay unambiguous (summary.vectorized_loops == 3),
    # because list children populate dotted ONLY, never leaf!
    claims_ok = {
        "vectorized_loops": 3,
        "functions.0.name": "saxpy",
        "functions[0].name": "saxpy",
        "functions[0].capabilities.inferred_pure": True,
        "functions.0.allocates": [],
        "functions[0].allocates": [],
        "functions.0.simd.isas": ["avx512", "avx2", "neon"],
        "functions[0].simd.isas[1]": "avx2",
        "functions[1].simd.vectorized_loops": 2,
        "audit.shape": [4096, 4096],
        "audit.shape[0]": 4096,
        "audit.shape.1": 4096,
        "cflags": ["-O3", "-mavx2", "-mfma"],
        "certificate.domain": [-1.0 + 5e-7, 1.0 - 5e-7],
    }
    res_ok = xeno_audit.ground_claims_against_receipts(claims_ok, [str(facts_receipt)], tol=1e-6)
    assert res_ok["passed"] is True, res_ok
    assert res_ok["grounded_count"] == len(claims_ok)
    assert res_ok["ungrounded_claims"] == []
    json.dumps(res_ok, allow_nan=False)

    # List mismatches: wrong length, wrong element, numeric outside tol, wrong type
    bad_list_claims = {
        "functions.0.simd.isas": ["avx512", "avx2"],          # length mismatch
        "functions[1].simd.isas": ["avx512", "neon"],         # string mismatch
        "certificate.domain": [-1.0, 1.01],                   # numeric mismatch
        "functions[0].allocates": ["malloc"],                 # length mismatch vs []
        "audit.shape": 4096,                                  # scalar vs list
        "vectorized_loops": [3],                              # list vs scalar
    }
    res_bad = xeno_audit.ground_claims_against_receipts(bad_list_claims, [str(facts_receipt)], tol=1e-6)
    assert res_bad["passed"] is False
    assert res_bad["grounded_count"] == 0
    reasons = {e["key"]: e["reason"] for e in res_bad["ungrounded_claims"]}
    assert reasons["functions.0.simd.isas"] == "list_length_mismatch"
    assert reasons["functions[1].simd.isas"] == "string_mismatch"
    assert reasons["certificate.domain"] == "numeric_mismatch"
    assert reasons["functions[0].allocates"] == "list_length_mismatch"
    assert reasons["audit.shape"] == "type_mismatch"
    assert reasons["vectorized_loops"] == "type_mismatch"

    # CLI end-to-end with bracket notation
    claims_file = _write_json(tmp_path / "facts_claims.json", claims_ok)
    proc = _run_cli("--ground-claims", str(claims_file), "--receipts", str(facts_receipt), "--tol", "1e-6")
    assert proc.returncode == 0, proc.stdout
    assert json.loads(proc.stdout)["passed"] is True


def test_list_bool_vs_int_and_nan_hard_veto(tmp_path: pathlib.Path):
    r = _make_signed_receipt(
        tmp_path / "list_edge.json",
        {
            "bools": [True, False],
            "ints": [1, 0],
            "nums": [1.0, 2.0],
        },
    )
    claims_bad = {
        "bools": [1, 0],
        "ints": [True, False],
        "nums": [1.0, float("nan")],
    }
    res = xeno_audit.ground_claims_against_receipts(claims_bad, [str(r)])
    assert res["passed"] is False
    assert res["grounded_count"] == 0
    reasons = {e["key"]: e["reason"] for e in res["ungrounded_claims"]}
    assert reasons["bools"] == "type_mismatch"
    assert reasons["ints"] == "type_mismatch"
    assert reasons["nums"] == "non_finite_claim"
    json.dumps(res, allow_nan=False)

    # Receipt JSON containing [NaN] or [Infinity] must be rejected on parse
    nan_list_rec = tmp_path / "nan_list.json"
    nan_list_rec.write_text('{"nan_list":[NaN],"receipt_sha256":"' + "0" * 64 + '"}', encoding="utf-8")
    res_rec = xeno_audit.ground_claims_against_receipts({"nan_list": [0.0]}, [str(nan_list_rec)])
    assert res_rec["passed"] is False
    assert len(res_rec["tampered_receipts"]) == 1
    assert "Non-finite" in res_rec["tampered_receipts"][0]["reason"]
    json.dumps(res_rec, allow_nan=False)

    # CLI exits 1 on [True] vs [1] and on NaN in claims.json
    cli_claims = _write_json(tmp_path / "cli_bad_list.json", {"bools": [1, 0]})
    proc = _run_cli("--ground-claims", str(cli_claims), "--receipts", str(r))
    assert proc.returncode == 1
    parsed = json.loads(proc.stdout)
    assert parsed["passed"] is False
    json.dumps(parsed, allow_nan=False)

    cli_nan_claims = tmp_path / "cli_nan_claims.json"
    cli_nan_claims.write_text('{"nums":[1.0, NaN]}', encoding="utf-8")
    proc_nan = _run_cli("--ground-claims", str(cli_nan_claims), "--receipts", str(r))
    assert proc_nan.returncode == 1
    assert json.loads(proc_nan.stdout)["passed"] is False


def test_empty_claims_hard_veto_and_single_read_toctou(tmp_path: pathlib.Path, monkeypatch):
    r = _make_signed_receipt(tmp_path / "r.json", {"score": 1.0})
    empty_claims = _write_json(tmp_path / "empty.json", {})

    # API hard veto
    res = xeno_audit.ground_claims_against_receipts({}, [str(r)])
    assert res["passed"] is False
    assert res["total_claims"] == 0
    assert any(e["reason"] == "empty_claims" for e in res["ungrounded_claims"])

    # CLI exit 1 on empty claims
    proc = _run_cli("--ground-claims", str(empty_claims), "--receipts", str(r))
    assert proc.returncode == 1
    out = json.loads(proc.stdout)
    assert out["passed"] is False
    assert any(e["reason"] == "empty_claims" for e in out["ungrounded_claims"])

    # Single disk open/read per receipt (TOCTOU-free)
    opens = []
    real_open = pathlib.Path.open

    def counting_open(self, *args, **kwargs):
        if self == r:
            opens.append(str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "open", counting_open)
    res_ok = xeno_audit.ground_claims_against_receipts({"score": 1.0}, [str(r)])
    assert res_ok["passed"] is True
    assert len(opens) == 1, f"expected 1 read of receipt, got {len(opens)}"


def test_ed25519_rfc8032_and_receipt_cli(tmp_path: pathlib.Path):
    # RFC 8032 Section 7.1 Test Vector 1 (empty message) & Test Vector 2 (1 byte 0x72)
    seed1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub1 = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    sig1 = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    assert xeno_audit.ed25519_public_key_from_seed(seed1) == pub1
    assert xeno_audit.ed25519_sign(seed1, b"") == sig1
    assert xeno_audit.ed25519_verify(pub1, b"", sig1) is True
    assert xeno_audit.ed25519_verify(pub1, b"x", sig1) is False

    seed2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
    pub2 = bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
    sig2 = bytes.fromhex(
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
        "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
    )
    assert xeno_audit.ed25519_public_key_from_seed(seed2) == pub2
    assert xeno_audit.ed25519_sign(seed2, b"\x72") == sig2
    assert xeno_audit.ed25519_verify(pub2, b"\x72", sig2) is True

    # CLI --sign-ed25519 and --verify-ed25519 / --require-ed25519 / --pubkey pub.hex
    seed_file = tmp_path / "seed.hex"
    seed_file.write_text(seed1.hex() + "\n", encoding="utf-8")
    pub_file = tmp_path / "pub.hex"
    pub_file.write_text(pub1.hex() + "\n", encoding="utf-8")

    proc_sign = _run_cli("--budget", "--sign-ed25519", str(seed_file))
    assert proc_sign.returncode == 0, proc_sign.stderr
    signed_rec = tmp_path / "signed_ed.json"
    signed_rec.write_text(proc_sign.stdout, encoding="utf-8")
    signed_obj = json.loads(proc_sign.stdout)
    assert signed_obj["signature"]["alg"] == "ed25519"
    assert signed_obj["signature"]["public_key_hex"] == pub1.hex()

    # Pass with --verify-ed25519 and --pubkey file
    p_ver = _run_cli("--verify-ed25519", str(signed_rec), "--pubkey", str(pub_file))
    assert p_ver.returncode == 0, p_ver.stdout
    assert json.loads(p_ver.stdout)["signature_valid"] is True

    # Pass with --ground-claims --require-ed25519 --pubkey pub.hex
    claims_file = _write_json(tmp_path / "claims_ed.json", {"dpi_exact_weights": True})
    p_gc = _run_cli("--ground-claims", str(claims_file), "--receipts", str(signed_rec), "--require-ed25519", "--pubkey", str(pub_file))
    assert p_gc.returncode == 0, p_gc.stdout

    # Fail with wrong pubkey
    p_wrong_pub = _run_cli("--verify-receipt", str(signed_rec), "--pubkey", pub2.hex())
    assert p_wrong_pub.returncode == 1
    assert json.loads(p_wrong_pub.stdout)["error"] == "ed25519_pubkey_mismatch"

    # Fail on 1-bit signature flip (receipt_sha256 unchanged!)
    flipped = dict(signed_obj)
    flipped_sig = dict(signed_obj["signature"])
    shex = flipped_sig["signature_hex"]
    flipped_sig["signature_hex"] = shex[:-1] + format(int(shex[-1], 16) ^ 1, "x")
    flipped["signature"] = flipped_sig
    flipped_path = _write_json(tmp_path / "flipped_ed.json", flipped)
    p_flip = _run_cli("--verify-receipt", str(flipped_path))
    assert p_flip.returncode == 1
    assert json.loads(p_flip.stdout)["error"] == "ed25519_signature_invalid"

    # Fail --require-ed25519 on SHA-256-only receipt
    sha_only = _make_signed_receipt(tmp_path / "sha_only.json", {"dpi_exact_weights": True})
    p_nosig = _run_cli("--ground-claims", str(claims_file), "--receipts", str(sha_only), "--require-ed25519")
    assert p_nosig.returncode == 1
    assert json.loads(p_nosig.stdout)["tampered_receipts"][0]["reason"] == "missing_ed25519_signature"

    # Parity with Vaektor flat format (vaektor.se3.receipt.v1)
    unsigned_v = {"schema": "vaektor.se3.receipt.v1", "ok": True}
    d_hex = xeno_audit.canonical_sha256(unsigned_v)
    v_sig = xeno_audit.ed25519_sign(seed1, bytes.fromhex(d_hex))
    vaektor_rec = _write_json(
        tmp_path / "vaektor.json",
        {
            **unsigned_v,
            "receipt_sha256": d_hex,
            "signature_alg": "ed25519",
            "public_key_hex": pub1.hex(),
            "signature_hex": v_sig.hex(),
        },
    )
    p_vk = _run_cli("--verify-ed25519", str(vaektor_rec), "--pubkey", pub1.hex())
    assert p_vk.returncode == 0, p_vk.stdout
    assert json.loads(p_vk.stdout)["signature_valid"] is True


def test_action_yml_passes_metacharacters_literally(tmp_path: pathlib.Path):
    import os
    action_path = REPO_ROOT / "action.yml"
    assert action_path.is_file()
    raw = action_path.read_text(encoding="utf-8")
    assert "${{ inputs." not in raw.split("run: |", 1)[1], "inputs must be passed via env, not interpolated in run"

    # Extract Python block from action.yml and run with a path containing spaces & "; echo INJECTED"
    marker = tmp_path / "injected.txt"
    weird = tmp_path / f"rec with space; touch {marker.name}.json"
    _make_signed_receipt(weird, {"score": 7})
    claims = _write_json(tmp_path / "claims.json", {"score": 7})
    py_block = raw.split("python3 - <<'PY'\n", 1)[1].split("\n        PY", 1)[0]
    py_code = "\n".join(line[8:] if line.startswith("        ") else line for line in py_block.splitlines())
    env = dict(os.environ)
    env.update({
        "XENO_ACTION_PATH": str(REPO_ROOT),
        "XENO_CLAIMS_JSON": str(claims),
        "XENO_RECEIPTS": str(weird),
        "XENO_TOL": "1e-6",
        "XENO_REQUIRE_ED25519": "false",
        "XENO_PUBKEY": "",
    })
    proc = subprocess.run([sys.executable, "-c", py_code], env=env, cwd=str(tmp_path), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not marker.exists()
    assert json.loads(proc.stdout)["passed"] is True

    # Also test nonexistent shell-injection payload never executes
    env["XENO_RECEIPTS"] = f"missing.json; touch {marker}"
    proc2 = subprocess.run([sys.executable, "-c", py_code], env=env, cwd=str(tmp_path), capture_output=True, text=True)
    assert proc2.returncode == 1
    assert not marker.exists()

