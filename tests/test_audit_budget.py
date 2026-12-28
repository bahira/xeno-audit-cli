#!/usr/bin/env python3
import json, subprocess, sys, tempfile, pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

def run_cli(*args, expected_rc: int = 0):
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "xeno_audit.py"), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == expected_rc, f"rc={res.returncode} != {expected_rc}: stdout={res.stdout} stderr={res.stderr}"
    return json.loads(res.stdout)

def main():
    rep = run_cli("--budget", "--alpha-quant", "1.0", "--alpha-prune", "0.95", "--alpha-hw", "0.90", "--eta-kernel", "0.85")
    ib = rep["information_budget"]
    assert ib["dpi_exact_weights"] is True
    assert ib["dominant_bottleneck"] == "H4_KERNEL_EFF"
    assert len(rep["receipt_sha256"]) == 64
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "receipt.json"
        p.write_text(json.dumps(rep), encoding="utf-8")
        assert run_cli("--verify-receipt", str(p), expected_rc=0)["valid"] is True
        rep["information_budget"]["alpha_quant"] = 0.5
        p.write_text(json.dumps(rep), encoding="utf-8")
        assert run_cli("--verify-receipt", str(p), expected_rc=1)["valid"] is False
    print("PASS: xeno_audit.py Information Budget + SHA-256 receipt verified.")

def test_audit_budget():
    main()

if __name__ == "__main__":
    main()
