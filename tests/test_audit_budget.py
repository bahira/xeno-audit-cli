#!/usr/bin/env python3
import json, subprocess, sys, tempfile, pathlib

def run_cli(*args):
    res = subprocess.run([sys.executable, "xeno_audit.py", *args], capture_output=True, text=True, check=True)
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
        assert run_cli("--verify-receipt", str(p))["valid"] is True
        rep["information_budget"]["alpha_quant"] = 0.5
        p.write_text(json.dumps(rep), encoding="utf-8")
        assert run_cli("--verify-receipt", str(p))["valid"] is False
    print("PASS: xeno_audit.py v0.3.0 Information Budget + SHA-256 receipt verified.")

if __name__ == "__main__":
    main()
