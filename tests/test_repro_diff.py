"""Tests for --repro-diff (M-25) and --predict-bf16-ratio (N-09) in xeno_audit.py."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import xeno_audit  # noqa: E402


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "xeno_audit.py"), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_repro_diff_exact_and_timing_masked(tmp_path: Path):
    ref = tmp_path / "ref.txt"
    cur = tmp_path / "cur.txt"
    ref.write_text(
        "# j05_shannon_rd on ubuntu-latest, 2026-12-15\n"
        "gap=+0.845 bits  elapsed 12.3 ms  step 1.45s\n"
        "wall 2.10 s, max RSS 45000 KB\n",
        encoding="utf-8",
    )
    cur.write_text(
        "# j05_shannon_rd on local-box, 2026-12-25\n"
        "gap=+0.845 bits  elapsed 48.9 ms  step 0.99s\n"
        "wall 9.50 s, max RSS 51000 KB\n",
        encoding="utf-8",
    )
    proc = _run_cli("--repro-diff", str(ref), str(cur))
    assert proc.returncode == 0, proc.stdout
    data = json.loads(proc.stdout)
    assert data["passed"] is True
    assert data["status"] == "IDENTICAL"
    assert data["diff_count"] == 0
    assert data["version"] == xeno_audit.VERSION


def test_repro_diff_tolerance_pass_fail_and_nonfinite(tmp_path: Path):
    ref = tmp_path / "ref.txt"
    cur = tmp_path / "cur.txt"
    ref.write_text("err=2.40e-14\n", encoding="utf-8")
    cur.write_text("err=2.33e-14\n", encoding="utf-8")

    # Default (no --tol) is exact -> DIFFERS
    assert _run_cli("--repro-diff", str(ref), str(cur)).returncode == 1
    # Within --tol 1e-12 -> PASS
    proc_ok = _run_cli("--repro-diff", str(ref), str(cur), "--tol", "1e-12")
    assert proc_ok.returncode == 0
    assert json.loads(proc_ok.stdout)["tolerated_lines"] == 1
    # Regression (M013): --tol=1e-6 (equals syntax) must NOT be crushed to atol=0.0
    proc_eq = _run_cli("--repro-diff", str(ref), str(cur), "--tol=1e-6")
    assert proc_eq.returncode == 0
    d_eq = json.loads(proc_eq.stdout)
    assert d_eq["atol"] == 1e-6
    assert d_eq["tolerated_lines"] == 1
    # Within --rtol 0.05 -> PASS
    assert _run_cli("--repro-diff", str(ref), str(cur), "--rtol", "0.05").returncode == 0
    # Non-finite values must NEVER match under tolerance
    ref.write_text("val=nan\n", encoding="utf-8")
    cur.write_text("val=nan\n", encoding="utf-8")
    assert _run_cli("--repro-diff", str(ref), str(cur), "--tol", "1.0").returncode == 0  # literal identical line
    cur.write_text("val=0.0\n", encoding="utf-8")
    assert _run_cli("--repro-diff", str(ref), str(cur), "--tol", "1e9", "--rtol", "1e9").returncode == 1
    ref.write_text("val=1.0\n", encoding="utf-8")
    cur.write_text("val=inf\n", encoding="utf-8")
    assert _run_cli("--repro-diff", str(ref), str(cur), "--tol", "1e9", "--rtol", "1e9").returncode == 1


def test_repro_diff_sign_and_missing_file(tmp_path: Path):
    ref = tmp_path / "ref.txt"
    cur = tmp_path / "cur.txt"
    ref.write_text("exact=1\n", encoding="utf-8")
    cur.write_text("exact=1\n", encoding="utf-8")

    proc = _run_cli("--repro-diff", str(ref), str(cur), "--sign")
    assert proc.returncode == 0
    signed = tmp_path / "repro_receipt.json"
    signed.write_text(proc.stdout, encoding="utf-8")
    v = _run_cli("--verify-receipt", str(signed))
    assert json.loads(v.stdout)["valid"] is True

    miss = _run_cli("--repro-diff", str(tmp_path / "nope.txt"), str(cur))
    assert miss.returncode == 1
    assert json.loads(miss.stdout)["status"] == "ERROR"


def test_predict_bf16_ratio_analytic():
    # N-09 benchmark anchor: H=2.62 -> ~0.6668, H=0 -> 0.5031
    p_llm = _run_cli("--predict-bf16-ratio", "--entropy-bits", "2.62")
    assert p_llm.returncode == 0
    d_llm = json.loads(p_llm.stdout)
    assert abs(d_llm["predicted_ratio"] - 0.66685) < 1e-4
    assert d_llm["best_mode"] == "v6_rans"

    p_zero = _run_cli("--predict-bf16-ratio", "--entropy-bits", "0.0")
    assert abs(json.loads(p_zero.stdout)["predicted_ratio"] - 0.5031) < 1e-6

    p_high = _run_cli("--predict-bf16-ratio", "--entropy-bits", "8.0")
    assert json.loads(p_high.stdout)["best_mode"] == "v7_nibble"

    assert _run_cli("--predict-bf16-ratio", "--entropy-bits", "9.5").returncode == 1
    assert _run_cli("--predict-bf16-ratio", "--padding", "0.5").returncode == 1
    with pytest.raises(ValueError):
        xeno_audit.predict_bf16_ratio_analytic(float("nan"))
