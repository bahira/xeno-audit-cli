# xeno-audit-cli

[![DOI: XENO-2765](https://zenodo.org/badge/DOI/10.5281/zenodo.25120890.svg)](https://doi.org/10.5281/zenodo.25120890)
[![DOI: XENO-Lang](https://zenodo.org/badge/DOI/10.5281/zenodo.25120894.svg)](https://doi.org/10.5281/zenodo.25120894)
[![DOI: XPv4-D128](https://zenodo.org/badge/DOI/10.5281/zenodo.25120896.svg)](https://doi.org/10.5281/zenodo.25120896)

Standalone Zero-Materialization XENO & XPv4 readiness audit CLI, parity profiler, receipt-grounding hard-veto auditor, and automated benchmark showcase.

**Live GitHub Pages:** [https://bahira.github.io/xeno-audit-cli/](https://bahira.github.io/xeno-audit-cli/)

## Receipt Grounding Hard-Veto Auditor (`f315a5b`, 2026-12-22)

Clean-room governance primitive inspired by Model Specializer (`arXiv:2612.25603v2`), implemented in [`xeno_audit.py`](xeno_audit.py) with tests in [`tests/test_receipt_grounding.py`](tests/test_receipt_grounding.py):

- Hardened `verify_receipt()` checking schema, signature/hash integrity, and strict rejection of `NaN`/`Inf` and `bool` ≠ `int`.
- Exhaustive `ground_claims_against_receipts(..., tol=1e-6)`: reports **all** `ungrounded_claims` and `tampered_receipts` instead of stopping at the first mismatch, returning a hard veto on any violation.
- Verified: `pytest tests/ -v` **7/7 PASS** (`0.44s`), `test_audit_budget.py` PASS, CI [`50966563289`](https://github.com/bahira/xeno-audit-cli/actions/runs/50966563289) **PASS**.

## Quickstart

```bash
python3 xeno_audit.py --ground-claims claims.json --receipts receipts.json --tol 1e-6
# Exit code 0 if every claim is grounded against untampered receipts, 1 otherwise.
```

## Honest Limits

- Receipt grounding checks syntactic, numeric (`tol`), and hash/integrity consistency against supplied receipts; it does not re-execute the external benchmark or prove the host hardware produced the receipt without external attestation.
- CLI flags `--ground-claims` / `--receipts` operate offline on local JSON artifacts; network telemetry fetching is outside the grounding gate.
- Rejects `bool` matched against numeric values and rejects non-finite values (`NaN`/`Inf`) by design.

## Ecosystem

- [XENO Ecosystem Hub (`bahira.github.io`)](https://bahira.github.io/)
- [PULSE v2 Live Observatory (`superspear`)](https://bahira.github.io/superspear/dashboard.html)
- [XENO (`bahira/xeno`)](https://github.com/bahira/xeno) · [XL (`bahira/xeno-lang`)](https://github.com/bahira/xeno-lang) · [SpearVM (`bahira/SpearVM`)](https://github.com/bahira/SpearVM) · [brainlab (`bahira/brainlab`)](https://github.com/bahira/brainlab)
