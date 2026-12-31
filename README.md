<div align="center">

# `xeno-audit-cli`

**Standalone Zero-Materialization `XENO` & `XPv4` Readiness Audit CLI, Parity Profiler & Receipt-Grounding Hard-Veto Auditor**

[![CI](https://github.com/bahira/xeno-audit-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-audit-cli/actions/workflows/ci.yml)
[![Deploy Pages](https://github.com/bahira/xeno-audit-cli/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/bahira/xeno-audit-cli/actions/workflows/deploy-pages.yml)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live%20Audit-22c55e?logo=github)](https://bahira.github.io/xeno-audit-cli/)
[![DOI: XENO-2765](https://zenodo.org/badge/DOI/10.5281/zenodo.25120890.svg)](https://doi.org/10.5281/zenodo.25120890)
[![DOI: XENO-Lang](https://zenodo.org/badge/DOI/10.5281/zenodo.25120894.svg)](https://doi.org/10.5281/zenodo.25120894)
[![DOI: XPv4-D128](https://zenodo.org/badge/DOI/10.5281/zenodo.25120896.svg)](https://doi.org/10.5281/zenodo.25120896)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[Live Pages (`bahira.github.io/xeno-audit-cli`)](https://bahira.github.io/xeno-audit-cli/)** · **[Architecture](#architecture)** · **[Verified Results](#receipt-grounding-hard-veto-auditor-f315a5b-2026-12-22)** · **[Quickstart](#quickstart)** · **[Honest Limits](#honest-limits)** · **[Observatory (20 Sites)](#xeno-20-site-ecosystem-observatory)**

</div>

---

Offline verification and audit CLI for `XENO` and `XPv4` benchmarks. Ensures every claimed metric matches untampered execution receipts before publication, rejecting `NaN`/`Inf`, `bool != int` coercion, and hash mismatches with an exhaustive hard veto.

## Architecture

```mermaid
flowchart LR
    CL["claims.json"] --> AUD["xeno_audit.py<br/>ground_claims_against_receipts()"]
    RC["receipts.json"] --> VER["verify_receipt()<br/>schema · hash · finite · strict type"]
    VER --> AUD
    AUD -->|"exit 0"| OK["PASS: All claims grounded"]
    AUD -->|"exit 1 (exhaustive)"| VETO["HARD VETO: all ungrounded_claims<br/>+ all tampered_receipts"]
```

## Receipt Grounding Hard-Veto Auditor (`f315a5b`, 2026-12-22)

Clean-room governance primitive inspired by Model Specializer (`arXiv:2612.25603v2`), implemented in [`xeno_audit.py`](xeno_audit.py) with tests in [`tests/test_receipt_grounding.py`](tests/test_receipt_grounding.py):

- Hardened `verify_receipt()` checking schema, signature/hash integrity, and strict rejection of `NaN`/`Inf` and `bool` ≠ `int`.
- Exhaustive `ground_claims_against_receipts(..., tol=1e-6)`: reports **all** `ungrounded_claims` and `tampered_receipts` instead of stopping at the first mismatch, returning a hard veto on any violation.

| Check | Result | Source |
| :--- | :--- | :--- |
| `pytest tests/ -v` | **`7/7 PASS`** (`0.44s`) | [`tests/test_receipt_grounding.py`](tests/test_receipt_grounding.py) |
| `test_audit_budget.py` | **PASS** | CI [`50966563289`](https://github.com/bahira/xeno-audit-cli/actions/runs/50966563289) |
| Non-finite & `bool` rejection | Strictly rejected (`NaN`, `Inf`, `True == 1`) | `verify_receipt()` |

## Quickstart

```bash
python3 xeno_audit.py --ground-claims claims.json --receipts receipts.json --tol 1e-6
# Exit code 0 if every claim is grounded against untampered receipts, 1 otherwise.

python3 xeno_audit.py --repro-diff ref_ci.txt cur_local.txt --tol 1e-12 --sign
# Normalizes CI headers, wall/RSS footers, and timing tokens; hard-veto exit 1 on DIFFERS.

python3 xeno_audit.py --predict-bf16-ratio --entropy-bits 2.62 --exc-rate 0.0 --padding 1.0
# Analytic N-09 XENO BF16 ratio estimator: P*(0.5 + H/16 + 0.0031 + 1.5*p_exc).

pytest tests/ -v
```

## Honest Limits

- Receipt grounding checks syntactic, numeric (`tol`), and hash/integrity consistency against supplied receipts; it does not re-execute the external benchmark or prove the host hardware produced the receipt without external attestation.
- CLI flags `--ground-claims` / `--receipts` operate offline on local JSON artifacts; network telemetry fetching is outside the grounding gate.
- Rejects `bool` matched against numeric values and rejects non-finite values (`NaN`/`Inf`) by design.

## XENO 20-Site Ecosystem Observatory

| Repository | Layer | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Central Silicon Studio Hub (14 zero-import WASMs) | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16`, `DS41-Fast`, `SimpleLoop` `LoopKV`, CUDA | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL v2.6.1` (`C99 / AVX-512 VNNI / 0-import WASM32 SIMD128 / CUDA / WGSL, 11-tool MCP + SE(3) WASM + Lean 4 proofs`) | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent VFS (`LD_PRELOAD` / Win32 IAT) & `XVM v1`–`v6` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-TERNLOG` W^X JIT, DFlash2 & LFlash | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Exact Bernstein minimax proofs, `KILO-PDF`, `S1` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel (QEMU/OVMF) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |
| **[`bahira/Vaektor`](https://github.com/bahira/Vaektor)** | SE(3) `exp`/`log`/6×6 Jacobian (`MIT`) | **[bahira.github.io/Vaektor](https://bahira.github.io/Vaektor/)** |
| **[`bahira/omega-inference`](https://github.com/bahira/omega-inference)** | Exact integer decision certs + `S3` router (`Apache-2.0`) | **[bahira.github.io/omega-inference](https://bahira.github.io/omega-inference/)** |
| **[`bahira/xeno-jepa`](https://github.com/bahira/xeno-jepa)** | BF16 JEPA + `S4` block-SO(3) + `S5` certified rollouts | **[bahira.github.io/xeno-jepa](https://bahira.github.io/xeno-jepa/)** |
| **[`bahira/xeno-video`](https://github.com/bahira/xeno-video)** | `.xv v2` (`I-LZ`/`P-LZ`), `XSV1 v2`, `S6` GF(2) self-healing | **[bahira.github.io/xeno-video](https://bahira.github.io/xeno-video/)** |
| **[`bahira/xeno-db`](https://github.com/bahira/xeno-db)** | Columnar OLAP + `S7` exact `TOP-K` + `S8 PLATO-DB` | **[bahira.github.io/xeno-db](https://bahira.github.io/xeno-db/)** |
| **[`bahira/superspear`](https://github.com/bahira/superspear)** | Symbolic regression (`143` kernels / `90` fast slots) + PULSE v2 | **[bahira.github.io/superspear](https://bahira.github.io/superspear/)** |
| **[`bahira/experiments`](https://github.com/bahira/experiments)** | Open lab & Paper 1 track (`TMLR`/`ICML 2027`) | **[bahira.github.io/experiments](https://bahira.github.io/experiments/)** |
| **[`bahira/xeno-showcase`](https://github.com/bahira/xeno-showcase)** | Public showcase — every claim with raw command/stdout | **[bahira.github.io/xeno-showcase](https://bahira.github.io/xeno-showcase/)** |
| **[`bahira/xeno-audit-cli`](https://github.com/bahira/xeno-audit-cli)** | Readiness audit & receipt-grounding hard-veto CLI | **[bahira.github.io/xeno-audit-cli](https://bahira.github.io/xeno-audit-cli/)** |
| **[`bahira/xeno-arch`](https://github.com/bahira/xeno-arch)** | `XIB-v4` breakthroughs B1–B9 (`MIT`) | **[bahira.github.io/xeno-arch](https://bahira.github.io/xeno-arch/)** |
| **[`bahira/xeno-olap-wasm`](https://github.com/bahira/xeno-olap-wasm)** | Browser-native compressed columnar OLAP WASM | **[bahira.github.io/xeno-olap-wasm](https://bahira.github.io/xeno-olap-wasm/)** |
| **[`bahira/xpv4-quantum-d128`](https://github.com/bahira/xpv4-quantum-d128)** | Exact Pauli-Z ground state & Gibbs (`MIT`) | **[bahira.github.io/xpv4-quantum-d128](https://bahira.github.io/xpv4-quantum-d128/)** |
