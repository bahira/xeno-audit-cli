# xeno-audit-cli

Standalone Zero-Materialization **XENO & XPv4** readiness audit CLI, parity profiler, and zero-token pre-agentic GitHub telemetry collector.

## Features

- **Tensor Compression Estimator (`xeno_audit.py`)**: Computes exact BF16 footprint (`rows * cols * 2` bytes) vs XENO v7 sparsity-aware packed footprint (`ceil(rows * cols * 0.5 * (1 - 0.35 * sparsity)) + rows * 4` bytes) and compression ratio.
- **Deterministic Micro-Benchmark (`--bench-iters`)**: Measures single-core floating-point loop latency and checksum determinism.
- **Zero-Token Pre-Agentic Fetch (`scripts/pre_agentic_fetch.sh`)**: Queries repository metadata, recent GitHub Actions runs, and open issues via `gh` CLI in a single compact JSON/text payload before invoking an LLM.

## Quick Start

```bash
# Run tensor compression audit & micro-benchmark
python3 xeno_audit.py --rows 4096 --cols 4096 --sparsity 0.35 --bench-iters 1000

# Collect zero-token GitHub telemetry for any repository
bash scripts/pre_agentic_fetch.sh bahira/xeno-lang
```

## Example Output

```json
{
  "tool": "xeno-audit-cli",
  "version": "0.1.0",
  "audit": {
    "shape": [4096, 4096],
    "bf16_bytes": 33554432,
    "xeno_v7_bytes": 7376896,
    "compression_ratio": 4.55
  }
}
```

## Live Interactive Calculator & Docs

Explore the interactive XENO compression calculator and CLI documentation on [GitHub Pages](https://bahira.github.io/xeno-audit-cli/).
