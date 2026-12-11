#!/usr/bin/env bash
# Run inside w30088651-20261209-Deepep_test.
# Usage: bash run_attn_epilogue_msprof_op_oragin.sh [T] [NG]
# Optional env: RUNS=100 WARMUP=20 TOOL_WARMUP=5 SET_LEVEL=default DEVICE_ID=0
#               OUT=/path LABEL=name PYTHON_BIN=python REPO_ROOT=/repo
#               CATLASS_PYTHON_ROOT=/catlass_parent
set -Eeuo pipefail

T="${1:-${T:-1536}}"
NG="${2:-${NG:-1}}"
RUNS="${RUNS:-100}"
WARMUP="${WARMUP:-20}"
TOOL_WARMUP="${TOOL_WARMUP:-5}"
SET_LEVEL="${SET_LEVEL:-default}"
DEVICE_ID="${DEVICE_ID:-0}"
LABEL="${LABEL:-oragin_mxfp8_rope}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$SCRIPT_DIR}"
CATLASS_PYTHON_ROOT="${CATLASS_PYTHON_ROOT:-/mnt/share/w30088651/20261210/catlass_runtime}"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/latest/set_env.sh}"

for value in "$T" "$NG" "$RUNS" "$WARMUP" "$TOOL_WARMUP" "$DEVICE_ID"; do
    [[ "$value" =~ ^[0-9]+$ ]] || { echo "[ERROR] T/NG/RUNS/WARMUP/TOOL_WARMUP/DEVICE_ID must be non-negative integers" >&2; exit 2; }
done
(( T > 0 && NG > 0 && RUNS > 0 && WARMUP > 0 )) || {
    echo "[ERROR] T, NG, RUNS and WARMUP must be greater than zero" >&2
    exit 2
}
[[ -f "$REPO_ROOT/flashinfer/catlass_dsl/attention/attn_epilogue/attn_epilogue.py" ]] || {
    echo "[ERROR] attn_epilogue.py not found; set REPO_ROOT to the flashinfer-ascend_oragin repository" >&2
    exit 2
}
[[ -f "$CATLASS_PYTHON_ROOT/catlass/tla/__init__.py" ]] || {
    echo "[ERROR] catlass.tla not found; set CATLASS_PYTHON_ROOT to the parent directory of catlass/" >&2
    exit 2
}

if ! command -v msprof >/dev/null 2>&1; then
    if [[ -f "$CANN_ENV" ]]; then
        set +u
        # shellcheck disable=SC1090
        source "$CANN_ENV"
        set -u
    fi
fi
command -v msprof >/dev/null 2>&1 || {
    echo "[ERROR] msprof is unavailable; set CANN_ENV to the container's CANN set_env.sh" >&2
    exit 2
}
PYTHON_BIN="$(command -v "$PYTHON_BIN")" || {
    echo "[ERROR] Python not found; set PYTHON_BIN to the environment containing torch and torch_npu" >&2
    exit 2
}

export PYTHONPATH="$REPO_ROOT:$CATLASS_PYTHON_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export FLASHINFER_NPU_JIT_DISABLE="${FLASHINFER_NPU_JIT_DISABLE:-0}"
export T NG RUNS WARMUP DEVICE_ID LABEL

OUT="${OUT:-$REPO_ROOT/profile_results/attn_epilogue_t${T}_ng${NG}_oragin_msopprof_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
WORKLOAD="$OUT/profile_attn_epilogue_oragin.py"
ANALYZER="$OUT/analyze_msprof_op_oragin.py"
CONSOLE_LOG="$OUT/msprof_op_console.log"

cat > "$WORKLOAD" <<'PY_WORKLOAD'
import os
from pathlib import Path

import catlass
import flashinfer
import torch
import torch_npu
from flashinfer.catlass_dsl.attention.attn_epilogue.attn_epilogue import (
    _cores,
    _tiles,
    prepare_attn_epilogue,
)


def quantize_mxfp8_reference(y):
    groups = y.float().reshape(*y.shape[:-1], y.shape[-1] // 32, 32)
    maximum = groups.abs().amax(dim=-1)
    exponent = torch.frexp(maximum).exponent - 1
    scale = torch.exp2((exponent - 8).float())
    scale = torch.where(maximum == 0, torch.ones_like(scale), scale)
    payload = (groups / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return payload.float() * scale.unsqueeze(-1)


t = int(os.environ["T"])
ng = int(os.environ["NG"])
warmup_runs = int(os.environ["WARMUP"])
measured_runs = int(os.environ["RUNS"])
device_id = int(os.environ["DEVICE_ID"])
k1, k2, n2 = 4096, ng * 1024, 5120

torch.npu.set_device(device_id)
if not torch.npu.is_available():
    raise RuntimeError("NPU is unavailable")
print(f"ENV python_flashinfer={Path(flashinfer.__file__).resolve()}", flush=True)
print(f"ENV python_catlass={Path(catlass.__file__).resolve()}", flush=True)
print(f"ENV device_count={torch.npu.device_count()} device_id={device_id}", flush=True)
print(f"CONFIG t={t} ng={ng} tiles={_tiles(t, ng, _cores(device_id))}", flush=True)

# Nonzero BF16 activations and permutation-like MXFP8 weights make the
# reference inexpensive while exercising both dynamic quantization stages.
x = ((torch.arange(t * ng * k1, dtype=torch.int32) % 257 - 128) / 256)
x = x.to(torch.bfloat16).reshape(t, ng * k1)
woa = torch.zeros((k2, k1), dtype=torch.float8_e4m3fn)
woa_indices = (torch.arange(k2) * 37) % k1
woa[torch.arange(k2), woa_indices] = 1
wob = torch.zeros((n2, k2), dtype=torch.float8_e4m3fn)
wob_indices = (torch.arange(n2) * 13) % k2
wob[torch.arange(n2), wob_indices] = 1
descale_woa = torch.full((k2, k1 // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
descale_wob = torch.full((n2, k2 // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
rope_sin = torch.zeros((t, 64), dtype=torch.float32)
rope_cos = torch.ones((t, 64), dtype=torch.float32)

# Identity inverse RoPE -> quantize X -> WoA -> BF16 -> quantize Y -> WoB.
a_dequantized = quantize_mxfp8_reference(x).reshape(t, ng * k1)
y = a_dequantized[:, woa_indices].to(torch.bfloat16)
y_dequantized = quantize_mxfp8_reference(y).reshape(t, k2)
expected = y_dequantized[:, wob_indices].to(torch.bfloat16)
inputs = tuple(
    tensor.npu()
    for tensor in (
        x.reshape(t, ng * 8, 512),
        woa,
        wob,
        descale_woa,
        descale_wob,
        rope_sin,
        rope_cos,
    )
)
del x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos
del a_dequantized, y, y_dequantized

prepared = prepare_attn_epilogue(*inputs)
actual = prepared.run()
torch.npu.synchronize()
actual_cpu = actual.cpu()
difference = (actual_cpu.float() - expected.float()).abs()
max_error = difference.max().item()
mismatches = torch.count_nonzero(difference).item()
exact = torch.equal(actual_cpu, expected)
print(
    f"ACCURACY shape={tuple(actual.shape)} max_abs_error={max_error} "
    f"mismatches={mismatches} exact={exact}",
    flush=True,
)
if not exact:
    raise AssertionError(f"oragin T{t} NG{ng} result mismatches reference")
del actual_cpu, expected, difference

for _ in range(warmup_runs - 1):
    prepared.run()
torch.npu.synchronize()
print(f"WARMUP_COMPLETE runs={warmup_runs}", flush=True)
for _ in range(measured_runs):
    prepared.run()
torch.npu.synchronize()
print(f"MEASURED_COMPLETE runs={measured_runs}", flush=True)
print(f"ORAGIN_T{t}_NG{ng}_MSPROF_RUN_PASSED", flush=True)
PY_WORKLOAD

cat > "$ANALYZER" <<'PY_ANALYZER'
import csv
import json
import math
import os
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
t = int(os.environ["T"])
ng = int(os.environ["NG"])
k2 = ng * 1024
flops1 = 2 * t * k2 * 4096
flops2 = 2 * t * 5120 * k2
logical_bytes = (
    t * ng * 4096 * 2
    + k2 * 4096
    + k2 * 4096 // 32
    + 5120 * k2
    + 5120 * k2 // 32
    + t * 5120 * 2
    + 2 * t * k2
    + 2 * t * (k2 // 32)
)


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


summary_candidates = sorted(root.rglob("summary.csv")) + sorted(root.rglob("op_summary.csv"))
basic_candidates = sorted(root.rglob("OpBasicInfo*.csv"))
summary_results = []
basic_rows = []
for candidate in summary_candidates:
    with candidate.open(newline="", encoding="utf-8-sig") as handle:
        current = list(csv.DictReader(handle))
    kernel_rows = [row for row in current if row.get("Op Name") == "kernel"]
    if kernel_rows and all(row.get("Task Duration(us)") for row in kernel_rows):
        summary_results.append((kernel_rows, candidate))
for candidate in basic_candidates:
    with candidate.open(newline="", encoding="utf-8-sig") as handle:
        current = list(csv.DictReader(handle))
    basic_rows.extend(
        row for row in current
        if row.get("Op Name") == "kernel" and row.get("Task Duration(us)")
    )
rows, source = max(summary_results, key=lambda item: len(item[0])) if summary_results else ([], None)
if len(basic_rows) >= len(rows) and basic_rows:
    rows = basic_rows
    source = f"{len(basic_candidates)} OpBasicInfo CSV files"
if not rows:
    discovered = "\n".join(str(path) for path in summary_candidates + basic_candidates)
    raise RuntimeError(f"No per-launch kernel durations found. Candidates:\n{discovered or '(none)'}")

durations = [float(row["Task Duration(us)"]) for row in rows]
expected_samples = int(os.environ["RUNS"])
if len(durations) != expected_samples:
    raise RuntimeError(f"Expected {expected_samples} kernel samples, found {len(durations)}")
mean_us = statistics.mean(durations)
mean_s = mean_us * 1e-6
ideal_s = (flops1 + flops2) / 919e12
summary = {
    "label": os.environ.get("LABEL", "oragin_mxfp8_rope"),
    "shape": {"T": t, "NG": ng, "output": [t, 5120]},
    "profiler": "msprof op",
    "sample_count": len(durations),
    "mean_us": mean_us,
    "std_us": statistics.stdev(durations) if len(durations) > 1 else 0.0,
    "p50_us": percentile(durations, 0.50),
    "p99_us": percentile(durations, 0.99),
    "min_us": min(durations),
    "max_us": max(durations),
    "range_us": max(durations) - min(durations),
    "flops_stage1_mxfp8": flops1,
    "flops_stage2_mxfp8": flops2,
    "total_flops": flops1 + flops2,
    "logical_bytes": logical_bytes,
    "mxfp8_ideal_us": ideal_s * 1e6,
    "mfu_percent": 100 * ideal_s / mean_s,
    "mbu_percent": 100 * logical_bytes / 4e12 / mean_s,
    "effective_tflops": (flops1 + flops2) / mean_s / 1e12,
    "effective_bandwidth_gbps": logical_bytes / mean_s / 1e9,
    "assumptions": {"mxfp8_peak_tflops": 919, "hbm_peak_gbps": 4000},
    "source_csv": str(source),
}
(root / "performance_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
with (root / "durations_us.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(["launch_index", "duration_us"])
    writer.writerows(enumerate(durations, 1))

print("\n===== oragin attn_epilogue msprof op performance =====")
print(f"T={t} NG={ng} samples={len(durations)}")
print(f"mean_us={mean_us:.5f}")
print(f"p50_us={summary['p50_us']:.5f}")
print(f"p99_us={summary['p99_us']:.5f}")
print(f"min_us={summary['min_us']:.5f}")
print(f"max_us={summary['max_us']:.5f}")
print(f"range_us={summary['range_us']:.5f}")
print(f"MFU={summary['mfu_percent']:.4f}%")
print(f"MBU={summary['mbu_percent']:.4f}%")
print(f"source_csv={source}")
print(f"summary_json={root / 'performance_summary.json'}")
PY_ANALYZER

printf '[INFO] repo=%s\n' "$REPO_ROOT"
printf '[INFO] output=%s\n' "$OUT"
printf '[INFO] command=msprof op --set=%s --replay-mode=kernel --warm-up=%s --launch-skip-before-match=%s --launch-count=%s\n' \
    "$SET_LEVEL" "$TOOL_WARMUP" "$WARMUP" "$RUNS"

set +e
msprof op \
    --output="$OUT" \
    --set="$SET_LEVEL" \
    --replay-mode=kernel \
    --warm-up="$TOOL_WARMUP" \
    --launch-skip-before-match="$WARMUP" \
    --launch-count="$RUNS" \
    "$PYTHON_BIN" -B "$WORKLOAD" > "$CONSOLE_LOG" 2>&1
MSPROF_RC=$?
set -e
cat "$CONSOLE_LOG"
if (( MSPROF_RC != 0 )) || grep -Eq 'Child process exited with return value|Get profiling data failed|ERR99999' "$CONSOLE_LOG"; then
    echo "[ERROR] msprof op failed (exit code $MSPROF_RC); profile data is preserved in $OUT" >&2
    (( MSPROF_RC != 0 )) && exit "$MSPROF_RC"
    exit 1
fi

"$PYTHON_BIN" -B "$ANALYZER" "$OUT"
printf '[DONE] Profile and performance summary preserved in %s\n' "$OUT"
