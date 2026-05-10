#!/usr/bin/env bash

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

case "${1:-}" in
  -h|--help)
    echo "Usage: $0"
    echo "  CNN grid: learning_rate × train_base × oversample."
    echo "  Edit LEARNING_RATES, TRAIN_BASE_OPTIONS, OVERSAMPLE_FLAGS at the top."
    echo "  Env: TUNE_DATA_DIR (default: data), TUNE_EPOCHS, TUNE_PATIENCE, TUNE_BATCH_SIZE (default 16), TUNE_QUICK=1"
    exit 0
    ;;
esac

# Grid (edit these arrays)
if [[ -n "${TUNE_QUICK:-}" ]]; then
  LEARNING_RATES=(1e-4)
  TRAIN_BASE_OPTIONS=("" "--train_base")
else
  LEARNING_RATES=(1e-4 5e-5)
  TRAIN_BASE_OPTIONS=("" "--train_base")
fi
# "" = no flag, "--oversample" = oversampled training batches
OVERSAMPLE_FLAGS=("" "--oversample")

# Fixed options
DATA_DIR="${TUNE_DATA_DIR:-data}"
EPOCHS="${TUNE_EPOCHS:-50}"
PATIENCE="${TUNE_PATIENCE:-7}"
BATCH_SIZE="${TUNE_BATCH_SIZE:-16}"
N_FOLDS=5

# Output
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TUNE_DIR="output/tune_cnn_${TIMESTAMP}"
mkdir -p "$TUNE_DIR"
RESULTS_CSV="${TUNE_DIR}/results.csv"
echo "run_id,lr,train_base,oversample,acc_mean,f1_macro_mean,pooled_acc,pooled_f1_macro,pooled_threshold" > "$RESULTS_CSV"
COMMANDS_TXT="${TUNE_DIR}/commands.txt"
{
  echo "# tune_cnn command log"
  echo "# generated_at: $(date -Iseconds)"
  echo "# root_dir: $ROOT_DIR"
} > "$COMMANDS_TXT"

run_id=0
total=$(( ${#LEARNING_RATES[@]} * ${#TRAIN_BASE_OPTIONS[@]} * ${#OVERSAMPLE_FLAGS[@]} ))
echo "Grid: ${total} runs (data_dir=$DATA_DIR, epochs=$EPOCHS, patience=$PATIENCE, n_folds=$N_FOLDS)"
echo "Results: $RESULTS_CSV"
echo ""

for lr in "${LEARNING_RATES[@]}"; do
  for tb_flag in "${TRAIN_BASE_OPTIONS[@]}"; do
    for os_flag in "${OVERSAMPLE_FLAGS[@]}"; do
      run_id=$((run_id + 1))

      tb_str="false"
      [[ "$tb_flag" == "--train_base" ]] && tb_str="true"
      os_str="false"
      [[ "$os_flag" == "--oversample" ]] && os_str="true"

      run_name="cnn_run_${run_id}_lr${lr}_tb${tb_str}_os${os_str}"
      out_path="${TUNE_DIR}/${run_name}"
      mkdir -p "$out_path"

      echo "========== Run $run_id / $total: lr=$lr train_base=$tb_str oversample=$os_str =========="
      cmd=(python main.py crossval
        --model_type cnn
        --data_dir "$DATA_DIR"
        --output_path "$out_path"
        --n_folds "$N_FOLDS"
        --epochs "$EPOCHS"
        --batch_size "$BATCH_SIZE"
        --patience "$PATIENCE"
        --learning_rate "$lr"
      )
      if [[ "$tb_flag" == "--train_base" ]]; then
        cmd+=(--train_base)
      fi
      if [[ "$os_flag" == "--oversample" ]]; then
        cmd+=(--oversample)
      fi

      cmd_str=""
      for arg in "${cmd[@]}"; do
        cmd_str+=$(printf "%q " "$arg")
      done
      cmd_str="${cmd_str% }"
      echo "$cmd_str" >> "$COMMANDS_TXT"

      if "${cmd[@]}" 2>&1 | tee "${out_path}/log.txt"; then
        if [[ -f "${out_path}/cv_summary.json" ]]; then
          python - "$RESULTS_CSV" "$out_path" "$run_id" "$lr" "$tb_str" "$os_str" <<'PY'
import csv
import json
import sys
p = sys.argv
results_csv, out_path, run_id, lr, tb_str, os_str = p[1], p[2], p[3], p[4], p[5], p[6]
with open(f"{out_path}/cv_summary.json") as f:
    d = json.load(f)
row = {
    "run_id": run_id,
    "lr": lr,
    "train_base": tb_str,
    "oversample": os_str,
    "acc_mean": round(d.get("accuracy_mean", 0), 2),
    "f1_macro_mean": round(d.get("f1_macro_mean", 0), 4),
    "pooled_acc": round(d.get("pooled_accuracy_opt", 0), 2),
    "pooled_f1_macro": round(d.get("pooled_f1_macro_opt", 0), 4),
    "pooled_threshold": round(d.get("pooled_optimal_threshold", 0.5), 2),
}
with open(results_csv, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=row.keys())
    w.writerow(row)
print(f"  -> pooled_acc={row['pooled_acc']} pooled_f1_macro={row['pooled_f1_macro']}")
PY
        else
          echo "  -> RUN FAILED (cv_summary.json not found)"
        fi
      else
        echo "  -> RUN FAILED (see ${out_path}/log.txt)"
      fi
      echo ""
    done
  done
done

echo "========== Top 5 by pooled F1 macro =========="
python - "$RESULTS_CSV" <<'PY'
import csv
import sys
path = sys.argv[1]
with open(path) as f:
    rows = list(csv.DictReader(f))
rows = [r for r in rows if r.get("pooled_f1_macro")]
rows.sort(key=lambda r: float(r["pooled_f1_macro"]), reverse=True)
for i, r in enumerate(rows[:5], 1):
    print(
        f"  {i}. F1m={r['pooled_f1_macro']} Acc={r['pooled_acc']}  "
        f"lr={r['lr']} train_base={r['train_base']} oversample={r['oversample']}"
    )
print("")
print("Full table:", path)
PY

echo "Commands log: $COMMANDS_TXT"
echo "Done. Tune dir: $TUNE_DIR"
