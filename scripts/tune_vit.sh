#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

case "${1:-}" in
  -h|--help)
    echo "Usage: $0"
  echo "  ViT 5-fold CV grid: lr × weight_decay × head_dropout."
    echo "  Edit LEARNING_RATES, WEIGHT_DECAYS, HEAD_DROPOUTS at the top."
    echo "  Env: TUNE_DATA_DIR (default: data_full), TUNE_EPOCHS, TUNE_PATIENCE, TUNE_BATCH_SIZE, TUNE_PRETRAINED, TUNE_QUICK=1"
    exit 0
    ;;
esac

# Grid (edit these arrays)
if [[ -n "${TUNE_QUICK:-}" ]]; then
  LEARNING_RATES=(1e-4)
  WEIGHT_DECAYS=(0.01)
  HEAD_DROPOUTS=(0.0 0.2)
else
  LEARNING_RATES=(1e-4 5e-5)
  WEIGHT_DECAYS=(0.01 0.05)
  HEAD_DROPOUTS=(0.0 0.2)
fi

# Fixed crossval options
DATA_DIR="${TUNE_DATA_DIR:-data_full}"
EPOCHS="${TUNE_EPOCHS:-50}"
PATIENCE="${TUNE_PATIENCE:-7}"
N_FOLDS=5
PRETRAINED="${TUNE_PRETRAINED:-imagenet1k}"
BATCH_SIZE="${TUNE_BATCH_SIZE:-16}"

# Output
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TUNE_DIR="output/tune_${TIMESTAMP}"
mkdir -p "$TUNE_DIR"
RESULTS_CSV="${TUNE_DIR}/results.csv"
echo "run_id,lr,weight_decay,head_dropout,acc_mean,f1_macro_mean,pooled_acc,pooled_f1_macro,pooled_threshold" > "$RESULTS_CSV"
COMMANDS_TXT="${TUNE_DIR}/commands.txt"
{
  echo "# tune_vit command log"
  echo "# generated_at: $(date -Iseconds)"
  echo "# root_dir: $ROOT_DIR"
} > "$COMMANDS_TXT"

run_id=0
total=$(( ${#LEARNING_RATES[@]} * ${#WEIGHT_DECAYS[@]} * ${#HEAD_DROPOUTS[@]} ))
echo "Grid: ${total} runs (data_dir=$DATA_DIR, epochs=$EPOCHS, n_folds=$N_FOLDS)"
echo "Results: $RESULTS_CSV"
echo ""

for lr in "${LEARNING_RATES[@]}"; do
  for wd in "${WEIGHT_DECAYS[@]}"; do
    for drop in "${HEAD_DROPOUTS[@]}"; do
      run_id=$((run_id + 1))
      run_name="run_${run_id}_lr${lr}_wd${wd}_drop${drop}"
      out_path="${TUNE_DIR}/${run_name}"
      mkdir -p "$out_path"

      echo "========== Run $run_id / $total: lr=$lr wd=$wd drop=$drop =========="
      cmd=(python main.py crossval --model_type vit
        --data_dir "$DATA_DIR"
        --output_path "$out_path"
        --n_folds "$N_FOLDS"
        --epochs "$EPOCHS"
        --batch_size "$BATCH_SIZE"
        --patience "$PATIENCE"
        --learning_rate "$lr"
        --weight_decay "$wd"
        --head_dropout "$drop"
        --pretrained "$PRETRAINED"
      )
      cmd_str=""
      for arg in "${cmd[@]}"; do
        cmd_str+=$(printf "%q " "$arg")
      done
      cmd_str="${cmd_str% }"
      echo "$cmd_str" >> "$COMMANDS_TXT"

      if "${cmd[@]}" 2>&1 | tee "${out_path}/log.txt"; then
        if [[ -f "${out_path}/cv_summary.json" ]]; then
          python - "$RESULTS_CSV" "$out_path" "$run_id" "$lr" "$wd" "$drop" <<'PY'
import csv
import json
import sys
p = sys.argv
results_csv, out_path, run_id = p[1], p[2], p[3]
lr, wd, drop = p[4], p[5], p[6]
with open(f"{out_path}/cv_summary.json") as f:
    d = json.load(f)
row = {
    "run_id": run_id,
    "lr": lr,
    "weight_decay": wd,
    "head_dropout": drop,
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
        f"lr={r['lr']} wd={r['weight_decay']} drop={r['head_dropout']}"
    )
print("")
print("Full table:", path)
PY

echo "Commands log: $COMMANDS_TXT"
echo "Done. Tune dir: $TUNE_DIR"
