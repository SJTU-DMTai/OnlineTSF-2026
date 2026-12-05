#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

RUN_ROOT="${1:-$PROJECT_ROOT/runs/ettm1_dqn_3x2_$(date +%Y%m%d_%H%M%S)}"
GPU="${2:-0}"
mkdir -p "$(dirname -- "$RUN_ROOT")"
mkdir "$RUN_ROOT"
RUN_ROOT="$(cd -- "$RUN_ROOT" && pwd)"
mkdir -p "$RUN_ROOT/configs" "$RUN_ROOT/logs" "$RUN_ROOT/pids"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

python - "$PROJECT_ROOT" "$RUN_ROOT" <<'PY_CONFIG'
import copy
from pathlib import Path
import sys

import yaml

project, output = map(Path, sys.argv[1:])
config_dir = project / "configs"
base = yaml.safe_load((config_dir / "rl_dqn.yaml").read_text(encoding="utf-8"))
architectures = {"mlp_128_64": [128, 64], "mlp_256_128": [256, 128]}
for method in ("fsnet", "onenet", "dsof"):
    supervised = yaml.safe_load(
        (config_dir / f"selector_ettm1_{method}_manual.yaml").read_text(encoding="utf-8"))
    for architecture, hidden_sizes in architectures.items():
        config = {name: copy.deepcopy(supervised[name])
                  for name in ("seed", "threads", "data", "forecast", "actions", "split")}
        config["data"]["path"] = str((config_dir / config["data"]["path"]).resolve())
        config["forecast"]["profiles"] = str((config_dir / config["forecast"]["profiles"]).resolve())
        config["forecast"]["device"] = "cuda:0"
        config["actions"] = str((config_dir / config["actions"]).resolve())
        config["split"] = {"offline_fraction": .2, "train_end_fraction": .4, "test_end_fraction": 1.0}
        config["collection"] = {name: supervised["collection"][name]
                                for name in ("feature_window", "error_window")}
        config["rl"] = copy.deepcopy(base["rl"])
        config["rl"].update(hidden_sizes=hidden_sizes, validation_fraction=.2, device="cuda:0")
        path = output / "configs" / f"{method}_{architecture}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
PY_CONFIG

cat > "$RUN_ROOT/run_method.sh" <<'SH_WORKER'
#!/usr/bin/env bash
set -euo pipefail
RUN_ROOT="$1"
METHOD="$2"

python -u -m onlinetsf.rl prepare \
  --config "$RUN_ROOT/configs/${METHOD}_mlp_128_64.yaml" \
  --output "$RUN_ROOT/$METHOD/prepared"

EXIT_CODE=0
for ARCH in mlp_128_64 mlp_256_128; do
  printf 'Starting experiment %s/%s\n' "$METHOD" "$ARCH"
  if python -u -m onlinetsf.rl train \
    --data "$RUN_ROOT/$METHOD/prepared" \
    --config "$RUN_ROOT/configs/${METHOD}_${ARCH}.yaml" \
    --output "$RUN_ROOT/$METHOD/$ARCH/models" && \
    python -u -m onlinetsf.rl evaluate \
      --data "$RUN_ROOT/$METHOD/prepared" \
      --model "$RUN_ROOT/$METHOD/$ARCH/models/model.pt" \
      --device cuda:0 \
      --output "$RUN_ROOT/$METHOD/$ARCH/test"; then
    printf 'Completed experiment %s/%s\n' "$METHOD" "$ARCH"
  else
    printf 'Experiment failed %s/%s\n' "$METHOD" "$ARCH" >&2
    EXIT_CODE=1
  fi
done
exit "$EXIT_CODE"

SH_WORKER

printf 'method\tpid\tpid_file\n' > "$RUN_ROOT/pids.tsv"
for METHOD in fsnet onenet dsof; do
  nohup env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    bash "$RUN_ROOT/run_method.sh" "$RUN_ROOT" "$METHOD" \
    > "$RUN_ROOT/logs/$METHOD.log" 2>&1 < /dev/null &
  PID=$!
  printf '%s\n' "$PID" > "$RUN_ROOT/pids/$METHOD.pid"
  printf '%s\t%s\t%s\n' "$METHOD" "$PID" "$RUN_ROOT/pids/$METHOD.pid" >> "$RUN_ROOT/pids.tsv"
done

printf 'Run directory %s\n' "$RUN_ROOT"
cat "$RUN_ROOT/pids.tsv"
