"""Schedule one GPU's share of the ETTm1 and Weather DQN/SAC experiments."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
# Each phase finishes before the next phase starts on that GPU.
PHASES = {
    0: [(("weather", "onenet"), ("weather", "dsof"))],
    1: [(("ettm1", "onenet"), ("ettm1", "dsof"))],
    2: [(("ettm1", "dlinear"), ("weather", "dlinear")),
        (("ettm1", "fsnet"), ("weather", "fsnet"))],
}
ARCHITECTURES = {"mlp_128_64": [128, 64], "mlp_256_128": [256, 128]}


def run_stage(directory: Path, stage: str, *args: str | Path) -> bool:
    log = directory / f"{stage}.log"
    print(f"Starting {stage} {directory}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            [sys.executable, "-u", "-m", "onlinetsf.rl", stage, *args],
            cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
        )
    status = "Completed" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
    print(f"{status} {stage} {log}", flush=True)
    return result.returncode == 0


def run_experiment(directory: Path, prepared: Path) -> bool:
    models = directory / "models"
    if not run_stage(directory, "train", "--data", prepared, "--config", directory / "config.yaml",
                     "--output", models):
        return False
    return run_stage(directory, "evaluate", "--data", prepared, "--model", models / "model.pt",
                     "--device", "cuda:0", "--output", directory / "test")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=PHASES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), os.getenv("PYTHONPATH")]))
    base = yaml.safe_load((CONFIGS / "rl_dqn.yaml").read_text(encoding="utf-8"))
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(base["threads"])
    failed = False
    with ThreadPoolExecutor(max_workers=3) as pool:
        for phase in PHASES[args.gpu]:
            preparations = {}
            for dataset, method in phase:
                directory = output / dataset / method
                directory.mkdir(parents=True, exist_ok=False)
                # Weather uses the same DLinear OGD profile and parameter groups as ETTm1.
                profile_dataset = "ettm1" if method == "dlinear" else dataset
                template = CONFIGS / f"selector_{profile_dataset}_{method}_manual.yaml"
                profile = yaml.safe_load(template.read_text(encoding="utf-8"))
                data = profile["data"]
                if profile_dataset != dataset:
                    source = CONFIGS / f"selector_{dataset}_onenet_manual.yaml"
                    data = yaml.safe_load(source.read_text(encoding="utf-8"))["data"]
                data["path"] = str((CONFIGS / data["path"]).resolve(strict=True))
                forecast = profile["forecast"]
                forecast["profiles"] = str((CONFIGS / forecast["profiles"]).resolve(strict=True))
                forecast["device"] = "cuda:0"
                config = {"seed": base["seed"], "threads": base["threads"], "split": base["split"],
                          "data": data, "forecast": forecast,
                          "actions": str((CONFIGS / profile["actions"]).resolve(strict=True))}
                path = directory / "prepare.yaml"
                path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
                job = pool.submit(run_stage, directory, "prepare", "--config", path,
                                  "--output", directory / "prepared")
                preparations[job] = directory

            experiments = []
            for job in as_completed(preparations):
                if not job.result():
                    failed = True
                    continue
                directory = preparations[job]
                for architecture, sizes in ARCHITECTURES.items():
                    for algorithm in ("dqn", "sac"):
                        target = directory / algorithm / architecture
                        target.mkdir(parents=True)
                        settings = dict(base["rl"], algorithm=algorithm, hidden_sizes=sizes, device="cuda:0")
                        path = target / "config.yaml"
                        path.write_text(yaml.safe_dump({"rl": settings}, sort_keys=False), encoding="utf-8")
                        experiments.append(pool.submit(run_experiment, target, directory / "prepared"))
            for job in as_completed(experiments):
                if not job.result():
                    failed = True
    print(f"GPU {args.gpu} finished, failures={failed}", flush=True)
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
