"""Independent preparation, RL training and saved-policy evaluation."""

import argparse
from pathlib import Path

import yaml

from ..decision.preparation import prepare_experiment
from .experiment import evaluate_rl, train_rl


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="offline fit and causal initial snapshot")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    train = commands.add_parser("train", help="train on history with optional chronological validation")
    train.add_argument("--data", type=Path, required=True, help="prepared snapshots directory")
    train.add_argument("--config", type=Path, help="YAML with optional rl overrides")
    train.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="evaluate a saved model, Native and Frozen on the test split")
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--device", default="cpu", help="RL inference device")
    evaluate.add_argument("--compact-output", action="store_true")
    evaluate.add_argument("--skip-prediction-arrays", action="store_true",
                          help="keep per-origin logs but omit predictions.npy and targets.npy")
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        prepare_experiment(config, args.config.resolve().parent, args.output)
    elif args.command == "train":
        options = None
        if args.config is not None:
            options = yaml.safe_load(args.config.read_text(encoding="utf-8")).get("rl", {})
        train_rl(args.data, args.output, options)
    else:
        evaluate_rl(args.data, args.model, args.output, device=args.device, compact_output=args.compact_output,
                    save_prediction_arrays=not args.skip_prediction_arrays)


if __name__ == "__main__":
    main()
