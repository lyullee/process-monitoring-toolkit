"""Command-line interface to discovery and declared CSV workflows."""

from __future__ import annotations
import argparse, json
from pathlib import Path
from .registry import list_detectors
from .config import monitor_from_config
from .datasets import load_csv
from .pipeline import Monitor


def main(argv=None):
    parser = argparse.ArgumentParser(prog="process-monitor")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List executable detector families")
    train = commands.add_parser("fit")
    train.add_argument("--config", required=True)
    train.add_argument("--train", required=True)
    train.add_argument("--calibration")
    train.add_argument("--label-column")
    train.add_argument("--time-column", required=True)
    train.add_argument("--channels", nargs="+", required=True)
    train.add_argument("--episode-column")
    train.add_argument("--mode-column")
    train.add_argument("--units", nargs="+", default=[])
    train.add_argument("--origin", default="user_declared")
    train.add_argument("--false-alarm-fraction", type=float, default=0.01)
    train.add_argument("--out", required=True)
    score = commands.add_parser("score")
    score.add_argument("--model", required=True)
    score.add_argument("--input", required=True)
    score.add_argument("--time-column", required=True)
    score.add_argument("--channels", nargs="+", required=True)
    score.add_argument("--episode-column")
    score.add_argument("--mode-column")
    score.add_argument("--units", nargs="+", default=[])
    score.add_argument("--origin", default="user_declared")
    score.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "list":
        print(json.dumps(list_detectors(), indent=2))
        return 0
    options = {
        "channels": args.channels,
        "time_column": args.time_column,
        "episode_column": args.episode_column,
        "mode_column": args.mode_column,
        "units": args.units,
        "origin": args.origin,
    }
    if args.command == "fit":
        dataset = load_csv(args.train, label_column=args.label_column, **options)
        model = monitor_from_config(args.config).fit(dataset.batch, dataset.labels)
        if args.calibration:
            model.calibrate(
                load_csv(args.calibration, **options).batch,
                false_alarm_fraction=args.false_alarm_fraction,
            )
        elif model.threshold is None:
            parser.error("a calibration CSV or an explicit threshold is required")
        model.save(args.out)
    else:
        model = Monitor.load(args.model)
        result = model.score(load_csv(args.input, **options).batch)
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result.to_dict(), indent=2, allow_nan=False), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
