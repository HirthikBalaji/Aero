"""CLI entrypoint for `python -m aero_bench`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .backends import detect_capabilities
from .experiments import run_all_experiments


def main() -> None:
    parser = argparse.ArgumentParser(prog="aero-bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("caps", help="Print detected Python ML backends (PyTorch XPU/CUDA, ONNX Runtime)")

    exp = sub.add_parser("run-suite", help="Run all 6 MLSys experiments and export CSV/JSON")
    exp.add_argument("--repo-root", default=".", help="Path to Aero repository root")
    exp.add_argument("--out-dir", default="aero_reports/bench", help="Output directory")
    exp.add_argument("--trials", type=int, default=3, help="Trials per configuration")
    exp.add_argument("--no-hw-probe", action="store_true", help="Skip live PyTorch/ORT micro-probe")

    args = parser.parse_args()
    if args.cmd == "caps":
        print(json.dumps(detect_capabilities().__dict__, indent=2))
    elif args.cmd == "run-suite":
        res = run_all_experiments(
            repo_root=Path(args.repo_root).resolve(),
            out_dir=Path(args.out_dir),
            trials=args.trials,
            include_hardware_probe=not args.no_hw_probe,
        )
        print(f"Completed {len(res['experiments'])} experiment runs and {len(res['hardware_placement_probe'])} hardware probes.")


if __name__ == "__main__":
    main()
