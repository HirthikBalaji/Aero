"""CLI entrypoint for `python -m aero_bench`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .aaie import AirLLMIntelligenceEngine
from .aaie.benchmark import run_aaie_benchmark_suite
from .backends import detect_capabilities
from .experiments import run_all_experiments


def main() -> None:
    parser = argparse.ArgumentParser(prog="aero-bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("caps", help="Print detected Python ML backends (PyTorch XPU/CUDA, ONNX Runtime)")
    sub.add_parser("aaie-status", help="Inspect AAIE hardware, storage, and upstream AirLLM compatibility")

    plan_p = sub.add_parser("plan", help="Run AAIE execution planning for a model and hardware budget")
    plan_p.add_argument("--model", required=True, help="Model name/path or synthetic:<M>")
    plan_p.add_argument("--airllm-enabled", action="store_true", help="Enable AAIE AirLLM evaluation")
    plan_p.add_argument("--execution-mode", default="auto", choices=["auto", "force_airllm", "disabled"])
    plan_p.add_argument("--prompt-tokens", type=int, default=128)
    plan_p.add_argument("--output-tokens", type=int, default=64)

    aaie_b = sub.add_parser("run-aaie-bench", help="Run reproducible AAIE layer-streaming & prefetch benchmarks")
    aaie_b.add_argument("--out-dir", default="aero_reports/aaie", help="Output directory")

    exp = sub.add_parser("run-suite", help="Run all 6 MLSys experiments and export CSV/JSON")
    exp.add_argument("--repo-root", default=".", help="Path to Aero repository root")
    exp.add_argument("--out-dir", default="aero_reports/bench", help="Output directory")
    exp.add_argument("--trials", type=int, default=3, help="Trials per configuration")
    exp.add_argument("--no-hw-probe", action="store_true", help="Skip live PyTorch/ORT micro-probe")

    args = parser.parse_args()
    if args.cmd == "caps":
        print(json.dumps(detect_capabilities().__dict__, indent=2))
    elif args.cmd == "aaie-status":
        engine = AirLLMIntelligenceEngine()
        hw = engine.inspect_hardware(run_storage_probe=True)
        print(json.dumps(hw.to_dict(), indent=2))
    elif args.cmd == "plan":
        engine = AirLLMIntelligenceEngine({"enabled": args.airllm_enabled, "execution_mode": args.execution_mode})
        decision, _, model = engine.plan_execution(
            model_spec=args.model,
            prompt_tokens=args.prompt_tokens,
            expected_output_tokens=args.output_tokens,
            run_storage_probe=True,
        )
        print(json.dumps({"model": model.to_dict(), "decision": decision.to_dict()}, indent=2))
    elif args.cmd == "run-aaie-bench":
        res = run_aaie_benchmark_suite(out_dir=args.out_dir)
        print(f"Completed {len(res['results'])} AAIE benchmark runs -> {args.out_dir}")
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
