"""CLI / stdin JSON entrypoint invoked by `aero doctor` and `aero plan`."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .engine import AirLLMIntelligenceEngine


def _handle_command(req: dict[str, Any]) -> str:
    cmd = req.get("command", "doctor")
    cfg = req.get("airllm") or {}
    engine = AirLLMIntelligenceEngine(config=cfg)
    hw_hint = req.get("hardware")

    if cmd == "doctor":
        return engine.doctor_summary(hardware_hint=hw_hint)

    if cmd == "plan":
        wl = req.get("workload") or {}
        prompt_tokens = int(wl.get("mean_prompt_tokens") or 128)
        expected_out = int(wl.get("mean_output_tokens") or 64)
        decision, hw, model = engine.plan_execution(
            model_desc=req.get("model"),
            model_spec=req.get("model_spec"),
            hardware_hint=hw_hint,
            batch_size=1,
            prompt_tokens=prompt_tokens,
            expected_output_tokens=expected_out,
        )
        return json.dumps(
            {
                "decision": decision.to_dict(),
                "model": model.to_dict(),
                "hardware_compatibility": hw.airllm_status.device_compatibility.get(hw.device_kind, {}),
                "storage": hw.storage.__dict__,
            },
            indent=2,
        )

    return json.dumps({"error": f"Unknown AAIE command: {cmd}"})


def main() -> None:
    parser = argparse.ArgumentParser(prog="aero_bench.aaie")
    parser.add_argument("--stdin", action="store_true", help="Read JSON request from stdin")
    args = parser.parse_args()
    if args.stdin:
        raw = sys.stdin.read().strip()
        req = json.loads(raw) if raw else {"command": "doctor"}
        print(_handle_command(req))
    else:
        engine = AirLLMIntelligenceEngine()
        print(engine.doctor_summary())


if __name__ == "__main__":
    main()
