"""Unit tests for aero_bench workload generators, statistical CI, and real PyTorch/ORT runners."""

import unittest

from aero_bench.backends import OnnxRuntimeRunner, PyTorchTransformerBlockRunner, detect_capabilities
from aero_bench.bridge import handle_payload
from aero_bench.stats import summarize_ci95
from aero_bench.workloads import generate_mixed_length_rag


class TestAeroBench(unittest.TestCase):
    def test_ci95_math(self) -> None:
        res = summarize_ci95([100.0, 102.0, 98.0, 101.0, 99.0])
        self.assertAlmostEqual(res["mean"], 100.0, places=6)
        self.assertLess(res["ci95_low"], 100.0)
        self.assertGreater(res["ci95_high"], 100.0)

    def test_workload_generator(self) -> None:
        trace = generate_mixed_length_rag(num_requests=20, seed=123)
        self.assertEqual(len(trace["requests"]), 20)
        self.assertTrue(any(r["prefix_key"] is not None for r in trace["requests"]))

    def test_real_pytorch_and_ort_bridge(self) -> None:
        caps = detect_capabilities()
        dev = "xpu" if caps.xpu_available else "cpu"
        pt = PyTorchTransformerBlockRunner(device=dev, hidden_dim=128, num_layers=2)
        out = pt.run_batch([64, 128], [8, 12])
        self.assertGreater(out["total_ms"], 0.0)

        ort = OnnxRuntimeRunner(hidden_dim=128)
        ort_out = ort.run_batch([64, 128], [8, 12])
        self.assertGreater(ort_out["total_ms"], 0.0)

        bridge_records = handle_payload(
            {
                "backend": f"pytorch_{pt.device}",
                "batch": [
                    {"id": "req-1", "prompt_tokens": 64, "max_new_tokens": 8},
                    {"id": "req-2", "prompt_tokens": 96, "max_new_tokens": 12},
                ],
                "queue_waits_ms": [0.0, 2.0],
                "cache_hits": [0, 32],
                "policy": {"memory": "prefix_kv_reuse"},
                "model": {
                    "hidden_dim": 256,
                    "num_layers": 4,
                    "parameter_count_millions": 350.0,
                    "weight_size_mb": 200.0,
                },
            }
        )
        self.assertEqual(len(bridge_records), 2)
        self.assertGreater(bridge_records[0]["e2e_latency_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
