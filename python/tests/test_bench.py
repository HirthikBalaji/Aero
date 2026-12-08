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

    def test_ollama_runner_keepalive_warmup_and_prefix_routing(self) -> None:
        import json
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading
        from aero_bench.backends import RealOllamaRunner

        calls: list[dict] = []

        class MockOllama(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                calls.append(body)
                resp = {
                    "prompt_eval_count": 24,
                    "eval_count": body["options"]["num_predict"],
                    "load_duration": 100000,
                    "prompt_eval_duration": 2000000,
                    "eval_duration": 4000000,
                    "response": "ok",
                    "done": True,
                }
                raw = (json.dumps(resp) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = HTTPServer(("127.0.0.1", 0), MockOllama)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            runner = RealOllamaRunner("qwen2.5:7b", base_url=f"http://127.0.0.1:{port}")
            out = runner.run_batch(
                prompts=["long prompt " * 10, "short b", "short a"],
                max_new_tokens_list=[16, 8, 8],
                num_batch=512,
                num_thread=4,
                num_gpu=99,
                concurrency=2,
                num_ctx=1024,
                stagger_ms=1.0,
                prefix_keys=["p2", "p1", "p1"],
                warm_slots=True,
            )
            self.assertEqual(len(out), 3)
            # Verify generated token order matches caller input order despite prefix-affinity routing
            self.assertEqual([r["generated_tokens"] for r in out], [16, 8, 8])
            # 2 warmup pings (one per parallel slot) + 3 real requests = 5 calls, all consistent options
            self.assertEqual(len(calls), 5)
            for c in calls:
                self.assertEqual(c["options"]["num_batch"], 512)
                self.assertEqual(c["options"]["num_ctx"], 1024)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
