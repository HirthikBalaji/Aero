"""Comprehensive unit & integration tests for the AERO AirLLM Intelligence Engine (AAIE)."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

from aero_bench.aaie import (
    AdaptiveOptimizer,
    AirLLMConfig,
    AirLLMIntelligenceEngine,
    AirLLMPerformanceProfiler,
    AirLLMRuntimeStatus,
    CacheManager,
    ExecutionPlanner,
    HardwareCapabilityDetector,
    HardwareSnapshot,
    LayerStreamingCoordinator,
    MemoryEstimator,
    MemoryMonitor,
    ModelAnalyzer,
    StorageProbeResult,
)
from aero_bench.bridge import handle_payload


class _TinyDecoderBlock(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.proj1 = nn.Linear(dim, dim * 2)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj2(self.act(self.proj1(x)))


def _make_snapshot(
    device_kind: str = "cuda",
    device_name: str = "NVIDIA RTX 4060",
    gpu_avail: bool = True,
    total_vram_mb: float = 8192.0,
    free_vram_mb: float = 7200.0,
    unified: bool = False,
    total_ram_mb: float = 32768.0,
    avail_ram_mb: float = 24576.0,
    disk_free_mb: float = 200000.0,
    disk_read_mbps: float = 3200.0,
    airllm_installed: bool = True,
    bnb_installed: bool = True,
) -> HardwareSnapshot:
    is_cuda = device_kind == "cuda" and gpu_avail
    is_xpu = device_kind == "xpu" and gpu_avail
    status = AirLLMRuntimeStatus(
        installed=airllm_installed,
        version="4.0.1" if airllm_installed else None,
        torch_version=torch.__version__,
        transformers_version="4.50.0" if airllm_installed else None,
        accelerate_installed=airllm_installed,
        safetensors_installed=True,
        bitsandbytes_installed=bnb_installed,
        huggingface_hub_installed=True,
        mlx_installed=False,
        compression_4bit_8bit_supported=bool(is_cuda and bnb_installed),
        pin_memory_supported=bool(is_cuda),
        device_compatibility={
            "cuda": {
                "supported": bool(is_cuda and airllm_installed),
                "hardware_capable": bool(is_cuda),
                "compression_supported": bool(is_cuda and bnb_installed),
            },
            "xpu": {
                "supported": bool(is_xpu and airllm_installed),
                "hardware_capable": bool(is_xpu),
                "compression_supported": False,
                "warnings": ["XPU compression unsupported; UMA limits streaming benefit."] if is_xpu else [],
            },
            "mps": {"supported": False, "hardware_capable": False},
            "cpu": {"supported": airllm_installed, "hardware_capable": True, "compression_supported": False},
        },
    )
    return HardwareSnapshot(
        os_name="linux",
        arch="x86_64",
        cpu_cores=8,
        cpu_threads=16,
        total_ram_mb=total_ram_mb,
        available_ram_mb=avail_ram_mb,
        device_kind=device_kind,
        device_name=device_name,
        gpu_available=gpu_avail,
        total_vram_mb=total_vram_mb,
        free_vram_mb=free_vram_mb,
        unified_memory=unified,
        cuda_compute_capability="sm_89" if is_cuda else "",
        storage=StorageProbeResult(
            cache_dir="/tmp/aero_shards",
            total_disk_mb=500000.0,
            available_disk_mb=disk_free_mb,
            read_throughput_mbps=disk_read_mbps,
            write_throughput_mbps=disk_read_mbps * 0.6,
            measured=True,
        ),
        airllm_status=status,
        provenance={"ram": "measured", "vram": "measured" if gpu_avail else "none", "storage_throughput": "measured"},
    )


class TestAAIE(unittest.TestCase):
    def test_hardware_detection_and_storage_probe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            det = HardwareCapabilityDetector()
            snap = det.detect(cache_dir=td, run_storage_probe=True)
            self.assertGreater(snap.total_ram_mb, 256.0)
            self.assertTrue(snap.storage.measured)
            self.assertGreater(snap.storage.read_throughput_mbps, 0.0)
            self.assertIn("cuda", snap.airllm_status.device_compatibility)
            self.assertIn("xpu", snap.airllm_status.device_compatibility)
            self.assertFalse(snap.airllm_status.device_compatibility["xpu"]["compression_supported"])

    def test_model_analyzer_and_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td)
            (mpath / "config.json").write_text(
                json.dumps({
                    "architectures": ["Qwen2ForCausalLM"],
                    "hidden_size": 4096,
                    "intermediate_size": 11008,
                    "num_hidden_layers": 32,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 8,
                    "vocab_size": 151936,
                    "torch_dtype": "bfloat16",
                }),
                encoding="utf-8",
            )
            analyzer = ModelAnalyzer()
            ma = analyzer.analyze(model_spec=str(mpath))
            self.assertEqual(ma.architecture, "Qwen2ForCausalLM")
            self.assertEqual(ma.num_layers, 32)
            self.assertEqual(ma.airllm_class, "AirLLMBaseModel")
            self.assertTrue(ma.airllm_supported)
            self.assertEqual(ma.provenance["architecture_shape"], "measured")

            onnx_m = analyzer.analyze(model_desc={"name": "bge", "format": "onnx", "path": "m.onnx", "weight_size_mb": 1300})
            self.assertFalse(onnx_m.airllm_supported)

            darwin_qwen = analyzer.analyze(model_spec=str(mpath), os_name="darwin")
            self.assertFalse(darwin_qwen.airllm_supported)

    def test_memory_estimation_includes_activations_kv_and_overhead(self) -> None:
        analyzer = ModelAnalyzer()
        model = analyzer.analyze(model_desc={
            "name": "llama-70b-bf16",
            "format": "pytorch",
            "architecture": "LlamaForCausalLM",
            "parameter_count_millions": 70000.0,
            "num_layers": 80,
            "hidden_dim": 8192,
            "num_heads": 64,
            "num_kv_heads": 8,
            "bytes_per_param": 2.0,
            "quantization": "BF16",
            "weight_size_mb": 133514.0,
        })
        hw = _make_snapshot(total_vram_mb=8192.0, free_vram_mb=7500.0)
        cfg = AirLLMConfig(enabled=True, compression="4bit", delete_original=False)
        est = MemoryEstimator().estimate(model, hw, cfg, batch_size=1, prompt_tokens=1024, expected_output_tokens=256)
        self.assertGreater(est.activation_memory_mb, 10.0)
        self.assertGreater(est.kv_cache_mb, 10.0)
        self.assertGreater(est.runtime_overhead_mb, 100.0)
        # Never claims zero GPU memory under AirLLM
        self.assertGreater(est.estimated_peak_vram_airllm_mb, est.single_layer_mb)
        self.assertLess(est.estimated_peak_vram_airllm_mb, est.estimated_peak_vram_conventional_mb)
        # Without delete_original, storage = original + compressed shards
        self.assertGreater(est.estimated_storage_requirement_mb, model.weight_size_mb)

    def test_execution_planner_decisions_and_fallback(self) -> None:
        analyzer = ModelAnalyzer()
        planner = ExecutionPlanner()

        small_m = analyzer.analyze(model_desc={
            "name": "qwen-1.5b", "format": "pytorch", "architecture": "Qwen2ForCausalLM",
            "parameter_count_millions": 1500.0, "num_layers": 28, "hidden_dim": 1536, "weight_size_mb": 2900.0,
        })
        huge_m = analyzer.analyze(model_desc={
            "name": "llama-70b", "format": "pytorch", "architecture": "LlamaForCausalLM",
            "parameter_count_millions": 70000.0, "num_layers": 80, "hidden_dim": 8192, "weight_size_mb": 133500.0,
        })

        cuda_8g = _make_snapshot(
            device_kind="cuda",
            total_vram_mb=8192.0,
            free_vram_mb=7200.0,
            disk_free_mb=400000.0,
        )
        cfg_auto = AirLLMConfig(enabled=True, execution_mode="auto", fallback_enabled=True)

        # 1. Model fits VRAM -> MUST choose conventional GPU, NOT AirLLM
        d_fit = planner.plan(small_m, cuda_8g, cfg_auto)
        self.assertEqual(d_fit.selected_backend, "pytorch_cuda")

        # 2. 70B exceeds 8GB VRAM on compatible CUDA host with enough NVMe -> selects AirLLM
        d_big = planner.plan(huge_m, cuda_8g, cfg_auto)
        self.assertEqual(d_big.selected_backend, "airllm")
        self.assertEqual(d_big.memory_strategy, "layer_wise_streaming")
        self.assertTrue(d_big.prefetch_enabled)

        # 2b. Insufficient storage for duplicate shards when delete_original=False -> safe fallback
        cuda_low_disk = _make_snapshot(
            device_kind="cuda",
            total_vram_mb=8192.0,
            free_vram_mb=7200.0,
            disk_free_mb=200000.0,
        )
        d_disk_fb = planner.plan(huge_m, cuda_low_disk, cfg_auto)
        self.assertNotEqual(d_disk_fb.selected_backend, "airllm")
        self.assertTrue(d_disk_fb.fallback_from_airllm)
        self.assertTrue(any("Insufficient storage space" in w for w in d_disk_fb.warnings))

        # 3. Missing AirLLM package -> emits compatibility warning & falls back cleanly
        cuda_no_pkg = _make_snapshot(device_kind="cuda", total_vram_mb=8192.0, free_vram_mb=7200.0, airllm_installed=False)
        d_fb = planner.plan(huge_m, cuda_no_pkg, cfg_auto)
        self.assertNotEqual(d_fb.selected_backend, "airllm")
        self.assertTrue(d_fb.fallback_from_airllm)
        self.assertTrue(any("not installed" in w for w in d_fb.warnings))

        # 4. Intel XPU UMA fitting in RAM -> prefers conventional XPU with explicit warning on compressed shards
        xpu_uma = _make_snapshot(device_kind="xpu", device_name="Intel Arc", unified=True, total_vram_mb=8192.0, avail_ram_mb=20000.0)
        cfg_comp = AirLLMConfig(enabled=True, execution_mode="force_airllm", compression="4bit", fallback_enabled=True)
        d_xpu = planner.plan(huge_m, xpu_uma, cfg_comp)
        self.assertNotEqual(d_xpu.selected_backend, "airllm")
        self.assertTrue(d_xpu.fallback_from_airllm)

        # 5. Forced AirLLM with fallback disabled raises cleanly
        cfg_strict = AirLLMConfig(enabled=True, execution_mode="force_airllm", fallback_enabled=False)
        with self.assertRaises(RuntimeError):
            planner.plan(huge_m, cuda_no_pkg, cfg_strict)

    def test_layer_streaming_prefetch_cache_and_failure_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shard_root = Path(td) / "shards"
            model_dir = Path(td) / "toy_model"
            model_dir.mkdir(parents=True)

            # Save 4 real PyTorch decoder layers independently on disk
            layer_files: list[Path] = []
            for i in range(4):
                blk = _TinyDecoderBlock(64)
                p = model_dir / f"layer_{i}.pt"
                torch.save(blk.state_dict(), p)
                layer_files.append(p)

            x_in = torch.randn(2, 16, 64)
            for strat in ("sequential", "bounded_queue", "adaptive"):
                cfg = AirLLMConfig(
                    enabled=True,
                    prefetching=True,
                    prefetch_strategy=strat,
                    prefetch_queue_size=2,
                    storage_cache_directory=str(shard_root),
                    clean_memory_per_layer=False,
                )
                mm = MemoryMonitor(device_kind="cpu")
                cm = CacheManager(cfg)
                coord = LayerStreamingCoordinator(cfg, mm, cm)
                res = coord.run_sharded_pytorch_blocks(
                    shard_dir=model_dir,
                    layer_files=layer_files,
                    layer_factory=lambda: _TinyDecoderBlock(64),
                    hidden_state=x_in,
                    target_device="cpu",
                )
                self.assertEqual(res["engine"], "aero_layer_stream_local")
                self.assertEqual(len(res["layer_events"]), 4)
                self.assertEqual(res["output_shape"], [2, 16, 64])
                # Verify all layers returned cleanly to meta residency
                for ev in res["layer_events"]:
                    self.assertEqual(mm.residency[ev.layer_name], "meta")

            # Verify failure recovery: corrupt shard triggers exception but releases concurrency slot & resets residency
            corrupt = model_dir / "layer_bad.pt"
            corrupt.write_text("not a valid torch file", encoding="utf-8")
            cfg_err = AirLLMConfig(enabled=True, max_concurrent_models=1, storage_cache_directory=str(shard_root))
            mm_err = MemoryMonitor(device_kind="cpu")
            cm_err = CacheManager(cfg_err)
            coord_err = LayerStreamingCoordinator(cfg_err, mm_err, cm_err)
            with self.assertRaises(Exception):
                coord_err.run_sharded_pytorch_blocks(
                    shard_dir=model_dir,
                    layer_files=[layer_files[0], corrupt],
                    layer_factory=lambda: _TinyDecoderBlock(64),
                    hidden_state=x_in,
                    target_device="cpu",
                )
            # Slot must be released so acquiring again succeeds immediately
            slot = cm_err.acquire_model_slot(timeout_s=0.5)
            slot.release()

            # Verify LRU cache pruning strictly inside managed root (never touches external model_dir)
            d1 = cm_err.model_shard_dir("old_model")
            d1.mkdir(parents=True, exist_ok=True)
            (d1 / "dummy.bin").write_bytes(b"0" * 1024)
            cm_err.record_cached_shards("old_model", d1, 1024)
            removed = cm_err.prune_lru_if_needed(required_free_mb=1e12, active_model_key="other")
            self.assertIn("old_model", removed)
            self.assertTrue(model_dir.exists())

    def test_profiling_accuracy_and_adaptive_optimizer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hist = Path(td) / "aaie_hist.json"
            opt = AdaptiveOptimizer(history_path=hist)
            analyzer = ModelAnalyzer()
            ma = analyzer.analyze(model_desc={"name": "test-70b", "parameter_count_millions": 70000.0, "weight_size_mb": 140000.0})
            prof = AirLLMPerformanceProfiler()

            raw = {
                "engine": "upstream_airllm",
                "device": "cuda:0",
                "model_init_ms": 120.0,
                "initial_decomposition_ms": 50.0,
                "disk_to_cpu_ms": 80.0,
                "cpu_to_gpu_ms": 10.0,
                "layer_compute_ms": 40.0,
                "layer_release_ms": 4.0,
                "prefetch_wait_ms": 20.0,
                "overlapped_io_ms": 60.0,
                "total_inference_ms": 74.0,
                "bytes_read": 100 * 1024 * 1024,
                "memory_snapshot": {"peak_vram_mb": 1950.0, "peak_ram_mb": 4200.0},
                "cache_stats": {"hit_rate_pct": 100.0},
            }
            recs = prof.build_request_records(
                batch=[{"id": "q1", "prompt_tokens": 64, "max_new_tokens": 16}],
                queue_waits_ms=[2.0],
                cache_hits=[0],
                model=ma,
                raw_exec=raw,
                prefetch_strategy="adaptive",
                fallback_triggered=False,
            )
            t = recs[0]["timings"]
            stage_sum = (
                t["queue_wait_ms"]
                + t["h2d_transfer_ms"]
                + t["prefill_compute_ms"]
                + t["decode_compute_ms"]
                + t["d2h_transfer_ms"]
                + t["sync_overhead_ms"]
            )
            # Zero double-counting: sum of 6 stages matches e2e latency tightly
            self.assertAlmostEqual(stage_sum, recs[0]["e2e_latency_ms"], places=2)
            self.assertEqual(recs[0]["layer_streaming"]["overlapped_io_ms"], 60.0)

            diag = opt.record_run("test-70b", "cuda", "airllm", recs, fits_vram_or_ram=False)
            self.assertTrue(diag.prefetch_effective)
            prior = opt.query_prior("test-70b", "cuda")
            self.assertTrue(prior["has_prior"])

    def test_upstream_airllm_contract_and_bridge_fallback(self) -> None:
        # 1. Mock `airllm` module to verify exact upstream API calls (AutoModel.from_pretrained, generate, clean hooks)
        captured: dict[str, object] = {}

        class FakeTokenizer:
            def __call__(self, texts, **kwargs):
                return {"input_ids": torch.ones((len(texts), 6), dtype=torch.long)}

            def decode(self, seq, skip_special_tokens=True):
                return "mocked airllm response"

        class FakeProfiler:
            def __init__(self):
                self.profiling_time_dict = {"load_safe_tensor": [0.005, 0.004], "compression_time": [0.0, 0.0]}

        class FakeModel:
            def __init__(self, model_id, **kwargs):
                captured["model_id"] = model_id
                captured["kwargs"] = kwargs
                self.tokenizer = FakeTokenizer()
                self.layers = [nn.Linear(8, 8), nn.Linear(8, 8)]
                self.layer_names = ["model.layers.0", "model.layers.1"]
                self.profiler = FakeProfiler()

            def generate(self, input_ids, **kwargs):
                captured["gen_kwargs"] = kwargs
                for layer in self.layers:
                    _ = layer(torch.randn(1, 8))
                return types.SimpleNamespace(sequences=torch.ones((input_ids.shape[0], input_ids.shape[1] + 4), dtype=torch.long))

        fake_airllm = types.ModuleType("airllm")
        fake_airllm.AutoModel = types.SimpleNamespace(from_pretrained=lambda mid, **kw: FakeModel(mid, **kw))

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, {"airllm": fake_airllm}):
            cfg = AirLLMConfig(
                enabled=True,
                execution_mode="force_airllm",
                prefetching=True,
                storage_cache_directory=td,
                delete_original=False,
                clean_memory_per_layer=False,
            )
            eng = AirLLMIntelligenceEngine(cfg)
            hw = _make_snapshot(device_kind="cpu", gpu_avail=False, total_vram_mb=0.0, airllm_installed=True, bnb_installed=False)
            ma = ModelAnalyzer().analyze(model_desc={"name": "mock-llama", "format": "pytorch", "architecture": "LlamaForCausalLM"})
            recs = eng.execute_upstream(
                model_spec="meta-llama/Mock-Llama",
                prompts=["Hello AERO"],
                batch=[{"id": "b1", "prompt_tokens": 6, "max_new_tokens": 4}],
                queue_waits_ms=[0.0],
                cache_hits=[0],
                model_analysis=ma,
                hw=hw,
            )
            self.assertEqual(captured["model_id"], "meta-llama/Mock-Llama")
            self.assertTrue(captured["kwargs"]["prefetching"])
            self.assertEqual(recs[0]["layer_streaming"]["layers_streamed"], 2)
            self.assertEqual(recs[0]["layer_streaming"]["execution_backend_actual"], "upstream_airllm")

        # 2. Verify bridge `backend="airllm"` gracefully falls back on real machine without `airllm` installed
        with tempfile.TemporaryDirectory() as td:
            out = handle_payload({
                "backend": "airllm",
                "batch": [{"id": "req-fb", "prompt_tokens": 32, "max_new_tokens": 8}],
                "queue_waits_ms": [0.0],
                "cache_hits": [0],
                "policy": {"placement": "cpu_only"},
                "model": {"name": "tiny", "hidden_dim": 256, "num_layers": 2, "parameter_count_millions": 120.0, "weight_size_mb": 200.0},
                "airllm": {"enabled": True, "execution_mode": "auto", "fallback_enabled": True, "storage_cache_directory": td},
            })
            self.assertEqual(len(out), 1)
            self.assertGreater(out[0]["e2e_latency_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
