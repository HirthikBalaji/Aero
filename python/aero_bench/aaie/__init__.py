"""AERO AirLLM Intelligence Engine (AAIE) package."""

from .analyzer import ModelAnalysis, ModelAnalyzer
from .config import AirLLMConfig
from .engine import AirLLMIntelligenceEngine
from .hardware import AirLLMRuntimeStatus, HardwareCapabilityDetector, HardwareSnapshot, StorageProbeResult
from .memory import CacheManager, MemoryEstimate, MemoryEstimator, MemoryMonitor, clean_device_memory
from .optimizer import AdaptiveDiagnosis, AdaptiveOptimizer, HeuristicStatisticalPredictor, PerformancePredictor
from .planner import ExecutionDecision, ExecutionPlanner
from .profiler import AirLLMPerformanceProfiler
from .streaming import LayerStreamingCoordinator, LayerTelemetryEvent, PrefetchController

__all__ = [
    "AdaptiveDiagnosis",
    "AdaptiveOptimizer",
    "AirLLMConfig",
    "AirLLMIntelligenceEngine",
    "AirLLMPerformanceProfiler",
    "AirLLMRuntimeStatus",
    "CacheManager",
    "ExecutionDecision",
    "ExecutionPlanner",
    "HardwareCapabilityDetector",
    "HardwareSnapshot",
    "HeuristicStatisticalPredictor",
    "LayerStreamingCoordinator",
    "LayerTelemetryEvent",
    "MemoryEstimate",
    "MemoryEstimator",
    "MemoryMonitor",
    "ModelAnalysis",
    "ModelAnalyzer",
    "PerformancePredictor",
    "PrefetchController",
    "StorageProbeResult",
    "clean_device_memory",
]
