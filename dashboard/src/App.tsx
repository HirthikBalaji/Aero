import { useEffect, useState } from "react";
import { Activity, Cpu, Gauge, RefreshCw, ShieldCheck } from "lucide-react";
import { ExperimentReport } from "./types";
import { SAMPLE_REPORT } from "./data/sampleReport";
import { BottleneckPanel } from "./components/BottleneckPanel";
import { ParetoChart } from "./components/ParetoChart";
import { OptimizationReview } from "./components/OptimizationReview";

export function App() {
  const [report, setReport] = useState<ExperimentReport>(SAMPLE_REPORT);
  const [isLive, setIsLive] = useState(false);
  const [selectedIdx, setSelectedIdx] = useState(0);

  const loadLiveReport = async () => {
    try {
      const res = await fetch("/api/report");
      if (res.ok) {
        const data = (await res.json()) as ExperimentReport;
        setReport(data);
        setIsLive(true);
        const aeroIdx = data.results.findIndex((r) => r.policy.mode === "aero_adaptive");
        setSelectedIdx(aeroIdx >= 0 ? aeroIdx : 0);
      }
    } catch {
      setIsLive(false);
    }
  };

  useEffect(() => {
    loadLiveReport();
  }, []);

  const handleReview = async (id: string, action: "accept" | "reject") => {
    setReport((prev) => ({
      ...prev,
      proposals: prev.proposals.map((p) =>
        p.id === id ? { ...p, status: action === "accept" ? "accepted" : "rejected" } : p
      ),
    }));
    try {
      await fetch("/api/proposals/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id, action }),
      });
    } catch {
      // Offline preview mode updates local state cleanly
    }
  };

  const selected = report.results[selectedIdx] ?? report.results[0];
  const aero =
    report.results.find((r) => r.policy.mode === "aero_adaptive") ??
    report.results[report.results.length - 1];
  const baseline = report.results[0];

  const speedup =
    baseline && aero && baseline.throughput_tps.mean > 0
      ? aero.throughput_tps.mean / baseline.throughput_tps.mean
      : 1;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>
            <Activity size={24} color="#38bdf8" /> AERO Runtime Observatory
          </h1>
          <p>
            {report.experiment_name} &middot; {report.model.name} ({report.model.quantization},{" "}
            {report.model.parameter_count_millions.toFixed(0)}M params)
          </p>
        </div>

        <div className="controls">
          <span className={`badge ${isLive ? "badge-pass" : "badge-warn"}`}>
            {isLive ? "Live API Connected" : "Preview Mode"}
          </span>
          <button className="btn" onClick={loadLiveReport}>
            <RefreshCw size={14} /> Refresh Report
          </button>
        </div>
      </header>

      <section className="grid-4">
        <div className="card">
          <div className="kpi-label">Host Hardware</div>
          <div className="kpi-val" style={{ fontSize: "1.05rem" }}>
            <Cpu size={16} style={{ verticalAlign: "middle", marginRight: 6 }} />
            {report.hardware.cpu.brand}
          </div>
          <div className="kpi-sub">
            {report.hardware.cpu.physical_cores}C / {report.hardware.cpu.logical_threads}T &middot;{" "}
            {report.hardware.gpu.name}
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">AERO Throughput</div>
          <div className="kpi-val">{aero?.throughput_tps.mean.toFixed(1)} tok/s</div>
          <div className="kpi-sub">
            {speedup.toFixed(2)}x vs baseline ({baseline?.throughput_tps.mean.toFixed(1)} tok/s)
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">Tail Latency (p95 / p99)</div>
          <div className="kpi-val">
            {aero?.e2e_p95_ms.mean.toFixed(0)} / {aero?.e2e_p99_ms.mean.toFixed(0)} ms
          </div>
          <div className="kpi-sub">
            SLA Targets: &le;{report.sla_targets.max_p95_latency_ms} / &le;
            {report.sla_targets.max_p99_latency_ms} ms
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">KV Prefix Reuse &amp; SLA</div>
          <div className="kpi-val">{aero?.kv_cache_hit_rate_pct.toFixed(1)}% hit</div>
          <div className="kpi-sub">
            <ShieldCheck size={14} style={{ verticalAlign: "middle", marginRight: 4 }} />
            {aero?.sla_compliant ? "All SLA Constraints Met" : "SLA Violation Detected"}
          </div>
        </div>
      </section>

      <section className="card" style={{ marginBottom: 20 }}>
        <h2>
          <Gauge size={18} color="#38bdf8" /> Policy Comparison Matrix (95% Confidence Intervals)
        </h2>
        <div style={{ overflowX: "auto" }}>
          <table>
            <thead>
              <tr>
                <th>Policy</th>
                <th>Placement / Batch</th>
                <th>Throughput (tok/s)</th>
                <th>p50 (ms)</th>
                <th>p95 (ms)</th>
                <th>p99 (ms)</th>
                <th>TTFT p95</th>
                <th>KV Hit</th>
                <th>GPU Util</th>
                <th>SLA</th>
              </tr>
            </thead>
            <tbody>
              {report.results.map((r, idx) => (
                <tr
                  key={r.policy.name}
                  onClick={() => setSelectedIdx(idx)}
                  style={{
                    cursor: "pointer",
                    background: idx === selectedIdx ? "rgba(56, 189, 248, 0.08)" : "transparent",
                  }}
                >
                  <td>
                    <code>{r.policy.name}</code>
                  </td>
                  <td className="muted">
                    {r.policy.placement} (B={r.policy.max_batch_size})
                  </td>
                  <td>
                    <strong>{r.throughput_tps.mean.toFixed(1)}</strong>{" "}
                    <span className="muted" style={{ fontSize: "0.75rem" }}>
                      [{r.throughput_tps.ci95_low.toFixed(0)}, {r.throughput_tps.ci95_high.toFixed(0)}]
                    </span>
                  </td>
                  <td>{r.e2e_p50_ms.mean.toFixed(1)}</td>
                  <td>{r.e2e_p95_ms.mean.toFixed(1)}</td>
                  <td>{r.e2e_p99_ms.mean.toFixed(1)}</td>
                  <td>{r.ttft_p95_ms.mean.toFixed(1)}</td>
                  <td>{r.kv_cache_hit_rate_pct.toFixed(1)}%</td>
                  <td>{r.mean_gpu_util_pct.toFixed(1)}%</td>
                  <td>
                    <span className={`badge ${r.sla_compliant ? "badge-pass" : "badge-fail"}`}>
                      {r.sla_compliant ? "PASS" : "FAIL"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="grid-2">
        {selected && <BottleneckPanel selected={selected} />}
        <ParetoChart results={report.results} p99Target={report.sla_targets.max_p99_latency_ms} />
      </section>

      <section className="grid-2">
        <OptimizationReview proposals={report.proposals} onReview={handleReview} />

        <div className="card">
          <h2>Adaptive Scheduler Decision Timeline</h2>
          {aero?.decisions && aero.decisions.length > 0 ? (
            aero.decisions.map((d, i) => (
              <div key={i} className="timeline-item">
                <div style={{ fontSize: "0.85rem", fontWeight: 600 }}>
                  Epoch {d.epoch} &middot; {d.observed_bottleneck} &rarr; B={d.batch_size},{" "}
                  {d.placement}, {d.memory_policy}
                </div>
                <div className="muted" style={{ fontSize: "0.82rem" }}>
                  {d.reason}
                </div>
              </div>
            ))
          ) : (
            <p className="muted">No dynamic policy transitions recorded for this run.</p>
          )}
        </div>
      </section>
    </div>
  );
}

export default App;
