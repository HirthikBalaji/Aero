import { PolicyTrialAggregate } from "../types";

export function BottleneckPanel({
  selected,
}: {
  selected: PolicyTrialAggregate;
}) {
  const shares = selected.diagnosis.stage_shares_pct;
  const segments = [
    { label: "Queue Wait", pct: shares.queue_wait, color: "#fbbf24" },
    { label: "H2D Transfer", pct: shares.h2d_transfer, color: "#f97316" },
    { label: "Prefill Compute", pct: shares.prefill_compute, color: "#38bdf8" },
    { label: "Decode Compute", pct: shares.decode_compute, color: "#818cf8" },
    { label: "D2H Transfer", pct: shares.d2h_transfer, color: "#ec4899" },
    { label: "Sync Overhead", pct: shares.sync_overhead, color: "#94a3b8" },
  ];

  return (
    <div className="card">
      <h2>
        Bottleneck Attribution — <code>{selected.policy.name}</code>
      </h2>
      <div style={{ display: "flex", gap: 10, alignItems: "center", marginBottom: 8 }}>
        <span className={`badge ${selected.sla_compliant ? "badge-pass" : "badge-fail"}`}>
          {selected.diagnosis.primary_bottleneck}
        </span>
        <span className="muted" style={{ fontSize: "0.84rem" }}>
          Confidence: {(selected.diagnosis.confidence * 100).toFixed(0)}% | AI:{" "}
          {selected.diagnosis.arithmetic_intensity.toFixed(2)} vs Ridge:{" "}
          {selected.diagnosis.ridge_point.toFixed(2)} FLOP/B
        </span>
      </div>
      <p style={{ margin: "6px 0 12px", fontSize: "0.9rem" }}>{selected.diagnosis.summary}</p>

      <div className="stage-bar" title="Execution Stage Time Breakdown">
        {segments.map((s) =>
          s.pct > 0.3 ? (
            <div
              key={s.label}
              style={{ width: `${s.pct}%`, background: s.color }}
              title={`${s.label}: ${s.pct.toFixed(1)}%`}
            />
          ) : null
        )}
      </div>

      <div className="legend">
        {segments.map((s) => (
          <span key={s.label} className="legend-item">
            <span className="dot" style={{ background: s.color }} />
            {s.label}: {s.pct.toFixed(1)}%
          </span>
        ))}
      </div>
    </div>
  );
}
