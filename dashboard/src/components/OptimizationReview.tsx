import { OptimizationProposal } from "../types";

export function OptimizationReview({
  proposals,
  onReview,
}: {
  proposals: OptimizationProposal[];
  onReview: (id: string, action: "accept" | "reject") => void;
}) {
  return (
    <div className="card">
      <h2>Optimization Proposals (Explicit Accept / Reject)</h2>
      <p className="muted" style={{ fontSize: "0.85rem", marginTop: 0 }}>
        AERO never blindly modifies your application. Review measured improvements and accept or reject each policy.
      </p>
      {proposals.length === 0 ? (
        <p className="muted">No candidate policy outperformed the baseline under current SLA constraints.</p>
      ) : (
        proposals.map((p) => (
          <div key={p.id} className="proposal-item">
            <div style={{ display: "flex", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
              <div>
                <strong>{p.title}</strong>
                <div className="muted" style={{ fontSize: "0.84rem", marginTop: 4 }}>
                  {p.rationale}
                </div>
              </div>
              <span
                className={`badge ${
                  p.status === "accepted"
                    ? "badge-pass"
                    : p.status === "rejected"
                    ? "badge-fail"
                    : "badge-info"
                }`}
              >
                {p.status}
              </span>
            </div>

            <div style={{ display: "flex", gap: 16, flexWrap: "wrap", marginTop: 10, fontSize: "0.84rem" }}>
              <span>Throughput: <strong>{p.throughput_delta_pct >= 0 ? "+" : ""}{p.throughput_delta_pct.toFixed(1)}%</strong></span>
              <span>p95 Latency: <strong>{p.p95_latency_delta_pct >= 0 ? "+" : ""}{p.p95_latency_delta_pct.toFixed(1)}%</strong></span>
              <span>p99 Latency: <strong>{p.p99_latency_delta_pct >= 0 ? "+" : ""}{p.p99_latency_delta_pct.toFixed(1)}%</strong></span>
              <span>TTFT: <strong>{p.ttft_delta_pct >= 0 ? "+" : ""}{p.ttft_delta_pct.toFixed(1)}%</strong></span>
            </div>

            <div style={{ display: "flex", gap: 10, marginTop: 12 }}>
              <button className="btn btn-accept" onClick={() => onReview(p.id, "accept")}>
                Accept Policy
              </button>
              <button className="btn btn-reject" onClick={() => onReview(p.id, "reject")}>
                Reject
              </button>
            </div>
          </div>
        ))
      )}
    </div>
  );
}
