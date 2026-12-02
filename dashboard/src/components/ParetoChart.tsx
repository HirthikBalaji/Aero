import { PolicyTrialAggregate } from "../types";

export function ParetoChart({
  results,
  p99Target,
}: {
  results: PolicyTrialAggregate[];
  p99Target: number;
}) {
  const width = 520;
  const height = 240;
  const pad = { top: 20, right: 24, bottom: 38, left: 54 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const maxLat = Math.max(p99Target * 1.15, ...results.map((r) => r.e2e_p99_ms.mean * 1.1), 100);
  const maxTps = Math.max(...results.map((r) => r.throughput_tps.mean * 1.15), 100);

  const sx = (lat: number) => pad.left + (lat / maxLat) * innerW;
  const sy = (tps: number) => pad.top + innerH - (tps / maxTps) * innerH;
  const slaX = sx(p99Target);

  return (
    <div className="card">
      <h2>Throughput vs p99 Latency Frontier</h2>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: "100%", height: "auto" }}>
        <rect
          x={pad.left}
          y={pad.top}
          width={Math.max(0, slaX - pad.left)}
          height={innerH}
          fill="rgba(52, 211, 153, 0.06)"
        />
        <line
          x1={slaX}
          y1={pad.top}
          x2={slaX}
          y2={pad.top + innerH}
          stroke="#fbbf24"
          strokeDasharray="5 4"
          strokeWidth={1.5}
        />
        <text x={slaX + 4} y={pad.top + 12} fill="#fbbf24" fontSize="10">
          p99 SLA ({p99Target}ms)
        </text>

        <line
          x1={pad.left}
          y1={pad.top + innerH}
          x2={pad.left + innerW}
          y2={pad.top + innerH}
          stroke="#334155"
        />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + innerH} stroke="#334155" />

        {results.map((r) => {
          const cx = sx(r.e2e_p99_ms.mean);
          const cy = sy(r.throughput_tps.mean);
          const fill = r.policy.mode === "aero_adaptive" ? "#38bdf8" : r.sla_compliant ? "#34d399" : "#f87171";
          return (
            <g key={r.policy.name}>
              <circle cx={cx} cy={cy} r={7} fill={fill} stroke="#0b0f17" strokeWidth={2} />
              <text x={cx + 9} y={cy + 3} fill="#e6ecf8" fontSize="11">
                {r.policy.name}
              </text>
            </g>
          );
        })}

        <text x={pad.left + innerW / 2} y={height - 8} textAnchor="middle" fill="#8ea0c0" fontSize="11">
          p99 Latency (ms) — lower is better
        </text>
        <text
          x={14}
          y={pad.top + innerH / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${pad.top + innerH / 2})`}
          fill="#8ea0c0"
          fontSize="11"
        >
          Throughput (tok/s)
        </text>
      </svg>
    </div>
  );
}
