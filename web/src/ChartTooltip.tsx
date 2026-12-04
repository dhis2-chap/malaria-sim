import { fmt } from "./spec";

interface Entry {
  name: string;
  value: number | number[] | null;
  color: string;
  dataKey: string;
}

/** Tooltip for Recharts line and area charts: the x label, then one row per series with its swatch. */
export function ChartTooltip({ active, payload, label, labelFormatter }: {
  active?: boolean; payload?: Entry[]; label?: string | number; labelFormatter?: (label: string | number) => string;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="tooltip">
      <div className="tooltip-title">{label !== undefined && labelFormatter ? labelFormatter(label) : label}</div>
      {payload
        .filter((p) => p.value !== null && p.value !== undefined)
        .map((p) => (
          <div key={p.dataKey} className="tooltip-row">
            <span className="swatch" style={{ background: p.color }} />
            <span>{p.name}</span>
            <b>{Array.isArray(p.value) ? `${fmt(p.value[0])} – ${fmt(p.value[1])}` : fmt(p.value)}</b>
          </div>
        ))}
    </div>
  );
}
