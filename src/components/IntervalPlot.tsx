import React from "react";
import { niceTicks } from "@/lib/multivariate";
import { formatNumber as fmt } from "@/components/StatsTable";

export interface Interval {
  lo: number;
  hi: number;
  center: number;
  covers: boolean;
}

interface IntervalPlotProps {
  intervals: Interval[]; // oldest first; the newest is drawn at the top
  truth: number;
  domain: [number, number];
  coverColor: string;
  missColor: string;
  truthColor: string;
  rows: number; // rows reserved, so the plot doesn't grow while it fills
}

const WIDTH = 600;
const ROW = 6;
const PAD = { top: 8, right: 12, bottom: 40, left: 12 };

// One horizontal bar per confidence interval, with a vertical line at the true value
const IntervalPlot: React.FC<IntervalPlotProps> = ({ intervals, truth, domain, coverColor, missColor, truthColor, rows }) => {
  const height = PAD.top + rows * ROW + PAD.bottom;
  const plotW = WIDTH - PAD.left - PAD.right;
  const [d0, d1] = domain;
  const x = (v: number) => PAD.left + ((Math.min(Math.max(v, d0), d1) - d0) / (d1 - d0)) * plotW;
  const axisY = PAD.top + rows * ROW + 4;

  return (
    <svg viewBox={`0 0 ${WIDTH} ${height}`} className="w-full" role="img" aria-label="Confidence intervals from recent samples">
      {intervals.map((iv, i) => {
        const y = PAD.top + (rows - intervals.length + i) * ROW + ROW / 2;
        const color = iv.covers ? coverColor : missColor;
        return (
          <g key={i}>
            <line x1={x(iv.lo)} x2={x(iv.hi)} y1={y} y2={y} stroke={color} strokeWidth={2} />
            <circle cx={x(iv.center)} cy={y} r={1.8} fill={color} />
          </g>
        );
      })}
      <line x1={x(truth)} x2={x(truth)} y1={PAD.top - 4} y2={axisY} stroke={truthColor} strokeWidth={1.5} strokeDasharray="5 4" />
      <line x1={PAD.left} x2={WIDTH - PAD.right} y1={axisY} y2={axisY} stroke="#94a3b8" />
      {niceTicks(d0, d1).map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={axisY} y2={axisY + 4} stroke="#94a3b8" />
          <text x={x(t)} y={axisY + 16} textAnchor="middle" fontSize={11} fill="#64748b">
            {fmt(t, 3)}
          </text>
        </g>
      ))}
      <text x={WIDTH / 2} y={axisY + 32} textAnchor="middle" fontSize={12} fill="#64748b">
        Value
      </text>
    </svg>
  );
};

export default IntervalPlot;
