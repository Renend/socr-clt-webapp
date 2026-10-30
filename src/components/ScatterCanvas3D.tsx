import React, { useEffect, useRef, useState } from "react";
import { niceTicks, type Vec } from "@/lib/multivariate";
import { fillLabel, type PointLayer, type CurveLayer } from "@/components/ScatterCanvas";

export interface Rotation {
  // Turn around the vertical (X₃) axis, and tilt toward looking from above, in radians
  yaw: number;
  pitch: number;
}

export const initialRotation: Rotation = { yaw: -0.6, pitch: 0.35 };

interface ScatterCanvas3DProps {
  layers: PointLayer[];
  curves?: CurveLayer[];
  domains: [number, number][];
  labels: string[];
  // Controlled, so several plots can share one view
  rotation: Rotation;
  onRotate: (rotation: Rotation) => void;
  height?: number;
  // Use the same scale on all three axes so shapes aren't distorted
  equalAspect?: boolean;
}

const formatTick = (t: number) => Number(t.toPrecision(3)).toString();
const DRAG_SPEED = 0.01;
// Points this far outside the box (in box half-widths) aren't drawn
const CLIP = 1.05;
// Tick labels this close to a box corner (in box half-widths) are skipped, so the three axes don't collide there
const CORNER_GAP = 0.2;
// Minimum on-screen length of an axis edge for it to get tick labels, and spacing between labels, in px
const MIN_TICK_EDGE = 90;
const MIN_TICK_GAP = 26;

// The 12 edges of the cube [-1, 1]³, as pairs of corner indices (bit i of the index = coordinate i is +1)
const CUBE_EDGES: [number, number][] = [];
for (let a = 0; a < 8; a++) for (let i = 0; i < 3; i++) if (!(a & (1 << i))) CUBE_EDGES.push([a, a | (1 << i)]);
const corner = (a: number): Vec => [0, 1, 2].map((i) => (a & (1 << i) ? 1 : -1));

// Canvas 3D scatter in an orthographic box; drag to rotate
const ScatterCanvas3D: React.FC<ScatterCanvas3DProps> = ({
  layers,
  curves = [],
  domains,
  labels,
  rotation,
  onRotate,
  height = 380,
  equalAspect = false,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const dragRef = useRef<{ x: number; y: number; start: Rotation } | null>(null);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver((entries) => setWidth(entries[0].contentRect.width));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // Redraw on every render; callers mutate point arrays in place and re-render to refresh
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width === 0) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    // Data → box coordinates in [-1, 1]³
    const centers = domains.map(([lo, hi]) => (lo + hi) / 2);
    let halves = domains.map(([lo, hi]) => (hi - lo) / 2);
    if (equalAspect) halves = halves.map(() => Math.max(...halves));
    const toBox = (p: Vec) => p.map((v, i) => (v - centers[i]) / halves[i]);

    // Box → screen: turn by yaw around the vertical axis, then tilt by pitch
    const cy = Math.cos(rotation.yaw), sy = Math.sin(rotation.yaw);
    const cp = Math.cos(rotation.pitch), sp = Math.sin(rotation.pitch);
    // The box's corners reach at most √3 from the centre; in practice ~1.6 leaves room for labels
    const scale = Math.min(width, height) / 2 / 1.6;
    const ox = width / 2, oy = height / 2;
    const project = (b: Vec): [number, number] => {
      const x = b[0] * cy - b[1] * sy;
      const depth = b[0] * sy + b[1] * cy;
      const up = b[2] * cp + depth * sp;
      return [ox + scale * x, oy - scale * up];
    };

    // Box edges
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    for (const [a, b] of CUBE_EDGES) {
      const [x1, y1] = project(corner(a));
      const [x2, y2] = project(corner(b));
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }

    // Axis ticks and titles along the three edges that meet at the corner (−1, −1, −1).
    // Titles go first; a tick label is skipped if it would land on any label already drawn.
    const along = (i: number, t: number): Vec => [0, 1, 2].map((k) => (k === i ? t : -1));
    const [cx0, cy0] = project([0, 0, 0]);
    // Push labels away from the box centre on screen
    const offset = ([x, y]: [number, number], by: number): [number, number] => {
      const dx = x - cx0, dy = y - cy0;
      const len = Math.hypot(dx, dy) || 1;
      return [x + (dx / len) * by, y + (dy / len) * by];
    };
    const placed: [number, number][] = [];
    const isFree = ([x, y]: [number, number]) => placed.every(([px, py]) => Math.hypot(x - px, y - py) >= MIN_TICK_GAP);

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#334155";
    ctx.font = "13px system-ui, sans-serif";
    for (let i = 0; i < 3; i++) {
      const pos = offset(project(along(i, 0)), 36);
      fillLabel(ctx, labels[i], ...pos);
      placed.push(pos);
    }

    ctx.fillStyle = "#64748b";
    ctx.font = "11px system-ui, sans-serif";
    for (let i = 0; i < 3; i++) {
      // An axis pointing at the viewer is too short on screen for readable ticks
      const [ex1, ey1] = project(along(i, -1));
      const [ex2, ey2] = project(along(i, 1));
      if (Math.hypot(ex2 - ex1, ey2 - ey1) < MIN_TICK_EDGE) continue;
      for (const t of niceTicks(domains[i][0], domains[i][1], 4)) {
        const b = (t - centers[i]) / halves[i];
        if (Math.abs(b) > 1 - CORNER_GAP) continue;
        const pos = offset(project(along(i, b)), 16);
        if (!isFree(pos)) continue;
        ctx.fillText(formatTick(t), ...pos);
        placed.push(pos);
      }
    }

    for (const layer of layers) {
      ctx.fillStyle = layer.color;
      for (const p of layer.points) {
        const b = toBox(p);
        if (b.some((v) => Math.abs(v) > CLIP)) continue;
        const [x, y] = project(b);
        ctx.beginPath();
        ctx.arc(x, y, layer.radius, 0, 2 * Math.PI);
        ctx.fill();
      }
    }

    for (const curve of curves) {
      if (curve.points.length < 2) continue;
      ctx.strokeStyle = curve.color;
      ctx.lineWidth = curve.width ?? 1.5;
      ctx.setLineDash(curve.dashed ? [6, 4] : []);
      ctx.beginPath();
      curve.points.forEach((p, i) => {
        const [x, y] = project(toBox(p));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }
    ctx.setLineDash([]);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "12px system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.fillText("Drag to rotate", width - 6, 6);
  });

  const onPointerDown = (e: React.PointerEvent) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = { x: e.clientX, y: e.clientY, start: rotation };
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const drag = dragRef.current;
    if (!drag) return;
    const limit = Math.PI / 2;
    onRotate({
      yaw: drag.start.yaw + (e.clientX - drag.x) * DRAG_SPEED,
      pitch: Math.max(-limit, Math.min(limit, drag.start.pitch + (e.clientY - drag.y) * DRAG_SPEED)),
    });
  };
  const onPointerUp = () => {
    dragRef.current = null;
  };

  return (
    <div ref={containerRef} className="w-full">
      <canvas
        ref={canvasRef}
        style={{ width: "100%", height, touchAction: "none", cursor: "grab" }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
      />
    </div>
  );
};

export default ScatterCanvas3D;
