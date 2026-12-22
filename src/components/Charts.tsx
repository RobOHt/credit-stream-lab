import React, { useEffect, useRef } from 'react';
import type { AxonEdge } from '../engine/networkIdbd';

export interface SeriesSpec {
  label: string;
  color: string;
  values: number[];
  dashed?: boolean;
  strokeWidth?: number;
}

interface LineChartProps {
  title?: string;
  series: SeriesSpec[];
  xLabels?: number[];
  yLabel?: string;
  yMin?: number;
  yMax?: number;
  height?: number;
  referenceLine?: number;
  logScale?: boolean;
}

export const LineChart: React.FC<LineChartProps> = ({
  series,
  xLabels,
  yLabel,
  yMin,
  yMax,
  height = 210,
  referenceLine,
  logScale = false,
}) => {
  const width = 560;
  const padL = 52;
  const padR = 14;
  const padT = 14;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const transform = (v: number) => (logScale ? Math.log10(Math.max(v, 1e-7)) : v);

  let minV = yMin !== undefined ? transform(yMin) : Infinity;
  let maxV = yMax !== undefined ? transform(yMax) : -Infinity;
  let maxLen = 0;

  for (const s of series) {
    if (s.values.length > maxLen) maxLen = s.values.length;
    if (yMin === undefined || yMax === undefined) {
      for (const raw of s.values) {
        if (!Number.isFinite(raw)) continue;
        const v = transform(raw);
        if (yMin === undefined && v < minV) minV = v;
        if (yMax === undefined && v > maxV) maxV = v;
      }
    }
  }

  if (referenceLine !== undefined) {
    const rv = transform(referenceLine);
    if (yMin === undefined && rv < minV) minV = rv;
    if (yMax === undefined && rv > maxV) maxV = rv;
  }

  if (!Number.isFinite(minV) || !Number.isFinite(maxV)) {
    minV = 0;
    maxV = 1;
  }
  if (Math.abs(maxV - minV) < 1e-6) {
    minV -= 0.5;
    maxV += 0.5;
  } else if (yMin === undefined && yMax === undefined) {
    const pad = (maxV - minV) * 0.08;
    minV -= pad;
    maxV += pad;
  }

  const xPos = (idx: number, len: number) =>
    len <= 1 ? padL : padL + (idx / (len - 1)) * plotW;
  const yPos = (raw: number) => {
    const v = transform(raw);
    const norm = (v - minV) / (maxV - minV);
    return padT + plotH * (1 - Math.max(0, Math.min(1, norm)));
  };

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((frac) => {
    const tv = minV + frac * (maxV - minV);
    const real = logScale ? Math.pow(10, tv) : tv;
    return {
      y: padT + plotH * (1 - frac),
      label: logScale ? real.toExponential(0) : Math.abs(real) >= 100 ? real.toFixed(0) : real.toFixed(2),
    };
  });

  const xStart = xLabels && xLabels.length > 0 ? xLabels[0] : 0;
  const xEnd = xLabels && xLabels.length > 0 ? xLabels[xLabels.length - 1] : Math.max(0, maxLen - 1);
  const xMid = Math.round((xStart + xEnd) / 2);

  return (
    <div>
      <div className="legend-row">
        {series.map((s) => (
          <span key={s.label} className="legend-item">
            <span className="legend-dot" style={{ backgroundColor: s.color }} />
            <span>{s.label}</span>
          </span>
        ))}
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: '100%', height: 'auto', display: 'block', background: '#faf6ee', borderRadius: 8, border: '1px solid rgba(49,41,27,0.1)' }}
        role="img"
        aria-label={yLabel ?? 'Line chart'}
      >
        {yTicks.map((t, idx) => (
          <g key={idx}>
            <line x1={padL} y1={t.y} x2={width - padR} y2={t.y} stroke="rgba(49,41,27,0.09)" strokeDasharray="3 4" />
            <text x={padL - 7} y={t.y + 3.5} textAnchor="end" fontSize="10" fill="rgba(49,41,27,0.62)" fontFamily="IBM Plex Mono, monospace">
              {t.label}
            </text>
          </g>
        ))}

        {referenceLine !== undefined && (
          <line
            x1={padL}
            y1={yPos(referenceLine)}
            x2={width - padR}
            y2={yPos(referenceLine)}
            stroke="rgba(49,41,27,0.3)"
            strokeDasharray="4 3"
          />
        )}

        {series.map((s) => {
          if (s.values.length === 0) return null;
          const d = s.values
            .map((v, i) => `${i === 0 ? 'M' : 'L'}${xPos(i, s.values.length).toFixed(1)},${yPos(v).toFixed(1)}`)
            .join(' ');
          return (
            <path
              key={s.label}
              d={d}
              fill="none"
              stroke={s.color}
              strokeWidth={s.strokeWidth ?? 1.9}
              strokeDasharray={s.dashed ? '4 3' : undefined}
              strokeLinejoin="round"
            />
          );
        })}

        <line x1={padL} y1={padT + plotH} x2={width - padR} y2={padT + plotH} stroke="rgba(49,41,27,0.22)" />
        <text x={padL} y={height - 7} textAnchor="start" fontSize="10" fill="rgba(49,41,27,0.58)" fontFamily="IBM Plex Mono, monospace">
          t={xStart.toLocaleString()}
        </text>
        <text x={padL + plotW / 2} y={height - 7} textAnchor="middle" fontSize="10" fill="rgba(49,41,27,0.58)" fontFamily="IBM Plex Mono, monospace">
          t={xMid.toLocaleString()}
        </text>
        <text x={width - padR} y={height - 7} textAnchor="end" fontSize="10" fill="rgba(49,41,27,0.58)" fontFamily="IBM Plex Mono, monospace">
          t={xEnd.toLocaleString()}
        </text>
      </svg>
    </div>
  );
};

interface AxonCanvasProps {
  title: string;
  caption: string;
  gridSize: number;
  patchRow: number;
  patchCol: number;
  patchSize: number;
  hiddenUnits: number;
  edges: AxonEdge[];
  w2: Float32Array;
  accentColor: string;
  yawDeg: number;
}

/**
 * 3D isometric axon connection canvas inspired directly by Oak Lab's
 * July 13, 2026 Figs. 7 & 8 (input retina -> ReLU hidden sheet -> output unit).
 * Renders every sampled connection with |w| > 0.0002 in real time.
 */
export const Axon3DCanvas: React.FC<AxonCanvasProps> = ({
  title,
  caption,
  gridSize,
  patchRow,
  patchCol,
  patchSize,
  hiddenUnits,
  edges,
  w2,
  accentColor,
  yawDeg,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#faf6ee';
    ctx.fillRect(0, 0, W, H);

    const yaw = (yawDeg * Math.PI) / 180;
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const pitch = 0.44;
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);

    const project = (x: number, y: number, z: number): [number, number] => {
      // x, z in [-1, 1], y vertical [0..1.5]
      const rx = x * cosY - z * sinY;
      const rz = x * sinY + z * cosY;
      const ry = y * cosP - rz * sinP;
      const scale = 152;
      return [W * 0.5 + rx * scale, H * 0.78 - ry * scale];
    };

    const drawQuad = (
      x0: number,
      z0: number,
      x1: number,
      z1: number,
      y: number,
      fill: string,
      stroke: string
    ) => {
      const p0 = project(x0, y, z0);
      const p1 = project(x1, y, z0);
      const p2 = project(x1, y, z1);
      const p3 = project(x0, y, z1);
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.lineTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.lineTo(p3[0], p3[1]);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.stroke();
    };

    // 1. Base input retina plane (y = 0)
    drawQuad(-1, -1, 1, 1, 0, '#7e8f7b', '#4d5d4b');

    // Highlight active digit patch region on input plane (exact Oak Lab style)
    const px0 = -1 + (patchCol / gridSize) * 2;
    const px1 = -1 + ((patchCol + patchSize) / gridSize) * 2;
    const pz0 = -1 + (patchRow / gridSize) * 2;
    const pz1 = -1 + ((patchRow + patchSize) / gridSize) * 2;
    drawQuad(px0, pz0, px1, pz1, 0.006, '#3c4338', '#1f261d');

    // Hidden grid coordinates helper (arrange hiddenUnits on a 16x12 sheet at y = 0.68)
    const hCols = 16;
    const hRows = Math.ceil(hiddenUnits / hCols);
    const hiddenCoord = (idx: number): [number, number] => {
      const hr = Math.floor(idx / hCols);
      const hc = idx % hCols;
      const hx = -0.82 + (hc / Math.max(1, hCols - 1)) * 1.64;
      const hz = -0.82 + (hr / Math.max(1, hRows - 1)) * 1.64;
      return [hx, hz];
    };

    // 2. Input -> Hidden strong edges (|w| > 0.0002)
    const activeHiddenSet = new Set<number>();
    ctx.lineWidth = 0.65;
    for (const e of edges) {
      const ix = -1 + ((e.inCol + 0.5) / gridSize) * 2;
      const iz = -1 + ((e.inRow + 0.5) / gridSize) * 2;
      const [hx, hz] = hiddenCoord(e.hiddenIdx);
      const p0 = project(ix, 0.01, iz);
      const p1 = project(hx, 0.68, hz);
      ctx.strokeStyle = e.inPatch ? 'rgba(25, 108, 61, 0.48)' : 'rgba(130, 118, 100, 0.34)';
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.lineTo(p1[0], p1[1]);
      ctx.stroke();
      activeHiddenSet.add(e.hiddenIdx);
    }

    // 3. Hidden ReLU nodes (only nodes with incoming strong edges)
    const outPt = project(0, 1.38, 0);
    for (const h of activeHiddenSet) {
      const [hx, hz] = hiddenCoord(h);
      const hp = project(hx, 0.68, hz);
      // Hidden -> Output connection
      const wOut = Math.abs(w2[h] ?? 0);
      if (wOut > 0.0005) {
        ctx.strokeStyle = 'rgba(110, 96, 78, 0.34)';
        ctx.lineWidth = Math.min(1.6, 0.45 + wOut * 1.8);
        ctx.beginPath();
        ctx.moveTo(hp[0], hp[1]);
        ctx.lineTo(outPt[0], outPt[1]);
        ctx.stroke();
      }
      ctx.fillStyle = accentColor;
      ctx.beginPath();
      ctx.arc(hp[0], hp[1], 3.1, 0, Math.PI * 2);
      ctx.fill();
    }

    // 4. Output node at top
    ctx.fillStyle = '#196c3d';
    ctx.beginPath();
    ctx.arc(outPt[0], outPt[1], 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#fcf9f4';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Subtle annotations matching Oak Lab's figures
    ctx.fillStyle = 'rgba(49, 41, 27, 0.72)';
    ctx.font = '11px Inter, sans-serif';
    ctx.fillText('Output', outPt[0] + 10, outPt[1] + 4);
    const labelRetina = project(1.02, 0, 0.8);
    ctx.fillText('32×32 Input', Math.min(W - 72, labelRetina[0] + 4), labelRetina[1]);
    ctx.fillStyle = 'rgba(49, 41, 27, 0.56)';
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillText(`rendered edges (|w|>2e-4): ${edges.length}`, 12, H - 10);
  }, [edges, gridSize, hiddenUnits, patchCol, patchRow, patchSize, w2, accentColor, yawDeg]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 8 }}>
        <strong style={{ fontSize: '0.88rem', fontFamily: 'var(--font-serif)', whiteSpace: 'nowrap' }}>{title}</strong>
        <span className="kpi-sub" style={{ whiteSpace: 'nowrap' }}>{edges.length} sampled edges</span>
      </div>
      <canvas ref={canvasRef} width={440} height={275} className="canvas-frame" />
      <span style={{ fontSize: '0.78rem', color: 'var(--ink-soft)', textAlign: 'center' }}>{caption}</span>
    </div>
  );
};
