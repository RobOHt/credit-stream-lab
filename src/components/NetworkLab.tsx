import React, { useEffect, useRef, useState } from 'react';
import { Compass, Pause, Play, RotateCcw, Zap } from 'lucide-react';
import {
  DEFAULT_NETWORK_CONFIG,
  NetworkIdbdEngine,
  type NetworkSnapshot,
  type PatchLocation,
} from '../engine/networkIdbd';
import { Axon3DCanvas, LineChart } from './Charts';

interface HeatmapCanvasProps {
  title: string;
  subtitle: string;
  gridSize: number;
  patchRow: number;
  patchCol: number;
  patchSize: number;
  values: Float32Array | Uint8Array;
  colorMode: 'binary' | 'orange' | 'green' | 'blue';
  maxValue?: number;
  onSelectPixel: (r: number, c: number) => void;
  selectedPixel: { r: number; c: number } | null;
}

const HeatmapCanvas: React.FC<HeatmapCanvasProps> = ({
  title,
  subtitle,
  gridSize,
  patchRow,
  patchCol,
  patchSize,
  values,
  colorMode,
  maxValue,
  onSelectPixel,
  selectedPixel,
}) => {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const scale = 6;
    const size = gridSize * scale;
    if (canvas.width !== size) {
      canvas.width = size;
      canvas.height = size;
    }

    let vmax = maxValue ?? 1;
    if (maxValue === undefined) {
      vmax = 1e-6;
      for (let i = 0; i < values.length; i++) {
        if (values[i] > vmax) vmax = values[i];
      }
    }

    ctx.fillStyle = '#fcf9f4';
    ctx.fillRect(0, 0, size, size);

    for (let r = 0; r < gridSize; r++) {
      for (let c = 0; c < gridSize; c++) {
        const raw = values[r * gridSize + c];
        const norm = Math.min(1, raw / Math.max(vmax, 1e-9));
        if (norm <= 0.005) continue;
        if (colorMode === 'binary') {
          ctx.fillStyle = '#f1582b';
        } else if (colorMode === 'orange') {
          ctx.fillStyle = `rgba(241, 88, 43, ${0.12 + 0.88 * Math.sqrt(norm)})`;
        } else if (colorMode === 'green') {
          ctx.fillStyle = `rgba(25, 108, 61, ${0.12 + 0.88 * Math.sqrt(norm)})`;
        } else {
          ctx.fillStyle = `rgba(39, 93, 122, ${0.12 + 0.88 * Math.sqrt(norm)})`;
        }
        ctx.fillRect(c * scale, r * scale, scale, scale);
      }
    }

    // Subtle dashed outline around true active digit patch
    ctx.strokeStyle = 'rgba(49, 41, 27, 0.55)';
    ctx.lineWidth = 1.25;
    ctx.setLineDash([3, 3]);
    ctx.strokeRect(patchCol * scale + 0.5, patchRow * scale + 0.5, patchSize * scale - 1, patchSize * scale - 1);
    ctx.setLineDash([]);

    if (selectedPixel) {
      ctx.strokeStyle = '#31291b';
      ctx.lineWidth = 1.8;
      ctx.strokeRect(selectedPixel.c * scale, selectedPixel.r * scale, scale, scale);
    }
  }, [values, gridSize, patchRow, patchCol, patchSize, colorMode, maxValue, selectedPixel]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const c = Math.max(0, Math.min(gridSize - 1, Math.floor((x / rect.width) * gridSize)));
    const r = Math.max(0, Math.min(gridSize - 1, Math.floor((y / rect.height) * gridSize)));
    onSelectPixel(r, c);
  };

  return (
    <div className="pixel-grid-wrap">
      <div style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--ink)' }}>{title}</div>
      <canvas ref={ref} className="pixel-canvas" onClick={handleClick} title="Click any pixel to inspect credit" />
      <div style={{ fontSize: '0.74rem', color: 'var(--ink-soft)', textAlign: 'center' }}>{subtitle}</div>
    </div>
  );
};

export const NetworkLab: React.FC = () => {
  const engineRef = useRef<NetworkIdbdEngine | null>(null);
  if (!engineRef.current) {
    const eng = new NetworkIdbdEngine(DEFAULT_NETWORK_CONFIG);
    // Warm up cleanly so visitors immediately see non-trivial separation while continuing live
    for (let i = 0; i < 12; i++) eng.stepMany(350, true);
    engineRef.current = eng;
  }

  const [snap, setSnap] = useState<NetworkSnapshot>(() => engineRef.current!.getSnapshot());
  const [running, setRunning] = useState(true);
  const [stepsPerFrame, setStepsPerFrame] = useState(140);
  const [noiseVariance, setNoiseVariance] = useState(DEFAULT_NETWORK_CONFIG.noiseVariance);
  const [continualBackprop, setContinualBackprop] = useState(false);
  const [yawDeg, setYawDeg] = useState(32);
  const [selectedPixel, setSelectedPixel] = useState<{ r: number; c: number }>({ r: 15, c: 15 });

  useEffect(() => {
    if (!running) return;
    let raf = 0;
    const tick = () => {
      const eng = engineRef.current!;
      eng.config.noiseVariance = noiseVariance;
      eng.config.continualBackprop = continualBackprop;
      eng.stepMany(stepsPerFrame, true);
      setSnap(eng.getSnapshot());
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [running, stepsPerFrame, noiseVariance, continualBackprop]);

  const handleReset = () => {
    const eng = new NetworkIdbdEngine({
      ...DEFAULT_NETWORK_CONFIG,
      noiseVariance,
      continualBackprop,
    });
    eng.stepMany(500, true);
    engineRef.current = eng;
    setSnap(eng.getSnapshot());
  };

  const handleBurst = (n: number) => {
    const eng = engineRef.current!;
    eng.config.noiseVariance = noiseVariance;
    eng.config.continualBackprop = continualBackprop;
    const chunks = 10;
    const perChunk = Math.max(1, Math.floor(n / chunks));
    for (let i = 0; i < chunks; i++) {
      eng.stepMany(perChunk, true);
    }
    setSnap(eng.getSnapshot());
  };

  const handleRelocate = (loc: PatchLocation) => {
    engineRef.current!.setPatchLocation(loc, true);
    setSnap(engineRef.current!.getSnapshot());
  };

  const m = snap.metrics;
  const xSteps = snap.history.map((h) => h.step);
  const selIdx = selectedPixel.r * snap.gridSize + selectedPixel.c;
  const selInPatch =
    selectedPixel.r >= snap.patchRow &&
    selectedPixel.r < snap.patchRow + snap.patchSize &&
    selectedPixel.c >= snap.patchCol &&
    selectedPixel.c < snap.patchCol + snap.patchSize;

  return (
    <div className="stack">
      <div className="grid-4">
        <div className="kpi-tile">
          <div className="kpi-label">Patch / Border Credit Ratio</div>
          <div className="kpi-value" style={{ color: 'var(--green)' }}>
            {m.ratioIdbd.toFixed(1)}×{' '}
            <span style={{ fontSize: '0.82rem', color: 'var(--orange)' }}>vs SGD {m.ratioSgd.toFixed(1)}×</span>
          </div>
          <div className="kpi-sub">
            Adam {m.ratioAdam.toFixed(1)}× · α ratio {m.alphaRatio.toFixed(1)}×
          </div>
        </div>

        <div className="kpi-tile">
          <div className="kpi-label">Blank-Step Hallucination RMS</div>
          <div className="kpi-value" style={{ color: 'var(--green)' }}>
            {m.blankRmsIdbd.toFixed(4)}
          </div>
          <div className="kpi-sub">
            SGD {m.blankRmsSgd.toFixed(4)} · Adam {m.blankRmsAdam.toFixed(4)} (ideal 0)
          </div>
        </div>

        <div className="kpi-tile">
          <div className="kpi-label">Digit Odd/Even Accuracy</div>
          <div className="kpi-value">
            {(m.accIdbd * 100).toFixed(1)}%
          </div>
          <div className="kpi-sub">
            SGD {(m.accSgd * 100).toFixed(1)}% · Adam {(m.accAdam * 100).toFixed(1)}%
          </div>
        </div>

        <div className="kpi-tile">
          <div className="kpi-label">Event-Driven Compute Savings</div>
          <div className="kpi-value" style={{ color: 'var(--blue)' }}>
            {m.speedupVsB1.toFixed(0)}×{' '}
            <span style={{ fontSize: '0.82rem', color: 'var(--ink-soft)' }}>vs dense b=1</span>
          </div>
          <div className="kpi-sub">
            {m.speedupVsReplayB32.toFixed(0)}× vs dense B=32 replay
          </div>
        </div>
      </div>

      <div className="grid-main">
        <aside className="card">
          <h2 className="card-title">
            <span>NoisyMNIST Controls</span>
            <span className="badge badge-green">t = {snap.step.toLocaleString()}</span>
          </h2>
          <p className="card-subtitle">
            Real batch-size-1 2-layer ReLU network ({snap.gridSize}×{snap.gridSize} retina → {snap.hiddenUnits} ReLU → 1 output) initialized in (−1e−4, +1e−4).
          </p>

          <div className="btn-row" style={{ marginBottom: 14 }}>
            <button
              type="button"
              className={`btn ${running ? 'btn-active' : 'btn-primary'}`}
              onClick={() => setRunning((r) => !r)}
              data-testid="net-play-toggle"
            >
              {running ? <Pause size={15} /> : <Play size={15} />}
              {running ? 'Pause' : 'Resume'}
            </button>
            <button type="button" className="btn" onClick={() => handleBurst(5000)} data-testid="net-burst">
              <Zap size={14} /> +5k steps
            </button>
            <button type="button" className="btn" onClick={handleReset} data-testid="net-reset">
              <RotateCcw size={14} /> Reset
            </button>
          </div>

          <div className="control-group">
            <label className="control-label" htmlFor="net-noise">
              <span>Target noise variance σ²</span>
              <span className="control-val">{noiseVariance.toFixed(1)}</span>
            </label>
            <input
              id="net-noise"
              type="range"
              min={0}
              max={10}
              step={0.5}
              value={noiseVariance}
              onChange={(e) => setNoiseVariance(Number(e.target.value))}
            />
          </div>

          <div className="control-group">
            <label className="control-label" htmlFor="net-speed">
              <span>Steps per frame</span>
              <span className="control-val">{stepsPerFrame}</span>
            </label>
            <input
              id="net-speed"
              type="range"
              min={20}
              max={300}
              step={20}
              value={stepsPerFrame}
              onChange={(e) => setStepsPerFrame(Number(e.target.value))}
            />
          </div>

          <div className="control-group">
            <label className="control-label" htmlFor="net-yaw">
              <span>3D axon camera yaw</span>
              <span className="control-val">{yawDeg}°</span>
            </label>
            <input
              id="net-yaw"
              type="range"
              min={-60}
              max={60}
              step={2}
              value={yawDeg}
              onChange={(e) => setYawDeg(Number(e.target.value))}
            />
          </div>

          <div style={{ borderTop: '1px solid var(--border)', paddingTop: 12, marginTop: 8 }}>
            <div style={{ fontSize: '0.8rem', fontWeight: 600, marginBottom: 8, color: 'var(--ink)' }}>
              Big World Spatial Shift (Relocate Digit Patch)
            </div>
            <div className="btn-row">
              {(['center', 'top-left', 'bottom-right'] as PatchLocation[]).map((loc) => (
                <button
                  key={loc}
                  type="button"
                  className={`btn ${snap.patchLocation === loc ? 'btn-active' : 'btn-accent'}`}
                  onClick={() => handleRelocate(loc)}
                  data-testid={`net-patch-${loc}`}
                >
                  <Compass size={13} /> {loc}
                </button>
              ))}
            </div>
            <p className="kpi-sub" style={{ marginTop: 8, lineHeight: 1.45 }}>
              Moves the 14×14 digit region mid-stream (shifts: {snap.shiftCount}). Watch NetworkIDBD redirect step sizes toward the new region.
            </p>
          </div>

          <div style={{ borderTop: '1px solid var(--border)', paddingTop: 12, marginTop: 12 }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.84rem', cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={continualBackprop}
                onChange={(e) => setContinualBackprop(e.target.checked)}
                data-testid="net-cbp-toggle"
              />
              <span>Continual Backprop (unit recycling)</span>
            </label>
            <div className="kpi-sub" style={{ marginTop: 4 }}>
              Active ReLU mean: {m.activeHiddenMeanIdbd.toFixed(1)}/{snap.hiddenUnits} · recycled units: {m.recycledUnits}
            </div>
          </div>

          <div className="callout" style={{ marginTop: 14 }}>
            <div style={{ fontWeight: 600, fontSize: '0.8rem', marginBottom: 4, color: 'var(--ink)' }}>
              Inspected pixel ({selectedPixel.r}, {selectedPixel.c}) · {selInPatch ? 'Inside digit patch' : 'Distractor border'}
            </div>
            <div className="kpi-sub">
              SGD |w|&gt;2e-4: {(snap.sgdFracMap[selIdx] * 100).toFixed(1)}%
              <br />
              NetworkIDBD |w|&gt;2e-4: {(snap.idbdFracMap[selIdx] * 100).toFixed(1)}%
              <br />
              NetworkIDBD mean α: {snap.idbdAlphaMap[selIdx].toExponential(2)}
            </div>
          </div>
        </aside>

        <div className="stack">
          <div className="card">
            <h3 className="card-title">
              <span>Live 3D Axon Credit Routing (Oak Lab Figs. 7 & 8)</span>
              <span className="badge badge-orange">threshold |w| &gt; 0.0002</span>
            </h3>
            <p className="card-subtitle">
              Every rendered axon connects an input pixel whose outgoing weight grew past 0.0002 (2× max init) to its ReLU hidden unit. Left: SGD routes noise across the entire retina. Right: NetworkIDBD concentrates credit over the true digit patch.
            </p>
            <div className="grid-2">
              <Axon3DCanvas
                title="Network learned by SGD"
                caption={`All input features receive credit (patch ${(m.patchFracSgd * 100).toFixed(1)}% vs border ${(m.borderFracSgd * 100).toFixed(1)}%)`}
                gridSize={snap.gridSize}
                patchRow={snap.patchRow}
                patchCol={snap.patchCol}
                patchSize={snap.patchSize}
                hiddenUnits={snap.hiddenUnits}
                edges={snap.sgdEdges}
                w2={snap.sgdW2}
                accentColor="#f1582b"
                yawDeg={yawDeg}
              />
              <Axon3DCanvas
                title="Network learned by NetworkIDBD"
                caption={`Only useful input features receive credit (patch ${(m.patchFracIdbd * 100).toFixed(1)}% vs border ${(m.borderFracIdbd * 100).toFixed(2)}%)`}
                gridSize={snap.gridSize}
                patchRow={snap.patchRow}
                patchCol={snap.patchCol}
                patchSize={snap.patchSize}
                hiddenUnits={snap.hiddenUnits}
                edges={snap.idbdEdges}
                w2={snap.idbdW2}
                accentColor="#196c3d"
                yawDeg={yawDeg}
              />
            </div>
          </div>

          <div className="card">
            <h3 className="card-title">
              <span>Retina Inspection (Click Any Pixel)</span>
              <span className="badge badge-blue">
                {snap.lastHasDigit ? `Digit ${snap.lastDigit} (true ${snap.lastTrueTarget > 0 ? '+1' : '−1'})` : 'Blank noise step (true 0)'} · y={snap.lastNoisyTarget.toFixed(2)}
              </span>
            </h3>
            <div className="grid-4">
              <HeatmapCanvas
                title="Latest Sensory Frame"
                subtitle="1% Bernoulli border + 10% digit"
                gridSize={snap.gridSize}
                patchRow={snap.patchRow}
                patchCol={snap.patchCol}
                patchSize={snap.patchSize}
                values={snap.lastInputGrid}
                colorMode="binary"
                maxValue={1}
                onSelectPixel={(r, c) => setSelectedPixel({ r, c })}
                selectedPixel={selectedPixel}
              />
              <HeatmapCanvas
                title="SGD |W1| > 0.0002"
                subtitle={`border ${(m.borderFracSgd * 100).toFixed(1)}% polluted`}
                gridSize={snap.gridSize}
                patchRow={snap.patchRow}
                patchCol={snap.patchCol}
                patchSize={snap.patchSize}
                values={snap.sgdFracMap}
                colorMode="orange"
                maxValue={1}
                onSelectPixel={(r, c) => setSelectedPixel({ r, c })}
                selectedPixel={selectedPixel}
              />
              <HeatmapCanvas
                title="NetworkIDBD |W1| > 0.0002"
                subtitle={`patch ${(m.patchFracIdbd * 100).toFixed(1)}% · border ${(m.borderFracIdbd * 100).toFixed(2)}%`}
                gridSize={snap.gridSize}
                patchRow={snap.patchRow}
                patchCol={snap.patchCol}
                patchSize={snap.patchSize}
                values={snap.idbdFracMap}
                colorMode="green"
                onSelectPixel={(r, c) => setSelectedPixel({ r, c })}
                selectedPixel={selectedPixel}
              />
              <HeatmapCanvas
                title="NetworkIDBD Step-Size α"
                subtitle={`patch/border ${m.alphaRatio.toFixed(1)}×`}
                gridSize={snap.gridSize}
                patchRow={snap.patchRow}
                patchCol={snap.patchCol}
                patchSize={snap.patchSize}
                values={snap.idbdAlphaMap}
                colorMode="blue"
                onSelectPixel={(r, c) => setSelectedPixel({ r, c })}
                selectedPixel={selectedPixel}
              />
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 className="card-title">Blank-Step Hallucination RMS</h3>
              <p className="card-subtitle">
                Prediction RMS on the 90% of frames containing ONLY random distractors (true target = 0). Adam and SGD hallucinate predictions from distractor noise.
              </p>
              <LineChart
                xLabels={xSteps}
                yLabel="Blank-step RMS"
                yMin={0}
                series={[
                  { label: 'SGD', color: '#f1582b', values: snap.history.map((h) => h.blankRmsSgd) },
                  { label: 'Adam', color: '#a86c16', values: snap.history.map((h) => h.blankRmsAdam) },
                  { label: 'NetworkIDBD', color: '#196c3d', values: snap.history.map((h) => h.blankRmsIdbd), strokeWidth: 2.3 },
                ]}
              />
            </div>

            <div className="card">
              <h3 className="card-title">Event-Driven Sparse Op Accounting</h3>
              <p className="card-subtitle">
                Exact cumulative floating-point weight ops counted live (Oak Lab Nov 2026: batch-size-1 + event-driven sparsity vs dense replay).
              </p>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Regime</th>
                      <th className="num">Cumulative Ops</th>
                      <th className="num">Relative</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>Dense Replay (B=32)</td>
                      <td className="num">{(m.denseReplayB32Ops / 1e9).toFixed(2)} G</td>
                      <td className="num">{m.speedupVsReplayB32.toFixed(0)}×</td>
                    </tr>
                    <tr>
                      <td>Dense Batch-Size 1</td>
                      <td className="num">{(m.denseB1Ops / 1e6).toFixed(1)} M</td>
                      <td className="num">{m.speedupVsB1.toFixed(1)}×</td>
                    </tr>
                    <tr>
                      <td style={{ color: 'var(--green)', fontWeight: 600 }}>Event-Driven NetworkIDBD</td>
                      <td className="num" style={{ color: 'var(--green)', fontWeight: 600 }}>
                        {(m.sparseEventIdbdOps / 1e6).toFixed(2)} M
                      </td>
                      <td className="num" style={{ color: 'var(--green)', fontWeight: 600 }}>1.0×</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
