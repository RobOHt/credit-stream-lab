import React, { useEffect, useRef, useState } from 'react';
import { Pause, Play, RotateCcw, Shuffle, Zap } from 'lucide-react';
import {
  DEFAULT_LINEAR_CONFIG,
  LinearCreditEngine,
  type LinearNoiseMode,
  type LinearSnapshot,
} from '../engine/linearStream';
import { LineChart } from './Charts';

export const LinearLab: React.FC = () => {
  const engineRef = useRef<LinearCreditEngine | null>(null);
  if (!engineRef.current) {
    const eng = new LinearCreditEngine(DEFAULT_LINEAR_CONFIG);
    eng.stepMany(16000, 160);
    engineRef.current = eng;
  }

  const [snap, setSnap] = useState<LinearSnapshot>(() => engineRef.current!.getSnapshot());
  const [running, setRunning] = useState(true);
  const [stepsPerFrame, setStepsPerFrame] = useState(120);
  const [numFeatures, setNumFeatures] = useState(DEFAULT_LINEAR_CONFIG.numFeatures);
  const [noiseMode, setNoiseMode] = useState<LinearNoiseMode>(DEFAULT_LINEAR_CONFIG.noiseMode);
  const [noiseVariance, setNoiseVariance] = useState(DEFAULT_LINEAR_CONFIG.noiseVariance);
  const [idbdMetaLr, setIdbdMetaLr] = useState(DEFAULT_LINEAR_CONFIG.idbdMetaLr);

  useEffect(() => {
    if (!running) return;
    let raf = 0;
    const tick = () => {
      const eng = engineRef.current!;
      eng.config.noiseMode = noiseMode;
      eng.config.noiseVariance = noiseVariance;
      eng.config.idbdMetaLr = idbdMetaLr;
      eng.stepMany(stepsPerFrame, Math.max(10, Math.floor(stepsPerFrame / 2)));
      setSnap(eng.getSnapshot());
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [running, stepsPerFrame, noiseMode, noiseVariance, idbdMetaLr]);

  const handleReset = (overrideFeatures?: number) => {
    const D = overrideFeatures ?? numFeatures;
    const eng = new LinearCreditEngine({
      ...DEFAULT_LINEAR_CONFIG,
      numFeatures: D,
      noiseMode,
      noiseVariance,
      idbdMetaLr,
    });
    eng.stepMany(1200, 40);
    engineRef.current = eng;
    setSnap(eng.getSnapshot());
  };

  const handleBurst = (n: number) => {
    const eng = engineRef.current!;
    eng.config.noiseMode = noiseMode;
    eng.config.noiseVariance = noiseVariance;
    eng.config.idbdMetaLr = idbdMetaLr;
    eng.stepMany(n, Math.max(20, Math.floor(n / 60)));
    setSnap(eng.getSnapshot());
  };

  const handleDrift = (mode: 'relocate' | 'flip') => {
    engineRef.current!.triggerDrift(mode);
    setSnap(engineRef.current!.getSnapshot());
  };

  const m = snap.latestMetrics;
  const xSteps = snap.history.map((h) => h.step);
  const speedupB1 = snap.denseOpsTotal / Math.max(1, snap.sparseOpsTotal);
  const speedupB32 = snap.denseMiniBatchOpsTotal / Math.max(1, snap.sparseOpsTotal);

  return (
    <div className="stack">
      <div className="grid-4">
        <div className="kpi-tile">
          <div className="kpi-label">IDBD vs SGD RMSE (True Signal)</div>
          <div className="kpi-value" style={{ color: 'var(--green)' }}>
            {m.rmseIdbd.toFixed(3)}{' '}
            <span style={{ fontSize: '0.85rem', color: 'var(--orange)' }}>vs {m.rmseSgd.toFixed(3)}</span>
          </div>
          <div className="kpi-sub">Adam {m.rmseAdam.toFixed(3)} · SwiftTD {m.rmseSwift.toFixed(3)}</div>
        </div>

        <div className="kpi-tile">
          <div className="kpi-label">Distractor Weight Pollution (L2)</div>
          <div className="kpi-value" style={{ color: 'var(--green)' }}>
            {m.distL2Idbd.toFixed(2)}{' '}
            <span style={{ fontSize: '0.85rem', color: 'var(--ink-soft)' }}>vs SGD {m.distL2Sgd.toFixed(2)}</span>
          </div>
          <div className="kpi-sub">Adam {m.distL2Adam.toFixed(2)} · SwiftTD {m.distL2Swift.toFixed(2)}</div>
        </div>

        <div className="kpi-tile">
          <div className="kpi-label">Signal Credit Ratio (α_sig / α_dist)</div>
          <div className="kpi-value" style={{ color: 'var(--blue)' }}>
            {m.creditRatioIdbd >= 1000 ? `${(m.creditRatioIdbd / 1000).toFixed(1)}k×` : `${m.creditRatioIdbd.toFixed(1)}×`}
          </div>
          <div className="kpi-sub">
            feature #{snap.signalFeature} (true w={snap.signalWeightTrue > 0 ? '+1' : '-1'}) · drifts {snap.driftCount}
          </div>
        </div>

        <div className="kpi-tile">
          <div className="kpi-label">Event-Driven Sparse Speedup</div>
          <div className="kpi-value">
            {speedupB1.toFixed(0)}× <span style={{ fontSize: '0.82rem', color: 'var(--ink-soft)' }}>vs dense b=1</span>
          </div>
          <div className="kpi-sub">
            {speedupB32.toFixed(0)}× vs dense B=32 replay ({snap.lastActiveCount}/{numFeatures} active)
          </div>
        </div>
      </div>

      <div className="grid-main">
        <aside className="card">
          <h2 className="card-title">
            <span>Stream Controls</span>
            <span className="badge badge-green">t = {snap.step.toLocaleString()}</span>
          </h2>
          <p className="card-subtitle">
            Reproduces Oak Lab Figs. 1–5 live at batch-size 1: sparse Bernoulli(0.01) inputs with a single predictive feature buried under target noise.
          </p>

          <div className="btn-row" style={{ marginBottom: 14 }}>
            <button
              type="button"
              className={`btn ${running ? 'btn-active' : 'btn-primary'}`}
              onClick={() => setRunning((r) => !r)}
              data-testid="linear-play-toggle"
            >
              {running ? <Pause size={15} /> : <Play size={15} />}
              {running ? 'Pause' : 'Resume'}
            </button>
            <button type="button" className="btn" onClick={() => handleBurst(5000)} data-testid="linear-burst">
              <Zap size={14} /> +5k steps
            </button>
            <button type="button" className="btn" onClick={() => handleReset()} data-testid="linear-reset">
              <RotateCcw size={14} /> Reset
            </button>
          </div>

          <div className="control-group">
            <label className="control-label" htmlFor="lin-features">
              <span>Input dimension D</span>
              <span className="control-val">{numFeatures.toLocaleString()}</span>
            </label>
            <select
              id="lin-features"
              className="select-input"
              value={numFeatures}
              onChange={(e) => {
                const v = Number(e.target.value);
                setNumFeatures(v);
                handleReset(v);
              }}
            >
              <option value={512}>512 sparse features</option>
              <option value={1024}>1,024 sparse features</option>
              <option value={4096}>4,096 sparse features (Oak Lab Fig. 4–5)</option>
            </select>
          </div>

          <div className="control-group">
            <label className="control-label" htmlFor="lin-noise-mode">
              <span>Target noise regime</span>
              <span className="control-val">{noiseMode}</span>
            </label>
            <select
              id="lin-noise-mode"
              className="select-input"
              value={noiseMode}
              onChange={(e) => setNoiseMode(e.target.value as LinearNoiseMode)}
            >
              <option value="clean">Fig. 1: Clean (noise = 0)</option>
              <option value="spikes">Fig. 2: ±1 spikes @ 1%</option>
              <option value="gaussian">Fig. 3–5: Gaussian N(0, σ²)</option>
            </select>
          </div>

          <div className="control-group">
            <label className="control-label" htmlFor="lin-variance">
              <span>Gaussian noise variance σ²</span>
              <span className="control-val">{noiseVariance.toFixed(1)}</span>
            </label>
            <input
              id="lin-variance"
              type="range"
              min={0}
              max={10}
              step={0.5}
              value={noiseVariance}
              onChange={(e) => setNoiseVariance(Number(e.target.value))}
            />
          </div>

          <div className="control-group">
            <label className="control-label" htmlFor="lin-meta">
              <span>IDBD meta step-size θ</span>
              <span className="control-val">{idbdMetaLr.toFixed(3)}</span>
            </label>
            <input
              id="lin-meta"
              type="range"
              min={0.01}
              max={0.2}
              step={0.01}
              value={idbdMetaLr}
              onChange={(e) => setIdbdMetaLr(Number(e.target.value))}
            />
          </div>

          <div className="control-group">
            <label className="control-label" htmlFor="lin-speed">
              <span>Streaming speed</span>
              <span className="control-val">{stepsPerFrame} steps/frame</span>
            </label>
            <input
              id="lin-speed"
              type="range"
              min={10}
              max={400}
              step={10}
              value={stepsPerFrame}
              onChange={(e) => setStepsPerFrame(Number(e.target.value))}
            />
          </div>

          <div style={{ borderTop: '1px solid var(--border)', paddingTop: 12, marginTop: 8 }}>
            <div style={{ fontSize: '0.8rem', fontWeight: 600, marginBottom: 8, color: 'var(--ink)' }}>
              Big World Non-Stationarity
            </div>
            <div className="btn-row">
              <button
                type="button"
                className="btn btn-accent"
                onClick={() => handleDrift('relocate')}
                data-testid="linear-drift-relocate"
              >
                <Shuffle size={14} /> Relocate signal feature
              </button>
              <button
                type="button"
                className="btn btn-accent"
                onClick={() => handleDrift('flip')}
                data-testid="linear-drift-flip"
              >
                Flip sign (+1 ↔ −1)
              </button>
            </div>
            <p className="kpi-sub" style={{ marginTop: 8, lineHeight: 1.45 }}>
              Triggering a shift mid-stream tests online tracking: IDBD and SwiftTD suppress the stale feature and route credit to the newly predictive index.
            </p>
          </div>
        </aside>

        <div className="stack">
          <div className="grid-2">
            <div className="card">
              <h3 className="card-title">Prediction RMSE vs. True Signal</h3>
              <p className="card-subtitle">
                Rolling 400-step RMSE against the noise-free predictable component. SGD and Adam absorb zero-mean target variance into all {numFeatures - 1} distractors.
              </p>
              <LineChart
                xLabels={xSteps}
                yLabel="RMSE vs true signal"
                yMin={0}
                series={[
                  { label: 'SGD', color: '#f1582b', values: snap.history.map((h) => h.rmseSgd) },
                  { label: 'Adam', color: '#a86c16', values: snap.history.map((h) => h.rmseAdam) },
                  { label: 'IDBD (1992)', color: '#196c3d', values: snap.history.map((h) => h.rmseIdbd), strokeWidth: 2.3 },
                  { label: 'SwiftTD (2024)', color: '#275d7a', values: snap.history.map((h) => h.rmseSwift), strokeWidth: 2.1 },
                ]}
              />
            </div>

            <div className="card">
              <h3 className="card-title">Signal Weight w[sig] & Distractor L2</h3>
              <p className="card-subtitle">
                Learned weight on active signal feature #{snap.signalFeature} (dashed line = true weight {snap.signalWeightTrue > 0 ? '+1.0' : '−1.0'}).
              </p>
              <LineChart
                xLabels={xSteps}
                yLabel="Signal weight"
                referenceLine={snap.signalWeightTrue}
                series={[
                  { label: 'SGD w[sig]', color: '#f1582b', values: snap.history.map((h) => h.signalWeightSgd) },
                  { label: 'Adam w[sig]', color: '#a86c16', values: snap.history.map((h) => h.signalWeightAdam) },
                  { label: 'IDBD w[sig]', color: '#196c3d', values: snap.history.map((h) => h.signalWeightIdbd), strokeWidth: 2.3 },
                  { label: 'SwiftTD w[sig]', color: '#275d7a', values: snap.history.map((h) => h.signalWeightSwift), strokeWidth: 2.1 },
                ]}
              />
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 className="card-title">Live Stream Predictions (Oak Lab Figs. 4–5)</h3>
              <p className="card-subtitle">
                Sampled predictions on recent steps. IDBD stays flat at 0 during distractor-only noise steps and spikes cleanly when feature #{snap.signalFeature} fires.
              </p>
              <LineChart
                xLabels={xSteps.slice(-120)}
                yLabel="Predictions"
                referenceLine={0}
                series={[
                  { label: 'True Signal', color: '#31291b', values: snap.history.slice(-120).map((h) => h.trueTarget), dashed: true, strokeWidth: 1.4 },
                  { label: 'SGD Pred', color: '#f1582b', values: snap.history.slice(-120).map((h) => h.predSgd) },
                  { label: 'IDBD Pred', color: '#196c3d', values: snap.history.slice(-120).map((h) => h.predIdbd), strokeWidth: 2.2 },
                  { label: 'SwiftTD Pred', color: '#275d7a', values: snap.history.slice(-120).map((h) => h.predSwift), strokeWidth: 1.9 },
                ]}
              />
            </div>

            <div className="card">
              <h3 className="card-title">Weight Spectrum |w_i| Across Features 0–47</h3>
              <p className="card-subtitle">
                Green bar = IDBD weight, terracotta outline = SGD weight. Notice how SGD scatters noise across every distractor while IDBD isolates feature #{snap.signalFeature}.
              </p>
              <div style={{ background: '#faf6ee', borderRadius: 8, border: '1px solid rgba(49,41,27,0.1)', padding: '10px 8px 6px' }}>
                <svg viewBox="0 0 560 198" style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label="Feature weight spectrum">
                  {(() => {
                    const maxW = Math.max(
                      1.1,
                      ...snap.spectrum.map((s) => Math.max(Math.abs(s.wSgd), Math.abs(s.wIdbd)))
                    );
                    const barW = 524 / snap.spectrum.length;
                    return snap.spectrum.map((item, idx) => {
                      const x = 22 + idx * barW;
                      const hSgd = (Math.abs(item.wSgd) / maxW) * 150;
                      const hIdbd = (Math.abs(item.wIdbd) / maxW) * 150;
                      return (
                        <g key={item.index}>
                          <rect
                            x={x + 1}
                            y={170 - hSgd}
                            width={Math.max(2, barW * 0.44)}
                            height={hSgd}
                            fill={item.isSignal ? 'rgba(241, 88, 43, 0.85)' : 'rgba(241, 88, 43, 0.45)'}
                          />
                          <rect
                            x={x + barW * 0.48}
                            y={170 - hIdbd}
                            width={Math.max(2, barW * 0.44)}
                            height={hIdbd}
                            fill={item.isSignal ? '#196c3d' : 'rgba(25, 108, 61, 0.55)'}
                          />
                          {item.isSignal && (
                            <text
                              x={x + barW * 0.5}
                              y={187}
                              textAnchor="middle"
                              fontSize="9.5"
                              fontWeight="600"
                              fill="#196c3d"
                              fontFamily="IBM Plex Mono, monospace"
                            >
                              #{item.index}
                            </text>
                          )}
                        </g>
                      );
                    });
                  })()}
                  <line x1={20} y1={170} x2={548} y2={170} stroke="rgba(49,41,27,0.25)" />
                </svg>
                <div className="legend-row" style={{ margin: '4px 0 0', justifyContent: 'center' }}>
                  <span className="legend-item">
                    <span className="legend-dot" style={{ background: '#f1582b' }} />
                    <span>SGD |w_i|</span>
                  </span>
                  <span className="legend-item">
                    <span className="legend-dot" style={{ background: '#196c3d' }} />
                    <span>IDBD |w_i|</span>
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
