import React, { useMemo, useState } from 'react';
import { Check, Copy, GitCompare } from 'lucide-react';
import {
  runAlternatingStressTest,
  runCorrelatedChainControl,
  runIssue2AnalyticalProof,
  runNonSparseOvershootOrderCheck,
  SWIFTTD_CPP_DIFF,
} from '../engine/swifttdIssue2';
import { LineChart } from './Charts';

export const SwiftTdLab: React.FC = () => {
  const [altSteps, setAltSteps] = useState(200);
  const [metaLr, setMetaLr] = useState(0.04);
  const [alphaInit, setAlphaInit] = useState(0.15);
  const [copied, setCopied] = useState(false);

  const proof = useMemo(() => runIssue2AnalyticalProof(), []);
  const alt = useMemo(
    () => runAlternatingStressTest(altSteps, metaLr, alphaInit),
    [altSteps, metaLr, alphaInit]
  );
  const chain = useMemo(() => runCorrelatedChainControl(240, 0.03), []);
  const overshootCheck = useMemo(() => runNonSparseOvershootOrderCheck(), []);

  const handleCopyDiff = async () => {
    try {
      await navigator.clipboard.writeText(SWIFTTD_CPP_DIFF);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="stack">
      <div className="callout">
        <strong style={{ color: 'var(--ink)' }}>Verified upstream diagnostic on </strong>
        <a href="https://github.com/kjaved0/swifttd/issues/2" target="_blank" rel="noreferrer">
          kjaved0/swifttd#2
        </a>{' '}
        (<code>src/cpp/SwiftTD.cpp</code>, lines 102, 247, 384). In Loop 2 of all three C++ classes (<code>SwiftTDNonSparse</code>,{' '}
        <code>SwiftTDBinaryFeatures</code>, <code>SwiftTD</code>), trace <code>p</code> accumulates <code>this-&gt;h_old</code> instead of{' '}
        <code>this-&gt;h</code>. That extra 1-step lag flips the sign of <code>(delta - v_delta) * p</code> on alternating-sign TD errors, driving step sizes{' '}
        <em>up</em> instead of <em>down</em>. Separately, <code>SwiftTDNonSparse::Step</code> resets overshoot (<code>tau &gt; eta</code>) after mutating{' '}
        <code>z/p/z_bar/h_temp</code>, unlike the two sparse classes. Every calculation below runs a line-accurate port of <code>SwiftTD.cpp</code> live in your browser.
      </div>

      <div className="grid-4">
        <div className="kpi-tile">
          <div className="kpi-label">Step t=3 Δβ (Original h_old)</div>
          <div className="kpi-value" style={{ color: 'var(--orange)' }}>
            +{proof.original[3].dBeta.toFixed(6)}
          </div>
          <div className="kpi-sub">Exact +139/8192 &gt; 0 (wrong sign!)</div>
        </div>

        <div className="kpi-tile">
          <div className="kpi-label">Step t=3 Δβ (Patched h)</div>
          <div className="kpi-value" style={{ color: 'var(--green)' }}>
            {proof.patched[3].dBeta.toFixed(6)}
          </div>
          <div className="kpi-sub">Exact −(139/16384)·e^(5/256) &lt; 0</div>
        </div>

        <div className="kpi-tile">
          <div className="kpi-label">Alternating Final α (t={altSteps})</div>
          <div className="kpi-value">
            <span style={{ color: 'var(--orange)' }}>{alt.finalOrigAlpha.toFixed(3)}</span>{' '}
            <span style={{ fontSize: '0.85rem', color: 'var(--ink-soft)' }}>→</span>{' '}
            <span style={{ color: 'var(--green)' }}>{alt.finalPatchedAlpha.toFixed(4)}</span>
          </div>
          <div className="kpi-sub">Tail oscillation RMS: {alt.tailOrigRmse.toFixed(3)} → {alt.tailPatchedRmse.toFixed(3)}</div>
        </div>

        <div className="kpi-tile">
          <div className="kpi-label">Correlated Chain Control RMSE</div>
          <div className="kpi-value" style={{ color: 'var(--blue)' }}>
            {chain.tailPatchedRmse.toFixed(4)}
          </div>
          <div className="kpi-sub">vs original {chain.tailOrigRmse.toFixed(4)} (no regression)</div>
        </div>
      </div>

      <div className="card">
        <h2 className="card-title">
          <span>1. Exact 3-Step Analytical Reproduction (ϕ=1, α₀=0.5, γ=0.5, λ=0.5, η=1, μ=1/64)</span>
          <span className="badge badge-green">Zero overshoot · Zero pruning</span>
        </h2>
        <p className="card-subtitle">
          Rewards <code>r = [0, +1, −1, +1]</code> starting from zero initialization. At <code>t=3</code>, consecutive errors alternate sign (+1, −1.25, +139/128), so optimal meta-descent must shrink <code>β</code>. Lag-2 causes <code>p</code> to carry the stale sign from <code>t=1</code>.
        </p>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Step</th>
                <th className="num">r</th>
                <th className="num">δ − v_δ</th>
                <th className="num">h_old, h (Loop 1)</th>
                <th className="num">Original (p += h_old): p_in → Δβ → p_out</th>
                <th className="num">Patched (p += h): p_in → Δβ → p_out</th>
              </tr>
            </thead>
            <tbody>
              {[1, 2, 3].map((t) => {
                const o = proof.original[t];
                const p = proof.patched[t];
                return (
                  <tr key={t}>
                    <td><code>t = {t}</code></td>
                    <td className="num">{o.reward > 0 ? `+${o.reward}` : o.reward}</td>
                    <td className="num">{o.deltaMinusVDelta.toFixed(5)}</td>
                    <td className="num">
                      {o.hOldAfterLoop1.toFixed(4)}, {o.hAfterLoop1.toFixed(4)}
                    </td>
                    <td className="num" style={{ color: t === 3 ? 'var(--orange)' : undefined, fontWeight: t === 3 ? 600 : 400 }}>
                      {o.pBeforeLoop1.toFixed(4)} → {o.dBeta >= 0 ? '+' : ''}
                      {o.dBeta.toFixed(6)} → {o.pAfterLoop2.toFixed(4)}
                    </td>
                    <td className="num" style={{ color: t === 3 ? 'var(--green)' : undefined, fontWeight: t === 3 ? 600 : 400 }}>
                      {p.pBeforeLoop1.toFixed(4)} → {p.dBeta >= 0 ? '+' : ''}
                      {p.dBeta.toFixed(6)} → {p.pAfterLoop2.toFixed(4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid-main">
        <aside className="card">
          <h3 className="card-title">Stress-Test Parameters</h3>
          <p className="card-subtitle">
            Perturb meta step-size μ, initial α₀, and horizon to watch how lag-2 destabilizes oscillatory TD error streams while the 1-line fix converges cleanly.
          </p>

          <div className="control-group">
            <label className="control-label" htmlFor="swift-steps">
              <span>Alternating horizon T</span>
              <span className="control-val">{altSteps} steps</span>
            </label>
            <input
              id="swift-steps"
              type="range"
              min={60}
              max={400}
              step={20}
              value={altSteps}
              onChange={(e) => setAltSteps(Number(e.target.value))}
            />
          </div>

          <div className="control-group">
            <label className="control-label" htmlFor="swift-meta">
              <span>Meta step-size μ</span>
              <span className="control-val">{metaLr.toFixed(3)}</span>
            </label>
            <input
              id="swift-meta"
              type="range"
              min={0.01}
              max={0.08}
              step={0.005}
              value={metaLr}
              onChange={(e) => setMetaLr(Number(e.target.value))}
            />
          </div>

          <div className="control-group">
            <label className="control-label" htmlFor="swift-alpha">
              <span>Initial step-size α₀</span>
              <span className="control-val">{alphaInit.toFixed(2)}</span>
            </label>
            <input
              id="swift-alpha"
              type="range"
              min={0.05}
              max={0.35}
              step={0.01}
              value={alphaInit}
              onChange={(e) => setAlphaInit(Number(e.target.value))}
            />
          </div>

          <div className="callout" style={{ marginTop: 12 }}>
            <div style={{ fontWeight: 600, fontSize: '0.8rem', marginBottom: 4, color: 'var(--ink)' }}>
              SwiftTDNonSparse Overshoot Check (τ = 0.8 &gt; η = 0.5)
            </div>
            <div className="kpi-sub">
              Unaligned (reset after Loop 2): p = {overshootCheck.origPAfterOvershoot.toFixed(4)}
              <br />
              Aligned (matches SwiftTDBinaryFeatures): p = {overshootCheck.alignedPAfterOvershoot.toFixed(4)}
            </div>
          </div>
        </aside>

        <div className="grid-2">
          <div className="card">
            <h3 className="card-title">2. Alternating-Error Step Size α(t)</h3>
            <p className="card-subtitle">
              Under pure zero-mean alternating rewards, original <code>p += h_old</code> drives α <strong>up</strong> toward η, amplifying prediction jitter. Patched <code>p += h</code> shrinks α toward zero.
            </p>
            <LineChart
              xLabels={alt.points.map((p) => p.step)}
              yLabel="Step size alpha"
              yMin={0}
              series={[
                { label: 'Original (p += h_old)', color: '#f1582b', values: alt.points.map((p) => p.origAlpha), strokeWidth: 2.2 },
                { label: 'Patched (p += h)', color: '#196c3d', values: alt.points.map((p) => p.patchedAlpha), strokeWidth: 2.3 },
              ]}
            />
          </div>

          <div className="card">
            <h3 className="card-title">3. Smoothly Correlated Chain Control</h3>
            <p className="card-subtitle">
              8-state periodic delayed-reward chain (γ=0.9, λ=0.8). Consecutive TD errors share signs, explaining why Atari masked Issue #2, while verifying zero regression with the fix.
            </p>
            <LineChart
              xLabels={chain.points.map((p) => p.step)}
              yLabel="Absolute value error"
              yMin={0}
              series={[
                { label: 'Original |v − v*|', color: '#f1582b', values: chain.points.map((p) => p.origAbsErr), dashed: true },
                { label: 'Patched |v − v*|', color: '#196c3d', values: chain.points.map((p) => p.patchedAbsErr), strokeWidth: 2.1 },
              ]}
            />
          </div>
        </div>
      </div>

      <div className="card">
        <h3 className="card-title">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <GitCompare size={17} /> Minimal Verified Patch for <code>kjaved0/swifttd/src/cpp/SwiftTD.cpp</code>
          </span>
          <button type="button" className="btn" onClick={handleCopyDiff} data-testid="copy-cpp-diff">
            {copied ? <Check size={14} /> : <Copy size={14} />}
            {copied ? 'Copied diff' : 'Copy unified diff'}
          </button>
        </h3>
        <pre className="diff-block">
          {SWIFTTD_CPP_DIFF.split('\n').map((line, i) => {
            const cls = line.startsWith('+') && !line.startsWith('+++')
              ? 'diff-add'
              : line.startsWith('-') && !line.startsWith('---')
                ? 'diff-del'
                : line.startsWith('@@')
                  ? 'diff-hunk'
                  : '';
            return (
              <span key={i} className={cls}>
                {line}
                {'\n'}
              </span>
            );
          })}
        </pre>
      </div>
    </div>
  );
};
