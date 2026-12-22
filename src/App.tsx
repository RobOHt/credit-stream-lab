import React, { useState } from 'react';
import { Activity, Cpu, FileSpreadsheet, GitCompare } from 'lucide-react';
import { BenchmarkLab } from './components/BenchmarkLab';
import { LinearLab } from './components/LinearLab';
import { NetworkLab } from './components/NetworkLab';
import { SwiftTdLab } from './components/SwiftTdLab';

type TabId = 'linear' | 'network' | 'swifttd' | 'benchmarks';

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>('network');

  return (
    <div className="app-shell">
      <header className="hero-band">
        <div className="hero-inner">
          <div className="hero-top">
            <div className="brand-mark">
              <span className="brand-glyph" aria-hidden="true">
                OaK
              </span>
              <h1 className="hero-title">Credit Stream Lab</h1>
            </div>
            <div className="hero-meta">
              <span>Batch-size 1 · Zero Replay</span>
              <a href="https://oaklab.ai/posts/learning-from-experience-instead-of-curated-datasets.html" target="_blank" rel="noreferrer">
                Oak Lab Jul 2026
              </a>
              <a href="https://oaklab.ai/posts/making-learning-abundant.html" target="_blank" rel="noreferrer">
                Oak Lab Nov 2026
              </a>
              <a href="https://github.com/kjaved0/swifttd/issues/2" target="_blank" rel="noreferrer">
                SwiftTD #2
              </a>
              <a href="https://github.com/RobOHt/credit-stream-lab" target="_blank" rel="noreferrer">
                Source
              </a>
            </div>
          </div>
          <p className="hero-lead">
            An interactive real-time laboratory built around Oak Lab&apos;s 2026 research on learning from raw noisy experience. Every curve, 3D axon map, sparse operation counter, and SwiftTD trace below runs live in your browser at batch-size 1 without curated batches or replay buffers.
          </p>
        </div>
      </header>

      <nav className="tab-bar" role="tablist" aria-label="Laboratory views">
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'network'}
          className={`tab-btn ${tab === 'network' ? 'active' : ''}`}
          onClick={() => setTab('network')}
          data-testid="tab-network"
        >
          <Cpu size={16} />
          <span>1. NetworkIDBD &amp; NoisyMNIST</span>
          <span className="tab-pill">Figs. 6–8 + Sparsity</span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={tab === 'linear'}
          className={`tab-btn ${tab === 'linear' ? 'active' : ''}`}
          onClick={() => setTab('linear')}
          data-testid="tab-linear"
        >
          <Activity size={16} />
          <span>2. 4,096-Feature Linear Stream</span>
          <span className="tab-pill">Figs. 1–5 + Drift</span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={tab === 'swifttd'}
          className={`tab-btn ${tab === 'swifttd' ? 'active' : ''}`}
          onClick={() => setTab('swifttd')}
          data-testid="tab-swifttd"
        >
          <GitCompare size={16} />
          <span>3. SwiftTD Issue #2 Reproducer</span>
          <span className="tab-pill">C++ Lag-2 Patch</span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={tab === 'benchmarks'}
          className={`tab-btn ${tab === 'benchmarks' ? 'active' : ''}`}
          onClick={() => setTab('benchmarks')}
          data-testid="tab-benchmarks"
        >
          <FileSpreadsheet size={16} />
          <span>4. Equations &amp; 5-Seed Benchmarks</span>
          <span className="tab-pill">Verified Data</span>
        </button>
      </nav>

      <main>
        {tab === 'network' && <NetworkLab />}
        {tab === 'linear' && <LinearLab />}
        {tab === 'swifttd' && <SwiftTdLab />}
        {tab === 'benchmarks' && <BenchmarkLab />}
      </main>

      <footer className="footer-bar">
        <span>Built by Robin Zhong (University of Waterloo) · Deterministic TypeScript engine + Vitest suite</span>
        <span>
          <a href="https://github.com/RobOHt/credit-stream-lab" target="_blank" rel="noreferrer">
            github.com/RobOHt/credit-stream-lab
          </a>
        </span>
      </footer>
    </div>
  );
};

export default App;
