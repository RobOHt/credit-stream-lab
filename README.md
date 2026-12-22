# Credit Stream Lab

**Live demo:** [https://roboht.github.io/credit-stream-lab/](https://roboht.github.io/credit-stream-lab/)

An interactive, deterministic, batch-size-one continual learning laboratory built around [Oak Lab](https://oaklab.ai)'s 2026 research on learning from raw noisy experience (*Learning from Experience Instead of Curated Datasets*, Jul 2026; *Making Learning Abundant*, Nov 2026) and Khurram Javed's open-source [SwiftTD](https://github.com/kjaved0/swifttd) implementation.

![Credit Stream Lab — NetworkIDBD vs SGD on NoisyMNIST](docs/uat/01-networkidbd-desktop.png)

## What it runs live in the browser

Every curve, 3D axon visualization, heatmap, sparse operation counter, and C++ trace executes live in TypeScript at batch-size 1 with zero replay buffers and zero pre-recorded curves:

1. **NetworkIDBD & NoisyMNIST (Oak Lab Figs. 6–8 + Event-Driven Sparsity):** Runs SGD, Adam, and AutoStep-normalized NetworkIDBD (with SwiftTD effective learning-rate bound $\eta$ and optional Continual Backprop unit recycling) side-by-side on a $32\times 32$ sensory stream ($14\times 14$ embedded digits at 10% rate, odd $+1$ / even $-1$, 1% Bernoulli border distractors, Gaussian target noise $\sigma^2 = 5$). Renders live 3D isometric axon views (`|w| > 0.0002`), interactive pixel credit inspection, mid-stream **Big World spatial patch relocation**, and exact measured event-driven floating-point operation savings vs. dense batch-size-1 and dense $B=32$ mini-batch replay.
2. **4,096-Feature Noisy Linear Stream (Oak Lab Figs. 1–5 + Concept Drift):** Runs SGD, exact Kingma & Ba Adam, Sutton's IDBD (1992), and SwiftTD (2024) in lockstep on a 4,096-dimensional sparse Bernoulli(0.01) stream with variance-5 Gaussian noise, plus one-click mid-stream signal relocation and sign flips to test online tracking.
3. **SwiftTD Issue #2 Reproducer & Verified C++ Patch:** Line-accurate port of `kjaved0/swifttd/src/cpp/SwiftTD.cpp` reproducing [Issue #2](https://github.com/kjaved0/swifttd/issues/2) (`p += h_old` lag-2 sign inversion in Loop 2 across all three C++ classes, plus the `SwiftTDNonSparse` overshoot-reset ordering mismatch), including the exact 3-step analytical proof, a 200-step alternating-error stress test, a 240-step correlated chain control confirming zero regression, and the copyable unified diff.
4. **Equations & 5-Seed Benchmarks:** Reproducible empirical metrics across seeds `[7, 19, 42, 73, 101]` (`npm run bench`) and an explicit summary of simplifications made for real-time browser execution.

## Verified 5-seed benchmark results

Generated directly by `npm run bench` (`src/data/benchmarks.json`):

| Experiment | Metric | SGD (b=1) | Adam (b=1) | IDBD / NetworkIDBD | SwiftTD (2024) |
|---|---|---:|---:|---:|---:|
| **Linear 4,096** (25k steps, $\sigma^2=5$) | Signal RMSE | 1.300 ± 0.033 | 1.456 ± 0.035 | **0.308 ± 0.009** | **0.334 ± 0.010** |
| **Linear 4,096** (25k steps, $\sigma^2=5$) | Distractor L2 | 12.67 | 14.32 | **3.11** | **3.37** |
| **Linear 4,096** (25k steps, $\sigma^2=5$) | Sparse Op Savings | 1× dense b=1 | — | **66.7×** vs b=1 / **2,135×** vs B=32 | **66.7×** |
| **NoisyMNIST** ($32\times 32$, $H=192$, 15k) | Digit Odd/Even Acc | 75.2% | 93.0% | **84.3%** | — |
| **NoisyMNIST** ($32\times 32$, $H=192$, 15k) | Blank-Step RMS (ideal 0) | 0.0352 | 0.1146 | **0.0060** | — |
| **NoisyMNIST** ($32\times 32$, $H=192$, 15k) | Patch / Border `\|w\|>2e-4` | 0.98× | 0.82× | **5.5×** ($\alpha$ ratio **7.4×**) | — |
| **NoisyMNIST** ($32\times 32$, $H=192$, 15k) | Event-Driven Op Savings | 1× dense b=1 | — | **96.1×** vs b=1 / **3,074×** vs B=32 | — |
| **SwiftTD #2** (200-step alternating TD) | Tail Oscillation RMS | — | — | — | **0.506 → 0.0062** (patched) |
| **SwiftTD #2** (240-step correlated chain) | Tail Value RMSE | — | — | — | **0.7278 → 0.7275** (no regression) |

## Local development and testing

```bash
npm install
npm test        # Runs 7 Vitest scientific & numerical verification checks
npm run bench   # Re-runs 5-seed benchmarks and regenerates src/data/benchmarks.json
npm run build   # Type-checks (tsc --noEmit) and builds dist/
npm run dev     # Starts local Vite dev server
```

## Live UAT verification

All four views, interactive controls (play/pause, burst stepping, Big World spatial relocation, linear concept drift, pixel inspection, SwiftTD stress sliders, diff copy), and mobile viewport (`390×844`) were verified end-to-end against the live GitHub Pages deployment with zero console or network errors. Screenshots are stored in [`docs/uat/`](docs/uat/).
