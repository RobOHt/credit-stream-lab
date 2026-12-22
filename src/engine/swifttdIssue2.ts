/**
 * Line-accurate TypeScript port of kjaved0/swifttd/src/cpp/SwiftTD.cpp
 * (SwiftTDNonSparse & SwiftTDBinaryFeatures) to reproduce and verify Issue #2:
 *   - Loop 2 accumulates `p[i] += h_old[i] * x[i]` instead of `p[i] += h[i] * x[i]`
 *     (lines 102, 247, 384 of src/cpp/SwiftTD.cpp), introducing an extra 1-step lag
 *     that flips the sign of `(delta - v_delta) * p` on alternating-sign TD errors.
 *   - SwiftTDNonSparse runs its overshoot reset (`if (tau > eta)`, lines 106-113)
 *     after mutating `z, p, z_bar, h_temp`, whereas SwiftTDBinaryFeatures (238-245)
 *     and SwiftTD (375-382) reset overshoot before those updates.
 */

export interface SwiftTDParams {
  numFeatures: number;
  lambda: number;
  alphaInit: number;
  gamma: number;
  epsilon: number;
  eta: number;
  decay: number;
  metaStepSize: number;
  etaMin: number;
  usePatchedH: boolean;
  alignNonSparseOvershoot: boolean;
}

export interface SwiftTDStepTrace {
  step: number;
  reward: number;
  v: number;
  delta: number;
  deltaMinusVDelta: number;
  hOldAfterLoop1: number;
  hAfterLoop1: number;
  pBeforeLoop1: number;
  dBeta: number;
  pAfterLoop2: number;
  alphaAfter: number;
  wAfter: number;
  tau: number;
  overshot: boolean;
}

export class SwiftTDNonSparseExact {
  readonly params: SwiftTDParams;
  w: Float64Array;
  z: Float64Array;
  zDelta: Float64Array;
  deltaW: Float64Array;
  h: Float64Array;
  hOld: Float64Array;
  hTemp: Float64Array;
  beta: Float64Array;
  zBar: Float64Array;
  p: Float64Array;
  vOld = 0;
  vDelta = 0;
  stepCount = 0;

  constructor(params: SwiftTDParams) {
    this.params = { ...params };
    const n = params.numFeatures;
    this.w = new Float64Array(n);
    this.z = new Float64Array(n);
    this.zDelta = new Float64Array(n);
    this.deltaW = new Float64Array(n);
    this.h = new Float64Array(n);
    this.hOld = new Float64Array(n);
    this.hTemp = new Float64Array(n);
    this.beta = new Float64Array(n).fill(Math.log(params.alphaInit));
    this.zBar = new Float64Array(n);
    this.p = new Float64Array(n);
  }

  step(features: Float64Array | number[], reward: number): SwiftTDStepTrace {
    const n = this.params.numFeatures;
    const { gamma, lambda, metaStepSize, eta, etaMin, decay, usePatchedH, alignNonSparseOvershoot } = this.params;

    let v = 0;
    for (let i = 0; i < n; i++) {
      v += this.w[i] * features[i];
    }

    const delta = reward + gamma * v - this.vOld;
    const deltaMinusVDelta = delta - this.vDelta;
    const p0Before = this.p[0];
    let dBeta0 = 0;

    // Loop 1 (matches SwiftTD.cpp lines 49-78)
    for (let i = 0; i < n; i++) {
      this.deltaW[i] = delta * this.z[i] - this.zDelta[i] * this.vDelta;
      this.w[i] += this.deltaW[i];
      const dBeta = (metaStepSize / Math.exp(this.beta[i])) * (delta - this.vDelta) * this.p[i];
      if (i === 0) dBeta0 = dBeta;
      this.beta[i] += dBeta;
      const expBeta = Math.exp(this.beta[i]);
      if (expBeta > eta || !Number.isFinite(expBeta)) {
        this.beta[i] = Math.log(eta);
      }
      if (Math.exp(this.beta[i]) < etaMin) {
        this.beta[i] = Math.log(etaMin);
      }
      this.hOld[i] = this.h[i];
      this.h[i] = this.hTemp[i] + delta * this.zBar[i] - this.zDelta[i] * this.vDelta;
      this.hTemp[i] = this.h[i];
      this.zDelta[i] = 0;
      this.z[i] *= gamma * lambda;
      this.p[i] *= gamma * lambda;
      this.zBar[i] *= gamma * lambda;
    }

    const hOld0AfterLoop1 = this.hOld[0];
    const h0AfterLoop1 = this.h[0];

    this.vDelta = 0;
    let tau = 0;
    for (let i = 0; i < n; i++) {
      tau += Math.exp(this.beta[i]) * features[i] * features[i];
    }
    let b = 0;
    for (let i = 0; i < n; i++) {
      b += this.z[i] * features[i];
    }

    const overshot = tau > eta;

    // Loop 2 (matches SwiftTD.cpp lines 90-115)
    for (let i = 0; i < n; i++) {
      this.vDelta += this.deltaW[i] * features[i];
      const multiplier = eta / tau < 1 ? eta / tau : 1;
      this.zDelta[i] = multiplier * Math.exp(this.beta[i]) * features[i];

      if (alignNonSparseOvershoot && tau > eta) {
        this.hTemp[i] = 0;
        this.h[i] = 0;
        this.hOld[i] = 0;
        this.zBar[i] = 0;
        this.beta[i] += Math.log(decay) * features[i] * features[i];
      }

      this.z[i] += this.zDelta[i] * (1 - b);
      // Issue #2 exact line: `h_old` (original bug) vs `h` (patched)
      this.p[i] += (usePatchedH ? this.h[i] : this.hOld[i]) * features[i];
      this.zBar[i] += this.zDelta[i] * (1 - b - this.zBar[i] * features[i]);
      this.hTemp[i] =
        this.h[i] -
        this.hOld[i] * features[i] * (this.z[i] - this.zDelta[i]) -
        this.h[i] * this.zDelta[i] * features[i];

      if (!alignNonSparseOvershoot && tau > eta) {
        this.hTemp[i] = 0;
        this.h[i] = 0;
        this.hOld[i] = 0;
        this.zBar[i] = 0;
        this.beta[i] += Math.log(decay) * features[i] * features[i];
      }
    }

    this.vOld = v;
    const trace: SwiftTDStepTrace = {
      step: this.stepCount,
      reward,
      v,
      delta,
      deltaMinusVDelta,
      hOldAfterLoop1: hOld0AfterLoop1,
      hAfterLoop1: h0AfterLoop1,
      pBeforeLoop1: p0Before,
      dBeta: dBeta0,
      pAfterLoop2: this.p[0],
      alphaAfter: Math.exp(this.beta[0]),
      wAfter: this.w[0],
      tau,
      overshot,
    };
    this.stepCount++;
    return trace;
  }
}

export interface Issue2ProofResult {
  original: SwiftTDStepTrace[];
  patched: SwiftTDStepTrace[];
  exactExpectedOrigDBeta3: number;
  exactExpectedPatchedDBeta3: number;
}

/** Exact 3-step analytical proof from kjaved0/swifttd Issue #2. */
export function runIssue2AnalyticalProof(): Issue2ProofResult {
  const base: Omit<SwiftTDParams, 'usePatchedH'> = {
    numFeatures: 1,
    alphaInit: 0.5,
    gamma: 0.5,
    lambda: 0.5,
    eta: 1.0,
    etaMin: 1e-10,
    epsilon: 1e-5,
    decay: 0.9,
    metaStepSize: 1 / 64,
    alignNonSparseOvershoot: false,
  };
  const orig = new SwiftTDNonSparseExact({ ...base, usePatchedH: false });
  const patch = new SwiftTDNonSparseExact({ ...base, usePatchedH: true });
  const rewards = [0, 1, -1, 1];
  const phi = [1];

  const original = rewards.map((r) => orig.step(phi, r));
  const patched = rewards.map((r) => patch.step(phi, r));

  return {
    original,
    patched,
    exactExpectedOrigDBeta3: 139 / 8192,
    exactExpectedPatchedDBeta3: -(139 / 16384) * Math.exp(5 / 256),
  };
}

export interface StreamComparisonPoint {
  step: number;
  reward: number;
  origAlpha: number;
  patchedAlpha: number;
  origAbsErr: number;
  patchedAbsErr: number;
  origP: number;
  patchedP: number;
}

export interface Issue2DiagnosticSummary {
  name: string;
  points: StreamComparisonPoint[];
  finalOrigAlpha: number;
  finalPatchedAlpha: number;
  tailOrigRmse: number;
  tailPatchedRmse: number;
}

/** Alternating-sign TD noise stream where lag-2 inverts the meta-gradient sign. */
export function runAlternatingStressTest(steps = 200, metaStepSize = 0.04, alphaInit = 0.15): Issue2DiagnosticSummary {
  const base: Omit<SwiftTDParams, 'usePatchedH'> = {
    numFeatures: 1,
    alphaInit,
    gamma: 0.5,
    lambda: 0.5,
    eta: 0.8,
    etaMin: 1e-6,
    epsilon: 1e-5,
    decay: 0.9,
    metaStepSize,
    alignNonSparseOvershoot: true,
  };
  const orig = new SwiftTDNonSparseExact({ ...base, usePatchedH: false });
  const patch = new SwiftTDNonSparseExact({ ...base, usePatchedH: true });
  const phi = [1];
  const points: StreamComparisonPoint[] = [];
  let origSq = 0;
  let patchSq = 0;
  let tailCount = 0;
  const tailStart = Math.floor(steps * 0.5);

  for (let t = 0; t < steps; t++) {
    // Zero-mean alternating reward sequence: true expected discounted return is 0 on average,
    // optimal stationary step size for pure zero-mean alternating noise shrinks toward 0.
    const r = t === 0 ? 0 : t % 2 === 1 ? 1.0 : -1.0;
    const trO = orig.step(phi, r);
    const trP = patch.step(phi, r);
    if (t >= tailStart) {
      // Measure prediction oscillation around the stationary zero mean
      origSq += trO.v * trO.v;
      patchSq += trP.v * trP.v;
      tailCount++;
    }
    points.push({
      step: t,
      reward: r,
      origAlpha: trO.alphaAfter,
      patchedAlpha: trP.alphaAfter,
      origAbsErr: Math.abs(trO.v),
      patchedAbsErr: Math.abs(trP.v),
      origP: trO.pAfterLoop2,
      patchedP: trP.pAfterLoop2,
    });
  }

  return {
    name: 'Alternating-sign TD stream (r = [0, +1, -1, +1, ...])',
    points,
    finalOrigAlpha: points[points.length - 1].origAlpha,
    finalPatchedAlpha: points[points.length - 1].patchedAlpha,
    tailOrigRmse: Math.sqrt(origSq / Math.max(tailCount, 1)),
    tailPatchedRmse: Math.sqrt(patchSq / Math.max(tailCount, 1)),
  };
}

/** Smoothly correlated delayed-reward chain showing why Atari masked the lag-2 bug. */
export function runCorrelatedChainControl(steps = 240, metaStepSize = 0.03): Issue2DiagnosticSummary {
  const chainLen = 8;
  const base: Omit<SwiftTDParams, 'usePatchedH'> = {
    numFeatures: chainLen,
    alphaInit: 0.05,
    gamma: 0.9,
    lambda: 0.8,
    eta: 0.5,
    etaMin: 1e-6,
    epsilon: 1e-5,
    decay: 0.9,
    metaStepSize,
    alignNonSparseOvershoot: true,
  };
  const orig = new SwiftTDNonSparseExact({ ...base, usePatchedH: false });
  const patch = new SwiftTDNonSparseExact({ ...base, usePatchedH: true });
  const points: StreamComparisonPoint[] = [];
  let origSq = 0;
  let patchSq = 0;
  let tailCount = 0;
  const tailStart = Math.floor(steps * 0.5);

  // True return from state s in periodic cycle of length chainLen with +1 reward at s=chainLen-1 -> 0:
  const gamma = base.gamma;
  const denom = 1 - Math.pow(gamma, chainLen);

  for (let t = 0; t < steps; t++) {
    const s = t % chainLen;
    const phi = new Float64Array(chainLen);
    phi[s] = 1;
    // Reward arrives when transitioning into s === 0 (after t > 0)
    const r = t > 0 && s === 0 ? 1.0 : 0.0;
    const trO = orig.step(phi, r);
    const trP = patch.step(phi, r);
    const distToReward = (chainLen - 1 - s + chainLen) % chainLen;
    const trueV = Math.pow(gamma, distToReward) / denom;
    if (t >= tailStart) {
      origSq += (trO.v - trueV) ** 2;
      patchSq += (trP.v - trueV) ** 2;
      tailCount++;
    }
    points.push({
      step: t,
      reward: r,
      origAlpha: Math.exp(orig.beta[chainLen - 1]),
      patchedAlpha: Math.exp(patch.beta[chainLen - 1]),
      origAbsErr: Math.abs(trO.v - trueV),
      patchedAbsErr: Math.abs(trP.v - trueV),
      origP: orig.p[chainLen - 1],
      patchedP: patch.p[chainLen - 1],
    });
  }

  return {
    name: 'Periodic 8-state delayed-reward chain (smoothly correlated errors)',
    points,
    finalOrigAlpha: points[points.length - 1].origAlpha,
    finalPatchedAlpha: points[points.length - 1].patchedAlpha,
    tailOrigRmse: Math.sqrt(origSq / Math.max(tailCount, 1)),
    tailPatchedRmse: Math.sqrt(patchSq / Math.max(tailCount, 1)),
  };
}

export interface OvershootOrderCheck {
  origPAfterOvershoot: number;
  alignedPAfterOvershoot: number;
  origAlphaAfterOvershoot: number;
  alignedAlphaAfterOvershoot: number;
}

/** Verifies SwiftTDNonSparse overshoot reset ordering mismatch against SwiftTDBinaryFeatures. */
export function runNonSparseOvershootOrderCheck(): OvershootOrderCheck {
  const base: Omit<SwiftTDParams, 'alignNonSparseOvershoot'> = {
    numFeatures: 2,
    alphaInit: 0.4, // 2 active features => tau = 0.8 > eta = 0.5 triggers overshoot
    gamma: 0.5,
    lambda: 0.5,
    eta: 0.5,
    etaMin: 1e-6,
    epsilon: 1e-5,
    decay: 0.9,
    metaStepSize: 0.05,
    usePatchedH: true,
  };
  const origOrder = new SwiftTDNonSparseExact({ ...base, alignNonSparseOvershoot: false });
  const alignedOrder = new SwiftTDNonSparseExact({ ...base, alignNonSparseOvershoot: true });

  // Step 0: single feature active so no overshoot, builds non-zero h
  origOrder.step([1, 0], 0);
  alignedOrder.step([1, 0], 0);
  origOrder.step([1, 0], 1);
  alignedOrder.step([1, 0], 1);
  // Step 2: both features active -> tau > eta overshoot!
  const trOrig = origOrder.step([1, 1], 1);
  const trAligned = alignedOrder.step([1, 1], 1);

  return {
    origPAfterOvershoot: trOrig.pAfterLoop2,
    alignedPAfterOvershoot: trAligned.pAfterLoop2,
    origAlphaAfterOvershoot: trOrig.alphaAfter,
    alignedAlphaAfterOvershoot: trAligned.alphaAfter,
  };
}

export const SWIFTTD_CPP_DIFF = `--- a/src/cpp/SwiftTD.cpp
+++ b/src/cpp/SwiftTD.cpp
@@ -98,17 +98,17 @@ float SwiftTDNonSparse::Step(const std::vector<float>& features, float reward)
             multiplier = eta / tau;
         }
         this->z_delta[i] = multiplier * exp(this->beta[i]) * features[i];
+        if (tau > eta)
+        {
+            this->h_temp[i] = 0;
+            this->h[i] = 0;
+            this->h_old[i] = 0;
+            this->z_bar[i] = 0;
+            this->beta[i] += log(this->decay) * features[i] * features[i];
+        }
         this->z[i] += this->z_delta[i] * (1 - b);
-        this->p[i] += this->h_old[i] * features[i];
+        this->p[i] += this->h[i] * features[i];
         this->z_bar[i] += this->z_delta[i] * (1 - b - this->z_bar[i] * features[i]);
         this->h_temp[i] = this->h[i] - this->h_old[i] * features[i] * (this->z[i] - this->z_delta[i]) -
             this->h[i] * this->z_delta[i] * features[i];
-        if (tau > eta)
-        {
-            this->h_temp[i] = 0;
-            this->h[i] = 0;
-            this->h_old[i] = 0;
-            this->z_bar[i] = 0;
-            this->beta[i] += log(this->decay) * features[i] * features[i];
-        }
     }
@@ -244,7 +244,7 @@ float SwiftTDBinaryFeatures::Step(const std::vector<int>& feature_indices, float
             this->beta[index] += log(this->decay);
         }
         this->z[index] += this->z_delta[index] * (1 - t);
-        this->p[index] += this->h_old[index];
+        this->p[index] += this->h[index];
         this->z_bar[index] += this->z_delta[index] * (1 - t - this->z_bar[index]);
@@ -381,7 +381,7 @@ float SwiftTD::Step(const std::vector<std::pair<int, float>>& feature_indices, f
             this->beta[index.first] += log(this->decay) * index.second * index.second;
         }
         this->z[index.first] += this->z_delta[index.first] * (1 - t);
-        this->p[index.first] += this->h_old[index.first] * index.second;
+        this->p[index.first] += this->h[index.first] * index.second;
         this->z_bar[index.first] += this->z_delta[index.first] * (1 - t - this->z_bar[index.first] * index.second);`;
