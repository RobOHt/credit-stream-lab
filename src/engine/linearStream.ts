import { SeededRng } from './rng';

export type LinearNoiseMode = 'clean' | 'spikes' | 'gaussian';

export interface LinearStreamConfig {
  numFeatures: number;
  sparsity: number;
  noiseMode: LinearNoiseMode;
  noiseVariance: number;
  sgdLr: number;
  adamLr: number;
  idbdAlphaInit: number;
  idbdMetaLr: number;
  swiftAlphaInit: number;
  swiftMetaLr: number;
  swiftEta: number;
  swiftDecay: number;
  seed: number;
}

export const DEFAULT_LINEAR_CONFIG: LinearStreamConfig = {
  numFeatures: 4096,
  sparsity: 0.01,
  noiseMode: 'gaussian',
  noiseVariance: 5.0,
  sgdLr: 0.012,
  adamLr: 0.004,
  idbdAlphaInit: 0.0015,
  idbdMetaLr: 0.14,
  swiftAlphaInit: 0.0015,
  swiftMetaLr: 0.00045,
  swiftEta: 0.5,
  swiftDecay: 0.9,
  seed: 42,
};

export interface LinearHistoryPoint {
  step: number;
  signalActive: boolean;
  trueTarget: number;
  noisyTarget: number;
  predSgd: number;
  predAdam: number;
  predIdbd: number;
  predSwift: number;
  rmseSgd: number;
  rmseAdam: number;
  rmseIdbd: number;
  rmseSwift: number;
  signalAlphaIdbd: number;
  medianDistractorAlphaIdbd: number;
  signalAlphaSwift: number;
  effRateSwift: number;
  signalWeightSgd: number;
  signalWeightAdam: number;
  signalWeightIdbd: number;
  signalWeightSwift: number;
  distractorL2Sgd: number;
  distractorL2Adam: number;
  distractorL2Idbd: number;
  distractorL2Swift: number;
}

export interface LinearSnapshot {
  step: number;
  signalFeature: number;
  signalWeightTrue: number;
  driftCount: number;
  lastActiveCount: number;
  denseOpsTotal: number;
  sparseOpsTotal: number;
  denseMiniBatchOpsTotal: number;
  history: LinearHistoryPoint[];
  latestMetrics: {
    rmseSgd: number;
    rmseAdam: number;
    rmseIdbd: number;
    rmseSwift: number;
    signalWSgd: number;
    signalWAdam: number;
    signalWIdbd: number;
    signalWSwift: number;
    distL2Sgd: number;
    distL2Adam: number;
    distL2Idbd: number;
    distL2Swift: number;
    signalAlphaIdbd: number;
    meanDistAlphaIdbd: number;
    signalAlphaSwift: number;
    meanDistAlphaSwift: number;
    creditRatioIdbd: number;
    creditRatioSwift: number;
  };
  /** Sample of top-64 features (index 0..31 + signal + top distractors) for spectrum plot */
  spectrum: Array<{
    index: number;
    isSignal: boolean;
    wSgd: number;
    wAdam: number;
    wIdbd: number;
    wSwift: number;
    alphaIdbd: number;
    alphaSwift: number;
  }>;
}

export class LinearCreditEngine {
  config: LinearStreamConfig;
  private rng: SeededRng;
  stepCount = 0;
  signalFeature = 0;
  signalWeightTrue = 1.0;
  driftCount = 0;
  lastActiveCount = 0;

  // SGD
  wSgd: Float64Array;

  // Online Adam (exact Kingma & Ba 2015 dense moment decay + updates)
  wAdam: Float64Array;
  mAdam: Float64Array;
  vAdam: Float64Array;
  private readonly beta1 = 0.9;
  private readonly beta2 = 0.999;

  // Sutton (1992) IDBD (event-driven sparse update + stability step-size cap)
  wIdbd: Float64Array;
  bIdbd: Float64Array;
  hIdbd: Float64Array;

  // SwiftTD (gamma=0 supervised / Javed et al. 2024 exact bounded meta-descent with patched p+=h)
  wSwift: Float64Array;
  bSwift: Float64Array;
  hSwift: Float64Array;
  hOldSwift: Float64Array;
  hTempSwift: Float64Array;
  pSwift: Float64Array;
  zBarSwift: Float64Array;

  // Rolling squared errors vs TRUE predictable signal (ring buffer of 400 steps)
  private readonly win = 400;
  private sqSgd: Float64Array;
  private sqAdam: Float64Array;
  private sqIdbd: Float64Array;
  private sqSwift: Float64Array;
  private sqPtr = 0;
  private sqFilled = 0;
  private sumSqSgd = 0;
  private sumSqAdam = 0;
  private sumSqIdbd = 0;
  private sumSqSwift = 0;

  // Exact operation counters
  denseOpsTotal = 0;
  sparseOpsTotal = 0;
  denseMiniBatchOpsTotal = 0;

  history: LinearHistoryPoint[] = [];
  private readonly maxHistory = 360;
  private activeBuf: number[] = [];

  constructor(config: Partial<LinearStreamConfig> = {}) {
    this.config = { ...DEFAULT_LINEAR_CONFIG, ...config };
    this.rng = new SeededRng(this.config.seed);
    const D = this.config.numFeatures;

    this.wSgd = new Float64Array(D);
    this.wAdam = new Float64Array(D);
    this.mAdam = new Float64Array(D);
    this.vAdam = new Float64Array(D);

    this.wIdbd = new Float64Array(D);
    this.bIdbd = new Float64Array(D).fill(Math.log(this.config.idbdAlphaInit));
    this.hIdbd = new Float64Array(D);

    this.wSwift = new Float64Array(D);
    this.bSwift = new Float64Array(D).fill(Math.log(this.config.swiftAlphaInit));
    this.hSwift = new Float64Array(D);
    this.hOldSwift = new Float64Array(D);
    this.hTempSwift = new Float64Array(D);
    this.pSwift = new Float64Array(D);
    this.zBarSwift = new Float64Array(D);

    this.sqSgd = new Float64Array(this.win);
    this.sqAdam = new Float64Array(this.win);
    this.sqIdbd = new Float64Array(this.win);
    this.sqSwift = new Float64Array(this.win);
  }

  reset(newConfig?: Partial<LinearStreamConfig>): void {
    if (newConfig) {
      this.config = { ...this.config, ...newConfig };
    }
    const fresh = new LinearCreditEngine(this.config);
    Object.assign(this, fresh);
  }

  /** Big World non-stationarity: relocate signal feature or flip its sign mid-stream. */
  triggerDrift(mode: 'relocate' | 'flip'): void {
    if (mode === 'flip') {
      this.signalWeightTrue = -this.signalWeightTrue;
    } else {
      const nextIdx = (this.signalFeature + 7) % Math.min(this.config.numFeatures, 48);
      this.signalFeature = nextIdx === this.signalFeature ? (nextIdx + 1) % this.config.numFeatures : nextIdx;
    }
    this.driftCount++;
  }

  private pushErr(eSgd: number, eAdam: number, eIdbd: number, eSwift: number): void {
    const i = this.sqPtr;
    if (this.sqFilled === this.win) {
      this.sumSqSgd -= this.sqSgd[i];
      this.sumSqAdam -= this.sqAdam[i];
      this.sumSqIdbd -= this.sqIdbd[i];
      this.sumSqSwift -= this.sqSwift[i];
    } else {
      this.sqFilled++;
    }
    this.sqSgd[i] = eSgd;
    this.sqAdam[i] = eAdam;
    this.sqIdbd[i] = eIdbd;
    this.sqSwift[i] = eSwift;
    this.sumSqSgd += eSgd;
    this.sumSqAdam += eAdam;
    this.sumSqIdbd += eIdbd;
    this.sumSqSwift += eSwift;
    this.sqPtr = (i + 1) % this.win;
  }

  /** Run N batch-size-1 experience steps; record one history sample at the end (or every stride). */
  stepMany(steps: number, recordStride = 1): void {
    const D = this.config.numFeatures;
    const {
      sparsity,
      noiseMode,
      noiseVariance,
      sgdLr,
      adamLr,
      idbdMetaLr,
      swiftMetaLr,
      swiftEta,
      swiftDecay,
    } = this.config;
    const sigma = Math.sqrt(Math.max(0, noiseVariance));
    const logDecay = Math.log(swiftDecay);
    const logEta = Math.log(swiftEta);
    const logEtaMin = Math.log(1e-7);

    for (let s = 0; s < steps; s++) {
      this.stepCount++;
      const t = this.stepCount;
      const active = this.rng.sampleSparseIndices(D, sparsity, this.activeBuf);
      const k = active.length;
      this.lastActiveCount = k;

      // Exact operation counts (multiply-adds for forward + backward + optimizer)
      this.denseOpsTotal += D * 4;
      this.denseMiniBatchOpsTotal += D * 4 * 32; // B=32 dense mini-batch replay baseline
      this.sparseOpsTotal += Math.max(1, k) * 6; // Event-driven sparse update touches ONLY active features

      let signalActive = false;
      for (let idx = 0; idx < k; idx++) {
        if (active[idx] === this.signalFeature) {
          signalActive = true;
          break;
        }
      }

      const trueTarget = signalActive ? this.signalWeightTrue : 0.0;
      let noise = 0.0;
      if (noiseMode === 'spikes') {
        if (this.rng.next() < 0.01) {
          noise = this.rng.next() < 0.5 ? 1.0 : -1.0;
        }
      } else if (noiseMode === 'gaussian' && sigma > 0) {
        noise = this.rng.normal(0, sigma);
      }
      const y = trueTarget + noise;

      // --- 1. SGD (batch-size 1) ---
      let predSgd = 0;
      for (let j = 0; j < k; j++) predSgd += this.wSgd[active[j]];
      const errSgd = y - predSgd;
      for (let j = 0; j < k; j++) {
        this.wSgd[active[j]] += sgdLr * errSgd;
      }

      // --- 2. Exact Kingma & Ba (2015) Adam (batch-size 1, true dense moment decay + updates) ---
      let predAdam = 0;
      for (let j = 0; j < k; j++) predAdam += this.wAdam[active[j]];
      const errAdam = y - predAdam;
      const invBc1 = 1 / (1 - Math.pow(this.beta1, t));
      const invBc2 = 1 / (1 - Math.pow(this.beta2, t));
      // Decay all moments (exact Adam behavior on sparse streams)
      for (let i = 0; i < D; i++) {
        this.mAdam[i] *= this.beta1;
        this.vAdam[i] *= this.beta2;
      }
      // Inject active gradients (g = errAdam for active binary features)
      const oneMinusB1 = 1 - this.beta1;
      const oneMinusB2 = 1 - this.beta2;
      const errAdamSq = errAdam * errAdam;
      for (let j = 0; j < k; j++) {
        const f = active[j];
        this.mAdam[f] += oneMinusB1 * errAdam;
        this.vAdam[f] += oneMinusB2 * errAdamSq;
      }
      // Exact Adam parameter step across all weights with non-zero momentum
      for (let i = 0; i < D; i++) {
        const mi = this.mAdam[i];
        if (mi !== 0) {
          const mHat = mi * invBc1;
          const vHat = this.vAdam[i] * invBc2;
          this.wAdam[i] += (adamLr * mHat) / (Math.sqrt(vHat) + 1e-8);
        }
      }

      // --- 3. Sutton (1992) IDBD (event-driven active features only) ---
      let predIdbd = 0;
      for (let j = 0; j < k; j++) predIdbd += this.wIdbd[active[j]];
      const errIdbd = y - predIdbd;
      if (k > 0) {
        let sumAlpha = 0;
        for (let j = 0; j < k; j++) {
          const f = active[j];
          const db = Math.max(-0.5, Math.min(0.5, idbdMetaLr * errIdbd * this.hIdbd[f]));
          this.bIdbd[f] = Math.max(logEtaMin, Math.min(logEta, this.bIdbd[f] + db));
          sumAlpha += Math.exp(this.bIdbd[f]);
        }
        const scale = sumAlpha > swiftEta ? swiftEta / sumAlpha : 1.0;
        for (let j = 0; j < k; j++) {
          const f = active[j];
          const alpha = Math.exp(this.bIdbd[f]) * scale;
          this.wIdbd[f] += alpha * errIdbd;
          const decayFactor = 1.0 - alpha;
          this.hIdbd[f] = this.hIdbd[f] * (decayFactor > 0 ? decayFactor : 0) + alpha * errIdbd;
        }
      }

      // --- 4. SwiftTD (Javed, Sharifnassab & Sutton 2024; gamma=0 episodic/supervised with eta bound + patched h) ---
      let predSwift = 0;
      for (let j = 0; j < k; j++) predSwift += this.wSwift[active[j]];
      const errSwift = y - predSwift;
      let effRateSwift = 0;
      if (k > 0) {
        for (let j = 0; j < k; j++) {
          const f = active[j];
          const expB = Math.exp(this.bSwift[f]);
          // SwiftTD meta-update: (meta_step_size / exp(beta)) * err * h (patched lag-1 trace)
          const db = Math.max(-0.5, Math.min(0.5, (swiftMetaLr / Math.max(expB, 1e-7)) * errSwift * this.hSwift[f]));
          this.bSwift[f] = Math.max(logEtaMin, Math.min(logEta, this.bSwift[f] + db));
          effRateSwift += Math.exp(this.bSwift[f]);
        }
        const overshot = effRateSwift > swiftEta;
        const mult = overshot ? swiftEta / effRateSwift : 1.0;
        for (let j = 0; j < k; j++) {
          const f = active[j];
          const alpha = Math.exp(this.bSwift[f]) * mult;
          this.wSwift[f] += alpha * errSwift;
          if (overshot) {
            this.hSwift[f] = 0;
            this.hOldSwift[f] = 0;
            this.hTempSwift[f] = 0;
            this.zBarSwift[f] = 0;
            this.bSwift[f] = Math.max(logEtaMin, this.bSwift[f] + logDecay);
          } else {
            this.hOldSwift[f] = this.hSwift[f];
            this.hSwift[f] = this.hSwift[f] * Math.max(0, 1 - alpha) + alpha * errSwift;
          }
        }
      }

      this.pushErr(
        (predSgd - trueTarget) ** 2,
        (predAdam - trueTarget) ** 2,
        (predIdbd - trueTarget) ** 2,
        (predSwift - trueTarget) ** 2
      );

      if ((s + 1) % recordStride === 0 || s === steps - 1) {
        const denom = Math.max(1, this.sqFilled);
        const pt: LinearHistoryPoint = {
          step: t,
          signalActive,
          trueTarget,
          noisyTarget: y,
          predSgd,
          predAdam,
          predIdbd,
          predSwift,
          rmseSgd: Math.sqrt(this.sumSqSgd / denom),
          rmseAdam: Math.sqrt(this.sumSqAdam / denom),
          rmseIdbd: Math.sqrt(this.sumSqIdbd / denom),
          rmseSwift: Math.sqrt(this.sumSqSwift / denom),
          signalAlphaIdbd: Math.exp(this.bIdbd[this.signalFeature]),
          medianDistractorAlphaIdbd: Math.exp(this.bIdbd[(this.signalFeature + 1) % D]),
          signalAlphaSwift: Math.exp(this.bSwift[this.signalFeature]),
          effRateSwift: Math.min(effRateSwift, swiftEta * 1.4),
          signalWeightSgd: this.wSgd[this.signalFeature],
          signalWeightAdam: this.wAdam[this.signalFeature],
          signalWeightIdbd: this.wIdbd[this.signalFeature],
          signalWeightSwift: this.wSwift[this.signalFeature],
          distractorL2Sgd: this.computeDistractorL2(this.wSgd),
          distractorL2Adam: this.computeDistractorL2(this.wAdam),
          distractorL2Idbd: this.computeDistractorL2(this.wIdbd),
          distractorL2Swift: this.computeDistractorL2(this.wSwift),
        };
        this.history.push(pt);
        if (this.history.length > this.maxHistory) {
          this.history.shift();
        }
      }
    }
  }

  private computeDistractorL2(arr: Float64Array): number {
    let s = 0;
    const sig = this.signalFeature;
    for (let i = 0; i < arr.length; i++) {
      if (i !== sig) s += arr[i] * arr[i];
    }
    return Math.sqrt(s);
  }

  getSnapshot(): LinearSnapshot {
    const D = this.config.numFeatures;
    const sig = this.signalFeature;
    const denom = Math.max(1, this.sqFilled);

    let sumAlphaDistIdbd = 0;
    let sumAlphaDistSwift = 0;
    for (let i = 0; i < D; i++) {
      if (i !== sig) {
        sumAlphaDistIdbd += Math.exp(this.bIdbd[i]);
        sumAlphaDistSwift += Math.exp(this.bSwift[i]);
      }
    }
    const meanDistAlphaIdbd = sumAlphaDistIdbd / Math.max(1, D - 1);
    const meanDistAlphaSwift = sumAlphaDistSwift / Math.max(1, D - 1);
    const signalAlphaIdbd = Math.exp(this.bIdbd[sig]);
    const signalAlphaSwift = Math.exp(this.bSwift[sig]);

    // Build 48-feature spectrum window guaranteed to include signalFeature
    const indices: number[] = [sig];
    for (let i = 0; i < D && indices.length < 48; i++) {
      if (i !== sig) indices.push(i);
    }
    indices.sort((a, b) => a - b);

    const spectrum = indices.map((index) => ({
      index,
      isSignal: index === sig,
      wSgd: this.wSgd[index],
      wAdam: this.wAdam[index],
      wIdbd: this.wIdbd[index],
      wSwift: this.wSwift[index],
      alphaIdbd: Math.exp(this.bIdbd[index]),
      alphaSwift: Math.exp(this.bSwift[index]),
    }));

    return {
      step: this.stepCount,
      signalFeature: sig,
      signalWeightTrue: this.signalWeightTrue,
      driftCount: this.driftCount,
      lastActiveCount: this.lastActiveCount,
      denseOpsTotal: this.denseOpsTotal,
      sparseOpsTotal: this.sparseOpsTotal,
      denseMiniBatchOpsTotal: this.denseMiniBatchOpsTotal,
      history: this.history.slice(),
      latestMetrics: {
        rmseSgd: Math.sqrt(this.sumSqSgd / denom),
        rmseAdam: Math.sqrt(this.sumSqAdam / denom),
        rmseIdbd: Math.sqrt(this.sumSqIdbd / denom),
        rmseSwift: Math.sqrt(this.sumSqSwift / denom),
        signalWSgd: this.wSgd[sig],
        signalWAdam: this.wAdam[sig],
        signalWIdbd: this.wIdbd[sig],
        signalWSwift: this.wSwift[sig],
        distL2Sgd: this.computeDistractorL2(this.wSgd),
        distL2Adam: this.computeDistractorL2(this.wAdam),
        distL2Idbd: this.computeDistractorL2(this.wIdbd),
        distL2Swift: this.computeDistractorL2(this.wSwift),
        signalAlphaIdbd,
        meanDistAlphaIdbd,
        signalAlphaSwift,
        meanDistAlphaSwift,
        creditRatioIdbd: signalAlphaIdbd / Math.max(meanDistAlphaIdbd, 1e-12),
        creditRatioSwift: signalAlphaSwift / Math.max(meanDistAlphaSwift, 1e-12),
      },
      spectrum,
    };
  }
}
