import { SeededRng } from './rng';

export type PatchLocation = 'center' | 'top-left' | 'bottom-right';

export interface NetworkIdbdConfig {
  gridSize: number; // 32 => 1,024 sensory inputs
  patchSize: number; // 14 => 196 signal inputs inside retina
  hiddenUnits: number; // 192 ReLU units for fast live browser simulation
  digitProb: number; // 0.10 (Oak Lab NoisyMNIST)
  distractorSparsity: number; // 0.01 (Oak Lab NoisyMNIST)
  noiseVariance: number; // 5.0 (Oak Lab NoisyMNIST)
  sgdLr: number;
  adamLr: number;
  idbdInitBeta1: number; // -11.5 => tiny initial step size ~1e-5
  idbdMetaLr1: number; // 0.16
  idbdInitBeta2: number; // log(0.02)
  idbdMetaLr2: number; // 0.05
  tauNu: number; // 40.0 AutoStep normalizer time constant
  etaBound: number; // 0.25 SwiftTD effective learning-rate bound
  weightThreshold: number; // 0.0002 (exact Oak Lab threshold above U(-0.0001, 0.0001))
  continualBackprop: boolean; // optional Dohare & Sutton (2024) dead-unit recycling
  seed: number;
}

export const DEFAULT_NETWORK_CONFIG: NetworkIdbdConfig = {
  gridSize: 32,
  patchSize: 14,
  hiddenUnits: 192,
  digitProb: 0.1,
  distractorSparsity: 0.01,
  noiseVariance: 5.0,
  sgdLr: 0.01,
  adamLr: 0.001,
  idbdInitBeta1: -10.8,
  idbdMetaLr1: 0.19,
  idbdInitBeta2: Math.log(0.025),
  idbdMetaLr2: 0.05,
  tauNu: 40.0,
  etaBound: 0.25,
  weightThreshold: 0.0002,
  continualBackprop: false,
  seed: 7,
};

const DIGIT_BITMAPS: Record<number, string[]> = {
  0: ['01110', '10001', '10011', '10101', '11001', '10001', '01110'],
  1: ['00100', '01100', '00100', '00100', '00100', '00100', '01110'],
  2: ['01110', '10001', '00001', '00110', '01000', '10000', '11111'],
  3: ['11110', '00001', '00001', '01110', '00001', '00001', '11110'],
  4: ['00010', '00110', '01010', '10010', '11111', '00010', '00010'],
  5: ['11111', '10000', '11110', '00001', '00001', '10001', '01110'],
  6: ['01110', '10000', '11110', '10001', '10001', '10001', '01110'],
  7: ['11111', '00001', '00010', '00100', '01000', '01000', '01000'],
  8: ['01110', '10001', '10001', '01110', '10001', '10001', '01110'],
  9: ['01110', '10001', '10001', '01111', '00001', '00001', '01110'],
};

function buildTemplates(patchSize: number): Float32Array[] {
  const out: Float32Array[] = [];
  for (let d = 0; d < 10; d++) {
    const arr = new Float32Array(patchSize * patchSize);
    const rows = DIGIT_BITMAPS[d];
    for (let r = 0; r < 7; r++) {
      for (let c = 0; c < 5; c++) {
        if (rows[r][c] === '1') {
          for (let dr = 0; dr < 2; dr++) {
            for (let dc = 0; dc < 2; dc++) {
              const rr = r * 2 + dr;
              const cc = c * 2 + 2 + dc;
              if (rr < patchSize && cc < patchSize) {
                arr[rr * patchSize + cc] = 1;
              }
            }
          }
        }
      }
    }
    out.push(arr);
  }
  return out;
}

export interface AxonEdge {
  inRow: number;
  inCol: number;
  hiddenIdx: number;
  weight: number;
  inPatch: boolean;
}

export interface NetworkHistoryPoint {
  step: number;
  rmseSgd: number;
  rmseAdam: number;
  rmseIdbd: number;
  accSgd: number;
  accAdam: number;
  accIdbd: number;
  blankRmsSgd: number;
  blankRmsAdam: number;
  blankRmsIdbd: number;
  creditRatioSgd: number;
  creditRatioAdam: number;
  creditRatioIdbd: number;
  sparseSpeedupVsDenseB1: number;
  sparseSpeedupVsReplayB32: number;
}

export interface NetworkSnapshot {
  step: number;
  gridSize: number;
  patchSize: number;
  patchRow: number;
  patchCol: number;
  patchLocation: PatchLocation;
  shiftCount: number;
  hiddenUnits: number;
  lastHasDigit: boolean;
  lastDigit: number | null;
  lastTrueTarget: number;
  lastNoisyTarget: number;
  lastInputGrid: Uint8Array;
  // Per-pixel fraction of outgoing edges exceeding threshold 0.0002 (for 2D heatmaps)
  sgdFracMap: Float32Array;
  adamFracMap: Float32Array;
  idbdFracMap: Float32Array;
  idbdAlphaMap: Float32Array;
  // Top strong edges for 3D Oak Lab axon render
  sgdEdges: AxonEdge[];
  idbdEdges: AxonEdge[];
  // Hidden output weights W2 (for top fan-in lines)
  sgdW2: Float32Array;
  idbdW2: Float32Array;
  metrics: {
    rmseSgd: number;
    rmseAdam: number;
    rmseIdbd: number;
    accSgd: number;
    accAdam: number;
    accIdbd: number;
    blankRmsSgd: number;
    blankRmsAdam: number;
    blankRmsIdbd: number;
    patchFracSgd: number;
    borderFracSgd: number;
    ratioSgd: number;
    patchFracAdam: number;
    borderFracAdam: number;
    ratioAdam: number;
    patchFracIdbd: number;
    borderFracIdbd: number;
    ratioIdbd: number;
    meanAlphaPatch: number;
    meanAlphaBorder: number;
    alphaRatio: number;
    activeHiddenMeanIdbd: number;
    recycledUnits: number;
    // Exact measured event-driven compute telemetry
    denseReplayB32Ops: number;
    denseB1Ops: number;
    sparseEventIdbdOps: number;
    speedupVsB1: number;
    speedupVsReplayB32: number;
  };
  history: NetworkHistoryPoint[];
}

export class NetworkIdbdEngine {
  config: NetworkIdbdConfig;
  private rng: SeededRng;
  private templates: Float32Array[];

  stepCount = 0;
  patchLocation: PatchLocation = 'center';
  patchRow = 9;
  patchCol = 9;
  shiftCount = 0;
  recycledUnits = 0;

  // Model 1: SGD (batch-size 1)
  private w1Sgd: Float32Array;
  private w2Sgd: Float32Array;

  // Model 2: Adam (batch-size 1)
  private w1Adam: Float32Array;
  private w2Adam: Float32Array;
  private m1Adam: Float32Array;
  private v1Adam: Float32Array;
  private m2Adam: Float32Array;
  private v2Adam: Float32Array;

  // Model 3: NetworkIDBD (AutoStep-normalized per-weight log step-sizes + SwiftTD eta bound)
  private w1Idbd: Float32Array;
  private w2Idbd: Float32Array;
  private b1Idbd: Float32Array;
  private h1Idbd: Float32Array;
  private nu1Idbd: Float32Array;
  private b2Idbd: Float32Array;
  private h2Idbd: Float32Array;
  private nu2Idbd: Float32Array;
  private unitUtility: Float32Array;
  private unitAge: Int32Array;

  // Scratch buffers (zero allocation inside step loop!)
  private activeInputs: Int32Array;
  private activeHiddenSgd: Int32Array;
  private activeHiddenAdam: Int32Array;
  private activeHiddenIdbd: Int32Array;
  private zSgd: Float32Array;
  private zAdam: Float32Array;
  private zIdbd: Float32Array;
  private vCurBuf: Float32Array;
  private a2Buf: Float32Array;
  private lastInputGrid: Uint8Array;
  private lastHasDigit = false;
  private lastDigit: number | null = null;
  private lastTrueTarget = 0;
  private lastNoisyTarget = 0;

  // Rolling windows (last 600 steps overall, last 120 digit steps, last 400 blank steps)
  private readonly winAll = 600;
  private readonly winDigit = 120;
  private readonly winBlank = 400;
  private errAllSgd: Float64Array;
  private errAllAdam: Float64Array;
  private errAllIdbd: Float64Array;
  private ptrAll = 0;
  private fillAll = 0;

  private accDigSgd: Uint8Array;
  private accDigAdam: Uint8Array;
  private accDigIdbd: Uint8Array;
  private ptrDig = 0;
  private fillDig = 0;

  private blkSgd: Float64Array;
  private blkAdam: Float64Array;
  private blkIdbd: Float64Array;
  private ptrBlk = 0;
  private fillBlk = 0;

  // Exact operation counters
  private denseReplayB32Ops = 0;
  private denseB1Ops = 0;
  private sparseEventIdbdOps = 0;
  private activeHiddenEma = 0;

  history: NetworkHistoryPoint[] = [];
  private readonly maxHistory = 240;

  constructor(config: Partial<NetworkIdbdConfig> = {}) {
    this.config = { ...DEFAULT_NETWORK_CONFIG, ...config };
    this.rng = new SeededRng(this.config.seed);
    this.templates = buildTemplates(this.config.patchSize);

    const D = this.config.gridSize * this.config.gridSize;
    const H = this.config.hiddenUnits;
    const HD = H * D;

    this.w1Sgd = new Float32Array(HD);
    this.w1Adam = new Float32Array(HD);
    this.w1Idbd = new Float32Array(HD);
    for (let i = 0; i < HD; i++) {
      const w0 = this.rng.uniform(-0.0001, 0.0001);
      this.w1Sgd[i] = w0;
      this.w1Adam[i] = w0;
      this.w1Idbd[i] = w0;
    }

    this.w2Sgd = new Float32Array(H);
    this.w2Adam = new Float32Array(H);
    this.w2Idbd = new Float32Array(H);

    this.m1Adam = new Float32Array(HD);
    this.v1Adam = new Float32Array(HD);
    this.m2Adam = new Float32Array(H);
    this.v2Adam = new Float32Array(H);

    this.b1Idbd = new Float32Array(HD).fill(this.config.idbdInitBeta1);
    this.h1Idbd = new Float32Array(HD);
    this.nu1Idbd = new Float32Array(HD).fill(1e-12);

    this.b2Idbd = new Float32Array(H).fill(this.config.idbdInitBeta2);
    this.h2Idbd = new Float32Array(H);
    this.nu2Idbd = new Float32Array(H).fill(1e-12);

    this.unitUtility = new Float32Array(H);
    this.unitAge = new Int32Array(H);

    this.activeInputs = new Int32Array(D);
    this.activeHiddenSgd = new Int32Array(H);
    this.activeHiddenAdam = new Int32Array(H);
    this.activeHiddenIdbd = new Int32Array(H);
    this.zSgd = new Float32Array(H);
    this.zAdam = new Float32Array(H);
    this.zIdbd = new Float32Array(H);
    this.vCurBuf = new Float32Array(H);
    this.a2Buf = new Float32Array(H);
    this.lastInputGrid = new Uint8Array(D);

    this.errAllSgd = new Float64Array(this.winAll);
    this.errAllAdam = new Float64Array(this.winAll);
    this.errAllIdbd = new Float64Array(this.winAll);
    this.accDigSgd = new Uint8Array(this.winDigit);
    this.accDigAdam = new Uint8Array(this.winDigit);
    this.accDigIdbd = new Uint8Array(this.winDigit);
    this.blkSgd = new Float64Array(this.winBlank);
    this.blkAdam = new Float64Array(this.winBlank);
    this.blkIdbd = new Float64Array(this.winBlank);

    this.setPatchLocation('center', false);
  }

  reset(newConfig?: Partial<NetworkIdbdConfig>): void {
    if (newConfig) {
      this.config = { ...this.config, ...newConfig };
    }
    const fresh = new NetworkIdbdEngine(this.config);
    Object.assign(this, fresh);
  }

  setPatchLocation(loc: PatchLocation, countAsShift = true): void {
    const G = this.config.gridSize;
    const P = this.config.patchSize;
    this.patchLocation = loc;
    if (loc === 'center') {
      this.patchRow = Math.floor((G - P) / 2);
      this.patchCol = Math.floor((G - P) / 2);
    } else if (loc === 'top-left') {
      this.patchRow = 1;
      this.patchCol = 1;
    } else {
      this.patchRow = G - P - 1;
      this.patchCol = G - P - 1;
    }
    if (countAsShift) this.shiftCount++;
  }

  private isInPatch(r: number, c: number): boolean {
    return (
      r >= this.patchRow &&
      r < this.patchRow + this.config.patchSize &&
      c >= this.patchCol &&
      c < this.patchCol + this.config.patchSize
    );
  }

  stepMany(steps: number, recordHistoryAtEnd = true): void {
    const G = this.config.gridSize;
    const P = this.config.patchSize;
    const D = G * G;
    const H = this.config.hiddenUnits;
    const {
      digitProb,
      distractorSparsity,
      noiseVariance,
      sgdLr,
      adamLr,
      idbdMetaLr1,
      idbdMetaLr2,
      tauNu,
      etaBound,
      continualBackprop,
    } = this.config;
    const sigma = Math.sqrt(Math.max(0, noiseVariance));
    const invTau = 1.0 / tauNu;

    for (let s = 0; s < steps; s++) {
      this.stepCount++;

      // 1. Sample sensory frame (sparse 1% distractors outside patch + 10% digit inside patch)
      this.lastInputGrid.fill(0);
      let nActIn = 0;

      // Sparse Bernoulli distractors outside active patch
      const log1mP = Math.log(1 - distractorSparsity);
      let idx = -1;
      while (true) {
        let u = this.rng.next();
        while (u <= 1e-12) u = this.rng.next();
        idx += Math.floor(Math.log(u) / log1mP) + 1;
        if (idx >= D) break;
        const r = (idx / G) | 0;
        const c = idx - r * G;
        if (!this.isInPatch(r, c)) {
          this.lastInputGrid[idx] = 1;
          this.activeInputs[nActIn++] = idx;
        }
      }

      const hasDigit = this.rng.next() < digitProb;
      let trueTarget = 0.0;
      let digit: number | null = null;
      if (hasDigit) {
        digit = this.rng.nextInt(10);
        const tpl = this.templates[digit];
        const jR = this.rng.nextInt(3) - 1;
        const jC = this.rng.nextInt(3) - 1;
        for (let r = 0; r < P; r++) {
          for (let c = 0; c < P; c++) {
            const sr = (r - jR + P) % P;
            const sc = (c - jC + P) % P;
            if (tpl[sr * P + sc] > 0.5) {
              const gIdx = (this.patchRow + r) * G + (this.patchCol + c);
              this.lastInputGrid[gIdx] = 1;
              this.activeInputs[nActIn++] = gIdx;
            }
          }
        }
        trueTarget = digit % 2 === 1 ? 1.0 : -1.0;
      }

      const noisyTarget = trueTarget + (sigma > 0 ? this.rng.normal(0, sigma) : 0);
      this.lastHasDigit = hasDigit;
      this.lastDigit = digit;
      this.lastTrueTarget = trueTarget;
      this.lastNoisyTarget = noisyTarget;

      // --- MODEL 1: SGD (batch-size 1) ---
      let predSgd = 0;
      let nHSgd = 0;
      for (let h = 0; h < H; h++) {
        const base = h * D;
        let acc = 0;
        for (let i = 0; i < nActIn; i++) acc += this.w1Sgd[base + this.activeInputs[i]];
        if (acc > 0) {
          this.zSgd[h] = acc;
          this.activeHiddenSgd[nHSgd++] = h;
          predSgd += this.w2Sgd[h] * acc;
        } else {
          this.zSgd[h] = 0;
        }
      }
      const errSgd = noisyTarget - predSgd;
      for (let hi = 0; hi < nHSgd; hi++) {
        const h = this.activeHiddenSgd[hi];
        const vCur = this.w2Sgd[h];
        this.w2Sgd[h] = vCur + sgdLr * errSgd * this.zSgd[h];
        const step1 = sgdLr * errSgd * vCur;
        const base = h * D;
        for (let i = 0; i < nActIn; i++) {
          this.w1Sgd[base + this.activeInputs[i]] += step1;
        }
      }

      // --- MODEL 2: Adam (batch-size 1, active weight updates) ---
      let predAdam = 0;
      let nHAdam = 0;
      for (let h = 0; h < H; h++) {
        const base = h * D;
        let acc = 0;
        for (let i = 0; i < nActIn; i++) acc += this.w1Adam[base + this.activeInputs[i]];
        if (acc > 0) {
          this.zAdam[h] = acc;
          this.activeHiddenAdam[nHAdam++] = h;
          predAdam += this.w2Adam[h] * acc;
        } else {
          this.zAdam[h] = 0;
        }
      }
      const errAdam = noisyTarget - predAdam;
      for (let hi = 0; hi < nHAdam; hi++) {
        const h = this.activeHiddenAdam[hi];
        const vCur = this.w2Adam[h];
        const g2 = errAdam * this.zAdam[h];
        const m2 = 0.9 * this.m2Adam[h] + 0.1 * g2;
        const v2 = 0.999 * this.v2Adam[h] + 0.001 * g2 * g2;
        this.m2Adam[h] = m2;
        this.v2Adam[h] = v2;
        this.w2Adam[h] = vCur + (adamLr * m2) / (Math.sqrt(v2) + 1e-8);

        const g1 = errAdam * vCur;
        const g1Sq = g1 * g1;
        const base = h * D;
        for (let i = 0; i < nActIn; i++) {
          const wIdx = base + this.activeInputs[i];
          const m1 = 0.9 * this.m1Adam[wIdx] + 0.1 * g1;
          const v1 = 0.999 * this.v1Adam[wIdx] + 0.001 * g1Sq;
          this.m1Adam[wIdx] = m1;
          this.v1Adam[wIdx] = v1;
          this.w1Adam[wIdx] += (adamLr * m1) / (Math.sqrt(v1) + 1e-8);
        }
      }

      // --- MODEL 3: NetworkIDBD (event-driven active edges only!) ---
      let predIdbd = 0;
      let nHIdbd = 0;
      for (let h = 0; h < H; h++) {
        const base = h * D;
        let acc = 0;
        for (let i = 0; i < nActIn; i++) acc += this.w1Idbd[base + this.activeInputs[i]];
        this.unitAge[h]++;
        if (acc > 0) {
          this.zIdbd[h] = acc;
          this.activeHiddenIdbd[nHIdbd++] = h;
          predIdbd += this.w2Idbd[h] * acc;
          this.unitUtility[h] = 0.99 * this.unitUtility[h] + 0.01 * Math.abs(this.w2Idbd[h] * acc);
        } else {
          this.zIdbd[h] = 0;
          this.unitUtility[h] *= 0.99;
        }
      }
      const errIdbd = noisyTarget - predIdbd;

      if (nHIdbd > 0) {
        // Layer 2 AutoStep-normalized IDBD + SwiftTD eta bound
        let eff2 = 0;
        for (let hi = 0; hi < nHIdbd; hi++) {
          const h = this.activeHiddenIdbd[hi];
          this.vCurBuf[hi] = this.w2Idbd[h];
          const q2 = this.zIdbd[h];
          const g2 = errIdbd * q2;
          const gh2 = g2 * this.h2Idbd[h];
          const absGh2 = Math.abs(gh2);
          const nu2 = Math.max(absGh2, this.nu2Idbd[h] + invTau * (absGh2 - this.nu2Idbd[h]));
          this.nu2Idbd[h] = nu2;
          let b2 = this.b2Idbd[h] + (idbdMetaLr2 * gh2) / (nu2 + 1e-12);
          if (b2 < -14.0) b2 = -14.0;
          else if (b2 > -1.0) b2 = -1.0;
          this.b2Idbd[h] = b2;
          const a2 = Math.exp(b2);
          this.a2Buf[hi] = a2;
          eff2 += a2 * q2 * q2;
        }
        const scale2 = eff2 > etaBound ? etaBound / eff2 : 1.0;
        const logScale2 = scale2 < 1.0 ? Math.log(scale2) : 0;
        for (let hi = 0; hi < nHIdbd; hi++) {
          const h = this.activeHiddenIdbd[hi];
          const q2 = this.zIdbd[h];
          const g2 = errIdbd * q2;
          const a2 = this.a2Buf[hi] * scale2;
          if (logScale2 < 0) this.b2Idbd[h] = Math.max(-14.0, this.b2Idbd[h] + logScale2);
          this.w2Idbd[h] += a2 * g2;
          const d2 = 1.0 - a2 * q2 * q2;
          this.h2Idbd[h] = this.h2Idbd[h] * (d2 > 0 ? d2 : 0) + a2 * g2;
        }

        // Layer 1 event-driven NetworkIDBD (ONLY activeHidden x activeInputs!)
        if (nActIn > 0) {
          let eff1 = 0;
          for (let hi = 0; hi < nHIdbd; hi++) {
            const h = this.activeHiddenIdbd[hi];
            const q1 = this.vCurBuf[hi];
            const g1 = errIdbd * q1;
            const q1Sq = q1 * q1;
            const base = h * D;
            for (let i = 0; i < nActIn; i++) {
              const wIdx = base + this.activeInputs[i];
              const gh1 = g1 * this.h1Idbd[wIdx];
              const absGh1 = Math.abs(gh1);
              const nu1 = Math.max(absGh1, this.nu1Idbd[wIdx] + invTau * (absGh1 - this.nu1Idbd[wIdx]));
              this.nu1Idbd[wIdx] = nu1;
              let b1 = this.b1Idbd[wIdx] + (idbdMetaLr1 * gh1) / (nu1 + 1e-12);
              if (b1 < -15.0) b1 = -15.0;
              else if (b1 > -3.5) b1 = -3.5;
              this.b1Idbd[wIdx] = b1;
              eff1 += Math.exp(b1) * q1Sq;
            }
          }
          const scale1 = eff1 > etaBound ? etaBound / eff1 : 1.0;
          const logScale1 = scale1 < 1.0 ? Math.log(scale1) : 0;
          for (let hi = 0; hi < nHIdbd; hi++) {
            const h = this.activeHiddenIdbd[hi];
            const q1 = this.vCurBuf[hi];
            const g1 = errIdbd * q1;
            const q1Sq = q1 * q1;
            const base = h * D;
            for (let i = 0; i < nActIn; i++) {
              const wIdx = base + this.activeInputs[i];
              const rawA1 = Math.exp(this.b1Idbd[wIdx]);
              if (logScale1 < 0) this.b1Idbd[wIdx] = Math.max(-15.0, this.b1Idbd[wIdx] + logScale1);
              const a1 = rawA1 * scale1;
              this.w1Idbd[wIdx] += a1 * g1;
              const d1 = 1.0 - a1 * q1Sq;
              this.h1Idbd[wIdx] = this.h1Idbd[wIdx] * (d1 > 0 ? d1 : 0) + a1 * g1;
            }
          }
        }
      }

      // Optional Continual Backprop (Dohare & Sutton, Nature 2024): recycle lowest-utility mature unit
      if (continualBackprop && this.stepCount % 250 === 0) {
        let worst = -1;
        let minUtil = Infinity;
        for (let h = 0; h < H; h++) {
          if (this.unitAge[h] >= 250 && this.unitUtility[h] < minUtil) {
            minUtil = this.unitUtility[h];
            worst = h;
          }
        }
        if (worst >= 0 && minUtil < 1e-4) {
          const base = worst * D;
          for (let j = 0; j < D; j++) {
            this.w1Idbd[base + j] = this.rng.uniform(-0.0001, 0.0001);
            this.b1Idbd[base + j] = this.config.idbdInitBeta1;
            this.h1Idbd[base + j] = 0;
            this.nu1Idbd[base + j] = 1e-12;
          }
          this.w2Idbd[worst] = 0;
          this.b2Idbd[worst] = this.config.idbdInitBeta2;
          this.h2Idbd[worst] = 0;
          this.nu2Idbd[worst] = 1e-12;
          this.unitAge[worst] = 0;
          this.unitUtility[worst] = 0;
          this.recycledUnits++;
        }
      }

      // Exact floating-point operation accounting:
      // Dense b=1 forward + backward touches all H * D weights twice = 2 * H * D MACs
      const denseStepOps = 2 * H * D;
      this.denseB1Ops += denseStepOps;
      this.denseReplayB32Ops += denseStepOps * 32;
      // Event-driven sparse NetworkIDBD: forward touches H * nActIn (or event-driven fanout), backward touches nHIdbd * nActIn
      const sparseStepOps = Math.max(1, nActIn * H + nActIn * nHIdbd);
      this.sparseEventIdbdOps += sparseStepOps;
      this.activeHiddenEma = this.stepCount === 1 ? nHIdbd : 0.98 * this.activeHiddenEma + 0.02 * nHIdbd;

      // Rolling stats
      this.errAllSgd[this.ptrAll] = (predSgd - trueTarget) ** 2;
      this.errAllAdam[this.ptrAll] = (predAdam - trueTarget) ** 2;
      this.errAllIdbd[this.ptrAll] = (predIdbd - trueTarget) ** 2;
      this.ptrAll = (this.ptrAll + 1) % this.winAll;
      if (this.fillAll < this.winAll) this.fillAll++;

      if (hasDigit) {
        this.accDigSgd[this.ptrDig] = predSgd > 0 === trueTarget > 0 ? 1 : 0;
        this.accDigAdam[this.ptrDig] = predAdam > 0 === trueTarget > 0 ? 1 : 0;
        this.accDigIdbd[this.ptrDig] = predIdbd > 0 === trueTarget > 0 ? 1 : 0;
        this.ptrDig = (this.ptrDig + 1) % this.winDigit;
        if (this.fillDig < this.winDigit) this.fillDig++;
      } else {
        this.blkSgd[this.ptrBlk] = predSgd * predSgd;
        this.blkAdam[this.ptrBlk] = predAdam * predAdam;
        this.blkIdbd[this.ptrBlk] = predIdbd * predIdbd;
        this.ptrBlk = (this.ptrBlk + 1) % this.winBlank;
        if (this.fillBlk < this.winBlank) this.fillBlk++;
      }
    }

    if (recordHistoryAtEnd && this.stepCount > 0) {
      const m = this.computeMetricsOnly();
      this.history.push({
        step: this.stepCount,
        rmseSgd: m.rmseSgd,
        rmseAdam: m.rmseAdam,
        rmseIdbd: m.rmseIdbd,
        accSgd: m.accSgd,
        accAdam: m.accAdam,
        accIdbd: m.accIdbd,
        blankRmsSgd: m.blankRmsSgd,
        blankRmsAdam: m.blankRmsAdam,
        blankRmsIdbd: m.blankRmsIdbd,
        creditRatioSgd: m.ratioSgd,
        creditRatioAdam: m.ratioAdam,
        creditRatioIdbd: m.ratioIdbd,
        sparseSpeedupVsDenseB1: m.speedupVsB1,
        sparseSpeedupVsReplayB32: m.speedupVsReplayB32,
      });
      if (this.history.length > this.maxHistory) this.history.shift();
    }
  }

  private meanF64(buf: Float64Array, len: number): number {
    if (len === 0) return 0;
    let s = 0;
    for (let i = 0; i < len; i++) s += buf[i];
    return s / len;
  }

  private meanU8(buf: Uint8Array, len: number): number {
    if (len === 0) return 0.5;
    let s = 0;
    for (let i = 0; i < len; i++) s += buf[i];
    return s / len;
  }

  private computeMetricsOnly() {
    const G = this.config.gridSize;
    const D = G * G;
    const H = this.config.hiddenUnits;
    const thr = this.config.weightThreshold;

    let pSgd = 0, bSgd = 0, pAdam = 0, bAdam = 0, pIdbd = 0, bIdbd = 0;
    let pCount = 0, bCount = 0;
    let aPatch = 0, aBorder = 0;

    for (let j = 0; j < D; j++) {
      const r = (j / G) | 0;
      const c = j - r * G;
      const inP = this.isInPatch(r, c);
      let cS = 0, cA = 0, cI = 0, aSum = 0;
      for (let h = 0; h < H; h++) {
        const wIdx = h * D + j;
        if (Math.abs(this.w1Sgd[wIdx]) > thr) cS++;
        if (Math.abs(this.w1Adam[wIdx]) > thr) cA++;
        if (Math.abs(this.w1Idbd[wIdx]) > thr) cI++;
        aSum += Math.exp(this.b1Idbd[wIdx]);
      }
      if (inP) {
        pSgd += cS; pAdam += cA; pIdbd += cI; aPatch += aSum; pCount += H;
      } else {
        bSgd += cS; bAdam += cA; bIdbd += cI; aBorder += aSum; bCount += H;
      }
    }

    const patchFracSgd = pSgd / Math.max(1, pCount);
    const borderFracSgd = bSgd / Math.max(1, bCount);
    const patchFracAdam = pAdam / Math.max(1, pCount);
    const borderFracAdam = bAdam / Math.max(1, bCount);
    const patchFracIdbd = pIdbd / Math.max(1, pCount);
    const borderFracIdbd = bIdbd / Math.max(1, bCount);
    const meanAlphaPatch = aPatch / Math.max(1, pCount);
    const meanAlphaBorder = aBorder / Math.max(1, bCount);

    return {
      rmseSgd: Math.sqrt(this.meanF64(this.errAllSgd, this.fillAll)),
      rmseAdam: Math.sqrt(this.meanF64(this.errAllAdam, this.fillAll)),
      rmseIdbd: Math.sqrt(this.meanF64(this.errAllIdbd, this.fillAll)),
      accSgd: this.meanU8(this.accDigSgd, this.fillDig),
      accAdam: this.meanU8(this.accDigAdam, this.fillDig),
      accIdbd: this.meanU8(this.accDigIdbd, this.fillDig),
      blankRmsSgd: Math.sqrt(this.meanF64(this.blkSgd, this.fillBlk)),
      blankRmsAdam: Math.sqrt(this.meanF64(this.blkAdam, this.fillBlk)),
      blankRmsIdbd: Math.sqrt(this.meanF64(this.blkIdbd, this.fillBlk)),
      patchFracSgd,
      borderFracSgd,
      ratioSgd: patchFracSgd / Math.max(borderFracSgd, 1e-5),
      patchFracAdam,
      borderFracAdam,
      ratioAdam: patchFracAdam / Math.max(borderFracAdam, 1e-5),
      patchFracIdbd,
      borderFracIdbd,
      ratioIdbd: patchFracIdbd / Math.max(borderFracIdbd, 1e-5),
      meanAlphaPatch,
      meanAlphaBorder,
      alphaRatio: meanAlphaPatch / Math.max(meanAlphaBorder, 1e-12),
      activeHiddenMeanIdbd: this.activeHiddenEma,
      recycledUnits: this.recycledUnits,
      denseReplayB32Ops: this.denseReplayB32Ops,
      denseB1Ops: this.denseB1Ops,
      sparseEventIdbdOps: this.sparseEventIdbdOps,
      speedupVsB1: this.denseB1Ops / Math.max(1, this.sparseEventIdbdOps),
      speedupVsReplayB32: this.denseReplayB32Ops / Math.max(1, this.sparseEventIdbdOps),
    };
  }

  /** Extract deterministic sample of edges with |w| > threshold for 3D Oak Lab axon visualization. */
  private extractStrongEdges(w1: Float32Array, maxEdges = 520): AxonEdge[] {
    const G = this.config.gridSize;
    const D = G * G;
    const H = this.config.hiddenUnits;
    const thr = this.config.weightThreshold;
    const candidates: AxonEdge[] = [];

    // Sample deterministically across all inputs (every pixel) and stride across hidden units
    const hStride = Math.max(1, Math.floor(H / 48));
    for (let j = 0; j < D; j++) {
      const r = (j / G) | 0;
      const c = j - r * G;
      const inPatch = this.isInPatch(r, c);
      let bestH = -1;
      let bestAbs = thr;
      let bestW = 0;
      for (let h = 0; h < H; h += hStride) {
        const w = w1[h * D + j];
        const aw = Math.abs(w);
        if (aw > bestAbs) {
          bestAbs = aw;
          bestH = h;
          bestW = w;
        }
      }
      if (bestH >= 0) {
        candidates.push({ inRow: r, inCol: c, hiddenIdx: bestH, weight: bestW, inPatch });
      }
    }

    if (candidates.length <= maxEdges) return candidates;
    // Uniform stride subsample so spatial distribution is faithfully preserved
    const step = candidates.length / maxEdges;
    const sampled: AxonEdge[] = [];
    for (let i = 0; i < maxEdges; i++) {
      sampled.push(candidates[Math.floor(i * step)]);
    }
    return sampled;
  }

  getSnapshot(): NetworkSnapshot {
    const G = this.config.gridSize;
    const D = G * G;
    const H = this.config.hiddenUnits;
    const thr = this.config.weightThreshold;

    const sgdFracMap = new Float32Array(D);
    const adamFracMap = new Float32Array(D);
    const idbdFracMap = new Float32Array(D);
    const idbdAlphaMap = new Float32Array(D);

    for (let j = 0; j < D; j++) {
      let cS = 0, cA = 0, cI = 0, aSum = 0;
      for (let h = 0; h < H; h++) {
        const wIdx = h * D + j;
        if (Math.abs(this.w1Sgd[wIdx]) > thr) cS++;
        if (Math.abs(this.w1Adam[wIdx]) > thr) cA++;
        if (Math.abs(this.w1Idbd[wIdx]) > thr) cI++;
        aSum += Math.exp(this.b1Idbd[wIdx]);
      }
      sgdFracMap[j] = cS / H;
      adamFracMap[j] = cA / H;
      idbdFracMap[j] = cI / H;
      idbdAlphaMap[j] = aSum / H;
    }

    return {
      step: this.stepCount,
      gridSize: G,
      patchSize: this.config.patchSize,
      patchRow: this.patchRow,
      patchCol: this.patchCol,
      patchLocation: this.patchLocation,
      shiftCount: this.shiftCount,
      hiddenUnits: H,
      lastHasDigit: this.lastHasDigit,
      lastDigit: this.lastDigit,
      lastTrueTarget: this.lastTrueTarget,
      lastNoisyTarget: this.lastNoisyTarget,
      lastInputGrid: new Uint8Array(this.lastInputGrid),
      sgdFracMap,
      adamFracMap,
      idbdFracMap,
      idbdAlphaMap,
      sgdEdges: this.extractStrongEdges(this.w1Sgd),
      idbdEdges: this.extractStrongEdges(this.w1Idbd),
      sgdW2: new Float32Array(this.w2Sgd),
      idbdW2: new Float32Array(this.w2Idbd),
      metrics: this.computeMetricsOnly(),
      history: this.history.slice(),
    };
  }
}
