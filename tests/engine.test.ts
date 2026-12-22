import { describe, expect, it } from 'vitest';
import { LinearCreditEngine } from '../src/engine/linearStream';
import { NetworkIdbdEngine } from '../src/engine/networkIdbd';
import {
  runAlternatingStressTest,
  runCorrelatedChainControl,
  runIssue2AnalyticalProof,
  runNonSparseOvershootOrderCheck,
} from '../src/engine/swifttdIssue2';

describe('Lab 1: Oak Lab 4,096-feature noisy linear stream', () => {
  it('IDBD and SwiftTD crush SGD and Adam on variance-5 Gaussian noise', () => {
    const engine = new LinearCreditEngine({ numFeatures: 4096, noiseVariance: 5.0, seed: 42 });
    engine.stepMany(25000, 500);
    const snap = engine.getSnapshot();
    const m = snap.latestMetrics;

    // IDBD & SwiftTD should have dramatically lower RMSE vs true predictable signal than SGD & Adam
    expect(m.rmseIdbd).toBeLessThan(m.rmseSgd * 0.45);
    expect(m.rmseSwift).toBeLessThan(m.rmseSgd * 0.45);
    expect(m.rmseIdbd).toBeLessThan(m.rmseAdam * 0.35);

    // Distractor weight pollution L2 norm should be much lower for IDBD & SwiftTD
    expect(m.distL2Idbd).toBeLessThan(m.distL2Sgd * 0.35);
    expect(m.distL2Swift).toBeLessThan(m.distL2Adam * 0.35);

    // Signal-to-distractor step-size ratio should strongly favor feature 0
    expect(m.creditRatioIdbd).toBeGreaterThan(5);
    expect(m.creditRatioSwift).toBeGreaterThan(3);

    // Event-driven sparse op count must be at least 15x lower than dense batch-size 1
    expect(snap.denseOpsTotal / snap.sparseOpsTotal).toBeGreaterThan(15);
  });

  it('tracks non-stationary Big World signal relocation and sign flip online', () => {
    const engine = new LinearCreditEngine({ numFeatures: 1024, noiseVariance: 2.0, seed: 11 });
    engine.stepMany(22000, 1000);
    const beforeW = engine.getSnapshot().latestMetrics.signalWIdbd;
    expect(beforeW).toBeGreaterThan(0.6);

    // Flip true signal weight from +1 to -1
    engine.triggerDrift('flip');
    engine.stepMany(20000, 1000);
    const afterFlip = engine.getSnapshot().latestMetrics.signalWIdbd;
    expect(afterFlip).toBeLessThan(-0.6);

    // Relocate signal to a new feature index
    engine.triggerDrift('relocate');
    engine.stepMany(26000, 1000);
    const afterReloc = engine.getSnapshot();
    expect(afterReloc.driftCount).toBe(2);
    expect(Math.abs(afterReloc.latestMetrics.signalWIdbd - afterReloc.signalWeightTrue)).toBeLessThan(0.45);
  });
});

describe('Lab 2: Non-linear NetworkIDBD on NoisyMNIST sensory stream', () => {
  it('concentrates outgoing weight growth inside the center digit patch and keeps blank RMS near zero', () => {
    const engine = new NetworkIdbdEngine({ hiddenUnits: 192, seed: 7 });
    engine.stepMany(16000, true);
    const snap = engine.getSnapshot();
    const m = snap.metrics;

    // NetworkIDBD achieves strong digit accuracy while suppressing border distractor pollution
    expect(m.accIdbd).toBeGreaterThan(0.8);
    expect(m.ratioIdbd).toBeGreaterThan(5.0);
    expect(m.ratioIdbd).toBeGreaterThan(m.ratioSgd * 4.0);
    expect(m.ratioIdbd).toBeGreaterThan(m.ratioAdam * 4.0);

    // Blank-step hallucination RMS is dramatically lower than SGD and Adam
    expect(m.blankRmsIdbd).toBeLessThan(m.blankRmsSgd * 0.35);
    expect(m.blankRmsIdbd).toBeLessThan(m.blankRmsAdam * 0.15);

    // Meta-learned step-size alpha is significantly higher in the digit patch than border
    expect(m.alphaRatio).toBeGreaterThan(4.0);

    // Event-driven sparse ops achieve >30x reduction vs dense b=1 and >1000x vs dense replay B=32
    expect(m.speedupVsB1).toBeGreaterThan(30);
    expect(m.speedupVsReplayB32).toBeGreaterThan(1000);
  }, 20000);

  it('adapts credit when digit patch relocates mid-stream (Big World spatial shift)', () => {
    const engine = new NetworkIdbdEngine({ hiddenUnits: 128, seed: 19, continualBackprop: true });
    engine.stepMany(6000, true);
    engine.setPatchLocation('top-left', true);
    engine.stepMany(12000, true);
    const snap = engine.getSnapshot();

    expect(snap.patchLocation).toBe('top-left');
    expect(snap.shiftCount).toBe(1);
    expect(snap.metrics.accIdbd).toBeGreaterThan(0.75);
    expect(snap.metrics.alphaRatio).toBeGreaterThan(2.5);
  }, 20000);
});

describe('Lab 3: kjaved0/swifttd Issue #2 exact reproduction and verification', () => {
  it('reproduces the exact 3-step analytical sign inversion at t=3', () => {
    const proof = runIssue2AnalyticalProof();

    // t=1: delta - v_delta = +1, h = +0.5
    expect(proof.original[1].deltaMinusVDelta).toBeCloseTo(1.0, 10);
    expect(proof.original[1].hAfterLoop1).toBeCloseTo(0.5, 10);
    expect(proof.original[1].pAfterLoop2).toBeCloseTo(0.0, 10);
    expect(proof.patched[1].pAfterLoop2).toBeCloseTo(0.5, 10);

    // t=2: delta - v_delta = -1.25
    expect(proof.original[2].deltaMinusVDelta).toBeCloseTo(-1.25, 10);
    expect(proof.original[2].dBeta).toBeCloseTo(0.0, 10);
    expect(proof.patched[2].dBeta).toBeCloseTo(-0.01953125, 10);

    // t=3: original flips sign (+139/8192 > 0), patched decreases step size (-(139/16384)*exp(5/256) < 0)
    expect(proof.original[3].dBeta).toBeCloseTo(proof.exactExpectedOrigDBeta3, 10);
    expect(proof.original[3].dBeta).toBeGreaterThan(0);
    expect(proof.patched[3].dBeta).toBeCloseTo(proof.exactExpectedPatchedDBeta3, 10);
    expect(proof.patched[3].dBeta).toBeLessThan(0);
  });

  it('prevents step-size blowup on alternating-sign errors without regressing correlated TD chains', () => {
    const alt = runAlternatingStressTest(200, 0.04, 0.15);
    // Original drives alpha UP under pure zero-mean alternating noise; patched shrinks alpha DOWN
    expect(alt.finalOrigAlpha).toBeGreaterThan(0.15);
    expect(alt.finalPatchedAlpha).toBeLessThan(0.03);
    expect(alt.tailPatchedRmse).toBeLessThan(alt.tailOrigRmse * 0.4);

    // Correlated Markov chain control shows zero regression with the fix
    const chain = runCorrelatedChainControl(240, 0.03);
    expect(chain.tailPatchedRmse).toBeLessThanOrEqual(chain.tailOrigRmse + 0.08);
  });

  it('verifies SwiftTDNonSparse overshoot-reset ordering mismatch against SwiftTDBinaryFeatures', () => {
    const check = runNonSparseOvershootOrderCheck();
    // Unaligned non-sparse mutates p before zeroing h, while aligned zeroes h before p += h * x
    expect(check.alignedPAfterOvershoot).toBeLessThan(Math.abs(check.origPAfterOvershoot));
  });
});
