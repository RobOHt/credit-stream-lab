import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { LinearCreditEngine } from '../src/engine/linearStream';
import { NetworkIdbdEngine } from '../src/engine/networkIdbd';
import {
  runAlternatingStressTest,
  runCorrelatedChainControl,
  runIssue2AnalyticalProof,
} from '../src/engine/swifttdIssue2';

const SEEDS = [7, 19, 42, 73, 101];

function mean(vals: number[]): number {
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}

function std(vals: number[]): number {
  const m = mean(vals);
  return Math.sqrt(vals.reduce((a, b) => a + (b - m) ** 2, 0) / vals.length);
}

console.log('Running 5-seed reproducible benchmarks...');

// 1. Linear 4,096-feature noisy stream (25,000 steps per seed)
const linRows = SEEDS.map((seed) => {
  const eng = new LinearCreditEngine({ numFeatures: 4096, noiseVariance: 5.0, seed });
  eng.stepMany(25000, 2500);
  const s = eng.getSnapshot();
  return {
    seed,
    ...s.latestMetrics,
    sparseSpeedupVsB1: s.denseOpsTotal / s.sparseOpsTotal,
    sparseSpeedupVsReplayB32: s.denseMiniBatchOpsTotal / s.sparseOpsTotal,
  };
});

// 2. Non-linear NetworkIDBD on NoisyMNIST (15,000 steps per seed, H=192)
const netRows = SEEDS.map((seed) => {
  const eng = new NetworkIdbdEngine({ hiddenUnits: 192, seed });
  eng.stepMany(15000, true);
  const s = eng.getSnapshot();
  return {
    seed,
    ...s.metrics,
  };
});

// 3. SwiftTD Issue #2 analytical & stream checks
const proof = runIssue2AnalyticalProof();
const alt = runAlternatingStressTest(200, 0.04, 0.15);
const chain = runCorrelatedChainControl(240, 0.03);

const summary = {
  generatedAt: new Date().toISOString(),
  seeds: SEEDS,
  linear4096: {
    stepsPerSeed: 25000,
    noiseVariance: 5.0,
    sgd: {
      rmseMean: mean(linRows.map((r) => r.rmseSgd)),
      rmseStd: std(linRows.map((r) => r.rmseSgd)),
      distL2Mean: mean(linRows.map((r) => r.distL2Sgd)),
      signalWMean: mean(linRows.map((r) => r.signalWSgd)),
    },
    adam: {
      rmseMean: mean(linRows.map((r) => r.rmseAdam)),
      rmseStd: std(linRows.map((r) => r.rmseAdam)),
      distL2Mean: mean(linRows.map((r) => r.distL2Adam)),
      signalWMean: mean(linRows.map((r) => r.signalWAdam)),
    },
    idbd: {
      rmseMean: mean(linRows.map((r) => r.rmseIdbd)),
      rmseStd: std(linRows.map((r) => r.rmseIdbd)),
      distL2Mean: mean(linRows.map((r) => r.distL2Idbd)),
      signalWMean: mean(linRows.map((r) => r.signalWIdbd)),
      creditRatioMean: mean(linRows.map((r) => r.creditRatioIdbd)),
    },
    swiftTd: {
      rmseMean: mean(linRows.map((r) => r.rmseSwift)),
      rmseStd: std(linRows.map((r) => r.rmseSwift)),
      distL2Mean: mean(linRows.map((r) => r.distL2Swift)),
      signalWMean: mean(linRows.map((r) => r.signalWSwift)),
      creditRatioMean: mean(linRows.map((r) => r.creditRatioSwift)),
    },
    sparseSpeedupVsB1Mean: mean(linRows.map((r) => r.sparseSpeedupVsB1)),
    sparseSpeedupVsReplayB32Mean: mean(linRows.map((r) => r.sparseSpeedupVsReplayB32)),
  },
  noisyMnist: {
    stepsPerSeed: 15000,
    gridSize: 32,
    patchSize: 14,
    hiddenUnits: 192,
    noiseVariance: 5.0,
    sgd: {
      rmseMean: mean(netRows.map((r) => r.rmseSgd)),
      accMean: mean(netRows.map((r) => r.accSgd)),
      blankRmsMean: mean(netRows.map((r) => r.blankRmsSgd)),
      patchFracMean: mean(netRows.map((r) => r.patchFracSgd)),
      borderFracMean: mean(netRows.map((r) => r.borderFracSgd)),
      ratioMean: mean(netRows.map((r) => r.ratioSgd)),
    },
    adam: {
      rmseMean: mean(netRows.map((r) => r.rmseAdam)),
      accMean: mean(netRows.map((r) => r.accAdam)),
      blankRmsMean: mean(netRows.map((r) => r.blankRmsAdam)),
      patchFracMean: mean(netRows.map((r) => r.patchFracAdam)),
      borderFracMean: mean(netRows.map((r) => r.borderFracAdam)),
      ratioMean: mean(netRows.map((r) => r.ratioAdam)),
    },
    networkIdbd: {
      rmseMean: mean(netRows.map((r) => r.rmseIdbd)),
      accMean: mean(netRows.map((r) => r.accIdbd)),
      blankRmsMean: mean(netRows.map((r) => r.blankRmsIdbd)),
      patchFracMean: mean(netRows.map((r) => r.patchFracIdbd)),
      borderFracMean: mean(netRows.map((r) => r.borderFracIdbd)),
      ratioMean: mean(netRows.map((r) => r.ratioIdbd)),
      alphaRatioMean: mean(netRows.map((r) => r.alphaRatio)),
    },
    sparseSpeedupVsB1Mean: mean(netRows.map((r) => r.speedupVsB1)),
    sparseSpeedupVsReplayB32Mean: mean(netRows.map((r) => r.speedupVsReplayB32)),
  },
  swifttdIssue2: {
    step3OrigDBeta: proof.original[3].dBeta,
    step3PatchedDBeta: proof.patched[3].dBeta,
    alternating200: {
      finalOrigAlpha: alt.finalOrigAlpha,
      finalPatchedAlpha: alt.finalPatchedAlpha,
      tailOrigRmse: alt.tailOrigRmse,
      tailPatchedRmse: alt.tailPatchedRmse,
    },
    correlatedChain240: {
      tailOrigRmse: chain.tailOrigRmse,
      tailPatchedRmse: chain.tailPatchedRmse,
    },
  },
};

const outPath = resolve(process.cwd(), 'src/data/benchmarks.json');
writeFileSync(outPath, JSON.stringify(summary, null, 2) + '\n', 'utf-8');
console.log('Saved verified benchmark results to', outPath);
console.log(JSON.stringify(summary, null, 2));
