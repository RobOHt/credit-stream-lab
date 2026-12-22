export class SeededRng {
  private state: number;
  private spareGaussian: number | null = null;

  constructor(seed: number) {
    this.state = seed >>> 0;
    if (this.state === 0) this.state = 0x6d2b79f5;
  }

  /** Uniform float in [0, 1) using Mulberry32. */
  next(): number {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Uniform float in [min, max). */
  uniform(min: number, max: number): number {
    return min + (max - min) * this.next();
  }

  /** Uniform integer in [0, bound). */
  nextInt(bound: number): number {
    return Math.floor(this.next() * bound);
  }

  /** Standard normal N(0, 1) via Box-Muller transform. */
  normal(mean = 0, std = 1): number {
    if (this.spareGaussian !== null) {
      const z = this.spareGaussian;
      this.spareGaussian = null;
      return mean + std * z;
    }
    let u1 = this.next();
    while (u1 <= 1e-12) u1 = this.next();
    const u2 = this.next();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    const z0 = mag * Math.cos(2.0 * Math.PI * u2);
    const z1 = mag * Math.sin(2.0 * Math.PI * u2);
    this.spareGaussian = z1;
    return mean + std * z0;
  }

  /**
   * Event-driven geometric-skip Bernoulli(p) sampler over [0, n).
   * Runs in O(n * p) expected time instead of O(n), enabling 4,096-feature
   * sparse streams at >50,000 batch-size-1 steps/sec in the browser.
   */
  sampleSparseIndices(n: number, p: number, out: number[]): number[] {
    out.length = 0;
    if (p <= 0) return out;
    if (p >= 1) {
      for (let i = 0; i < n; i++) out.push(i);
      return out;
    }
    const log1mP = Math.log(1 - p);
    let i = -1;
    while (true) {
      let u = this.next();
      while (u <= 1e-12) u = this.next();
      const skip = Math.floor(Math.log(u) / log1mP);
      i += skip + 1;
      if (i >= n) break;
      out.push(i);
    }
    return out;
  }
}
