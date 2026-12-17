/**
 * Exact DPM++ 2M Karras Scheduler matching diffusers.DPMSolverMultistepScheduler
 * (algorithm_type="dpmsolver++", solver_order=2, solver_type="midpoint",
 *  use_karras_sigmas=True, lower_order_final=True, steps_offset=1, scaled_linear betas).
 */

export class DPMSolverMultistepKarras {
  constructor(cfg = {}) {
    this.numTrainTimesteps = cfg.num_train_timesteps ?? 1000;
    this.betaStart = cfg.beta_start ?? 0.00085;
    this.betaEnd = cfg.beta_end ?? 0.012;
    this.stepsOffset = cfg.steps_offset ?? 1;

    // scaled_linear betas
    const sqrtStart = Math.sqrt(this.betaStart);
    const sqrtEnd = Math.sqrt(this.betaEnd);
    this.alphasCumprod = new Float64Array(this.numTrainTimesteps);
    this.sigmasFull = new Float64Array(this.numTrainTimesteps);
    let prod = 1.0;
    for (let i = 0; i < this.numTrainTimesteps; i++) {
      const t = i / (this.numTrainTimesteps - 1);
      const b = Math.pow(sqrtStart + t * (sqrtEnd - sqrtStart), 2);
      prod *= 1.0 - b;
      this.alphasCumprod[i] = prod;
      this.sigmasFull[i] = Math.sqrt((1.0 - prod) / prod);
    }

    this.timesteps = [];
    this.sigmas = [];
    this.modelOutputs = [];
    this.lowerOrderNums = 0;
    this.initNoiseSigma = 1.0;
  }

  _sigmaToT(sigma) {
    // Log-sigma linear interpolation matching diffusers._sigma_to_t
    const logSigma = Math.log(Math.max(sigma, 1e-10));
    let lowIdx = 0;
    for (let i = 0; i < this.numTrainTimesteps - 1; i++) {
      if (logSigma >= Math.log(this.sigmasFull[i])) lowIdx = i;
    }
    const highIdx = Math.min(lowIdx + 1, this.numTrainTimesteps - 1);
    const logLow = Math.log(this.sigmasFull[lowIdx]);
    const logHigh = Math.log(this.sigmasFull[highIdx]);
    const w = highIdx === lowIdx ? 0 : Math.min(1, Math.max(0, (logLow - logSigma) / (logLow - logHigh)));
    return (1 - w) * lowIdx + w * highIdx;
  }

  setTimesteps(numInferenceSteps) {
    const N = Math.max(2, numInferenceSteps | 0);
    // Base linspace timesteps
    const baseTs = [];
    for (let i = 0; i < N; i++) {
      const t = Math.round(((this.numTrainTimesteps - 1) * (N - 1 - i)) / (N - 1));
      baseTs.push(t);
    }
    const baseSigmas = baseTs.map((t) => this.sigmasFull[t]);
    const sigmaMin = baseSigmas[baseSigmas.length - 1];
    const sigmaMax = baseSigmas[0];

    // Karras sigma schedule (rho = 7)
    const rho = 7.0;
    const minInvRho = Math.pow(sigmaMin, 1.0 / rho);
    const maxInvRho = Math.pow(sigmaMax, 1.0 / rho);
    const karrasSigmas = [];
    for (let i = 0; i < N; i++) {
      const ramp = i / (N - 1);
      karrasSigmas.push(Math.pow(maxInvRho + ramp * (minInvRho - maxInvRho), rho));
    }

    this.timesteps = karrasSigmas.map((s) => Math.round(this._sigmaToT(s)));
    this.sigmas = [...karrasSigmas, 0.0];
    this.initNoiseSigma = 1.0;
    this.modelOutputs = [];
    this.lowerOrderNums = 0;
  }

  // Deterministic Box-Muller Gaussian latents matching seeded PRNG
  static randomLatents(shape, seed, initSigma = 1.0) {
    const total = shape.reduce((a, b) => a * b, 1);
    const out = new Float32Array(total);
    let a = (seed >>> 0) || 1;
    const rand = () => {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    for (let i = 0; i < total; i += 2) {
      const u1 = Math.max(1e-7, rand());
      const u2 = rand();
      const r = Math.sqrt(-2.0 * Math.log(u1)) * initSigma;
      const th = 2.0 * Math.PI * u2;
      out[i] = r * Math.cos(th);
      if (i + 1 < total) out[i + 1] = r * Math.sin(th);
    }
    return out;
  }

  scaleModelInput(sample, stepIdx) {
    // DPMSolverMultistepScheduler does NOT scale input in diffusers (returns sample / sqrt(sigma^2 + 1) only for EDM; for VP/epsilon it's identity!)
    return sample;
  }

  step(modelOutput, stepIdx, sample) {
    const sigmaT = this.sigmas[stepIdx + 1];
    const sigmaS0 = this.sigmas[stepIdx];
    const alphaT = 1.0 / Math.sqrt(sigmaT * sigmaT + 1.0);
    const alphaS0 = 1.0 / Math.sqrt(sigmaS0 * sigmaS0 + 1.0);
    const sigT = sigmaT * alphaT;
    const sigS0 = sigmaS0 * alphaS0;

    // Convert epsilon prediction -> x0 prediction (dpmsolver++ data prediction)
    const x0 = new Float32Array(sample.length);
    for (let i = 0; i < sample.length; i++) {
      x0[i] = (sample[i] - sigS0 * modelOutput[i]) / alphaS0;
    }

    this.modelOutputs.push(x0);
    if (this.modelOutputs.length > 2) this.modelOutputs.shift();

    const isFinal = stepIdx === this.timesteps.length - 1;
    const prevSample = new Float32Array(sample.length);

    if (sigmaT === 0.0) {
      prevSample.set(x0);
      return prevSample;
    }

    const lamT = Math.log(alphaT) - Math.log(sigT);
    const lamS0 = Math.log(alphaS0) - Math.log(sigS0);
    const h = lamT - lamS0;

    const useFirstOrder = this.lowerOrderNums < 1 || isFinal;
    if (useFirstOrder) {
      const cSample = sigT / sigS0;
      const cX0 = alphaT * (1.0 - Math.exp(-h));
      for (let i = 0; i < sample.length; i++) {
        prevSample[i] = cSample * sample[i] + cX0 * x0[i];
      }
    } else {
      const sigmaS1 = this.sigmas[stepIdx - 1];
      const alphaS1 = 1.0 / Math.sqrt(sigmaS1 * sigmaS1 + 1.0);
      const sigS1 = sigmaS1 * alphaS1;
      const lamS1 = Math.log(alphaS1) - Math.log(sigS1);
      const h0 = lamS0 - lamS1;
      const r0 = h0 / h;
      const m0 = this.modelOutputs[this.modelOutputs.length - 1];
      const m1 = this.modelOutputs[this.modelOutputs.length - 2];

      const cSample = sigT / sigS0;
      const expNegH = Math.exp(-h);
      const cX0 = alphaT * (1.0 - expNegH);
      const inv2r0 = 1.0 / (2.0 * r0);
      for (let i = 0; i < sample.length; i++) {
        const d1 = (m0[i] - m1[i]) * inv2r0;
        prevSample[i] = cSample * sample[i] + cX0 * (m0[i] + d1);
      }
    }

    this.lowerOrderNums = Math.min(this.lowerOrderNums + 1, 2);
    return prevSample;
  }
}
