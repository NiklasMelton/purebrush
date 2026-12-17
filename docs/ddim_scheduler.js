/**
 * Exact deterministic DDIM Trailing Scheduler matching diffusers.DDIMScheduler
 * (timestep_spacing="trailing", clip_sample=False, set_alpha_to_one=False,
 *  prediction_type="epsilon", scaled_linear betas, eta=0.0).
 */

export class DDIMTrailingScheduler {
  constructor(cfg = {}) {
    this.numTrainTimesteps = cfg.num_train_timesteps ?? 1000;
    this.betaStart = cfg.beta_start ?? 0.00085;
    this.betaEnd = cfg.beta_end ?? 0.012;

    const sqrtStart = Math.sqrt(this.betaStart);
    const sqrtEnd = Math.sqrt(this.betaEnd);
    this.alphasCumprod = new Float64Array(this.numTrainTimesteps);
    let prod = 1.0;
    for (let i = 0; i < this.numTrainTimesteps; i++) {
      const t = i / (this.numTrainTimesteps - 1);
      const b = Math.pow(sqrtStart + t * (sqrtEnd - sqrtStart), 2);
      prod *= 1.0 - b;
      this.alphasCumprod[i] = prod;
    }

    this.finalAlphaCumprod = this.alphasCumprod[0];
    this.timesteps = [];
    this.numInferenceSteps = 8;
    this.initNoiseSigma = 1.0;
  }

  setTimesteps(numInferenceSteps) {
    const N = Math.max(1, numInferenceSteps | 0);
    this.numInferenceSteps = N;
    const stepRatio = this.numTrainTimesteps / N;
    const ts = [];
    for (let i = 0; i < N; i++) {
      const t = Math.round(this.numTrainTimesteps - i * stepRatio) - 1;
      ts.push(Math.max(0, Math.min(this.numTrainTimesteps - 1, t)));
    }
    this.timesteps = ts;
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

  step(modelOutput, stepIdx, sample) {
    const t = this.timesteps[stepIdx];
    const prevT = t - Math.floor(this.numTrainTimesteps / this.numInferenceSteps);

    const alphaProdT = this.alphasCumprod[t];
    const alphaProdTPrev = prevT >= 0 ? this.alphasCumprod[prevT] : this.finalAlphaCumprod;
    const betaProdT = 1.0 - alphaProdT;

    const sqrtAlphaT = Math.sqrt(alphaProdT);
    const sqrtBetaT = Math.sqrt(betaProdT);
    const sqrtAlphaPrev = Math.sqrt(alphaProdTPrev);
    const sqrtOneMinusAlphaPrev = Math.sqrt(1.0 - alphaProdTPrev);

    const prevSample = new Float32Array(sample.length);
    for (let i = 0; i < sample.length; i++) {
      const eps = modelOutput[i];
      const predX0 = (sample[i] - sqrtBetaT * eps) / sqrtAlphaT;
      prevSample[i] = sqrtAlphaPrev * predX0 + sqrtOneMinusAlphaPrev * eps;
    }
    return prevSample;
  }
}
