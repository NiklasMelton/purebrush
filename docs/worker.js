/**
 * PureBrush Browser Inference Web Worker (Stage 1: ONNX Runtime Web WebGPU/WASM,
 * Stage 2: Pure-Brushstroke Differentiable Vectorizer in pure JS).
 */
import { ClipTokenizer } from "./clip_tokenizer.js";
import { DDIMTrailingScheduler } from "./ddim_scheduler.js";
import { vectorizeImageDiff } from "./diff_vectorizer.js";
import { unpackPGQ } from "./pgq_unpack.js";

const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
const CACHE_NAME = "purebrush-onnx-v6";
const IS_LOCAL = typeof location !== "undefined" && ["localhost", "127.0.0.1", "0.0.0.0"].includes(location.hostname);

let ort = null;
let tokenizer = null;
let sessText = null;
let sessUnet = null;
let sessVae = null;
let activeBackend = "wasm";
let loadedBaseUrl = null;
let loadedTier = null;
let loadTimeS = 0;

const MODEL_TIERS = {
  small:  { tePgq: "text_encoder.onnx_data.pgq",      unetPgq: "unet_q4.onnx_data.pgq",   label: "Small (556 MB)" },
  medium: { tePgq: "text_encoder.onnx_data.pgq",      unetPgq: "unet.onnx_data.pgq",      label: "Medium (816 MB)" },
  large:  { tePgq: "text_encoder_int8.onnx_data.pgq", unetPgq: "unet_int8.onnx_data.pgq", label: "Large (988 MB)" },
};

function post(type, payload = {}) {
  self.postMessage({ type, ...payload });
}

async function detectWebGPU() {
  if (typeof navigator === "undefined" || !navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch (_) {
    return false;
  }
}

async function fetchWithCacheAndProgress(url, label, fileIndex, totalFiles) {
  let cache = null;
  if (!IS_LOCAL) {
    try {
      if (typeof caches !== "undefined") cache = await caches.open(CACHE_NAME);
    } catch (_) {}
  }

  if (cache) {
    const cached = await cache.match(url);
    if (cached && cached.ok) {
      post("download_progress", {
        label: `${label} (cached)`,
        fileIndex,
        totalFiles,
        loaded: 1,
        total: 1,
        cached: true,
      });
      return new Uint8Array(await cached.arrayBuffer());
    }
  }

  const resp = await fetch(url, { mode: "cors" });
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${label} (${resp.status} ${resp.statusText}) from ${url}`);
  }

  const total = Number(resp.headers.get("Content-Length") || 0);
  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    if (cache) {
      try { await cache.put(url, new Response(buf)); } catch (_) {}
    }
    return buf;
  }

  const reader = resp.body.getReader();
  let out = total > 0 ? new Uint8Array(total) : null;
  const chunks = out ? null : [];
  let loaded = 0;
  let lastEmit = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (out) {
      if (loaded + value.byteLength <= out.byteLength) {
        out.set(value, loaded);
      } else {
        const grown = new Uint8Array(loaded + value.byteLength);
        grown.set(out.subarray(0, loaded), 0);
        grown.set(value, loaded);
        out = grown;
      }
    } else {
      chunks.push(value);
    }
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastEmit > 120) {
      lastEmit = now;
      post("download_progress", { label, fileIndex, totalFiles, loaded, total, cached: false });
    }
  }
  post("download_progress", { label, fileIndex, totalFiles, loaded, total: total || loaded, cached: false });

  if (!out) {
    out = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      out.set(c, offset);
      offset += c.byteLength;
    }
  } else if (loaded < out.byteLength) {
    out = out.slice(0, loaded);
  }

  // Avoid cloning >200 MB buffers into Cache API (triggers renderer OOM/IPC crash on large weights);
  // large files still benefit from the browser's native HTTP disk cache.
  if (cache && loaded <= 200 * 1024 * 1024) {
    try {
      await cache.put(
        url,
        new Response(out, { headers: { "Content-Type": "application/octet-stream", "Content-Length": String(loaded) } })
      );
    } catch (_) {
      // Quota exceeded or opaque storage; continue without caching
    }
  }
  return out;
}

async function createSession(modelBytes, preferWebGPU, label, externalData = null) {
  const eps = preferWebGPU ? ["webgpu", "wasm"] : ["wasm"];
  // Disable graph optimization for large weight-compressed models so ORT's ConstantFolding
  // does not expand 860M FP16 weights into 3.44 GB of FP32 inside the 32-bit WASM heap.
  const optLevel = label === "unet" ? "disabled" : "all";
  const baseOpts = {
    graphOptimizationLevel: optLevel,
    ...(externalData ? { externalData } : {}),
  };
  try {
    const sess = await ort.InferenceSession.create(modelBytes, {
      ...baseOpts,
      executionProviders: eps,
    });
    return { sess, ep: preferWebGPU ? "webgpu" : "wasm" };
  } catch (err) {
    if (preferWebGPU) {
      console.warn(`[PureBrush] WebGPU failed for ${label}, falling back to WASM:`, err);
      const sess = await ort.InferenceSession.create(modelBytes, {
        ...baseOpts,
        executionProviders: ["wasm"],
      });
      return { sess, ep: "wasm" };
    }
    throw err;
  }
}

async function loadModels({ modelBaseUrl, tokenizerUrl, modelSize = "medium", forceWasm = false }) {
  const t0 = performance.now();
  const base = modelBaseUrl.replace(/\/+$/, "");
  const tierKey = MODEL_TIERS[modelSize] ? modelSize : "medium";
  const tier = MODEL_TIERS[tierKey];

  if (sessText && sessUnet && sessVae && loadedBaseUrl === base && loadedTier === tierKey) {
    post("ready", {
      device: activeBackend === "webgpu" ? "WebGPU (Browser GPU)" : "WebAssembly (Browser CPU)",
      load_time_s: loadTimeS,
      tier: tierKey,
    });
    return;
  }

  // Release any previously loaded sessions before switching tiers
  sessText = null;
  sessUnet = null;
  sessVae = null;
  loadedTier = null;

  post("status", { message: "Loading ONNX Runtime Web..." });
  if (!ort) {
    ort = await import(`${ORT_CDN}ort.webgpu.min.mjs`);
    ort.env.wasm.wasmPaths = ORT_CDN;
    ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 4);
    ort.env.logLevel = "error";
  }

  const hasWebGPU = !forceWasm && (await detectWebGPU());
  post("status", {
    message: hasWebGPU ? "WebGPU detected — loading tokenizer & models..." : "WebGPU unavailable — using WASM CPU backend...",
  });

  if (!tokenizer) {
    const tokResp = await fetch(tokenizerUrl);
    if (!tokResp.ok) throw new Error(`Failed to load tokenizer (${tokResp.status})`);
    tokenizer = new ClipTokenizer(await tokResp.json());
  }

  // Load, unpack PGQ -> FP16, and initialize each model sequentially to minimize peak RAM
  let teBytes = await fetchWithCacheAndProgress(`${base}/text_encoder.onnx`, "CLIP Text Encoder Graph", 1, 5);
  let tePgq = await fetchWithCacheAndProgress(`${base}/${tier.tePgq}`, `CLIP Weights (${tier.label})`, 2, 5);
  post("status", { message: "Unpacking & initializing CLIP Text Encoder..." });
  let teData = unpackPGQ(tePgq);
  tePgq = null;
  const rTe = await createSession(teBytes, hasWebGPU, "text_encoder", [
    { path: "text_encoder.onnx_data", data: teData },
  ]);
  teBytes = null;
  teData = null;
  sessText = rTe.sess;

  let vaeBytes = await fetchWithCacheAndProgress(`${base}/taesd_decoder.onnx`, "TAESD Decoder", 3, 5);
  post("status", { message: "Initializing TAESD Decoder..." });
  const rVae = await createSession(vaeBytes, hasWebGPU, "taesd_decoder");
  vaeBytes = null;
  sessVae = rVae.sess;

  let unetBytes = await fetchWithCacheAndProgress(`${base}/unet.onnx`, "PureBrush UNet Graph", 4, 5);
  let unetPgq = await fetchWithCacheAndProgress(`${base}/${tier.unetPgq}`, `UNet Weights (${tier.label})`, 5, 5);
  post("status", { message: "Unpacking & initializing PureBrush UNet..." });
  let unetData = unpackPGQ(unetPgq);
  unetPgq = null;
  await new Promise((r) => setTimeout(r, 50));
  const rUnet = await createSession(unetBytes, hasWebGPU, "unet", [
    { path: "unet.onnx_data", data: unetData },
  ]);
  unetBytes = null;
  unetData = null;
  sessUnet = rUnet.sess;
  activeBackend = rUnet.ep;
  loadedBaseUrl = base;
  loadedTier = tierKey;
  loadTimeS = Math.round(((performance.now() - t0) / 1000) * 100) / 100;

  post("ready", {
    device: activeBackend === "webgpu" ? "WebGPU (Browser GPU)" : "WebAssembly (Browser CPU)",
    load_time_s: loadTimeS,
    tier: tierKey,
  });
}

async function decodeLatentToRGB(latentData, latH, latW) {
  const latTensor = new ort.Tensor("float32", latentData, [1, 4, latH, latW]);
  const out = await sessVae.run({ latent: latTensor });
  const img = out.image.data; // [1, 3, H, W] in [-1, 1]
  const H = latH * 8;
  const W = latW * 8;
  const hw = H * W;

  const rgbFloat = new Float32Array(hw * 3);
  for (let i = 0; i < hw; i++) {
    rgbFloat[i * 3] = Math.min(1, Math.max(0, (img[i] + 1.0) * 0.5));
    rgbFloat[i * 3 + 1] = Math.min(1, Math.max(0, (img[hw + i] + 1.0) * 0.5));
    rgbFloat[i * 3 + 2] = Math.min(1, Math.max(0, (img[2 * hw + i] + 1.0) * 0.5));
  }
  return { rgbFloat, H, W };
}

const DETAIL_PRESETS = {
  standard: { nBroad: 100, broadSteps: 50, nMid: 180, midSteps: 55, nFine: 240, fineSteps: 55, nMicro: 380, microSteps: 65, microRes: 256 },
  high:     { nBroad: 100, broadSteps: 55, nMid: 200, midSteps: 65, nFine: 340, fineSteps: 80, nMicro: 600, microSteps: 100, microRes: 256 },
  ultra:    { nBroad: 110, broadSteps: 60, nMid: 220, midSteps: 70, nFine: 420, fineSteps: 100, nMicro: 900, microSteps: 120, microRes: 320 },
};

async function generate({ prompt, steps = 8, cfg = 1.0, seed = 2026, detail = "high" }) {
  if (!sessText || !sessUnet || !sessVae) {
    throw new Error("Models are not loaded yet.");
  }

  const t0 = performance.now();
  const res = 512;
  const latH = res / 8; // 64
  const latW = res / 8; // 64
  const latSize = 4 * latH * latW;
  const useCfg = cfg > 1.001;

  post("progress", { phase: "Stage 1: Encoding prompt...", step: 0, total_steps: steps });

  // 1. Encode prompt (batch=1 when CFG=1.0 for Hyper-SD; batch=2 if CFG>1.0)
  const condIds = tokenizer.encode(prompt);
  let encHidden;
  if (useCfg) {
    const uncondIds = tokenizer.encode("");
    const batchIds = new Int32Array(2 * 77);
    batchIds.set(uncondIds, 0);
    batchIds.set(condIds, 77);
    const teOut = await sessText.run({ input_ids: new ort.Tensor("int32", batchIds, [2, 77]) });
    encHidden = teOut.last_hidden_state; // [2, 77, 768]
  } else {
    const teOut = await sessText.run({ input_ids: new ort.Tensor("int32", condIds, [1, 77]) });
    encHidden = teOut.last_hidden_state; // [1, 77, 768]
  }

  // 2. DDIM trailing diffusion loop (Hyper-SD 8-step)
  const scheduler = new DDIMTrailingScheduler();
  scheduler.setTimesteps(steps);
  let latents = DDIMTrailingScheduler.randomLatents([1, 4, latH, latW], seed, scheduler.initNoiseSigma);
  const latentInput2 = useCfg ? new Float32Array(2 * latSize) : null;

  for (let i = 0; i < scheduler.timesteps.length; i++) {
    const tVal = scheduler.timesteps[i];
    const curStep = i + 1;
    post("progress", { phase: `Stage 1: Planning scene (${curStep}/${steps})`, step: curStep, total_steps: steps });

    let noisePred;
    if (useCfg) {
      latentInput2.set(latents, 0);
      latentInput2.set(latents, latSize);
      const unetOut = await sessUnet.run({
        sample: new ort.Tensor("float32", latentInput2, [2, 4, latH, latW]),
        timestep: new ort.Tensor("float32", new Float32Array([tVal]), [1]),
        encoder_hidden_states: encHidden,
      });
      const pred = unetOut.noise_pred.data;
      noisePred = new Float32Array(latSize);
      for (let k = 0; k < latSize; k++) {
        const u = pred[k];
        const c = pred[latSize + k];
        noisePred[k] = u + cfg * (c - u);
      }
    } else {
      const unetOut = await sessUnet.run({
        sample: new ort.Tensor("float32", latents, [1, 4, latH, latW]),
        timestep: new ort.Tensor("float32", new Float32Array([tVal]), [1]),
        encoder_hidden_states: encHidden,
      });
      noisePred = unetOut.noise_pred.data;
    }

    latents = scheduler.step(noisePred, i, latents);
  }

  // Final decode
  const finalPlan = await decodeLatentToRGB(latents, latH, latW);
  const t1 = performance.now();
  const stage1S = Math.round(((t1 - t0) / 1000) * 100) / 100;

  post("plan", { stage1_s: stage1S });

  // 3. Stage 2: Pure-Brushstroke Differentiable Vectorizer (streaming batches live)
  const preset = DETAIL_PRESETS[detail] || DETAIL_PRESETS.high;
  const vecRes = vectorizeImageDiff(finalPlan.rgbFloat, finalPlan.H, finalPlan.W, {
    ...preset,
    seed: 42,
    onProgress: (msg) => post("progress", { phase: `Stage 2: ${msg}` }),
    onStrokes: (batch, phaseLabel) => post("strokes", { strokes: batch, phase: phaseLabel }),
  });

  const t2 = performance.now();
  const stage2S = Math.round(((t2 - t1) / 1000) * 100) / 100;
  const totalS = Math.round(((t2 - t0) / 1000) * 100) / 100;
  const jsonKb = Math.round((JSON.stringify(vecRes.doc).length / 1024) * 10) / 10;

  post("done", {
    doc: vecRes.doc,
    timings: {
      stage1_s: stage1S,
      stage2_s: stage2S,
      total_s: totalS,
    },
    stats: {
      n_strokes: vecRes.doc.strokes.length,
      json_kb: jsonKb,
      mode: "pure_brushstrokes",
      seed,
      steps,
      cfg,
      device: activeBackend === "webgpu" ? "WebGPU" : "WASM CPU",
    },
  });
}

function vectorizePlan({ rgbFloat, H, W, detail = "high", stage1_s = 0, deviceLabel = "HF Cloud", seed = 2026, steps = 8, cfg = 1.0 }) {
  const t1 = performance.now();
  post("plan", { stage1_s });

  const preset = DETAIL_PRESETS[detail] || DETAIL_PRESETS.high;
  const vecRes = vectorizeImageDiff(rgbFloat, H, W, {
    ...preset,
    seed: 42,
    onProgress: (msg) => post("progress", { phase: `Stage 2: ${msg}` }),
    onStrokes: (batch, phaseLabel) => post("strokes", { strokes: batch, phase: phaseLabel }),
  });

  const stage2S = Math.round(((performance.now() - t1) / 1000) * 100) / 100;
  const totalS = Math.round((stage1_s + stage2S) * 100) / 100;
  const jsonKb = Math.round((JSON.stringify(vecRes.doc).length / 1024) * 10) / 10;

  post("done", {
    doc: vecRes.doc,
    timings: {
      stage1_s,
      stage2_s: stage2S,
      total_s: totalS,
    },
    stats: {
      n_strokes: vecRes.doc.strokes.length,
      json_kb: jsonKb,
      mode: "pure_brushstrokes",
      seed,
      steps,
      cfg,
      device: deviceLabel,
    },
  });
}

self.onmessage = async (ev) => {
  const { type, ...data } = ev.data || {};
  try {
    if (type === "load") {
      await loadModels(data);
    } else if (type === "generate") {
      await generate(data);
    } else if (type === "vectorize_plan") {
      vectorizePlan(data);
    }
  } catch (err) {
    post("error", { error: err?.message || String(err) });
  }
};
