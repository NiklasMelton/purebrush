---
license: creativeml-openrail-m
base_model:
  - Lykon/dreamshaper-8
  - ByteDance/Hyper-SD
  - madebyollin/taesd
tags:
  - stable-diffusion
  - text-to-image
  - onnx
  - webgpu
  - vector-graphics
  - purebrush
---

# PureBrush ONNX Weights (`NiklasMelton/purebrush-onnx`)

Quantized ONNX Stage-1 visual planner weights powering the 100% client-side WebGPU mode of **[PureBrush](https://github.com/NiklasMelton/purebrush)** ([Live Demo](https://niklasmelton.github.io/purebrush/)).

## Contents

- `text_encoder.onnx` + `text_encoder*.onnx_data.pgq` — CLIP text encoder exported from [`Lykon/dreamshaper-8`](https://huggingface.co/Lykon/dreamshaper-8)
- `unet.onnx` + `unet*.onnx_data.pgq` — SD 1.5 UNet from [`Lykon/dreamshaper-8`](https://huggingface.co/Lykon/dreamshaper-8) merged with [`ByteDance/Hyper-SD`](https://huggingface.co/ByteDance/Hyper-SD) (`Hyper-SD15-8steps-lora.safetensors`) and packed in custom PGQ tiers (Q4 / Mixed / INT8)
- `taesd_decoder.onnx` — Tiny AutoEncoder decoder from [`madebyollin/taesd`](https://huggingface.co/madebyollin/taesd)
- `manifest.json` — Model tier metadata for the browser loader

## License & Use Restrictions

While the PureBrush source code is licensed under the **MIT License**, these merged and quantized model weights remain governed by their upstream licenses:

1. **UNet & CLIP Text Encoder (`Lykon/dreamshaper-8` + `ByteDance/Hyper-SD` `Hyper-SD15-8steps-lora.safetensors`):** Licensed under the **[CreativeML Open RAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)** and **[CreativeML Open RAIL++-M](https://huggingface.co/ByteDance/Hyper-SD/blob/main/LICENSE.md)** licenses.
   - Commercial and non-commercial use is permitted.
   - You may not use the weights or generated outputs to violate applicable laws, exploit or harm minors, generate verifiably false information with the purpose of harming others, generate personally identifiable information to harm individuals, defame or harass others, perform fully automated decision-making that adversely impacts legal rights, or engage in other prohibited uses specified in Attachment A of the CreativeML Open RAIL-M / RAIL++-M licenses.
   - Any redistribution or derivative version of these weights must include these same use-based restrictions.
   - *(Note: Only the SD 1.5 LoRA `Hyper-SD15-8steps-lora.safetensors` is used; ByteDance/Hyper-SD's non-commercial FLUX.1-dev weights are not included.)*
2. **TAESD Decoder (`madebyollin/taesd`):** Licensed under the **MIT License** (Copyright (c) Ollin Boer Bohan).
