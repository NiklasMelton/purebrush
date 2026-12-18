"""
Export PureBrush Stage-1 models (CLIP Text Encoder, LoRA-merged SD 1.5 / BK-SDM-Tiny UNet,
and TAESD Decoder) to browser-ready ONNX format for ONNX Runtime Web (WebGPU / WASM).

Usage:
  .venv/bin/python purebrush/export_onnx.py \
    --unet-dir models/purebrush-unet \
    --out-dir models/purebrush-onnx \
    --precision fp16

Outputs in --out-dir:
  - text_encoder.onnx  (inputs: input_ids int32 [B, 77] -> last_hidden_state float32 [B, 77, 768])
  - unet.onnx          (inputs: sample float32 [B, 4, H, W], timestep float32 [1],
                        encoder_hidden_states float32 [B, 77, 768] -> noise_pred float32 [B, 4, H, W])
  - taesd_decoder.onnx (inputs: latent float32 [1, 4, H, W] -> image float32 [1, 3, H*8, W*8])
  - tokenizer/vocab.json, tokenizer/merges.txt
  - manifest.json      (file sizes, SHA256, scheduler config)
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
import torch.nn as nn
from diffusers import AutoencoderTiny, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent


class TextEncoderWrapper(nn.Module):
    def __init__(self, text_encoder: CLIPTextModel):
        super().__init__()
        self.text_encoder = text_encoder

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.text_encoder(input_ids=input_ids.to(torch.long))[0]


class UNetWrapper(nn.Module):
    def __init__(self, unet: UNet2DConditionModel):
        super().__init__()
        self.unet = unet

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.unet(sample, timestep, encoder_hidden_states=encoder_hidden_states, return_dict=False)[0]


class TAESDDecoderWrapper(nn.Module):
    def __init__(self, taesd: AutoencoderTiny):
        super().__init__()
        self.decoder = taesd.decoder

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)


def convert_model_proto_to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    """
    Convert all large FLOAT32 initializers in an ONNX ModelProto to FLOAT16 with inline Cast-to-FLOAT32
    nodes (weight-only FP16 storage). This halves model download size (~50% smaller) while keeping
    100% compatibility with both WebGPU and WASM execution providers in onnxruntime-web and
    avoiding FP16 overflow in LayerNorm / GroupNorm / Softmax.
    """
    graph = model.graph

    # Collect initializers that are FLOAT and have >= 64 elements
    fp32_inits = {}
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= 64:
                fp32_inits[init.name] = arr

    new_inits = []
    cast_nodes = []
    cast_map = {}

    for init in graph.initializer:
        if init.name in fp32_inits:
            arr16 = np.clip(fp32_inits[init.name], -65504.0, 65504.0).astype(np.float16)
            fp16_name = init.name + "__fp16"
            new_inits.append(numpy_helper.from_array(arr16, name=fp16_name))
            cast_out = init.name + "__f32"
            cast_nodes.append(
                helper.make_node(
                    "Cast",
                    inputs=[fp16_name],
                    outputs=[cast_out],
                    to=TensorProto.FLOAT,
                    name=f"Cast_{init.name}",
                )
            )
            cast_map[init.name] = cast_out
        else:
            new_inits.append(init)

    for node in graph.node:
        for idx, inp in enumerate(node.input):
            if inp in cast_map:
                node.input[idx] = cast_map[inp]

    orig_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes)
    graph.node.extend(orig_nodes)

    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    return model


def convert_model_proto_to_int8(model: onnx.ModelProto) -> onnx.ModelProto:
    """
    Per-channel symmetric INT8 weight storage for all >=2D FLOAT32 initializers (>=256 elems),
    with inline Cast(INT8->FLOAT32) * Cast(FP16 scale->FLOAT32) dequantization.
    Halves file & WASM heap size vs FP16 (~860 MB for SD 1.5 UNet, avoiding browser 2 GB WASM
    Aborted() OOM) while keeping 100% standard ONNX opset 17 compatibility (WebGPU + WASM)
    and near-FP16 numerical parity.
    """
    graph = model.graph

    int8_inits = {}
    fp16_inits = {}
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.ndim >= 2 and arr.size >= 256:
                int8_inits[init.name] = arr
            elif arr.size >= 64:
                fp16_inits[init.name] = arr

    new_inits = []
    dequant_nodes = []
    out_map = {}

    for init in graph.initializer:
        if init.name in int8_inits:
            arr = int8_inits[init.name].astype(np.float32)
            reduce_axes = tuple(range(1, arr.ndim))
            max_abs = np.max(np.abs(arr), axis=reduce_axes, keepdims=True)
            scale_f32 = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
            # Symmetric UINT8 around zero_point=128 (universally supported by WebGPU DequantizeLinear)
            q_arr = np.clip(np.round(arr / scale_f32) + 128.0, 1, 255).astype(np.uint8)
            scale_1d = scale_f32.reshape(-1)
            zp_1d = np.full(scale_1d.shape, 128, dtype=np.uint8)

            q_name = init.name + "__u8"
            s_name = init.name + "__s32"
            zp_name = init.name + "__zp"
            deq_name = init.name + "__deq"

            new_inits.append(numpy_helper.from_array(q_arr, name=q_name))
            new_inits.append(numpy_helper.from_array(scale_1d, name=s_name))
            new_inits.append(numpy_helper.from_array(zp_1d, name=zp_name))
            dequant_nodes.append(
                helper.make_node(
                    "DequantizeLinear",
                    inputs=[q_name, s_name, zp_name],
                    outputs=[deq_name],
                    axis=0,
                    name=f"Dequant_{init.name}",
                )
            )
            out_map[init.name] = deq_name
        elif init.name in fp16_inits:
            arr16 = np.clip(fp16_inits[init.name], -65504.0, 65504.0).astype(np.float16)
            fp16_name = init.name + "__fp16"
            cast_out = init.name + "__f32"
            new_inits.append(numpy_helper.from_array(arr16, name=fp16_name))
            dequant_nodes.append(helper.make_node("Cast", inputs=[fp16_name], outputs=[cast_out], to=TensorProto.FLOAT, name=f"Cast_{init.name}"))
            out_map[init.name] = cast_out
        else:
            new_inits.append(init)

    for node in graph.node:
        for idx, inp in enumerate(node.input):
            if inp in out_map:
                node.input[idx] = out_map[inp]

    orig_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(dequant_nodes)
    graph.node.extend(orig_nodes)

    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    return model


def convert_model_weights_to_int8(onnx_path: Path, out_path: Path) -> None:
    model = onnx.load(str(onnx_path), load_external_data=True)
    model = convert_model_proto_to_int8(model)
    onnx.save(model, str(out_path))


def pack_external_data_pgq(onnx_path: Path, ext_data_path: Path, pgq_path: Path, pgq_mode: str = "mixed") -> None:
    """
    Compress an FP16 ONNX external-data file into PGQ1 format:
      - pgq_mode="mixed" (Medium, ~816 MB): 2D -> Q4_0, >=3D -> INT8_PER_CH
      - pgq_mode="q4"    (Small,  ~556 MB): all >=2D -> Q4_0
      - pgq_mode="int8"  (Large,  ~988 MB): all >=2D -> INT8_PER_CH
      - Everything else (<2D or <256 elems) -> RAW bytes
    All tiers share the exact same .onnx graph and external-data byte offsets.
    """
    model = onnx.load(str(onnx_path), load_external_data=False)
    raw = ext_data_path.read_bytes()
    raw_len = len(raw)

    entries = []
    for init in model.graph.initializer:
        if init.data_location != TensorProto.EXTERNAL:
            continue
        ed = {kv.key: kv.value for kv in init.external_data}
        if ed.get("location") != ext_data_path.name:
            continue
        offset = int(ed.get("offset", "0"))
        length = int(ed.get("length", "0"))
        if length <= 0:
            continue
        dims = list(init.dims)
        entries.append((offset, length, init.data_type, dims))

    entries.sort(key=lambda x: x[0])

    # Include any uncovered gaps as RAW so reconstruction is byte-complete
    chunks = []
    cursor = 0
    for offset, length, dtype, dims in entries:
        if offset > cursor:
            chunks.append((cursor, offset - cursor, 0, raw[cursor:offset]))
        buf = raw[offset : offset + length]
        n_elems = int(np.prod(dims)) if dims else 0

        use_q4 = (
            dtype == TensorProto.FLOAT16
            and n_elems >= 256
            and ((pgq_mode == "q4" and len(dims) >= 2) or (pgq_mode == "mixed" and len(dims) == 2))
        )
        use_int8 = (
            dtype == TensorProto.FLOAT16
            and n_elems >= 256
            and ((pgq_mode == "int8" and len(dims) >= 2) or (pgq_mode == "mixed" and len(dims) >= 3))
        )

        if use_q4:
            # Codec 2: Block-32 Q4_0
            arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32).reshape(-1)
            blk = 32
            pad = (blk - (arr.size % blk)) % blk
            if pad:
                arr = np.concatenate([arr, np.zeros(pad, dtype=np.float32)])
            blocks = arr.reshape(-1, blk)
            max_abs = np.max(np.abs(blocks), axis=1, keepdims=True)
            scales_f16 = np.clip(np.maximum(max_abs / 7.0, 1e-6), 0.0, 65504.0).astype(np.float16)
            scales_f32 = scales_f16.astype(np.float32)
            q = np.clip(np.round(blocks / scales_f32), -7, 7).astype(np.int32) + 8  # [1..15]
            packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
            n_blocks = blocks.shape[0]
            payload = struct.pack("<II", n_elems, n_blocks) + scales_f16.reshape(-1).tobytes() + packed.tobytes()
            chunks.append((offset, length, 2, payload))
        elif use_int8:
            # Codec 1: Per-channel INT8 (stored as uint8 biased by +128 for fast LUT unpack)
            arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32).reshape(dims[0], -1)
            num_ch, ch_elems = arr.shape
            max_abs = np.max(np.abs(arr), axis=1, keepdims=True)
            scales_f32 = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
            q_u8 = (np.clip(np.round(arr / scales_f32), -127, 127).astype(np.int32) + 128).astype(np.uint8)
            payload = struct.pack("<II", num_ch, ch_elems) + scales_f32.reshape(-1).tobytes() + q_u8.tobytes()
            chunks.append((offset, length, 1, payload))
        else:
            chunks.append((offset, length, 0, buf))
        cursor = offset + length

    if cursor < raw_len:
        chunks.append((cursor, raw_len - cursor, 0, raw[cursor:raw_len]))

    with pgq_path.open("wb") as f:
        f.write(b"PGQ1")
        f.write(struct.pack("<II", raw_len, len(chunks)))
        for offset, length, codec, payload in chunks:
            f.write(struct.pack("<IIB", offset, length, codec))
            f.write(payload)


def unpack_external_data_pgq(pgq_path: Path, out_ext_path: Path) -> None:
    """Reference Python unpacker for PGQ1 -> FP16 external-data file (used for parity verification)."""
    data = pgq_path.read_bytes()
    assert data[:4] == b"PGQ1", "Invalid PGQ1 magic"
    raw_len, num_chunks = struct.unpack_from("<II", data, 4)
    out = bytearray(raw_len)
    pos = 12
    for _ in range(num_chunks):
        offset, length, codec = struct.unpack_from("<IIB", data, pos)
        pos += 9
        if codec == 0:
            out[offset : offset + length] = data[pos : pos + length]
            pos += length
        elif codec == 1:
            num_ch, ch_elems = struct.unpack_from("<II", data, pos)
            pos += 8
            scales = np.frombuffer(data, dtype=np.float32, count=num_ch, offset=pos).reshape(num_ch, 1)
            pos += num_ch * 4
            q_u8 = np.frombuffer(data, dtype=np.uint8, count=num_ch * ch_elems, offset=pos).reshape(num_ch, ch_elems)
            pos += num_ch * ch_elems
            dq = ((q_u8.astype(np.float32) - 128.0) * scales).astype(np.float16).tobytes()
            out[offset : offset + length] = dq
        elif codec == 2:
            n_elems, n_blocks = struct.unpack_from("<II", data, pos)
            pos += 8
            scales = np.frombuffer(data, dtype=np.float16, count=n_blocks, offset=pos).astype(np.float32).reshape(n_blocks, 1)
            pos += n_blocks * 2
            packed = np.frombuffer(data, dtype=np.uint8, count=n_blocks * 16, offset=pos).reshape(n_blocks, 16)
            pos += n_blocks * 16
            lo = (packed & 0x0F).astype(np.float32) - 8.0
            hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
            unpacked = np.empty((n_blocks, 32), dtype=np.float32)
            unpacked[:, 0::2] = lo
            unpacked[:, 1::2] = hi
            dq = (unpacked * scales).reshape(-1)[:n_elems].astype(np.float16).tobytes()
            out[offset : offset + length] = dq
        else:
            raise ValueError(f"Unknown PGQ codec {codec}")
    out_ext_path.write_bytes(out)


def convert_model_weights_to_fp16(onnx_path: Path, out_path: Path, external_data: bool = False) -> None:
    model = onnx.load(str(onnx_path), load_external_data=True)
    model = convert_model_proto_to_fp16(model)
    ext_file = out_path.parent / (out_path.name + "_data")
    if ext_file.exists():
        ext_file.unlink()
    if external_data:
        onnx.save_model(
            model,
            str(out_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=ext_file.name,
            size_threshold=1024,
        )
    else:
        onnx.save(model, str(out_path))


def quantize_linear_q4_and_fp16(onnx_path: Path, out_path: Path, block_size: int = 32) -> None:
    """Apply 4-bit MatMulNBits quantization to Linear/MatMul weights + FP16 compression to remaining weights in-memory."""
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    model = onnx.load(str(onnx_path), load_external_data=True)
    quant = MatMulNBitsQuantizer(
        model=model,
        bits=4,
        block_size=block_size,
        is_symmetric=True,
        accuracy_level=4,
    )
    quant.process()
    compressed = convert_model_proto_to_fp16(quant.model.model)
    onnx.save(compressed, str(out_path))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_all(unet_dir: Path, base_model: str, out_dir: Path, precision: str, verify: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_fp32"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[Export] Loading models from {unet_dir} and {base_model}...", flush=True)
    tokenizer = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer", local_files_only=True)
    try:
        text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float32, local_files_only=True).eval()
    except Exception:
        text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder", torch_dtype=torch.float32, local_files_only=True).eval()
    unet = UNet2DConditionModel.from_pretrained(str(unet_dir), torch_dtype=torch.float32).eval()
    taesd = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=torch.float32, local_files_only=True).eval()
    scheduler = DDIMScheduler.from_pretrained(base_model, subfolder="scheduler", timestep_spacing="trailing", local_files_only=True)

    # 1. Export tokenizer files
    tok_dir = out_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(tok_dir))
    print(f"[Export] Saved tokenizer to {tok_dir}", flush=True)

    # 2. Export CLIP Text Encoder
    te_fp32 = tmp_dir / "text_encoder_fp32.onnx"
    te_out = out_dir / "text_encoder.onnx"
    dummy_ids = torch.zeros((1, 77), dtype=torch.int32)
    print("[Export] Exporting text_encoder.onnx...", flush=True)
    with torch.inference_mode():
        torch.onnx.export(
            TextEncoderWrapper(text_encoder),
            (dummy_ids,),
            str(te_fp32),
            input_names=["input_ids"],
            output_names=["last_hidden_state"],
            dynamic_axes={"input_ids": {0: "batch"}, "last_hidden_state": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    if precision == "mixed_pgq":
        convert_model_weights_to_fp16(te_fp32, te_out, external_data=True)
        te_ext = out_dir / "text_encoder.onnx_data"
        te_pgq = out_dir / "text_encoder.onnx_data.pgq"
        te_int8_pgq = out_dir / "text_encoder_int8.onnx_data.pgq"
        pack_external_data_pgq(te_out, te_ext, te_pgq, pgq_mode="mixed")
        pack_external_data_pgq(te_out, te_ext, te_int8_pgq, pgq_mode="int8")
        te_ext.unlink()
        print(f"[Export] text_encoder: {te_out.stat().st_size / 1e6:.2f} MB graph + {te_pgq.stat().st_size / 1e6:.1f} MB Q4 / {te_int8_pgq.stat().st_size / 1e6:.1f} MB INT8", flush=True)
    elif precision == "int8":
        convert_model_weights_to_int8(te_fp32, te_out)
        print(f"[Export] text_encoder.onnx: {te_out.stat().st_size / 1e6:.1f} MB", flush=True)
    elif precision == "q4":
        quantize_linear_q4_and_fp16(te_fp32, te_out)
        print(f"[Export] text_encoder.onnx: {te_out.stat().st_size / 1e6:.1f} MB", flush=True)
    elif precision == "fp16":
        convert_model_weights_to_fp16(te_fp32, te_out)
        print(f"[Export] text_encoder.onnx: {te_out.stat().st_size / 1e6:.1f} MB", flush=True)
    else:
        shutil.copy2(te_fp32, te_out)
        print(f"[Export] text_encoder.onnx: {te_out.stat().st_size / 1e6:.1f} MB", flush=True)

    # 3. Export TAESD Decoder
    vae_fp32 = tmp_dir / "taesd_decoder_fp32.onnx"
    vae_out = out_dir / "taesd_decoder.onnx"
    dummy_lat = torch.randn((1, 4, 64, 64), dtype=torch.float32)
    print("[Export] Exporting taesd_decoder.onnx...", flush=True)
    with torch.inference_mode():
        torch.onnx.export(
            TAESDDecoderWrapper(taesd),
            (dummy_lat,),
            str(vae_fp32),
            input_names=["latent"],
            output_names=["image"],
            dynamic_axes={"latent": {0: "batch", 2: "height", 3: "width"}, "image": {0: "batch", 2: "img_height", 3: "img_width"}},
            opset_version=17,
            dynamo=False,
        )
    if precision in ("mixed_pgq", "int8", "fp16", "q4"):
        convert_model_weights_to_fp16(vae_fp32, vae_out)
    else:
        shutil.copy2(vae_fp32, vae_out)
    print(f"[Export] taesd_decoder.onnx: {vae_out.stat().st_size / 1e6:.1f} MB", flush=True)

    # 4. Export UNet
    unet_fp32 = tmp_dir / "unet_fp32.onnx"
    unet_out = out_dir / "unet.onnx"
    dummy_sample = torch.randn((1, 4, 64, 64), dtype=torch.float32)
    dummy_t = torch.tensor([500.0], dtype=torch.float32)
    dummy_enc = torch.randn((1, 77, 768), dtype=torch.float32)
    print("[Export] Exporting unet.onnx (this takes ~20-40s)...", flush=True)
    with torch.inference_mode():
        torch.onnx.export(
            UNetWrapper(unet),
            (dummy_sample, dummy_t, dummy_enc),
            str(unet_fp32),
            input_names=["sample", "timestep", "encoder_hidden_states"],
            output_names=["noise_pred"],
            dynamic_axes={
                "sample": {0: "batch", 2: "height", 3: "width"},
                "encoder_hidden_states": {0: "batch"},
                "noise_pred": {0: "batch", 2: "height", 3: "width"},
            },
            opset_version=17,
            dynamo=False,
        )
    if precision == "mixed_pgq":
        print("[Export] Exporting FP16 UNet + Small (Q4) / Medium (Mixed) / Large (INT8) PGQ wire weights...", flush=True)
        convert_model_weights_to_fp16(unet_fp32, unet_out, external_data=True)
        unet_ext = out_dir / "unet.onnx_data"
        unet_q4_pgq = out_dir / "unet_q4.onnx_data.pgq"
        unet_pgq = out_dir / "unet.onnx_data.pgq"
        unet_int8_pgq = out_dir / "unet_int8.onnx_data.pgq"
        pack_external_data_pgq(unet_out, unet_ext, unet_q4_pgq, pgq_mode="q4")
        pack_external_data_pgq(unet_out, unet_ext, unet_pgq, pgq_mode="mixed")
        pack_external_data_pgq(unet_out, unet_ext, unet_int8_pgq, pgq_mode="int8")
        unet_ext.unlink()
        print(
            f"[Export] unet: {unet_out.stat().st_size / 1e6:.2f} MB graph + "
            f"Small {unet_q4_pgq.stat().st_size / 1e6:.1f} MB / "
            f"Medium {unet_pgq.stat().st_size / 1e6:.1f} MB / "
            f"Large {unet_int8_pgq.stat().st_size / 1e6:.1f} MB",
            flush=True,
        )
    elif precision == "int8":
        print("[Export] Applying per-channel INT8 weight compression to UNet...", flush=True)
        convert_model_weights_to_int8(unet_fp32, unet_out)
        print(f"[Export] unet.onnx: {unet_out.stat().st_size / 1e6:.1f} MB", flush=True)
    elif precision == "q4":
        print("[Export] Applying 4-bit MatMulNBits + FP16 weight compression to UNet...", flush=True)
        quantize_linear_q4_and_fp16(unet_fp32, unet_out)
        print(f"[Export] unet.onnx: {unet_out.stat().st_size / 1e6:.1f} MB", flush=True)
    elif precision == "fp16":
        print("[Export] Applying FP16 weight compression to UNet (with external data for browser WASM safety)...", flush=True)
        convert_model_weights_to_fp16(unet_fp32, unet_out, external_data=True)
        unet_ext = out_dir / "unet.onnx_data"
        unet_total_mb = (unet_out.stat().st_size + (unet_ext.stat().st_size if unet_ext.exists() else 0)) / 1e6
        print(f"[Export] unet.onnx: {unet_out.stat().st_size / 1e6:.1f} MB (total with external data: {unet_total_mb:.1f} MB)", flush=True)
    else:
        shutil.copy2(unet_fp32, unet_out)
        print(f"[Export] unet.onnx: {unet_out.stat().st_size / 1e6:.1f} MB", flush=True)

    # Clean up temporary FP32 files
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # 5. Optional parity verification with ONNX Runtime
    parity = {}
    if verify:
        print("[Verify] Checking ONNX Runtime parity against PyTorch...", flush=True)
        temp_unpacked = []
        if precision == "mixed_pgq":
            for stem in ("text_encoder", "unet"):
                ext_p = out_dir / f"{stem}.onnx_data"
                unpack_external_data_pgq(out_dir / f"{stem}.onnx_data.pgq", ext_p)
                temp_unpacked.append(ext_p)
        try:
            sess_te = ort.InferenceSession(str(te_out), providers=["CPUExecutionProvider"])
            sess_unet = ort.InferenceSession(str(unet_out), providers=["CPUExecutionProvider"])
            sess_vae = ort.InferenceSession(str(vae_out), providers=["CPUExecutionProvider"])

            ids = tokenizer("A red barn in a sunlit meadow", padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(torch.int32)
            with torch.inference_mode():
                pt_te = text_encoder(ids.to(torch.long))[0].numpy()
            ort_te = sess_te.run(None, {"input_ids": ids.numpy()})[0]
            te_mae = float(np.abs(pt_te - ort_te).mean())

            lat = torch.randn((1, 4, 64, 64), dtype=torch.float32)
            t_val = torch.tensor([500.0], dtype=torch.float32)
            enc = torch.from_numpy(pt_te)
            with torch.inference_mode():
                pt_unet = unet(lat, t_val, encoder_hidden_states=enc, return_dict=False)[0].numpy()
                pt_vae = taesd.decoder(lat).numpy()
            ort_unet = sess_unet.run(None, {"sample": lat.numpy(), "timestep": t_val.numpy(), "encoder_hidden_states": enc.numpy()})[0]
            ort_vae = sess_vae.run(None, {"latent": lat.numpy()})[0]
            unet_mae = float(np.abs(pt_unet - ort_unet).mean())
            vae_mae = float(np.abs(pt_vae - ort_vae).mean())
            parity = {"text_encoder_mae": round(te_mae, 5), "unet_mae": round(unet_mae, 5), "taesd_mae": round(vae_mae, 5)}
            print(f"[Verify] Parity MAE: {parity}", flush=True)
        finally:
            for p in temp_unpacked:
                if p.exists():
                    p.unlink()

    # 6. Write manifest.json
    files_info = {}
    total_bytes = 0
    file_list = ["text_encoder.onnx", "unet.onnx", "taesd_decoder.onnx"]
    for extra in ("text_encoder.onnx_data", "text_encoder.onnx_data.pgq", "unet.onnx_data", "unet.onnx_data.pgq"):
        if (out_dir / extra).exists():
            file_list.append(extra)
    for name in file_list:
        p = out_dir / name
        sz = p.stat().st_size
        total_bytes += sz
        files_info[name] = {"bytes": sz, "mb": round(sz / 1e6, 2), "sha256": sha256_file(p)}

    manifest = {
        "precision": precision,
        "total_mb": round(total_bytes / 1e6, 2),
        "default_res": 512,
        "default_steps": 8,
        "default_cfg": 1.0,
        "taesd_scaling_factor": float(taesd.config.scaling_factor),
        "scheduler": {
            "type": "ddim_trailing",
            "num_train_timesteps": int(scheduler.config.num_train_timesteps),
            "beta_start": float(scheduler.config.beta_start),
            "beta_end": float(scheduler.config.beta_end),
            "beta_schedule": str(scheduler.config.beta_schedule),
            "steps_offset": int(scheduler.config.steps_offset),
            "timestep_spacing": "trailing",
        },
        "files": files_info,
        "parity": parity,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[Export] Done in {time.perf_counter() - t0:.1f}s. Total ONNX size: {manifest['total_mb']} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet-dir", default=str(REPO_ROOT / "models" / "purebrush-unet"))
    ap.add_argument("--base-model", default="Lykon/dreamshaper-8")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "models" / "purebrush-onnx"))
    ap.add_argument("--precision", default="mixed_pgq", choices=["mixed_pgq", "fp16", "int8", "q4", "fp32"])
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    export_all(Path(args.unet_dir), args.base_model, Path(args.out_dir), args.precision, not args.no_verify)


if __name__ == "__main__":
    main()
