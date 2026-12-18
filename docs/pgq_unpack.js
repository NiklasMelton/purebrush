/**
 * Fast PGQ1 (Packed Group-Quantized External Data) unpacker:
 * Decompresses Mixed Q4_0-Linear / Per-Channel-INT8-Conv2d wire weights directly
 * into a standard IEEE-754 FP16 ONNX external-data Uint8Array (~0.4s for 860M params).
 */

const _f32Buf = new ArrayBuffer(4);
const _f32View = new Float32Array(_f32Buf);
const _u32View = new Uint32Array(_f32Buf);

// Fast IEEE-754 float32 -> float16 (round-to-nearest-even)
export function f32ToF16(val) {
  _f32View[0] = val;
  const x = _u32View[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x007fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >>> (1 - exp);
    return sign | ((mant + 0x00001000) >>> 13);
  }
  if (exp >= 31) {
    return sign | 0x7bff; // clamp to max finite FP16 (65504)
  }
  const rounded = mant + 0x00000fff + ((mant >>> 13) & 1);
  if (rounded >= 0x00800000) {
    exp += 1;
    if (exp >= 31) return sign | 0x7bff;
    return sign | (exp << 10);
  }
  return sign | (exp << 10) | (rounded >>> 13);
}

// Fast IEEE-754 float16 -> float32
export function f16ToF32(h) {
  const s = (h & 0x8000) >>> 15;
  const e = (h & 0x7c00) >>> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

export function unpackPGQ(pgqBytes) {
  const dv = new DataView(pgqBytes.buffer, pgqBytes.byteOffset, pgqBytes.byteLength);
  if (
    pgqBytes[0] !== 0x50 || // 'P'
    pgqBytes[1] !== 0x47 || // 'G'
    pgqBytes[2] !== 0x51 || // 'Q'
    pgqBytes[3] !== 0x31    // '1'
  ) {
    throw new Error("Invalid PGQ1 header");
  }

  const rawLen = dv.getUint32(4, true);
  const numChunks = dv.getUint32(8, true);
  const out = new Uint8Array(rawLen);
  const outU16 = new Uint16Array(out.buffer);
  const lut256 = new Uint16Array(256);
  const lut16 = new Uint16Array(16);

  let pos = 12;
  for (let c = 0; c < numChunks; c++) {
    const offset = dv.getUint32(pos, true);
    const length = dv.getUint32(pos + 4, true);
    const codec = pgqBytes[pos + 8];
    pos += 9;

    if (codec === 0) {
      out.set(pgqBytes.subarray(pos, pos + length), offset);
      pos += length;
    } else if (codec === 1) {
      // Per-channel INT8 (uint8 biased +128) -> FP16 via 256-entry LUT per channel
      const numCh = dv.getUint32(pos, true);
      const chElems = dv.getUint32(pos + 4, true);
      pos += 8;
      const scalesOffset = pos;
      pos += numCh * 4;
      let dst = offset >>> 1;
      for (let ch = 0; ch < numCh; ch++) {
        const scale = dv.getFloat32(scalesOffset + ch * 4, true);
        for (let q = 0; q < 256; q++) {
          lut256[q] = f32ToF16((q - 128) * scale);
        }
        for (let i = 0; i < chElems; i++) {
          outU16[dst + i] = lut256[pgqBytes[pos + i]];
        }
        pos += chElems;
        dst += chElems;
      }
    } else if (codec === 2) {
      // Block-32 Q4_0 (FP16 scale + 16 packed bytes per 32 weights) -> FP16 via 16-entry LUT
      const nElems = dv.getUint32(pos, true);
      const nBlocks = dv.getUint32(pos + 4, true);
      pos += 8;
      const scalesOffset = pos;
      pos += nBlocks * 2;
      let dst = offset >>> 1;
      const dstEnd = dst + nElems;
      for (let b = 0; b < nBlocks; b++) {
        const scale = f16ToF32(dv.getUint16(scalesOffset + b * 2, true));
        for (let q = 0; q < 16; q++) {
          lut16[q] = f32ToF16((q - 8) * scale);
        }
        const rem = dstEnd - dst;
        if (rem >= 32) {
          for (let j = 0; j < 16; j++) {
            const byte = pgqBytes[pos + j];
            outU16[dst] = lut16[byte & 0x0f];
            outU16[dst + 1] = lut16[byte >>> 4];
            dst += 2;
          }
        } else {
          for (let j = 0; j < 16 && dst < dstEnd; j++) {
            const byte = pgqBytes[pos + j];
            outU16[dst++] = lut16[byte & 0x0f];
            if (dst < dstEnd) outU16[dst++] = lut16[byte >>> 4];
          }
        }
        pos += 16;
      }
    } else {
      throw new Error(`Unknown PGQ codec: ${codec}`);
    }
  }
  return out;
}
