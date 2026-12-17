/**
 * Minimal zero-dependency OpenAI CLIP BPE Tokenizer (for Stable Diffusion / BK-SDM-Tiny).
 * Loads Hugging Face `tokenizer.json` and emits Int32Array(77) token IDs matching CLIPTokenizer.
 */

const BOS_ID = 49406;
const EOS_ID = 49407;
const MAX_LEN = 77;

function bytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const map = new Map();
  for (let i = 0; i < bs.length; i++) {
    map.set(bs[i], String.fromCharCode(cs[i]));
  }
  return map;
}

const BYTE_ENCODER = bytesToUnicode();
const TEXT_ENCODER = new TextEncoder();
const PAT = /<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/giu;

export class ClipTokenizer {
  constructor(tokenizerJson) {
    this.vocab = tokenizerJson.model.vocab;
    this.bpeRanks = new Map();
    const merges = tokenizerJson.model.merges || [];
    for (let i = 0; i < merges.length; i++) {
      const m = merges[i];
      const key = Array.isArray(m) ? `${m[0]}\u0000${m[1]}` : m.replace(" ", "\u0000");
      this.bpeRanks.set(key, i);
    }
    this.cache = new Map();
  }

  bpe(token) {
    const cached = this.cache.get(token);
    if (cached !== undefined) return cached;

    let word = Array.from(token);
    if (word.length === 0) return [];
    word[word.length - 1] = word[word.length - 1] + "</w>";

    while (word.length > 1) {
      let bestRank = Infinity;
      let bestPair = null;
      for (let i = 0; i < word.length - 1; i++) {
        const key = `${word[i]}\u0000${word[i + 1]}`;
        const rank = this.bpeRanks.get(key);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPair = [word[i], word[i + 1]];
        }
      }
      if (!bestPair) break;

      const [first, second] = bestPair;
      const next = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
          next.push(first + second);
          i += 2;
        } else {
          next.push(word[i]);
          i += 1;
        }
      }
      word = next;
    }

    this.cache.set(token, word);
    return word;
  }

  encode(text) {
    const cleaned = String(text || "").replace(/\s+/g, " ").trim().toLowerCase();
    const ids = [BOS_ID];
    const matches = cleaned.match(PAT) || [];
    for (const token of matches) {
      const bytes = TEXT_ENCODER.encode(token);
      let encoded = "";
      for (let i = 0; i < bytes.length; i++) {
        encoded += BYTE_ENCODER.get(bytes[i]);
      }
      for (const bpeTok of this.bpe(encoded)) {
        const id = this.vocab[bpeTok];
        if (id !== undefined) ids.push(id);
        if (ids.length >= MAX_LEN - 1) break;
      }
      if (ids.length >= MAX_LEN - 1) break;
    }
    ids.push(EOS_ID);

    const out = new Int32Array(MAX_LEN);
    out.fill(EOS_ID);
    const n = Math.min(ids.length, MAX_LEN);
    for (let i = 0; i < n; i++) out[i] = ids[i];
    return out;
  }
}
