"""
Step 0 — Data Hygiene, Focal-Noun/Attribute Audit, Persistent dHash-Grouped Split,
and Native-Render Round-Trip Fidelity Check.

Outputs (in --out-dir):
  - dhash_split_v1.parquet   (id, split, dhash64, cluster_id, source, density_regime)
  - step0_audit_report.json  (full quantitative audit + round-trip PSNR comparison)
"""
import argparse
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_pipeline.stage3_build_dhash import compute_dhash64  # noqa: E402
from paintgpt.stroke_codec import (  # noqa: E402
    doc_to_stroke_records,
    encode_drawing_balanced_lite,
    stroke_records_to_v3_tokens,
)
from paintgpt.tokenizer import decode_tokens, encode_drawing  # noqa: E402

# Focal nouns & attributes to audit across all 3 caption granularities
FOCAL_TERMS = {
    "animals": [
        "bird", "birds", "owl", "robin", "duck", "swan", "eagle", "crow",
        "cat", "dog", "horse", "horses", "fox", "deer", "cow", "sheep", "fish", "butterfly", "lion",
    ],
    "vehicles_vessels": [
        "boat", "boats", "sailboat", "ship", "ships", "gondola", "carriage", "train", "balloon", "wagon",
    ],
    "architecture_focal": [
        "house", "cottage", "church", "tower", "lighthouse", "bridge", "windmill", "castle",
        "window", "windows", "door", "roof", "chimney", "lantern", "lamp", "fence", "pier", "bench",
    ],
    "still_life_objects": [
        "vase", "flower", "flowers", "rose", "roses", "tulip", "tulips", "pitcher", "teapot",
        "cup", "bowl", "bottle", "fruit", "lemon", "apple", "book", "candle", "clock", "table", "chair",
    ],
    "people_parts": [
        "woman", "man", "child", "girl", "boy", "figure", "figures", "person", "people",
        "face", "eye", "eyes", "hand", "hands", "hat", "dress", "coat",
    ],
    "nature_elements": [
        "tree", "trees", "pine", "oak", "birch", "willow", "branch", "leaf", "leaves",
        "mountain", "mountains", "hill", "hills", "river", "lake", "pond", "ocean", "sea", "wave", "waves",
        "cloud", "clouds", "sun", "moon", "star", "stars", "snow", "cliff", "rock", "rocks", "meadow", "forest",
    ],
    "colors": [
        "red", "blue", "yellow", "green", "orange", "purple", "pink", "white", "black",
        "brown", "gold", "golden", "silver", "crimson", "azure", "turquoise", "violet",
    ],
    "spatial_lighting": [
        "left", "right", "center", "foreground", "background", "upper", "lower", "beside", "above", "under",
        "sunset", "sunrise", "dawn", "twilight", "night", "midday", "sunlit", "glowing", "misty", "fog", "shadow",
    ],
    "counts": [
        "one", "two", "three", "four", "five", "single", "pair", "several", "many", "group",
    ],
}

WORD_RE = re.compile(r"[a-z]+")


def _compute_dhash_batch(args):
    bin_path, items = args
    fd = os.open(bin_path, os.O_RDONLY)
    out = []
    try:
        for rid, off, length in items:
            raw = os.pread(fd, length, off)
            im = Image.open(io.BytesIO(raw))
            out.append((rid, compute_dhash64(im)))
    finally:
        os.close(fd)
    return out


def cluster_dhashes_hamming(hashes_u64, max_hamming=4):
    """
    Cluster 64-bit dHashes with Hamming distance <= max_hamming using 5-band multi-index hashing
    (5 bands of 12-13 bits => by pigeonhole principle, any pair with Hamming <= 4 shares >=1 band).
    Returns int32 cluster_id array of length N.
    """
    n = len(hashes_u64)
    parent = np.arange(n, dtype=np.int32)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # 5 disjoint bit slices covering all 64 bits: 13+13+13+13+12 = 64
    bands = [(0, 13), (13, 13), (26, 13), (39, 13), (52, 12)]
    for shift, width in bands:
        mask = (1 << width) - 1
        buckets = defaultdict(list)
        keys = ((hashes_u64 >> np.uint64(shift)) & np.uint64(mask)).astype(np.int32)
        for idx, k in enumerate(keys.tolist()):
            buckets[k].append(idx)
        for idxs in buckets.values():
            if len(idxs) <= 1:
                continue
            # Cap pathological giant buckets (e.g., all-black/uniform images) to exact matches only
            if len(idxs) > 256:
                by_exact = defaultdict(list)
                for i in idxs:
                    by_exact[int(hashes_u64[i])].append(i)
                for e_idxs in by_exact.values():
                    r0 = e_idxs[0]
                    for j in e_idxs[1:]:
                        union(r0, j)
                continue
            vals = [int(hashes_u64[i]) for i in idxs]
            m = len(idxs)
            for a in range(m):
                va = vals[a]
                ia = idxs[a]
                for b in range(a + 1, m):
                    if (va ^ vals[b]).bit_count() <= max_hamming:
                        union(ia, idxs[b])

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    _, compact = np.unique(roots, return_inverse=True)
    return compact.astype(np.int32)


def quantiles(arr, qs=(0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)):
    if len(arr) == 0:
        return {}
    a = np.asarray(arr, dtype=np.float64)
    out = {"count": int(len(a)), "mean": round(float(a.mean()), 2), "max": round(float(a.max()), 2)}
    for q in qs:
        out[f"p{int(round(q * 100)):02d}"] = round(float(np.quantile(a, q)), 2)
    return out


def render_docs_via_node(docs, svg2drawing_path, tmp_dir):
    proc = subprocess.Popen(
        ["node", str(svg2drawing_path), "--render-worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    imgs = []
    try:
        for i, doc in enumerate(docs):
            out_png = str(Path(tmp_dir) / f"r_{i:04d}.png")
            proc.stdin.write(json.dumps({"doc": doc, "out_png": out_png}) + "\n")
            proc.stdin.flush()
            resp = proc.stdout.readline()
            if not resp:
                raise RuntimeError(f"Node render worker exited early on item {i}")
            j = json.loads(resp)
            if not j.get("ok"):
                raise RuntimeError(f"Render error on item {i}: {j.get('error')}")
            imgs.append(Image.open(out_png).convert("RGB"))
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=30)
    return imgs


def compute_psnr(im1, im2):
    a = np.asarray(im1.resize((400, 400), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    b = np.asarray(im2.resize((400, 400), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    mse = float(np.mean((a - b) ** 2))
    return float(-10.0 * np.log10(mse + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--img-bin", required=True)
    ap.add_argument("--img-idx", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--minimal-pairs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--max-hamming", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--roundtrip-samples", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("step 1/5 | Scanning parquet metadata, captions, and stroke/vertex/token distributions...", flush=True)
    pf = pq.ParquetFile(args.train_parquet)
    n_total = pf.metadata.num_rows

    # Flatten focal term lookup
    all_focal_words = set()
    for words in FOCAL_TERMS.values():
        all_focal_words.update(words)

    cap_doc_freq = {g: Counter() for g in ("short", "medium", "detailed", "any")}
    cap_lens = {g: [] for g in ("short", "medium", "detailed")}

    # Load minimal-pair prompts to check zero leakage against training captions
    mp_data = json.loads(Path(args.minimal_pairs).read_text())
    mp_prompts_norm = {}
    for pair in mp_data["pairs"]:
        for side in ("a", "b"):
            p = pair[side]["prompt"]
            mp_prompts_norm[pair[side]["slug"]] = " ".join(WORD_RE.findall(p.lower()))
    mp_exact_hits = Counter()

    ids_all = []
    sources_all = []
    regimes_all = []

    # Per-regime & per-source stats
    regime_stats = {
        "dense_s12": defaultdict(list),
        "stage3": defaultdict(list),
    }
    source_counts = Counter()
    source_l1_max = defaultdict(int)
    source_l2_max = defaultdict(int)
    pressure_stats = Counter()

    scanned = 0
    for batch in pf.iter_batches(
        batch_size=4096,
        columns=["id", "source", "total_strokes", "total_points", "est_tokens",
                 "caption_short", "caption_medium", "caption_detailed", "drawing_json"],
    ):
        b_id = batch.column("id").to_pylist()
        b_src = batch.column("source").to_pylist()
        b_cs = batch.column("caption_short").to_pylist()
        b_cm = batch.column("caption_medium").to_pylist()
        b_cd = batch.column("caption_detailed").to_pylist()
        b_dj = batch.column("drawing_json").to_pylist()

        for rid, src, cs, cm, cd, dj in zip(b_id, b_src, b_cs, b_cm, b_cd, b_dj):
            rid_s = str(rid)
            src_s = str(src)
            ids_all.append(rid_s)
            sources_all.append(src_s)
            source_counts[src_s] += 1

            # Caption audit
            ws = set(WORD_RE.findall((cs or "").lower()))
            wm = set(WORD_RE.findall((cm or "").lower()))
            wd = set(WORD_RE.findall((cd or "").lower()))
            wa = ws | wm | wd
            cap_lens["short"].append(len((cs or "").split()))
            cap_lens["medium"].append(len((cm or "").split()))
            cap_lens["detailed"].append(len((cd or "").split()))
            for w in ws & all_focal_words:
                cap_doc_freq["short"][w] += 1
            for w in wm & all_focal_words:
                cap_doc_freq["medium"][w] += 1
            for w in wd & all_focal_words:
                cap_doc_freq["detailed"][w] += 1
            for w in wa & all_focal_words:
                cap_doc_freq["any"][w] += 1

            # Check minimal-pair exact normalized overlap
            for c_txt in (cs, cm, cd):
                if c_txt:
                    norm = " ".join(WORD_RE.findall(c_txt.lower()))
                    for slug, mp_norm in mp_prompts_norm.items():
                        if mp_norm == norm:
                            mp_exact_hits[slug] += 1

            # Drawing stroke/layer/vertex/pressure audit
            doc = json.loads(dj)
            strokes = doc.get("strokes", [])
            n_l0 = n_l1 = n_l2 = 0
            n_fill = n_curved = 0
            fill_verts = 0
            max_v = 0
            small_l1 = 0
            for s in strokes:
                l = int(s.get("layer", 0))
                if l == 0:
                    n_l0 += 1
                elif l == 1:
                    n_l1 += 1
                else:
                    n_l2 += 1
                pts = s.get("points", [])
                if s.get("brush") == "fill":
                    n_fill += 1
                    lv = len(pts)
                    fill_verts += lv
                    if lv > max_v:
                        max_v = lv
                    if l == 1 and pts:
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        if (max(xs) - min(xs)) * (max(ys) - min(ys)) < 225.0:
                            small_l1 += 1
                else:
                    n_curved += 1
                    pa_arr = s.get("pressure")
                    if not pa_arr:
                        pressure_stats["curved_no_pressure_tapered"] += 1
                    else:
                        pm = float(np.mean(pa_arr))
                        if pm >= 0.90:
                            pressure_stats["curved_pressure_full_untapered"] += 1
                        else:
                            pressure_stats["curved_pressure_sub1_untapered"] += 1

            if n_l1 > source_l1_max[src_s]:
                source_l1_max[src_s] = n_l1
            if n_l2 > source_l2_max[src_s]:
                source_l2_max[src_s] = n_l2

            # Classify density regime: dense Stage 1-2 (24/72/72, total > 150 or L2 > 45 or L1 > 45)
            # vs Stage 3 (16/36/36)
            regime = "dense_s12" if (n_l1 > 44 or n_l2 > 44 or len(strokes) > 120) else "stage3"
            regimes_all.append(regime)
            rs = regime_stats[regime]
            rs["total_strokes"].append(len(strokes))
            rs["l0_strokes"].append(n_l0)
            rs["l1_strokes"].append(n_l1)
            rs["l2_strokes"].append(n_l2)
            rs["small_l1_polys"].append(small_l1)
            rs["fill_verts_total"].append(fill_verts)
            rs["max_fill_verts"].append(max_v)

            # Exact v3 token length on a deterministic 5% subsample (every 20th row) for speed
            if scanned % 20 == 0:
                t_full, _ = encode_drawing(doc, max_seq_len=16384, augment=False)
                t_lite = encode_drawing_balanced_lite(doc, max_seq_len=3200)
                rs["v3_full_tokens"].append(len(t_full))
                rs["v3_lite_tokens"].append(len(t_lite))
            scanned += 1

        if scanned % 40960 == 0 or scanned == n_total:
            print(f"step 1/5 | scanned {scanned:,}/{n_total:,} rows ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Step 2: Compute 64-bit dHash for all images in orig_img256.bin
    print("step 2/5 | Computing 64-bit dHashes across orig_img256.bin...", flush=True)
    idx_tbl = pq.read_table(args.img_idx, columns=["id", "offset", "length"])
    idx_ids = idx_tbl.column("id").to_pylist()
    idx_offs = idx_tbl.column("offset").to_pylist()
    idx_lens = idx_tbl.column("length").to_pylist()
    img_map = {str(i): (int(o), int(l)) for i, o, l in zip(idx_ids, idx_offs, idx_lens)}

    todo = []
    missing_imgs = 0
    for rid in ids_all:
        rec = img_map.get(rid)
        if rec is not None:
            todo.append((rid, rec[0], rec[1]))
        else:
            missing_imgs += 1

    chunk_sz = max(1, (len(todo) + args.workers * 4 - 1) // (args.workers * 4))
    chunks = [(args.img_bin, todo[i : i + chunk_sz]) for i in range(0, len(todo), chunk_sz)]
    dhash_map = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for ci, res in enumerate(pool.map(_compute_dhash_batch, chunks), 1):
            for rid, dh in res:
                dhash_map[rid] = dh
            if ci % 8 == 0 or ci == len(chunks):
                print(f"step 2/5 | dhash chunk {ci}/{len(chunks)} ({len(dhash_map):,} hashed, {time.perf_counter()-t0:.1f}s)", flush=True)

    hashes_u64 = np.array([dhash_map.get(rid, 0) for rid in ids_all], dtype=np.uint64)

    # Step 3: Cluster near-duplicates (Hamming <= max_hamming) & build persistent train/val split
    print(f"step 3/5 | Clustering near-duplicates (Hamming <= {args.max_hamming}) & building stratified split...", flush=True)
    cluster_ids = cluster_dhashes_hamming(hashes_u64, max_hamming=args.max_hamming)
    n_clusters = int(cluster_ids.max()) + 1
    cluster_members = defaultdict(list)
    for idx, cid in enumerate(cluster_ids.tolist()):
        cluster_members[cid].append(idx)
    dup_clusters = sum(1 for m in cluster_members.values() if len(m) > 1)
    dup_items = sum(len(m) for m in cluster_members.values() if len(m) > 1)

    # Stratify clusters by majority (regime, source) and assign entire clusters to val (~val_frac)
    rng = np.random.default_rng(args.seed)
    strata = defaultdict(list)
    for cid, mems in cluster_members.items():
        # Majority regime + source
        reg = Counter(regimes_all[i] for i in mems).most_common(1)[0][0]
        src = Counter(sources_all[i] for i in mems).most_common(1)[0][0]
        strata[(reg, src)].append(cid)

    val_mask = np.zeros(n_total, dtype=np.bool_)
    for key, cids in sorted(strata.items()):
        cids_arr = np.array(cids, dtype=np.int32)
        rng.shuffle(cids_arr)
        target_val = max(1, int(round(sum(len(cluster_members[c]) for c in cids) * args.val_frac)))
        got = 0
        for c in cids_arr.tolist():
            mems = cluster_members[c]
            # Avoid putting a huge near-dup cluster into val if it would blow up the stratum
            if got > 0 and got + len(mems) > target_val * 1.5 and len(mems) > 10:
                continue
            for i in mems:
                val_mask[i] = True
            got += len(mems)
            if got >= target_val:
                break

    splits_out = ["val" if v else "train" for v in val_mask.tolist()]
    n_val = int(val_mask.sum())
    n_train = n_total - n_val

    # Verify zero cluster leakage between train and val
    train_c = set(cluster_ids[~val_mask].tolist())
    val_c = set(cluster_ids[val_mask].tolist())
    assert len(train_c & val_c) == 0, "Cluster leakage detected!"

    split_path = out_dir / "dhash_split_v1.parquet"
    split_tbl = pa.table(
        {
            "id": pa.array(ids_all, type=pa.string()),
            "split": pa.array(splits_out, type=pa.string()),
            "dhash64": pa.array(hashes_u64, type=pa.uint64()),
            "cluster_id": pa.array(cluster_ids, type=pa.int32()),
            "source": pa.array(sources_all, type=pa.string()),
            "density_regime": pa.array(regimes_all, type=pa.string()),
        }
    )
    pq.write_table(split_tbl, split_path, compression="zstd")
    print(
        f"step 3/5 | Saved persistent split to {split_path} | train={n_train:,} val={n_val:,} "
        f"| clusters={n_clusters:,} near_dup_clusters={dup_clusters:,} ({dup_items:,} items)",
        flush=True,
    )

    # Step 4: Native-render round-trip fidelity check on stratified val sample
    print(f"step 4/5 | Running native-render round-trip fidelity check ({args.roundtrip_samples} val artworks)...", flush=True)
    val_dense_ids = [ids_all[i] for i in range(n_total) if val_mask[i] and regimes_all[i] == "dense_s12"]
    val_s3_ids = [ids_all[i] for i in range(n_total) if val_mask[i] and regimes_all[i] == "stage3"]
    half_n = args.roundtrip_samples // 2
    pick_dense = set(rng.choice(val_dense_ids, size=min(half_n, len(val_dense_ids)), replace=False).tolist())
    pick_s3 = set(rng.choice(val_s3_ids, size=min(half_n, len(val_s3_ids)), replace=False).tolist())
    pick_all = pick_dense | pick_s3

    rt_rows = []
    for batch in pf.iter_batches(batch_size=4096, columns=["id", "source", "drawing_json"]):
        for rid, src, dj in zip(
            batch.column("id").to_pylist(),
            batch.column("source").to_pylist(),
            batch.column("drawing_json").to_pylist(),
        ):
            rid_s = str(rid)
            if rid_s in pick_all:
                rt_rows.append((rid_s, str(src), "dense_s12" if rid_s in pick_dense else "stage3", json.loads(dj)))

    rt_results = {"dense_s12": defaultdict(list), "stage3": defaultdict(list)}
    with tempfile.TemporaryDirectory() as tmp_dir:
        orig_docs = [r[3] for r in rt_rows]
        v3_full_docs = []
        v3_lite_docs = []
        stroke_rec_docs = []

        for _, _, reg, doc in rt_rows:
            # 1) Full v3 (6656)
            t_full, _ = encode_drawing(doc, max_seq_len=6656, augment=False)
            v3_full_docs.append(decode_tokens(t_full))
            # 2) Balanced ~3200-token scalar v3
            t_lite = encode_drawing_balanced_lite(doc, max_seq_len=3200)
            v3_lite_docs.append(decode_tokens(t_lite))
            # 3) Canonical stroke-record converter (<=320 strokes) -> v3 tokens -> decode_tokens
            recs = doc_to_stroke_records(doc, max_strokes=320, max_fill_verts=24)
            t_rec = stroke_records_to_v3_tokens(recs, max_fill_verts=24)
            stroke_rec_docs.append(decode_tokens(t_rec))

            rt_results[reg]["n_strokes_orig"].append(len(doc.get("strokes", [])))
            rt_results[reg]["n_strokes_rec"].append(len(recs))
            rt_results[reg]["toks_full"].append(len(t_full))
            rt_results[reg]["toks_lite"].append(len(t_lite))
            rt_results[reg]["toks_rec"].append(len(t_rec))

        im_orig = render_docs_via_node(orig_docs, args.svg2drawing, tmp_dir)
        im_full = render_docs_via_node(v3_full_docs, args.svg2drawing, tmp_dir)
        im_lite = render_docs_via_node(v3_lite_docs, args.svg2drawing, tmp_dir)
        im_rec = render_docs_via_node(stroke_rec_docs, args.svg2drawing, tmp_dir)

        for i, (_, _, reg, _) in enumerate(rt_rows):
            rt_results[reg]["psnr_v3_full"].append(compute_psnr(im_orig[i], im_full[i]))
            rt_results[reg]["psnr_v3_lite3200"].append(compute_psnr(im_orig[i], im_lite[i]))
            rt_results[reg]["psnr_stroke_rec320"].append(compute_psnr(im_orig[i], im_rec[i]))

    # Step 5: Summarize and save report
    focal_summary = {}
    for cat, words in FOCAL_TERMS.items():
        focal_summary[cat] = {
            w: {
                "any": int(cap_doc_freq["any"][w]),
                "short": int(cap_doc_freq["short"][w]),
                "medium": int(cap_doc_freq["medium"][w]),
                "detailed": int(cap_doc_freq["detailed"][w]),
            }
            for w in words
        }

    report = {
        "total_rows": n_total,
        "missing_orig_img256": missing_imgs,
        "split": {
            "path": str(split_path),
            "train": n_train,
            "val": n_val,
            "val_frac_actual": round(n_val / n_total, 5),
            "max_hamming": args.max_hamming,
            "n_clusters": n_clusters,
            "near_dup_clusters": dup_clusters,
            "near_dup_items": dup_items,
            "val_dense_s12": len(val_dense_ids),
            "val_stage3": len(val_s3_ids),
        },
        "minimal_pair_exact_train_hits": dict(mp_exact_hits),
        "caption_word_lengths": {g: quantiles(v) for g, v in cap_lens.items()},
        "focal_term_frequencies": focal_summary,
        "pressure_distribution": dict(pressure_stats),
        "source_layer_max": {
            s: {"count": int(source_counts[s]), "max_l1": int(source_l1_max[s]), "max_l2": int(source_l2_max[s])}
            for s in sorted(source_counts, key=lambda x: -source_counts[x])
        },
        "regime_distributions": {
            reg: {k: quantiles(v) for k, v in stats.items()}
            for reg, stats in regime_stats.items()
        },
        "roundtrip_fidelity": {
            reg: {k: quantiles(v, qs=(0.10, 0.25, 0.50, 0.75, 0.90)) for k, v in stats.items()}
            for reg, stats in rt_results.items()
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    report_path = out_dir / "step0_audit_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"step 5/5 | DONE! Wrote {report_path} in {report['elapsed_sec']}s", flush=True)

    # Print concise executive summary to stdout
    print("\n=== STEP 0 AUDIT SUMMARY ===", flush=True)
    for reg in ("dense_s12", "stage3"):
        rd = report["regime_distributions"][reg]
        rt = report["roundtrip_fidelity"][reg]
        if not rd.get("total_strokes"):
            continue
        print(
            f"[{reg}] n={rd['total_strokes']['count']:,} | strokes p50={rd['total_strokes']['p50']} p95={rd['total_strokes']['p95']} "
            f"| v3_full_toks p50={rd['v3_full_tokens']['p50']} p95={rd['v3_full_tokens']['p95']} "
            f"| RT PSNR: full_v3={rt['psnr_v3_full']['mean']:.2f}dB, lite3200={rt['psnr_v3_lite3200']['mean']:.2f}dB, "
            f"stroke_rec320={rt['psnr_stroke_rec320']['mean']:.2f}dB",
            flush=True,
        )
    print(f"Pressure stats: {dict(pressure_stats)}", flush=True)
    print(f"Minimal-pair exact train hits: {dict(mp_exact_hits)}", flush=True)


if __name__ == "__main__":
    main()
