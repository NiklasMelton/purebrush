// Tile-parallel exact differentiable brushstroke rasterizer (CPU, C++17).
// Matches purebrush/diff_vectorizer.py::_render_strokes_diff mathematically
// in both forward and backward passes, using exact bounding-box culling +
// 16x16 tile parallelism across std::thread workers.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int TILE_SZ = 16;

struct StrokePrecomp {
    float r0;
    float sharp;
    float dsharp_dsoft;
    float center_op;
    float eff_alpha;
    int ix0, ix1, iy0, iy1;
    // Per-segment precomputed values (up to 16 segments; M is typically 9)
    float ax[16], ay[16];
    float abx[16], aby[16];
    float ab2_raw[16], ab2[16], inv_ab2[16];
    float rs_raw[16], inv_rs[16];
};

static inline void precompute_strokes(
    int N, int M, int H, int W,
    const float* a, const float* b, const float* r_seg,
    const float* alphas, const float* softness,
    std::vector<StrokePrecomp>& sp,
    std::vector<std::vector<int>>& tile_strokes,
    int n_tiles_x, int n_tiles_y
) {
    sp.resize(N);
    const float inv_dx = (W > 1) ? float(W - 1) / 99.0f : 1.0f;
    const float inv_dy = (H > 1) ? float(H - 1) / 99.0f : 1.0f;

    for (int i = 0; i < N; ++i) {
        StrokePrecomp& s = sp[i];
        const float soft = softness[i];
        const float hw2 = 0.16f * 0.16f + (1.2f * soft) * (1.2f * soft);
        const float hw = std::sqrt(hw2);
        s.r0 = 1.0f - 0.11f * soft;
        s.sharp = 2.6f / hw;
        s.dsharp_dsoft = -s.sharp * (1.44f * soft) / hw2;
        s.center_op = 1.0f - 0.55f * soft;
        s.eff_alpha = alphas[i] * s.center_op;

        float min_x = 1e9f, max_x = -1e9f;
        float min_y = 1e9f, max_y = -1e9f;
        float max_rs = 0.14f;

        for (int m = 0; m < M; ++m) {
            const int idx = (i * M + m) * 2;
            const float ax = a[idx];
            const float ay = a[idx + 1];
            const float bx = b[idx];
            const float by = b[idx + 1];
            const float abx = bx - ax;
            const float aby = by - ay;
            const float ab2_raw = abx * abx + aby * aby;
            const float ab2 = (ab2_raw > 1e-5f) ? ab2_raw : 1e-5f;

            const float rs_raw = r_seg[i * M + m];
            const float rs = (rs_raw > 0.14f) ? rs_raw : 0.14f;

            s.ax[m] = ax;
            s.ay[m] = ay;
            s.abx[m] = abx;
            s.aby[m] = aby;
            s.ab2_raw[m] = ab2_raw;
            s.ab2[m] = ab2;
            s.inv_ab2[m] = 1.0f / ab2;
            s.rs_raw[m] = rs_raw;
            s.inv_rs[m] = 1.0f / rs;

            if (ax < min_x) min_x = ax;
            if (ax > max_x) max_x = ax;
            if (bx < min_x) min_x = bx;
            if (bx > max_x) max_x = bx;
            if (ay < min_y) min_y = ay;
            if (ay > max_y) max_y = ay;
            if (by < min_y) min_y = by;
            if (by > max_y) max_y = by;
            if (rs > max_rs) max_rs = rs;
        }

        // sigmoid(-10.0) = 4.5e-5 -> negligible outside pad
        const float pad = max_rs * (s.r0 + 10.0f / std::max(s.sharp, 0.5f));
        int ix0 = int(std::floor((min_x - pad - 0.5f) * inv_dx));
        int ix1 = int(std::ceil((max_x + pad - 0.5f) * inv_dx));
        int iy0 = int(std::floor((min_y - pad - 0.5f) * inv_dy));
        int iy1 = int(std::ceil((max_y + pad - 0.5f) * inv_dy));

        s.ix0 = std::max(0, std::min(W - 1, ix0));
        s.ix1 = std::max(0, std::min(W - 1, ix1));
        s.iy0 = std::max(0, std::min(H - 1, iy0));
        s.iy1 = std::max(0, std::min(H - 1, iy1));

        if (ix1 < 0 || ix0 >= W || iy1 < 0 || iy0 >= H) {
            s.ix0 = 1; s.ix1 = 0; // empty
            continue;
        }

        const int tx0 = s.ix0 / TILE_SZ;
        const int tx1 = s.ix1 / TILE_SZ;
        const int ty0 = s.iy0 / TILE_SZ;
        const int ty1 = s.iy1 / TILE_SZ;
        for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tx = tx0; tx <= tx1; ++tx) {
                tile_strokes[ty * n_tiles_x + tx].push_back(i);
            }
        }
    }
}

struct HitRec {
    int stroke_idx;
    int best_m;
    float pre_r, pre_g, pre_b;
    float ak, cov, min_nd;
    float dx, dy, dist, t, t_raw;
};

} // namespace

extern "C" {

void render_strokes_forward_cpu(
    int N, int M, int H, int W, int num_threads,
    const float* a,
    const float* b,
    const float* r_seg,
    const float* colors,
    const float* alphas,
    const float* softness,
    const float* bg,
    float* out_canvas
) {
    const int n_tiles_x = (W + TILE_SZ - 1) / TILE_SZ;
    const int n_tiles_y = (H + TILE_SZ - 1) / TILE_SZ;
    const int n_tiles = n_tiles_x * n_tiles_y;

    std::vector<StrokePrecomp> sp;
    std::vector<std::vector<int>> tile_strokes(n_tiles);
    precompute_strokes(N, M, H, W, a, b, r_seg, alphas, softness, sp, tile_strokes, n_tiles_x, n_tiles_y);

    const float step_x = (W > 1) ? 99.0f / float(W - 1) : 0.0f;
    const float step_y = (H > 1) ? 99.0f / float(H - 1) : 0.0f;

    auto worker = [&](int tid, int n_workers) {
        for (int tile_id = tid; tile_id < n_tiles; tile_id += n_workers) {
            const int ty = tile_id / n_tiles_x;
            const int tx = tile_id % n_tiles_x;
            const int y0 = ty * TILE_SZ;
            const int y1 = std::min(H, y0 + TILE_SZ);
            const int x0 = tx * TILE_SZ;
            const int x1 = std::min(W, x0 + TILE_SZ);
            const auto& slist = tile_strokes[tile_id];

            if (slist.empty()) {
                for (int y = y0; y < y1; ++y) {
                    std::memcpy(out_canvas + (y * W + x0) * 3, bg + (y * W + x0) * 3, (x1 - x0) * 3 * sizeof(float));
                }
                continue;
            }

            for (int y = y0; y < y1; ++y) {
                const float py = 0.5f + y * step_y;
                for (int x = x0; x < x1; ++x) {
                    const float px = 0.5f + x * step_x;
                    const int p_off = (y * W + x) * 3;
                    float cr = bg[p_off];
                    float cg = bg[p_off + 1];
                    float cb = bg[p_off + 2];

                    for (int si : slist) {
                        const StrokePrecomp& s = sp[si];
                        if (x < s.ix0 || x > s.ix1 || y < s.iy0 || y > s.iy1) continue;

                        float min_nd = 1e9f;
                        for (int m = 0; m < M; ++m) {
                            const float pax = px - s.ax[m];
                            const float pay = py - s.ay[m];
                            float t = (pax * s.abx[m] + pay * s.aby[m]) * s.inv_ab2[m];
                            if (t < 0.0f) t = 0.0f;
                            else if (t > 1.0f) t = 1.0f;
                            const float dx = pax - t * s.abx[m];
                            const float dy = pay - t * s.aby[m];
                            const float nd = std::sqrt(dx * dx + dy * dy) * s.inv_rs[m];
                            if (nd < min_nd) min_nd = nd;
                        }

                        const float z = s.sharp * (s.r0 - min_nd);
                        if (z < -10.5f) continue;
                        const float cov = 1.0f / (1.0f + std::exp(-z));
                        const float ak = s.eff_alpha * cov;
                        const float oma = 1.0f - ak;
                        const int c_off = si * 3;
                        cr = cr * oma + colors[c_off] * ak;
                        cg = cg * oma + colors[c_off + 1] * ak;
                        cb = cb * oma + colors[c_off + 2] * ak;
                    }

                    out_canvas[p_off] = cr;
                    out_canvas[p_off + 1] = cg;
                    out_canvas[p_off + 2] = cb;
                }
            }
        }
    };

    const int n_workers = std::max(1, std::min(num_threads, n_tiles));
    if (n_workers == 1) {
        worker(0, 1);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_workers - 1);
        for (int t = 1; t < n_workers; ++t) {
            threads.emplace_back(worker, t, n_workers);
        }
        worker(0, n_workers);
        for (auto& th : threads) th.join();
    }
}

void render_strokes_backward_cpu(
    int N, int M, int H, int W, int num_threads,
    const float* a,
    const float* b,
    const float* r_seg,
    const float* colors,
    const float* alphas,
    const float* softness,
    const float* bg,
    const float* grad_canvas,
    float* grad_a,
    float* grad_b,
    float* grad_r_seg,
    float* grad_colors,
    float* grad_alphas,
    float* grad_softness,
    float* grad_bg
) {
    const int n_tiles_x = (W + TILE_SZ - 1) / TILE_SZ;
    const int n_tiles_y = (H + TILE_SZ - 1) / TILE_SZ;
    const int n_tiles = n_tiles_x * n_tiles_y;

    std::vector<StrokePrecomp> sp;
    std::vector<std::vector<int>> tile_strokes(n_tiles);
    precompute_strokes(N, M, H, W, a, b, r_seg, alphas, softness, sp, tile_strokes, n_tiles_x, n_tiles_y);

    const float step_x = (W > 1) ? 99.0f / float(W - 1) : 0.0f;
    const float step_y = (H > 1) ? 99.0f / float(H - 1) : 0.0f;

    const int n_workers = std::max(1, std::min(num_threads, n_tiles));

    struct ThreadGrads {
        std::vector<float> ga, gb, gr, gc, galp, gsoft;
        void init(int N_, int M_) {
            ga.assign(N_ * M_ * 2, 0.0f);
            gb.assign(N_ * M_ * 2, 0.0f);
            gr.assign(N_ * M_, 0.0f);
            gc.assign(N_ * 3, 0.0f);
            galp.assign(N_, 0.0f);
            gsoft.assign(N_, 0.0f);
        }
    };

    std::vector<ThreadGrads> tgrads(n_workers);
    for (int t = 0; t < n_workers; ++t) tgrads[t].init(N, M);

    auto worker = [&](int tid) {
        ThreadGrads& tg = tgrads[tid];
        std::vector<HitRec> hits;
        hits.reserve(64);

        for (int tile_id = tid; tile_id < n_tiles; tile_id += n_workers) {
            const int ty = tile_id / n_tiles_x;
            const int tx = tile_id % n_tiles_x;
            const int y0 = ty * TILE_SZ;
            const int y1 = std::min(H, y0 + TILE_SZ);
            const int x0 = tx * TILE_SZ;
            const int x1 = std::min(W, x0 + TILE_SZ);
            const auto& slist = tile_strokes[tile_id];

            if (slist.empty()) {
                if (grad_bg != nullptr) {
                    for (int y = y0; y < y1; ++y) {
                        std::memcpy(grad_bg + (y * W + x0) * 3, grad_canvas + (y * W + x0) * 3, (x1 - x0) * 3 * sizeof(float));
                    }
                }
                continue;
            }

            for (int y = y0; y < y1; ++y) {
                const float py = 0.5f + y * step_y;
                for (int x = x0; x < x1; ++x) {
                    const float px = 0.5f + x * step_x;
                    const int p_off = (y * W + x) * 3;
                    float cr = bg[p_off];
                    float cg = bg[p_off + 1];
                    float cb = bg[p_off + 2];

                    hits.clear();
                    for (int si : slist) {
                        const StrokePrecomp& s = sp[si];
                        if (x < s.ix0 || x > s.ix1 || y < s.iy0 || y > s.iy1) continue;

                        float min_nd = 1e9f;
                        int best_m = 0;
                        float best_dx = 0.0f, best_dy = 0.0f, best_dist = 0.0f;
                        float best_t = 0.0f, best_t_raw = 0.0f;

                        for (int m = 0; m < M; ++m) {
                            const float pax = px - s.ax[m];
                            const float pay = py - s.ay[m];
                            const float t_raw = (pax * s.abx[m] + pay * s.aby[m]) * s.inv_ab2[m];
                            float t = t_raw;
                            if (t < 0.0f) t = 0.0f;
                            else if (t > 1.0f) t = 1.0f;
                            const float dx = pax - t * s.abx[m];
                            const float dy = pay - t * s.aby[m];
                            const float dist = std::sqrt(dx * dx + dy * dy);
                            const float nd = dist * s.inv_rs[m];
                            if (nd < min_nd) {
                                min_nd = nd;
                                best_m = m;
                                best_dx = dx;
                                best_dy = dy;
                                best_dist = dist;
                                best_t = t;
                                best_t_raw = t_raw;
                            }
                        }

                        const float z = s.sharp * (s.r0 - min_nd);
                        if (z < -10.5f) continue;
                        const float cov = 1.0f / (1.0f + std::exp(-z));
                        const float ak = s.eff_alpha * cov;

                        hits.push_back({si, best_m, cr, cg, cb, ak, cov, min_nd, best_dx, best_dy, best_dist, best_t, best_t_raw});

                        const float oma = 1.0f - ak;
                        const int c_off = si * 3;
                        cr = cr * oma + colors[c_off] * ak;
                        cg = cg * oma + colors[c_off + 1] * ak;
                        cb = cb * oma + colors[c_off + 2] * ak;
                    }

                    float gr = grad_canvas[p_off];
                    float gg = grad_canvas[p_off + 1];
                    float gb = grad_canvas[p_off + 2];

                    for (int k = int(hits.size()) - 1; k >= 0; --k) {
                        const HitRec& h = hits[k];
                        const int si = h.stroke_idx;
                        const StrokePrecomp& s = sp[si];
                        const int c_off = si * 3;

                        // Color gradient
                        tg.gc[c_off]     += gr * h.ak;
                        tg.gc[c_off + 1] += gg * h.ak;
                        tg.gc[c_off + 2] += gb * h.ak;

                        // Alpha-map gradient
                        const float dL_dak = gr * (colors[c_off] - h.pre_r)
                                           + gg * (colors[c_off + 1] - h.pre_g)
                                           + gb * (colors[c_off + 2] - h.pre_b);

                        // Propagate canvas gradient backward
                        const float oma = 1.0f - h.ak;
                        gr *= oma;
                        gg *= oma;
                        gb *= oma;

                        tg.galp[si] += dL_dak * s.center_op * h.cov;
                        float dL_dsoft = dL_dak * alphas[si] * (-0.55f) * h.cov;

                        const float dL_dcov = dL_dak * s.eff_alpha;
                        const float dL_dz = dL_dcov * h.cov * (1.0f - h.cov);
                        dL_dsoft += dL_dz * (s.dsharp_dsoft * (s.r0 - h.min_nd) + s.sharp * (-0.11f));

                        const float dL_dmin_nd = dL_dz * (-s.sharp);
                        const int m = h.best_m;
                        const float inv_rs = s.inv_rs[m];

                        if (s.rs_raw[m] > 0.14f) {
                            const float dL_drs = dL_dmin_nd * (-h.min_nd * inv_rs);
                            tg.gr[si * M + m] += dL_drs;
                        }
                        tg.gsoft[si] += dL_dsoft;

                        if (h.dist > 1e-8f) {
                            const float dL_ddist = dL_dmin_nd * inv_rs;
                            const float inv_d = 1.0f / h.dist;
                            // q = a + t * (b - a); dx = px - qx -> dL/dq = -dL/ddist * (dx/dist)
                            const float dL_dqx = -dL_ddist * h.dx * inv_d;
                            const float dL_dqy = -dL_ddist * h.dy * inv_d;

                            const float omt = 1.0f - h.t;
                            float dL_dax = omt * dL_dqx;
                            float dL_day = omt * dL_dqy;
                            float dL_dbx = h.t * dL_dqx;
                            float dL_dby = h.t * dL_dqy;

                            if (h.t_raw > 0.0f && h.t_raw < 1.0f) {
                                const float abx = s.abx[m];
                                const float aby = s.aby[m];
                                const float dL_dt = dL_dqx * abx + dL_dqy * aby;
                                if (std::fabs(dL_dt) > 1e-12f) {
                                    const float pax = px - s.ax[m];
                                    const float pay = py - s.ay[m];
                                    const float inv_ab2 = s.inv_ab2[m];
                                    const float scale_den = (s.ab2_raw[m] > 1e-5f) ? (2.0f * h.t_raw * inv_ab2) : 0.0f;
                                    const float dt_dax = (-abx - pax) * inv_ab2 + scale_den * abx;
                                    const float dt_day = (-aby - pay) * inv_ab2 + scale_den * aby;
                                    const float dt_dbx = pax * inv_ab2 - scale_den * abx;
                                    const float dt_dby = pay * inv_ab2 - scale_den * aby;
                                    dL_dax += dL_dt * dt_dax;
                                    dL_day += dL_dt * dt_day;
                                    dL_dbx += dL_dt * dt_dbx;
                                    dL_dby += dL_dt * dt_dby;
                                }
                            }

                            const int pt_off = (si * M + m) * 2;
                            tg.ga[pt_off]     += dL_dax;
                            tg.ga[pt_off + 1] += dL_day;
                            tg.gb[pt_off]     += dL_dbx;
                            tg.gb[pt_off + 1] += dL_dby;
                        }
                    }

                    if (grad_bg != nullptr) {
                        grad_bg[p_off]     = gr;
                        grad_bg[p_off + 1] = gg;
                        grad_bg[p_off + 2] = gb;
                    }
                }
            }
        }
    };

    if (n_workers == 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_workers - 1);
        for (int t = 1; t < n_workers; ++t) {
            threads.emplace_back(worker, t);
        }
        worker(0);
        for (auto& th : threads) th.join();
    }

    // Reduce thread-local stroke gradients
    std::memset(grad_a, 0, N * M * 2 * sizeof(float));
    std::memset(grad_b, 0, N * M * 2 * sizeof(float));
    std::memset(grad_r_seg, 0, N * M * sizeof(float));
    std::memset(grad_colors, 0, N * 3 * sizeof(float));
    std::memset(grad_alphas, 0, N * sizeof(float));
    std::memset(grad_softness, 0, N * sizeof(float));

    for (int t = 0; t < n_workers; ++t) {
        const ThreadGrads& tg = tgrads[t];
        for (int i = 0; i < N * M * 2; ++i) {
            grad_a[i] += tg.ga[i];
            grad_b[i] += tg.gb[i];
        }
        for (int i = 0; i < N * M; ++i) grad_r_seg[i] += tg.gr[i];
        for (int i = 0; i < N * 3; ++i) grad_colors[i] += tg.gc[i];
        for (int i = 0; i < N; ++i) {
            grad_alphas[i] += tg.galp[i];
            grad_softness[i] += tg.gsoft[i];
        }
    }
}

} // extern "C"
