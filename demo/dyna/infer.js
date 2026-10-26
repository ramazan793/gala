// CPU side of the FINAL DynaAvatar UGB student: fp16 decoding, the regressor containers, the
// driving-window builder, the encoder-free rawtemp regressor and the int8 coefficient fold.
// Shared by the viewer (main.js, both as the ?mlp=cpu path and as the weight loader of the GPU
// passes) and the node check (checks/dump_js_frames.js).
//
// The student is  c = raw(h, window) - raw(h, window_ref)  with
//
//     raw = trunk.4(SiLU(trunk.2(SiLU(trunk.0[motion] . f + b_id))))
//     f   = flatten(SiLU(tconv.2(SiLU(tconv.0(embed.2(SiLU(embed.0(x))))))))     x[t] = [window_t, betas]
//
// where b_id = trunk.0[identity] . id_enc(h) + trunk.0.bias is folded per identity at export time
// and c_ref = raw(h, window_ref) is stored per identity and rung.  Two column re-orderings are
// applied on load so that every weight matrix is read contiguously along its input:
//   conv    W[o, i*3 + tap]     ->  W'[o, tap*C + i]       (tap-major)
//   trunk.0 W[o, ch*16 + t]     ->  W'[o, t*512 + ch]      (time-major: f' is h3 flattened row-major)
// The GPU passes in main.js read the same re-ordered fp16 bits from RGBA16F textures.
(function (root, factory) {
    if (typeof module !== 'undefined' && module.exports) module.exports = factory();
    else root.DynaInfer = factory();
})(typeof self !== 'undefined' ? self : this, function () {
    'use strict';

    const N_FRAMES = 16, N_ROWS = 23, ROW_DIM = N_ROWS * 3, N_BETAS = 10, FEAT_DIM = ROW_DIM + N_BETAS;
    const FEAT_PAD = 80;            // FEAT_DIM rounded up to a multiple of 4 (one zero input)
    const NJ = 55;

    function halfToFloat(h) {
        const s = (h & 0x8000) ? -1 : 1;
        const e = (h >> 10) & 0x1f;
        const f = h & 0x3ff;
        if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
        if (e === 31) return f ? NaN : s * Infinity;
        return s * Math.pow(2, e - 15) * (1 + f / 1024);
    }

    function halfArrayToFloat(u16) {
        const table = halfArrayToFloat._table || (halfArrayToFloat._table = (() => {
            const t = new Float32Array(65536);
            for (let i = 0; i < 65536; i++) t[i] = halfToFloat(i);
            return t;
        })());
        const out = new Float32Array(u16.length);
        for (let i = 0; i < u16.length; i++) out[i] = table[u16[i]];
        return out;
    }

    // torch.nn.SiLU: x * sigmoid(x)
    function silu(x) {
        return x / (1 + Math.exp(-x));
    }

    function siluInPlace(a) {
        for (let i = 0; i < a.length; i++) a[i] = a[i] / (1 + Math.exp(-a[i]));
        return a;
    }

    // Flex's container: header uint32 [n_layers,0,0,0]; per layer uint32 [in,out] + fp16 W[out,in]
    // + fp16 b[out].  Returns raw fp16 views (no decoding).
    function parseContainer(buffer) {
        const header = new Uint32Array(buffer, 0, 4);
        const nLayers = header[0];
        let offset = 16;
        const layers = [];
        for (let l = 0; l < nLayers; l++) {
            const dims = new Uint32Array(buffer, offset, 2);
            const inDim = dims[0], outDim = dims[1];
            offset += 8;
            const w16 = new Uint16Array(buffer, offset, inDim * outDim);
            offset += inDim * outDim * 2;
            const b16 = new Uint16Array(buffer, offset, outDim);
            offset += outDim * 2;
            layers.push({ inDim, outDim, w16, b16 });
        }
        return layers;
    }

    // W[o, i*taps + tap] -> W'[o, tap*inCh + i]
    function convTapMajor(w16, outDim, inCh, taps) {
        const out = new Uint16Array(outDim * inCh * taps);
        for (let o = 0; o < outDim; o++) {
            const src = o * inCh * taps, dst = o * inCh * taps;
            for (let i = 0; i < inCh; i++)
                for (let tap = 0; tap < taps; tap++) out[dst + tap * inCh + i] = w16[src + i * taps + tap];
        }
        return out;
    }

    // W[o, ch*nT + t] -> W'[o, t*nCh + ch]
    function timeMajor(w16, outDim, nCh, nT) {
        const n = nCh * nT, out = new Uint16Array(outDim * n);
        for (let o = 0; o < outDim; o++) {
            const src = o * n, dst = o * n;
            for (let ch = 0; ch < nCh; ch++)
                for (let t = 0; t < nT; t++) out[dst + t * nCh + ch] = w16[src + ch * nT + t];
        }
        return out;
    }

    // W[o, i] (inDim) -> W'[o, i] (inPad, zero-filled)
    function padColumns(w16, outDim, inDim, inPad) {
        if (inPad === inDim) return w16;
        const out = new Uint16Array(outDim * inPad);
        for (let o = 0; o < outDim; o++) out.set(w16.subarray(o * inDim, (o + 1) * inDim), o * inPad);
        return out;
    }

    function layer(name, w16, b16, inDim, outDim, extra) {
        const L = { name, w16, b16, inDim, outDim, bias: halfArrayToFloat(b16), _w: null, ...(extra || {}) };
        L.weight = () => L._w || (L._w = halfArrayToFloat(L.w16));     // decoded lazily (CPU path only)
        return L;
    }

    // shared/regressor_shared_fp16.bin -> the six shared layers with the re-ordered, padded columns
    function parseSharedRegressor(buffer, spec) {
        const raw = parseContainer(buffer);
        const names = ['embed.0', 'embed.2', 'tconv.0', 'tconv.2', 'trunk.0', 'trunk.2'];
        if (raw.length !== 6) throw new Error(`regressor container has ${raw.length} layers, expected 6`);
        if (spec) spec.forEach((s, i) => {
            if (s.name !== names[i] || s.in !== raw[i].inDim || s.out !== raw[i].outDim)
                throw new Error(`regressor layer ${i}: manifest says ${s.name} ${s.in}x${s.out}, file has ${raw[i].inDim}x${raw[i].outDim}`);
        });
        const [e0, e2, c0, c2, t0, t2] = raw;
        const C = e0.outDim;
        if (e0.inDim !== FEAT_DIM || c0.inDim !== 3 * C || t0.inDim !== C * N_FRAMES)
            throw new Error('regressor container dimensions do not match the rawtemp architecture');
        return {
            embed0: layer('embed.0', padColumns(e0.w16, e0.outDim, e0.inDim, FEAT_PAD), e0.b16, FEAT_PAD, e0.outDim, { silu: true }),
            embed2: layer('embed.2', e2.w16, e2.b16, e2.inDim, e2.outDim, { silu: false }),
            tconv0: layer('tconv.0', convTapMajor(c0.w16, c0.outDim, C, 3), c0.b16, c0.inDim, c0.outDim, { silu: true, taps: 3, ch: C }),
            tconv2: layer('tconv.2', convTapMajor(c2.w16, c2.outDim, C, 3), c2.b16, c2.inDim, c2.outDim, { silu: true, taps: 3, ch: C }),
            trunk0: layer('trunk.0', timeMajor(t0.w16, t0.outDim, C, N_FRAMES), t0.b16, t0.inDim, t0.outDim, { silu: true, ch: C }),
            trunk2: layer('trunk.2', t2.w16, t2.b16, t2.inDim, t2.outDim, { silu: true }),
            channels: C, hidden: t0.outDim,
        };
    }

    // r<key>/head_fp16.bin -> trunk.4 of this rung
    function parseHead(buffer) {
        const raw = parseContainer(buffer);
        if (raw.length !== 1) throw new Error(`head container has ${raw.length} layers, expected 1`);
        const h = raw[0];
        return layer('trunk.4', h.w16, h.b16, h.inDim, h.outDim, { silu: false });
    }

    // int8_coef_scale.bin: header [K,0,0,0] + fp32[K] (1.0 outside the int8-stored groups)
    function readCoefScale(buffer) {
        const K = new Uint32Array(buffer, 0, 1)[0];
        return new Float32Array(buffer.slice(16, 16 + 4 * K));
    }

    // cref_r<key>.bin: header [K,0,0,0] + fp32[K]
    function readCRef(buffer) {
        const K = new Uint32Array(buffer, 0, 1)[0];
        return new Float32Array(buffer.slice(16, 16 + 4 * K));
    }

    // The driving sequence (sequences/<take>.bin): header [n, row_dim, pose_dim, n_pre], then n_pre
    // pre-roll rows and per frame [motion(row_dim) | aa55 | trans | expr].  Two motion kinds:
    //   raw_window_rows  row_dim 69, n_pre 15: window[k] = rows[n_pre + t - k]   (sliding view)
    //   raw_windows      row_dim 16*69, n_pre 0: one whole [16, 23, 3] window per frame
    function makeSequence(buffer, seqJson) {
        const header = new Uint32Array(buffer, 0, 4);
        const n = header[0], rowDim = header[1], poseDim = header[2], nPre = header[3];
        const kind = seqJson.motion.kind;
        const stride = rowDim + poseDim;
        const payload = new Float32Array(buffer, 16, nPre * rowDim + n * stride);
        const frames = payload.subarray(nPre * rowDim);
        let rows = null;
        if (kind === 'raw_window_rows') {
            if (rowDim !== ROW_DIM || nPre !== N_FRAMES - 1) throw new Error(`raw_window_rows: row_dim ${rowDim}, pre-roll ${nPre}`);
            rows = new Float32Array((nPre + n) * ROW_DIM);
            rows.set(payload.subarray(0, nPre * ROW_DIM), 0);
            for (let t = 0; t < n; t++) rows.set(frames.subarray(t * stride, t * stride + ROW_DIM), (nPre + t) * ROW_DIM);
        } else if (kind === 'raw_windows') {
            if (rowDim !== N_FRAMES * ROW_DIM) throw new Error(`raw_windows: row_dim ${rowDim}`);
        } else throw new Error(`unknown motion kind ${kind}`);
        const exprDim = poseDim - 3 * NJ - 3;
        return {
            n, kind, rowDim, poseDim, nPre, exprDim, frames, stride,
            // -> Float32Array[16 * 69], index k = frame t-k
            window(t, out) {
                out = out || new Float32Array(N_FRAMES * ROW_DIM);
                if (kind === 'raw_windows') out.set(frames.subarray(t * stride, t * stride + rowDim));
                else for (let k = 0; k < N_FRAMES; k++) {
                    const r = (nPre + t - k) * ROW_DIM;
                    out.set(rows.subarray(r, r + ROW_DIM), k * ROW_DIM);
                }
                return out;
            },
            pose(t) {
                const p = t * stride + rowDim;
                return { aa: frames.subarray(p, p + 3 * NJ), trans: frames.subarray(p + 3 * NJ, p + 3 * NJ + 3),
                         expr: frames.subarray(p + 3 * NJ + 3, p + poseDim) };
            },
        };
    }

    // x[k] = [window_k (69), betas (10), 0]  -> Float32Array[16 * 80], the regressor input grid
    function buildInput(window, betas, out) {
        out = out || new Float32Array(N_FRAMES * FEAT_PAD);
        for (let k = 0; k < N_FRAMES; k++) {
            const o = k * FEAT_PAD;
            out.set(window.subarray(k * ROW_DIM, (k + 1) * ROW_DIM), o);
            for (let i = 0; i < N_BETAS; i++) out[o + ROW_DIM + i] = betas[i];
            out[o + FEAT_DIM] = 0;
        }
        return out;
    }

    // y[t, o] = b[o] + sum_i x[t, i] W[o, i]   (rows of the grid independently)
    function dense(L, x, nT, act) {
        const W = L.weight(), inDim = L.inDim, outDim = L.outDim;
        const y = new Float32Array(nT * outDim);
        for (let t = 0; t < nT; t++) {
            const xo = t * inDim, yo = t * outDim;
            for (let o = 0; o < outDim; o++) {
                let s = L.bias[o];
                const row = o * inDim;
                for (let i = 0; i < inDim; i++) s += W[row + i] * x[xo + i];
                y[yo + o] = act ? s / (1 + Math.exp(-s)) : s;
            }
        }
        return y;
    }

    // y[t, o] = SiLU(b[o] + sum_tap sum_i x[t + tap - 1, i] W'[o, tap*C + i]), zero padded in t
    function conv(L, x, nT) {
        const W = L.weight(), C = L.ch, taps = L.taps, outDim = L.outDim, inDim = L.inDim;
        const y = new Float32Array(nT * outDim);
        for (let t = 0; t < nT; t++) {
            for (let o = 0; o < outDim; o++) {
                let s = L.bias[o];
                for (let tap = 0; tap < taps; tap++) {
                    const tt = t + tap - 1;
                    if (tt < 0 || tt >= nT) continue;
                    const row = o * inDim + tap * C, xo = tt * C;
                    for (let i = 0; i < C; i++) s += W[row + i] * x[xo + i];
                }
                y[t * outDim + o] = s / (1 + Math.exp(-s));
            }
        }
        return y;
    }

    // raw(h, window): the full forward on the CPU, fp16 weights, fp32 accumulation
    function regressorRaw(shared, head, x, bId) {
        const h0 = dense(shared.embed0, x, N_FRAMES, true);
        const h1 = dense(shared.embed2, h0, N_FRAMES, false);
        const h2 = conv(shared.tconv0, h1, N_FRAMES);
        const h3 = conv(shared.tconv2, h2, N_FRAMES);          // [16, C] row-major == f' (time-major)
        const W0 = shared.trunk0.weight(), hid = shared.trunk0.outDim, n = shared.trunk0.inDim;
        const z = new Float32Array(hid);
        for (let o = 0; o < hid; o++) {
            let s = bId[o];
            const row = o * n;
            for (let i = 0; i < n; i++) s += W0[row + i] * h3[i];
            z[o] = s / (1 + Math.exp(-s));
        }
        const z2 = dense(shared.trunk2, z, 1, true);
        return dense(head, z2, 1, false);
    }

    // Returns {coefficients(window, betas)} for one identity on one rung.  `coefficientScale` is
    // the int8 fold (null for fp32/fp16); the shader multiplies the per-Gaussian half in.
    function makeRegressor(shared, head, identity, cRef, coefScale) {
        const bId = new Float32Array(identity.b_id);
        const betas = new Float32Array(identity.betas);
        if (cRef.length !== head.outDim) throw new Error(`c_ref is ${cRef.length} wide, the head produces ${head.outDim}`);
        const x = new Float32Array(N_FRAMES * FEAT_PAD);
        return {
            bId, betas, cRef, coefficientScale: coefScale || null,
            input: (window) => buildInput(window, betas, x),
            coefficients(window) {
                const raw = regressorRaw(shared, head, buildInput(window, betas, x), bId);
                const c = new Float32Array(raw.length);
                for (let i = 0; i < raw.length; i++) c[i] = raw[i] - cRef[i];
                if (coefScale) for (let i = 0; i < c.length; i++) c[i] *= coefScale[i];
                return c;
            },
        };
    }

    return {
        N_FRAMES, N_ROWS, ROW_DIM, N_BETAS, FEAT_DIM, FEAT_PAD, NJ,
        halfToFloat, halfArrayToFloat, silu, siluInPlace,
        parseContainer, parseSharedRegressor, parseHead, readCoefScale, readCRef,
        convTapMajor, timeMajor, padColumns,
        makeSequence, buildInput, regressorRaw, makeRegressor,
    };
});
