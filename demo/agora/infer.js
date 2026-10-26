// CPU side of the FINAL AGORA UGB student: fp16 decoding, the regressor container, the driving
// sequence and camera tracks, the MLP forward and the int8 coefficient fold.  Shared by the viewer
// (main.js, both as the ?mlp=cpu path and as the weight loader of the GPU passes) and the node
// check (checks/dump_js_frames.js).
//
// The student is  c = net.4(leaky(net.2(leaky(net.0 . x))))  with  x = [w_code(512), flame55(55), 0]
// (567 padded to 568 so every weight row is read four inputs at a time), LeakyReLU slope 0.2, the
// output standardisation folded into net.4 at export time (the container emits physical
// coefficients directly).  reference_impl.SharedAssets.regressor is the same maths in numpy.
(function (root, factory) {
    if (typeof module !== 'undefined' && module.exports) module.exports = factory();
    else root.AgoraInfer = factory();
})(typeof self !== 'undefined' ? self : this, function () {
    'use strict';

    const W_DIM = 512, FLAME_DIM = 55, IN_DIM = W_DIM + FLAME_DIM, IN_PAD = 568;
    const LEAKY_SLOPE = 0.2;
    const CAM_ROW = 20;             // w2c[3x4] row-major, fx fy cx cy (normalised), sh centre, pad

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

    function leaky(s) { return s > 0 ? s : LEAKY_SLOPE * s; }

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

    function layer(name, raw, act) {
        const L = { name, w16: raw.w16, b16: raw.b16, inDim: raw.inDim, outDim: raw.outDim,
                    bias: halfArrayToFloat(raw.b16), act, _w: null };
        L.weight = () => L._w || (L._w = halfArrayToFloat(L.w16));     // decoded lazily (CPU path only)
        return L;
    }

    // mlp_fp16.bin -> [net.0 (568 in, leaky), net.2 (leaky), net.4 (K out)]; `spec` is
    // manifest.regressor.layers and is checked against the file.
    function parseMlp(buffer, spec) {
        const raw = parseContainer(buffer);
        if (raw.length !== 3) throw new Error(`mlp container has ${raw.length} layers, expected 3`);
        const names = ['net.0', 'net.2', 'net.4'];
        if (spec) spec.forEach((s, i) => {
            if (s.name !== names[i] || s.in !== raw[i].inDim || s.out !== raw[i].outDim)
                throw new Error(`mlp layer ${i}: manifest says ${s.name} ${s.in}x${s.out}, file has ${raw[i].inDim}x${raw[i].outDim}`);
        });
        if (raw[0].inDim !== IN_PAD) throw new Error(`net.0 takes ${raw[0].inDim} inputs, the exporter pads to ${IN_PAD}`);
        if (raw[1].inDim !== raw[0].outDim || raw[2].inDim !== raw[1].outDim)
            throw new Error('mlp container: layer widths do not chain');
        for (const r of raw) if (r.inDim % 4) throw new Error(`${r.inDim}-wide input is not a multiple of 4`);
        return [layer('net.0', raw[0], 'leaky'), layer('net.2', raw[1], 'leaky'), layer('net.4', raw[2], null)];
    }

    // int8_coef_scale.bin: header [K,0,0,0] + fp32[K] (1.0 outside the int8-stored groups)
    function readCoefScale(buffer) {
        const K = new Uint32Array(buffer, 0, 1)[0];
        return new Float32Array(buffer.slice(16, 16 + 4 * K));
    }

    // shared/sequences/<seq>.bin: header [n, 55, 6, 0] + fp32 flame55[n, 55] + fp32 camera6[n, 6]
    function makeSequence(buffer) {
        const header = new Uint32Array(buffer, 0, 4);
        const n = header[0], d55 = header[1], d6 = header[2];
        if (d55 !== FLAME_DIM) throw new Error(`sequence rows are ${d55} wide, the regressor takes ${FLAME_DIM}`);
        const payload = new Float32Array(buffer, 16, n * (d55 + d6));
        const flame = payload.subarray(0, n * d55), cam6 = payload.subarray(n * d55);
        return {
            n,
            flame55: (t) => flame.subarray(t * d55, (t + 1) * d55),
            camera6: (t) => cam6.subarray(t * d6, (t + 1) * d6),
        };
    }

    // shared/seed<N>/cams_<seq>.bin: header [n, 20, 0, 0] + fp32 rows
    function makeCameras(buffer) {
        const header = new Uint32Array(buffer, 0, 4);
        const n = header[0], row = header[1];
        if (row !== CAM_ROW) throw new Error(`camera rows are ${row} wide, expected ${CAM_ROW}`);
        const rows = new Float32Array(buffer, 16, n * row);
        return {
            n,
            row: (t) => rows.subarray(t * row, (t + 1) * row),
            // row-major 4x4 world-to-camera (the stored 3x4 plus [0,0,0,1])
            w2c(t) { const r = rows.subarray(t * row, t * row + 12); return [...r, 0, 0, 0, 1]; },
            intrinsics(t) { const r = rows.subarray(t * row + 12, t * row + 16); return { fx: r[0], fy: r[1], cx: r[2], cy: r[3] }; },
            shCentre(t) { return rows.subarray(t * row + 16, t * row + 19); },
        };
    }

    // x = [w_code, flame55, 0] -> Float32Array[568]
    function buildInput(wCode, flame55, out) {
        out = out || new Float32Array(IN_PAD);
        out.set(wCode, 0);
        out.set(flame55, W_DIM);
        out[IN_DIM] = 0;
        return out;
    }

    // y[o] = act(b[o] + sum_i x[i] W[o, i])
    function dense(L, x) {
        const W = L.weight(), inDim = L.inDim, outDim = L.outDim;
        const y = new Float32Array(outDim);
        for (let o = 0; o < outDim; o++) {
            let s = L.bias[o];
            const row = o * inDim;
            for (let i = 0; i < inDim; i++) s += W[row + i] * x[i];
            y[o] = L.act === 'leaky' ? leaky(s) : s;
        }
        return y;
    }

    function forward(layers, x) {
        let h = x;
        for (const L of layers) h = dense(L, h);
        return h;
    }

    // Returns {input(flame55), coefficients(flame55)} for one identity.  `coefScale` is the int8
    // fold (null for fp32/fp16); the shader multiplies the per-Gaussian half in.
    function makeRegressor(layers, wCode, coefScale) {
        const w = new Float32Array(wCode);
        if (w.length !== W_DIM) throw new Error(`w_code has ${w.length} entries, expected ${W_DIM}`);
        const K = layers[layers.length - 1].outDim;
        if (coefScale && coefScale.length !== K) throw new Error(`coef scale is ${coefScale.length} wide, the regressor produces ${K}`);
        const x = new Float32Array(IN_PAD);
        return {
            K, coefficientScale: coefScale || null,
            input: (flame55) => buildInput(w, flame55, x),
            coefficients(flame55) {
                const c = forward(layers, buildInput(w, flame55, x));
                if (coefScale) for (let i = 0; i < c.length; i++) c[i] *= coefScale[i];
                return c;
            },
        };
    }

    return {
        W_DIM, FLAME_DIM, IN_DIM, IN_PAD, LEAKY_SLOPE, CAM_ROW,
        halfToFloat, halfArrayToFloat, leaky,
        parseContainer, parseMlp, readCoefScale, makeSequence, makeCameras,
        buildInput, dense, forward, makeRegressor,
    };
});
