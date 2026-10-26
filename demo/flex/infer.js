// CPU side of the FlexAvatar UGB student: fp16 decoding, the per-identity MLP
// (exact-erf GELU, as torch.nn.GELU) and the coefficient rule
//   c = (raw(u) - raw(u_neutral)) * coefficient_scale,  u = [embedding(256), (code - mean) / std]
// Shared by the browser viewer (main.js: the ?mlp=cpu path and the weight layout of the GPU
// passes) and the node checks (checks/dump_js_coefficients.js).
(function (root, factory) {
    if (typeof module !== 'undefined' && module.exports) module.exports = factory();
    else root.FlexInfer = factory();
})(typeof self !== 'undefined' ? self : this, function () {
    'use strict';

    const IN_DIM = 256 + 135;       // identity embedding + normalised expression code
    const IN_PAD = 392;             // IN_DIM rounded up to a multiple of 4 (one zero input) for the GPU passes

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

    // Abramowitz-Stegun 7.1.26, |error| <= 1.5e-7 (the GLSL of the GPU passes is the same formula)
    function erf(x) {
        const sign = x < 0 ? -1 : 1;
        x = Math.abs(x);
        const t = 1 / (1 + 0.3275911 * x);
        const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
        return sign * y;
    }

    function gelu(x) {
        return 0.5 * x * (1 + erf(x / Math.SQRT2));
    }

    // mlp_fp16.bin: header uint32 [n_layers,0,0,0]; per layer uint32 [in,out] + fp16 W[out,in] + fp16 b[out].
    // The fp16 bits are kept (they go up to the GPU unconverted); the fp32 copies decode lazily for the CPU path.
    function parseMlp(buffer) {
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
            const L = { name: `net.${2 * l}`, inDim, outDim, w16, b16, _w: null, _b: null };
            L.weight = () => L._w || (L._w = halfArrayToFloat(L.w16));
            L.bias = () => L._b || (L._b = halfArrayToFloat(L.b16));
            layers.push(L);
        }
        return { layers };
    }

    // W[out, in] fp16 -> W[out, inPad] with zero columns appended (the GPU passes read four inputs per texel)
    function padColumns(w16, outDim, inDim, inPad) {
        if (inPad === inDim) return w16;
        const out = new Uint16Array(outDim * inPad);
        for (let o = 0; o < outDim; o++) out.set(w16.subarray(o * inDim, (o + 1) * inDim), o * inPad);
        return out;
    }

    function mlpForward(mlp, input) {
        let h = input;
        for (let l = 0; l < mlp.layers.length; l++) {
            const L = mlp.layers[l], inDim = L.inDim, outDim = L.outDim, weight = L.weight(), bias = L.bias();
            const out = new Float32Array(outDim);
            for (let o = 0; o < outDim; o++) {
                let sum = bias[o];
                const row = o * inDim;
                for (let j = 0; j < inDim; j++) sum += weight[row + j] * h[j];
                out[o] = l < mlp.layers.length - 1 ? gelu(sum) : sum;
            }
            h = out;
        }
        return h;
    }

    function mlpInput(embedding, code, mean, std, out) {
        const input = out || new Float32Array(embedding.length + code.length);
        input.set(embedding, 0);
        for (let i = 0; i < code.length; i++) input[embedding.length + i] = (code[i] - mean[i]) / std[i];
        return input;
    }

    // Returns {rawNeutral, raw(code), coefficients(code)} for one identity; `rawNeutral` may be given
    // (the stored fp32 anchor, or the GPU passes' own) else it is the MLP at the neutral code.
    function makeRegressor(mlp, manifest, identity, rawNeutral) {
        const embedding = new Float32Array(identity.identity_embedding);
        const mean = manifest.expression_mean, std = manifest.expression_std, scale = manifest.coefficient_scale;
        rawNeutral = rawNeutral || mlpForward(mlp, mlpInput(embedding, manifest.neutral_expression, mean, std));
        return {
            embedding, rawNeutral,
            input: (code, out) => mlpInput(embedding, code, mean, std, out),
            raw: (code) => mlpForward(mlp, mlpInput(embedding, code, mean, std)),
            coefficients(code) {
                const raw = mlpForward(mlp, mlpInput(embedding, code, mean, std));
                const c = new Float32Array(raw.length);
                for (let i = 0; i < raw.length; i++) c[i] = (raw[i] - rawNeutral[i]) * scale[i];
                return c;
            },
        };
    }

    // header [K,0,0,0] + fp32[K] (int8_coef_scale.bin, <clip>/neutral_raw_fp32.bin)
    function readFloatBlob(buffer) {
        const K = new Uint32Array(buffer, 0, 1)[0];
        return new Float32Array(buffer.slice(16, 16 + 4 * K));
    }

    // int8 bases store B[k, i, :] / (s_k * t_i): fold s_k (int8_coef_scale.bin) into the coefficient
    function foldCoefScale(coefficients, coefScale) {
        const out = new Float32Array(coefficients.length);
        for (let i = 0; i < coefficients.length; i++) out[i] = coefficients[i] * coefScale[i];
        return out;
    }

    return { IN_DIM, IN_PAD, halfToFloat, halfArrayToFloat, erf, gelu, parseMlp, padColumns, mlpForward, mlpInput,
             makeRegressor, readFloatBlob, foldCoefScale };
});
