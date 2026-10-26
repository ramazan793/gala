// The FINAL AGORA UGB student (metric-PCA block bases hpixq32 … hpix / a5o, the aeid MLP
// regressor) in WebGL2.
//
// The reference for every number here is web_inference/reference_impl.py, which reads the same
// exported files in numpy and is itself pinned (checks/check_reference.py) against the deployed
// torch path of ugb_evaluation/agora/ag_common.py on the DGGHEAD-158 host.  If this file and
// reference_impl disagree, this file is wrong.
//
// Per frame:
//   JS       x = [w_code(512), flame55(t), 0] (568 floats) into an R32UI texture; the frame's
//            tracked camera (w2c, K) and the SH reference centre from cams_<seq>.bin
//   P0..P2   the regressor as three fragment passes writing float bits into R32UI targets:
//            net.0 (leaky 0.2) · net.2 (leaky 0.2) · net.4 (x the int8 fold)      [?mlp=cpu: infer.js]
//   pass C   one fragment per Gaussian: neutral base + the ragged block-local basis sum of xyz /
//            scale / rotation (each Gaussian reads only its own block's components), the host's
//            constraints, SH-1 colour at the frame's sh_ref centre from the DEFORMED position,
//            the 3D covariance -> MRT pos/cov/colour RGBA32UI
//   worker   depth sort on the neutral base positions (?sort=readback: the deformed ones)
//   pass D   instanced-quad splats into a float accumulation FBO (gsplat antialiased: eps2d 0.3,
//            opacity x compensation, alpha cap 0.999, 1/255 cut)
//   pass E   background quad (C + T*bg, as the rasteriser composites it) + blit
//
// Gaussians are stored in the exporter's block-sorted order (shared/gaussian_order.bin maps back);
// block b owns the contiguous range [start_b, start_b + n_b) and, per group g, its w_g[b]
// components sit at texel off_g[b] + k*n_b + i (dim channels).
//
// URL parameters:
//   data=<dir>       config tree, data_hpixq32 … data_a5o (default data_hpix48)
//   basis=fp32|fp16|int8   basis texture precision (default fp16, int8 on a phone)
//   id=seed<N>       identity (default: first of manifest.identities)
//   seq=<name>       driving sequence obama | magnus_wild | gaia (default: first of the index)
//   mlp=gpu|cpu      coefficient regressor in the three passes (default) or in JS via infer.js
//   sort=neutral|readback   depth-sort positions (default neutral: the identity's base xyz)
//   cam=tracked|free the sequence's head-pose camera, or orbit (default tracked)
//   aa=0|1           gsplat antialiased compensation (default 1 = the host's rasterize_mode)
//   fb=8|16|32       accumulation buffer bit depth (default 16)
//   bg=<v>           background grey the render composites onto (default: the host's white)
//   fit=1            canvas fixed at the host resolution (512), dpr 1 (headless parity)
//   frame=<t>        freeze on driving-frame index t
//   neutral=1        skip the basis deltas (render the identity's neutral base)
//   dpr, sync, log   render scale, gl.finish() timing, POST diagnostics to serve.py /log
//   name=<label>     names this device in the diagnostics (remembered in localStorage)
//
// Project-page copy (gala_website/demo): data/ is the only tree, no /log, and the page that frames
// it (demo/index.html) pauses it and reads its fps through the bridge below.
'use strict';

// A host may already have decoded a .gz (Content-Encoding: gzip): inflate only what still starts
// with the gzip magic.
async function gunzipIfNeeded(stream) {
    const reader = stream.getReader();
    const first = await reader.read();
    const body = new ReadableStream({
        start(c) { if (first.done) c.close(); else c.enqueue(first.value); },
        async pull(c) { const r = await reader.read(); if (r.done) c.close(); else c.enqueue(r.value); },
    });
    const gz = !first.done && first.value[0] === 0x1f && first.value[1] === 0x8b;
    return gz ? body.pipeThrough(new DecompressionStream('gzip')) : body;
}

// ── bridge to the framing page: {type: 'pause', paused} / {type: 'visible', visible} in;
// {type: 'progress' | 'ready' | 'stats' | 'error'} out ──
const gala = { paused: false, hidden: false };
const galaTell = (m) => { if (window.parent !== window) window.parent.postMessage({ gala: 1, ...m }, location.origin); };
let galaBytes = 0, galaToldAt = 0;
const galaProgress = (n) => {
    galaBytes += n;
    const now = performance.now();
    if (now - galaToldAt >= 100) { galaTell({ type: 'progress', bytes: galaBytes }); galaToldAt = now; }
};
window.addEventListener('message', (e) => {
    if (e.origin !== location.origin || !e.data || !e.data.gala) return;
    if (e.data.type === 'pause') gala.paused = !!e.data.paused;
    if (e.data.type === 'visible') gala.hidden = !e.data.visible;
});

const GROUPS = ['xyz', 'scale', 'rotation'];
const OUT_W = 1024;                  // compute-pass target width (the splat VS assumes 1024)
const COEF_W = 4096;                 // coefficient / post / bias texture width (K up to 16384)
const WEIGHT_W = 8192;               // regressor weight textures: RGBA16F, four inputs per texel
const ZNEAR = 0.01, ZFAR = 100.0;    // gsplat near_plane 0.01
const MAX_YAW = 45 * Math.PI / 180, MAX_PITCH = 35 * Math.PI / 180;
const LADDER = ['hpixq32', 'hpixq16', 'hpixq8', 'hpix48', 'hpixq4', 'hpix', 'a5o'];
const SH_C0 = 0.28209479177387814, SH_C1 = 0.4886025119029199;

// ───────────────────────────── column-major 4x4 helpers (vanilla viewer) ─────

function multiply4(a, b) {
    return [
        b[0] * a[0] + b[1] * a[4] + b[2] * a[8] + b[3] * a[12],
        b[0] * a[1] + b[1] * a[5] + b[2] * a[9] + b[3] * a[13],
        b[0] * a[2] + b[1] * a[6] + b[2] * a[10] + b[3] * a[14],
        b[0] * a[3] + b[1] * a[7] + b[2] * a[11] + b[3] * a[15],
        b[4] * a[0] + b[5] * a[4] + b[6] * a[8] + b[7] * a[12],
        b[4] * a[1] + b[5] * a[5] + b[6] * a[9] + b[7] * a[13],
        b[4] * a[2] + b[5] * a[6] + b[6] * a[10] + b[7] * a[14],
        b[4] * a[3] + b[5] * a[7] + b[6] * a[11] + b[7] * a[15],
        b[8] * a[0] + b[9] * a[4] + b[10] * a[8] + b[11] * a[12],
        b[8] * a[1] + b[9] * a[5] + b[10] * a[9] + b[11] * a[13],
        b[8] * a[2] + b[9] * a[6] + b[10] * a[10] + b[11] * a[14],
        b[8] * a[3] + b[9] * a[7] + b[10] * a[11] + b[11] * a[15],
        b[12] * a[0] + b[13] * a[4] + b[14] * a[8] + b[15] * a[12],
        b[12] * a[1] + b[13] * a[5] + b[14] * a[9] + b[15] * a[13],
        b[12] * a[2] + b[13] * a[6] + b[14] * a[10] + b[15] * a[14],
        b[12] * a[3] + b[13] * a[7] + b[14] * a[11] + b[15] * a[15],
    ];
}

function invert4(a) {
    const b00 = a[0] * a[5] - a[1] * a[4], b01 = a[0] * a[6] - a[2] * a[4];
    const b02 = a[0] * a[7] - a[3] * a[4], b03 = a[1] * a[6] - a[2] * a[5];
    const b04 = a[1] * a[7] - a[3] * a[5], b05 = a[2] * a[7] - a[3] * a[6];
    const b06 = a[8] * a[13] - a[9] * a[12], b07 = a[8] * a[14] - a[10] * a[12];
    const b08 = a[8] * a[15] - a[11] * a[12], b09 = a[9] * a[14] - a[10] * a[13];
    const b10 = a[9] * a[15] - a[11] * a[13], b11 = a[10] * a[15] - a[11] * a[14];
    const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (!det) return null;
    return [
        (a[5] * b11 - a[6] * b10 + a[7] * b09) / det,
        (a[2] * b10 - a[1] * b11 - a[3] * b09) / det,
        (a[13] * b05 - a[14] * b04 + a[15] * b03) / det,
        (a[10] * b04 - a[9] * b05 - a[11] * b03) / det,
        (a[6] * b08 - a[4] * b11 - a[7] * b07) / det,
        (a[0] * b11 - a[2] * b08 + a[3] * b07) / det,
        (a[14] * b02 - a[12] * b05 - a[15] * b01) / det,
        (a[8] * b05 - a[10] * b02 + a[11] * b01) / det,
        (a[4] * b10 - a[5] * b08 + a[7] * b06) / det,
        (a[1] * b08 - a[0] * b10 - a[3] * b06) / det,
        (a[12] * b04 - a[13] * b02 + a[15] * b00) / det,
        (a[9] * b02 - a[8] * b04 - a[11] * b00) / det,
        (a[5] * b07 - a[4] * b09 - a[6] * b06) / det,
        (a[0] * b09 - a[1] * b07 + a[2] * b06) / det,
        (a[13] * b01 - a[12] * b03 - a[14] * b00) / det,
        (a[8] * b03 - a[9] * b01 + a[10] * b00) / det,
    ];
}

function rotate4(a, rad, x, y, z) {
    const len = Math.hypot(x, y, z);
    x /= len; y /= len; z /= len;
    const s = Math.sin(rad), c = Math.cos(rad), t = 1 - c;
    const b00 = x * x * t + c, b01 = y * x * t + z * s, b02 = z * x * t - y * s;
    const b10 = x * y * t - z * s, b11 = y * y * t + c, b12 = z * y * t + x * s;
    const b20 = x * z * t + y * s, b21 = y * z * t - x * s, b22 = z * z * t + c;
    return [
        a[0] * b00 + a[4] * b01 + a[8] * b02, a[1] * b00 + a[5] * b01 + a[9] * b02,
        a[2] * b00 + a[6] * b01 + a[10] * b02, a[3] * b00 + a[7] * b01 + a[11] * b02,
        a[0] * b10 + a[4] * b11 + a[8] * b12, a[1] * b10 + a[5] * b11 + a[9] * b12,
        a[2] * b10 + a[6] * b11 + a[10] * b12, a[3] * b10 + a[7] * b11 + a[11] * b12,
        a[0] * b20 + a[4] * b21 + a[8] * b22, a[1] * b20 + a[5] * b21 + a[9] * b22,
        a[2] * b20 + a[6] * b21 + a[10] * b22, a[3] * b20 + a[7] * b21 + a[11] * b22,
        ...a.slice(12, 16),
    ];
}

function translate4(a, x, y, z) {
    return [
        ...a.slice(0, 12),
        a[0] * x + a[4] * y + a[8] * z + a[12], a[1] * x + a[5] * y + a[9] * z + a[13],
        a[2] * x + a[6] * y + a[10] * z + a[14], a[3] * x + a[7] * y + a[11] * z + a[15],
    ];
}

// OpenCV pinhole (pixels) -> GL clip space with the vanilla viewer's conventions (y flipped so that
// NDC -1 is the bottom row, z in [0,1]).  gsplat's pinhole projection is exactly this camera.
function projectionFromIntrinsics(fx, fy, cx, cy, width, height) {
    return [
        (2 * fx) / width, 0, 0, 0,
        0, -(2 * fy) / height, 0, 0,
        2 * cx / width - 1, 1 - 2 * cy / height, ZFAR / (ZFAR - ZNEAR), 1,
        0, 0, -(ZFAR * ZNEAR) / (ZFAR - ZNEAR), 0,
    ];
}

// row-major world-to-camera 4x4 (16 numbers) -> column-major GL view matrix
function viewFromW2C(w2c) {
    const v = new Array(16);
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) v[c * 4 + r] = w2c[r * 4 + c];
    return v;
}

function orbitDist(inv, centroid) {
    return (centroid[0] - inv[12]) * inv[8] + (centroid[1] - inv[13]) * inv[9]
         + (centroid[2] - inv[14]) * inv[10];
}

// Yaw/pitch clamp around the centroid in the frame of a reference camera-to-world matrix.
function makeOrbitClamp(ref, centroid) {
    const norm = (v) => { const l = Math.hypot(v[0], v[1], v[2]); return [v[0] / l, v[1] / l, v[2] / l]; };
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const Z = norm([ref[12] - centroid[0], ref[13] - centroid[1], ref[14] - centroid[2]]);
    let Y = [-ref[4], -ref[5], -ref[6]];
    const yz = dot(Y, Z);
    Y = norm([Y[0] - yz * Z[0], Y[1] - yz * Z[1], Y[2] - yz * Z[2]]);
    const X = cross(Y, Z);
    return function clamp(inv) {
        const v = [inv[12] - centroid[0], inv[13] - centroid[1], inv[14] - centroid[2]];
        const r = Math.hypot(v[0], v[1], v[2]);
        if (r < 1e-6) return inv;
        const vx = dot(v, X), vy = dot(v, Y), vz = dot(v, Z);
        let yaw = Math.atan2(vx, vz), pitch = Math.asin(Math.max(-1, Math.min(1, vy / r)));
        const ny = yaw / MAX_YAW, np = pitch / MAX_PITCH, d2 = ny * ny + np * np;
        if (d2 <= 1.0) return inv;
        const s = 1.0 / Math.sqrt(d2);
        yaw *= s; pitch *= s;
        const cp = Math.cos(pitch);
        const ax = cp * Math.sin(yaw), ay = Math.sin(pitch), az = cp * Math.cos(yaw);
        const p = [centroid[0] + r * (ax * X[0] + ay * Y[0] + az * Z[0]),
                   centroid[1] + r * (ax * X[1] + ay * Y[1] + az * Z[1]),
                   centroid[2] + r * (ax * X[2] + ay * Y[2] + az * Z[2])];
        const f = norm([centroid[0] - p[0], centroid[1] - p[1], centroid[2] - p[2]]);
        const down = [-Y[0], -Y[1], -Y[2]];
        const right = norm(cross(down, f));
        const dn = cross(f, right);
        return [right[0], right[1], right[2], 0, dn[0], dn[1], dn[2], 0,
                f[0], f[1], f[2], 0, p[0], p[1], p[2], 1];
    };
}

// ───────────────────────────── depth-sort worker ─────────────────────────────
// The expression deltas move a Gaussian by millimetres, so the sort keys come from the identity's
// neutral base positions (?sort=neutral); ?sort=readback reads the compute pass back and sorts the
// deformed centres exactly (the parity setting).
function createWorker(self) {
    let G = 0, neutralPos = null;
    let lastProj = [], positionsDirty = true, sortRunning = false, pendingView = null;
    let depthBuf = null, keys = null, tmpIndex = null, counts0 = null, starts0 = null;

    function init(msg) {
        G = msg.G;
        neutralPos = new Float32Array(msg.neutralPos);
        positionsDirty = true;
    }

    function runSort(pos, view, frameId) {
        if (!pos) return;
        if (!positionsDirty && lastProj.length) {
            const d = lastProj[2] * view[2] + lastProj[6] * view[6] + lastProj[10] * view[10];
            if (Math.abs(d - 1) < 0.01) { self.postMessage({ sorted: true, frameId, skipped: true }); return; }
        }
        // Head Gaussians are sub-millimetre and the head spans ~165 mm of depth, so the key must
        // resolve the depth range to well under 0.01 mm: a 32-bit key over [min, max] (bin 0.04 um)
        // sorted by a two-pass 16-bit LSD radix.  (A 1/4096-unit key, i.e. 0.24 mm bins, caps the
        // render at ~49.6 dB against an exact sort — see the task notes.)
        let maxDepth = -Infinity, minDepth = Infinity;
        if (!depthBuf) {
            depthBuf = new Float32Array(G); keys = new Uint32Array(G); tmpIndex = new Uint32Array(G);
            counts0 = new Uint32Array(65536); starts0 = new Uint32Array(65536);
        }
        for (let i = 0; i < G; i++) {
            const depth = view[2] * pos[3 * i] + view[6] * pos[3 * i + 1] + view[10] * pos[3 * i + 2];
            depthBuf[i] = depth;
            if (depth > maxDepth) maxDepth = depth;
            if (depth < minDepth) minDepth = depth;
        }
        const keyScale = 4294967295 / Math.max(maxDepth - minDepth, 1e-12);
        for (let i = 0; i < G; i++) keys[i] = Math.min(4294967295, (depthBuf[i] - minDepth) * keyScale) >>> 0;
        const depthIndex = new Uint32Array(G);
        // pass 1: low 16 bits, identity order -> tmpIndex
        counts0.fill(0);
        for (let i = 0; i < G; i++) counts0[keys[i] & 0xffff]++;
        starts0[0] = 0;
        for (let i = 1; i < 65536; i++) starts0[i] = starts0[i - 1] + counts0[i - 1];
        for (let i = 0; i < G; i++) tmpIndex[starts0[keys[i] & 0xffff]++] = i;
        // pass 2: high 16 bits, tmpIndex order -> depthIndex (stable, so the low bits stay sorted)
        counts0.fill(0);
        for (let i = 0; i < G; i++) counts0[keys[i] >>> 16]++;
        starts0[0] = 0;
        for (let i = 1; i < 65536; i++) starts0[i] = starts0[i - 1] + counts0[i - 1];
        for (let j = 0; j < G; j++) { const i = tmpIndex[j]; depthIndex[starts0[keys[i] >>> 16]++] = i; }
        lastProj = view; positionsDirty = false;
        self.postMessage({ depthIndex, frameId }, [depthIndex.buffer]);
    }

    function throttled() {
        if (sortRunning || !pendingView) return;
        sortRunning = true;
        const msg = pendingView; pendingView = null;
        let pos = neutralPos;
        if (msg.exact) { pos = new Float32Array(msg.exact); positionsDirty = true; }
        runSort(pos, msg.view, msg.frameId);
        setTimeout(() => { sortRunning = false; throttled(); }, 0);
    }

    self.onmessage = (e) => {
        if (e.data.init) init(e.data);
        else if (e.data.view) { pendingView = e.data; throttled(); }
    };
}

// ───────────────────────────── shaders ─────────────────────────────

const quadVertexShaderSource = `#version 300 es
in vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }`;

// One regressor pass.  Weights are RGBA16F textures WEIGHT_W wide holding W[o, i] flat at texel
// (o*nIn + i) >> 2 (nIn a multiple of 4); the input is the previous pass's R32UI target read as a
// row (i, 0); every target is R32UI float bits (float render targets need EXT_color_buffer_float,
// which a phone may not have).  s = b[o] + sum_i in[i] W[o, i], then LeakyReLU(0.2) if `act`.
// `flat` targets index o = y*COEF_W + x (the coefficient layout, K may exceed the texture width);
// `post` multiplies the int8 coefficient fold in (an RG32F texture of (0, scale)).
function mlpFragmentShaderSource(o) {
    const wshift = Math.log2(WEIGHT_W) | 0;
    return `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
uniform sampler2D u_w, u_b;
uniform usampler2D u_in;
uniform sampler2D u_post;       // (offset, int8 coefficient fold) — the last pass only
layout(location = 0) out uvec4 outV;
const int NIN = ${o.nIn};
vec4 w4(int idx) { return texelFetch(u_w, ivec2(idx & ${WEIGHT_W - 1}, idx >> ${wshift}), 0); }
float inAt(int i) { return uintBitsToFloat(texelFetch(u_in, ivec2(i, 0), 0).r); }
vec4 in4(int i) { return vec4(inAt(i), inAt(i + 1), inAt(i + 2), inAt(i + 3)); }
void main() {
${o.flat ? `    int o = int(gl_FragCoord.y) * ${COEF_W} + int(gl_FragCoord.x);
    if (o >= ${o.nOut}) { outV = uvec4(0u); return; }
    float s = texelFetch(u_b, ivec2(gl_FragCoord.xy), 0).r;`
         : `    int o = int(gl_FragCoord.x);
    float s = texelFetch(u_b, ivec2(o, 0), 0).r;`}
    int base = o * (NIN / 4);
    for (int i = 0; i < NIN; i += 4) s += dot(w4(base + (i >> 2)), in4(i));
${o.act === 'leaky' ? `    s = max(s, ${AgoraInfer.LEAKY_SLOPE} * s);` : ''}
${o.post ? '    vec2 p = texelFetch(u_post, ivec2(gl_FragCoord.xy), 0).rg; s = (s - p.r) * p.g;' : ''}
    outV = uvec4(floatBitsToUint(s), 0u, 0u, 0u);
}`;
}

// The compute pass: one fragment per Gaussian.  Reconstructs xyz / scale / rotation from their
// ragged block-local bases on top of the identity's neutral base, applies the host's constraints
// (ag_common.apply_geometric_constraints), evaluates the degree-1 SH colour at the frame's sh_ref
// centre from the deformed position (the host's _sh_to_rgb) and builds the 3D covariance.
//
// Block table: the uniform block `Blocks` carries, per (group slot, block), (texel_off, width,
// coef_off, n_b), and the block starts; a Gaussian's block id comes from block_index.bin and its
// local index is gid - start.  Every loop bound below is that block's own width.
function computeFragmentShaderSource(m, baseTexels, colorTexels, precision) {
    const W = m.basis_tex_width;
    const shift = Math.log2(W) | 0;
    if ((1 << shift) !== W) throw new Error('basis texture width must be a power of two');
    const BW = m.base_tex_width, bshift = Math.log2(BW) | 0;
    if ((1 << bshift) !== BW) throw new Error('identity texture width must be a power of two');
    const cshift = Math.log2(COEF_W) | 0;
    const NB = m.blocks.n_blocks, NB4 = Math.ceil(NB / 4) * 4;
    if (baseTexels !== 3 || colorTexels !== 3) throw new Error('the compute pass reads 3 base + 3 colour texels per Gaussian');
    const stored = {};
    for (const g of GROUPS) stored[g] = !!m.groups[g].stored;
    const slot = (g) => GROUPS.indexOf(g) * NB;
    const plane = (g) => (m.int8 && m.int8.gscale_groups ? m.int8.gscale_groups.indexOf(g) : -1);
    const gsc = (g) => (precision === 'int8' && plane(g) >= 0 ? `gscale(${plane(g)})` : '1.0');
    // the ragged block-local sum of a dim <= 4 group: sum_k c[coef_off + k] * B[off + k*n_b + lb]
    const blockSum = (g, tex, swz, T) => !stored[g] ? '' : `
        {
            ivec4 B = u_blk[${slot(g)} + blk];
            ${T} d = ${T}(0.0);
            for (int k = 0; k < B.y; k++) d += coefAt(B.z + k) * texelFetch(${tex}, tc(B.x + k * B.w + lb), 0)${swz};
            p_${g} += d * ${gsc(g)};
        }`;
    const OV = m.rasteriser.opacity_overshoot;

    return `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;

uniform sampler2D u_base;      // identity_base   RGBA32F, 3 texels/Gaussian: (xyz, sx) (sy, sz, rw, rx) (ry, rz, opacity, 0)
uniform sampler2D u_color;     // identity_color  RGBA16F, 3 texels/Gaussian: the 12 SH floats, index k*3 + ch
uniform sampler2D u_bxyz, u_bscl, u_brot;   // ragged block-contiguous bases
uniform sampler2D u_gscale;    // int8 per-Gaussian scale, one plane per stored group
uniform usampler2D u_coef;     // coefficients as float bits, COEF_W wide
uniform usampler2D u_block;    // block id per Gaussian (R16UI)

layout(std140) uniform Frame { vec4 u_sh_center; };
layout(std140) uniform Blocks { ivec4 u_blk[${3 * NB}]; ivec4 u_bstart[${NB4 / 4}]; };

uniform int u_int8, u_deform;
layout(location = 0) out uvec4 outPos;
layout(location = 1) out uvec4 outCov;
layout(location = 2) out uvec4 outCol;

const int G = ${m.num_gaussians};
int gid;

ivec2 tc(int i) { return ivec2(i & ${W - 1}, i >> ${shift}); }
ivec2 bc(int i) { return ivec2(i & ${BW - 1}, i >> ${bshift}); }
float coefAt(int i) { return uintBitsToFloat(texelFetch(u_coef, ivec2(i & ${COEF_W - 1}, i >> ${cshift}), 0).r); }
float gscale(int p) { return u_int8 == 1 ? texelFetch(u_gscale, tc(p * G + gid), 0).r : 1.0; }

void main() {
    gid = int(gl_FragCoord.y) * ${OUT_W} + int(gl_FragCoord.x);
    if (gid >= G) { outPos = uvec4(0u); outCov = uvec4(0u); outCol = uvec4(0u); return; }

    int bi = gid * 3;
    vec4 b0 = texelFetch(u_base, bc(bi), 0);
    vec4 b1 = texelFetch(u_base, bc(bi + 1), 0);
    vec4 b2 = texelFetch(u_base, bc(bi + 2), 0);
    vec3 p_xyz       = b0.xyz;
    vec3 p_scale     = vec3(b0.w, b1.x, b1.y);
    vec4 p_rotation  = vec4(b1.z, b1.w, b2.x, b2.y);
    float opacity    = b2.z;

    // this Gaussian's block and its index inside the block's contiguous range
    int blk = int(texelFetch(u_block, tc(gid), 0).r);
    int lb = gid - u_bstart[blk >> 2][blk & 3];

    if (u_deform == 1) {
${blockSum('xyz', 'u_bxyz', '.xyz', 'vec3')}
${blockSum('scale', 'u_bscl', '.xyz', 'vec3')}
${blockSum('rotation', 'u_brot', '', 'vec4')}
    }

    // ag_common.apply_geometric_constraints
    vec3 pos = p_xyz;
    vec3 scaling = max(p_scale, 1e-5);
    vec4 rot = normalize(p_rotation);
    opacity = clamp(opacity, ${(-OV + 1e-6).toFixed(9)}, ${(1.0 + OV - 1e-6).toFixed(9)});

    // degree-1 SH at the sh_ref centre, direction from the deformed position (gghead _sh_to_rgb)
    vec4 c0 = texelFetch(u_color, bc(bi), 0);
    vec4 c1 = texelFetch(u_color, bc(bi + 1), 0);
    vec4 c2 = texelFetch(u_color, bc(bi + 2), 0);
    vec3 sh0 = c0.xyz, sh1 = vec3(c0.w, c1.x, c1.y), sh2 = vec3(c1.z, c1.w, c2.x), sh3 = c2.yzw;
    vec3 d = normalize(pos - u_sh_center.xyz);
    vec3 rgb = max(${SH_C0} * sh0 + ${SH_C1} * (-d.y * sh1 + d.z * sh2 - d.x * sh3) + 0.5, 0.0);

    float w = rot.x, x = rot.y, y = rot.z, z = rot.w;
    mat3 R = mat3(
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y),
        2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x),
        2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y));
    mat3 Mx = R * mat3(scaling.x, 0.0, 0.0, 0.0, scaling.y, 0.0, 0.0, 0.0, scaling.z);
    mat3 Sg = Mx * transpose(Mx);

    // the covariance goes out as six exact floats (head Gaussians are sub-millimetre, a half
    // would be subnormal); the colour as three halves (it may exceed 1 — no clamp before compositing)
    outPos = uvec4(floatBitsToUint(pos.x), floatBitsToUint(pos.y), floatBitsToUint(pos.z), floatBitsToUint(opacity));
    outCov = uvec4(floatBitsToUint(Sg[0][0]), floatBitsToUint(Sg[1][0]), floatBitsToUint(Sg[2][0]), floatBitsToUint(Sg[1][1]));
    outCol = uvec4(floatBitsToUint(Sg[2][1]), floatBitsToUint(Sg[2][2]), packHalf2x16(rgb.rg), packHalf2x16(vec2(rgb.b, 0.0)));
}`;
}

const splatVertexShaderSource = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform usampler2D u_pos_texture;
uniform usampler2D u_cov_texture;
uniform usampler2D u_col_texture;
uniform mat4 projection, view;
uniform vec2 focal;
uniform vec2 viewport;
uniform bool u_antialiased;
uniform float u_eps2d;
in vec2 position;
in int index;
out vec3 vColor;
out float vOpacity;
out vec2 vPosition;
void main () {
    ivec2 tc = ivec2(uint(index) & 0x3ffu, uint(index) >> 10);
    uvec4 cen = texelFetch(u_pos_texture, tc, 0);
    vec4 cam = view * vec4(uintBitsToFloat(cen.xyz), 1.0);
    vec4 pos2d = projection * cam;
    float clip = 1.2 * pos2d.w;
    if (cam.z < ${ZNEAR} || pos2d.x < -clip || pos2d.x > clip || pos2d.y < -clip || pos2d.y > clip) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
    }
    float opa = uintBitsToFloat(cen.w);
    if (opa < 1.0 / 255.0) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
    }
    uvec4 cov = texelFetch(u_cov_texture, tc, 0);
    uvec4 col = texelFetch(u_col_texture, tc, 0);
    float s = 4.0;      // vanilla quad math expects Vrk = 4 * Sigma
    float c00 = uintBitsToFloat(cov.x) * s, c01 = uintBitsToFloat(cov.y) * s, c02 = uintBitsToFloat(cov.z) * s;
    float c11 = uintBitsToFloat(cov.w) * s, c12 = uintBitsToFloat(col.x) * s, c22 = uintBitsToFloat(col.y) * s;
    mat3 Vrk = mat3(c00, c01, c02, c01, c11, c12, c02, c12, c22);
    mat3 J = mat3(
        focal.x / cam.z, 0., -(focal.x * cam.x) / (cam.z * cam.z),
        0., -focal.y / cam.z, (focal.y * cam.y) / (cam.z * cam.z),
        0., 0., 0.);
    mat3 T = transpose(mat3(view)) * J;
    mat3 cov2d = transpose(T) * Vrk * T;
    float compensation = 1.0;
    float det_orig = cov2d[0][0] * cov2d[1][1] - cov2d[0][1] * cov2d[0][1];
    cov2d[0][0] += 4.0 * u_eps2d;
    cov2d[1][1] += 4.0 * u_eps2d;
    if (u_antialiased) {
        float det_reg = cov2d[0][0] * cov2d[1][1] - cov2d[0][1] * cov2d[0][1];
        compensation = sqrt(clamp(det_orig / det_reg, 0.0, 1.0));
    }
    float mid = (cov2d[0][0] + cov2d[1][1]) / 2.0;
    float radius = length(vec2((cov2d[0][0] - cov2d[1][1]) / 2.0, cov2d[0][1]));
    float lambda1 = mid + radius, lambda2 = mid - radius;
    if (lambda2 < 0.0) return;
    vec2 diagonalVector = normalize(vec2(cov2d[0][1], lambda1 - cov2d[0][0]));
    vec2 majorAxis = min(sqrt(2.0 * lambda1), 1024.0) * diagonalVector;
    vec2 minorAxis = min(sqrt(2.0 * lambda2), 1024.0) * vec2(diagonalVector.y, -diagonalVector.x);
    vColor = vec3(unpackHalf2x16(col.z), unpackHalf2x16(col.w).x);
    vOpacity = opa * compensation;
    vPosition = position;
    vec2 vCenter = vec2(pos2d) / pos2d.w;
    gl_Position = vec4(vCenter + position.x * majorAxis / viewport + position.y * minorAxis / viewport, 0.0, 1.0);
}`;

// |vPosition|^2 = the rasteriser's sigma (0.5 d^T Sigma^-1 d); the quad half-width 2.36 covers the
// whole alpha >= 1/255 footprint.  The 0.999 cap is gsplat's.
const splatFragmentShaderSource = `#version 300 es
precision highp float;
in vec3 vColor;
in float vOpacity;
in vec2 vPosition;
out vec4 fragColor;
void main () {
    float B = exp(-dot(vPosition, vPosition)) * vOpacity;
    if (B < 1.0 / 255.0) discard;
    B = min(B, 0.999);
    fragColor = vec4(B * vColor, B);
}`;

// The rasteriser writes C + T*bg, so the background is one more front-to-back layer at the back.
const backgroundFragmentShaderSource = `#version 300 es
precision highp float;
uniform vec3 u_bg;
out vec4 fragColor;
void main () { fragColor = vec4(u_bg, 1.0); }`;

const blitFragmentShaderSource = `#version 300 es
precision highp float;
uniform sampler2D u_accum;
out vec4 fragColor;
void main() { fragColor = texelFetch(u_accum, ivec2(gl_FragCoord.xy), 0); }`;

// gzipped wire bytes of one config tree at one basis precision (what the first load streams)
function rungWireBytes(m, precision) {
    const gz = (k) => (m.sizes_bytes[k] ? (m.sizes_bytes[k].gz ?? m.sizes_bytes[k].raw) : 0);
    let basis = 0;
    for (const g of GROUPS) if (m.groups[g].stored) basis += gz(`basis_${g}_${precision}.bin`);
    if (precision === 'int8') basis += gz('int8_gscale.bin') + gz('int8_coef_scale.bin');
    return { basis, regressor: gz(m.regressor.file), blocks: gz('shared/block_index.bin') };
}

// {model, os, browser} from the user-agent string (the client hints override it where they exist)
function parseUserAgent(ua) {
    const m = (re) => { const r = ua.match(re); return r ? r[1].replace(/_/g, '.') : null; };
    const android = m(/Android ([\d.]+)/), ios = m(/(?:iPhone|CPU) OS ([\d_]+)/);
    const os = android ? `Android ${android}` : ios ? `iOS ${ios}` : m(/Windows NT ([\d.]+)/) ? `Windows NT ${m(/Windows NT ([\d.]+)/)}`
        : m(/Mac OS X ([\d_]+)/) ? `macOS ${m(/Mac OS X ([\d_]+)/)}` : /Linux/.test(ua) ? 'Linux' : null;
    const androidModel = m(/Android [\d.]+; ([^;)]+?)(?: Build)?[;)]/);
    const model = /iPhone/.test(ua) ? 'iPhone' : /iPad/.test(ua) ? 'iPad' : androidModel && androidModel !== 'K' ? androidModel : null;
    const b = ua.match(/(EdgiOS|Edg|OPR|CriOS|FxiOS|Firefox|Chrome)\/([\d.]+)/);
    const names = { EdgiOS: 'Edge', Edg: 'Edge', OPR: 'Opera', CriOS: 'Chrome', FxiOS: 'Firefox' };
    const browser = b ? `${names[b[1]] || b[1]} ${b[2].split('.')[0]}` : /Safari/.test(ua) ? `Safari ${m(/Version\/([\d.]+)/) || ''}`.trim() : null;
    return { model, os, browser };
}

// "ANGLE (Apple, ANGLE Metal Renderer: Apple M1 Pro, Unspecified Version)" -> "Apple M1 Pro",
// "ANGLE (Qualcomm, Adreno (TM) 830, OpenGL ES 3.2)" -> "Adreno 830"
function shortGpu(renderer) {
    if (!renderer) return null;
    let s = String(renderer).replace(/^ANGLE \((.*)\)$/, '$1').replace(/\s*\((?:TM|R)\)/g, '');
    const inner = s.match(/(?:Renderer|Device): ([^,()]+)/);
    if (inner) s = inner[1];
    else if (/^[^,]+,\s*([^,()]+)/.test(s)) s = s.match(/^[^,]+,\s*([^,()]+)/)[1];
    return s.replace(/\s*\(.*$/, '').trim().slice(0, 48) || null;
}

// ───────────────────────────── main ─────────────────────────────

async function main() {
    const params = new URLSearchParams(location.search);
    const mlpMode = params.get('mlp') === 'cpu' ? 'cpu' : 'gpu';
    const antialiased = parseInt(params.get('aa') ?? '1') !== 0;
    const camMode = params.get('cam') === 'free' ? 'free' : 'tracked';
    const sortMode = params.get('sort') === 'readback' ? 'readback' : 'neutral';
    const fit = parseInt(params.get('fit') ?? '0') !== 0;
    const fixedFrameParam = params.has('frame') ? parseInt(params.get('frame')) : null;
    const deform = parseInt(params.get('neutral') ?? '0') === 0;
    const fbBitsParam = params.has('fb') ? parseInt(params.get('fb')) : 16;
    const DATA = (params.get('data') || 'data').replace(/\/+$/, '');
    const isMobile = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);
    // the device's own ratio everywhere (a phone at 3x rendered at 1x reads as blur); ?dpr=1 to trade it for fill rate
    const dpr = fit ? 1 : params.has('dpr') ? parseFloat(params.get('dpr')) : Math.max(devicePixelRatio || 1, 1);
    const syncTiming = parseInt(params.get('sync') ?? '0') !== 0;
    const logEnabled = parseInt(params.get('log') ?? '0') !== 0;

    // ── diagnostics: every stage into localStorage (survives a memory-pressure kill) and /log ──
    const session = Math.random().toString(36).slice(2, 8);
    const diag = {
        entries: [],
        log(stage, extra) {
            const e = { session, t: +(performance.now() / 1000).toFixed(1), stage, ...(extra || {}) };
            const mem = performance.memory;
            if (mem) e.heapMB = +(mem.usedJSHeapSize / 1e6).toFixed(0);
            this.entries.push(e);
            if (this.entries.length > 80) this.entries.shift();
            try { localStorage.setItem('agora_last_log', JSON.stringify(this.entries)); } catch (_) {}
            if (logEnabled) fetch('log', { method: 'POST', body: JSON.stringify(e), keepalive: true }).catch(() => {});
        },
    };
    let previousLog = null;
    try {
        previousLog = JSON.parse(localStorage.getItem('agora_last_log') || 'null');
        localStorage.removeItem('agora_last_log');
    } catch (_) {}
    if (logEnabled && previousLog && previousLog.length && previousLog[previousLog.length - 1].stage !== 'unload') {
        const last = previousLog[previousLog.length - 1];
        diag.log('previous_session_died', { at: last.stage, detail: last, entries: previousLog.slice(-12) });
        const el = document.getElementById('message');
        if (el) el.innerText = `previous session ended without unload at stage "${last.stage}" (${JSON.stringify(last)})`;
        setTimeout(() => { if (el && el.innerText.startsWith('previous session')) el.innerText = ''; }, 15000);
    }
    diag.log('start', {
        href: location.href, ua: navigator.userAgent, mobile: isMobile, dpr, devicePixelRatio,
        screen: [screen.width, screen.height], inner: [innerWidth, innerHeight],
        deviceMemoryGB: navigator.deviceMemory ?? null, cores: navigator.hardwareConcurrency ?? null,
    });
    // ── device identity for the log ("so many fps on such a device"): ?name=<label> names this device once
    // (kept in localStorage); Chrome's reduced UA hides the phone model ("Android 10; K"), so the
    // user-agent client hints are asked for where they exist; the GPU string is added at GL init ──
    let deviceName = params.get('name');
    try {
        if (deviceName) localStorage.setItem('agora_device_name', deviceName);
        else deviceName = localStorage.getItem('agora_device_name');
    } catch (_) {}
    const device = {
        name: deviceName || null, ...parseUserAgent(navigator.userAgent), ua: navigator.userAgent,
        platform: navigator.platform, language: navigator.language, mobile: isMobile,
        screen: [screen.width, screen.height], devicePixelRatio, colorDepth: screen.colorDepth,
        touchPoints: navigator.maxTouchPoints ?? null, cores: navigator.hardwareConcurrency ?? null,
        deviceMemoryGB: navigator.deviceMemory ?? null,
        connection: navigator.connection ? { type: navigator.connection.effectiveType, downlinkMbps: navigator.connection.downlink, rttMs: navigator.connection.rtt } : null,
    };
    if (navigator.userAgentData && navigator.userAgentData.getHighEntropyValues) {
        try {
            const h = await navigator.userAgentData.getHighEntropyValues(['model', 'platform', 'platformVersion', 'architecture', 'bitness', 'fullVersionList']);
            if (h.model) device.model = h.model;
            if (h.platform) device.os = `${h.platform} ${h.platformVersion || ''}`.trim();
            device.arch = [h.architecture, h.bitness].filter(Boolean).join('-') || null;
            const brands = (h.fullVersionList || []).filter((b) => !/Not.A.Brand/i.test(b.brand)).map((b) => `${b.brand} ${b.version.split('.')[0]}`);
            device.browser = brands.find((b) => !/^Chromium/.test(b)) || brands[0] || device.browser;
        } catch (_) {}
    }
    device.label = [device.name, device.model, device.os, device.browser].filter(Boolean).join(' · ');
    window.addEventListener('error', (ev) => diag.log('window_error', { message: String(ev.message), src: ev.filename, line: ev.lineno }));
    window.addEventListener('unhandledrejection', (ev) => diag.log('unhandled_rejection', { reason: String(ev.reason) }));
    window.addEventListener('pagehide', () => diag.log('unload'));
    document.addEventListener('visibilitychange', () => diag.log('visibility', { state: document.visibilityState }));

    const labelEl = document.getElementById('loading-label');
    const barEl = document.getElementById('loading-bar');
    const overlay = document.getElementById('loading-overlay');
    const canvas = document.getElementById('canvas');
    canvas.style.touchAction = camMode === 'free' ? 'none' : 'manipulation';   // the page scrolls over a tracked view
    const setLabel = (t) => { if (labelEl) labelEl.textContent = t; };

    // ── streaming fetch: compressed bytes drive the progress bar, decompressed chunks go straight
    // to the consumer, so a 150 MB basis never exists as one JS buffer (the iOS memory-pressure fix)
    let downloadedBytes = 0;
    async function fetchStream(url, label, onChunk) {
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(url + ': ' + resp.status);
        const totalBytes = +resp.headers.get('Content-Length');
        let received = 0;
        const progress = new TransformStream({
            transform(chunk, controller) {
                received += chunk.length;
                galaProgress(chunk.length);
                if (totalBytes) {
                    const pct = Math.min(100, (received / totalBytes * 100) | 0);
                    setLabel(`${label} ${pct}% (${(received / 1e6).toFixed(0)} / ${(totalBytes / 1e6).toFixed(0)} MB)`);
                    if (barEl) barEl.style.width = pct + '%';
                } else setLabel(`${label} ${(received / 1e6).toFixed(0)} MB`);
                controller.enqueue(chunk);
            },
        });
        let stream = resp.body.pipeThrough(progress);
        if (url.endsWith('.gz')) stream = await gunzipIfNeeded(stream);
        const reader = stream.getReader();
        for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            onChunk(value);
        }
        downloadedBytes += received;
    }
    async function fetchWhole(url, label) {
        const chunks = [];
        let total = 0;
        await fetchStream(url, label, (c) => { chunks.push(c); total += c.length; });
        const out = new Uint8Array(total);
        let o = 0;
        for (const c of chunks) { out.set(c, o); o += c.length; }
        return out.buffer;
    }
    const fetchGz = (path, label) => fetchWhole(path + '.gz', label).catch(() => fetchWhole(path, label));
    const fetchGzStream = (path, label, onChunk) => fetchStream(path + '.gz', label, onChunk).catch((e) => {
        if (String(e).includes(': 404')) return fetchStream(path, label, onChunk);
        throw e;
    });

    // ── manifest (one config tree), identity / sequence choice ──
    const manifest = await (await fetch(DATA + '/manifest.json')).json();
    if (manifest.format !== 'agora_web_final' || manifest.version !== 1)
        throw new Error(`${DATA}/manifest.json is ${manifest.format} v${manifest.version}; this viewer reads agora_web_final v1 (re-run export_model_for_web.py bases)`);
    const SHARED = `${DATA}/shared`;
    const seqIndex = await (await fetch(`${SHARED}/sequences/index.json`)).json();
    const sequences = Array.isArray(seqIndex) ? seqIndex : seqIndex.sequences;
    const rungKey = manifest.rung.key;
    const defaultPrecision = isMobile && manifest.precisions.includes('int8') ? 'int8' : manifest.default_precision;
    const precision = manifest.precisions.includes(params.get('basis')) ? params.get('basis') : defaultPrecision;
    // manifest.identities is a directory scan taken when the bases stage ran, so a tree whose
    // identity folders were added afterwards lists none.  Say that, rather than fetching
    // ".../undefined/identity.json" and dying on the 404 page.
    const identity = params.get('id') || manifest.identities[0];
    if (!identity) throw new Error(
        `${DATA}/manifest.json lists no identities. Re-run the identities stage (it refreshes every ` +
        `config's manifest), or pass ?id=seed<N>.`);
    const sequence = params.get('seq') || sequences[0];
    if (!sequences.includes(sequence)) throw new Error(`unknown sequence ${sequence}; the index lists ${sequences.join(', ')}`);
    const G = manifest.num_gaussians;
    if (G > OUT_W * OUT_W) throw new Error(`${G} Gaussians exceed the ${OUT_W}-wide compute target`);
    const K_TOTAL = manifest.total_coefficients;
    const COEF_H = Math.ceil(K_TOTAL / COEF_W);
    const NB = manifest.blocks.n_blocks;
    const imgW = manifest.rasteriser.resolution, imgH = manifest.rasteriser.resolution;
    const bgRGB = params.has('bg') ? [1, 1, 1].map(() => parseFloat(params.get('bg'))) : manifest.rasteriser.background;
    const eps2d = manifest.rasteriser.eps2d / dpr;      // exactly the rasteriser's 0.3 px^2 at dpr 1 (fit)

    const fill = (sel, items, current, key) => {
        sel.innerHTML = '';
        for (const it of items) {
            const o = document.createElement('option');
            o.value = it.value ?? it; o.textContent = it.label ?? it;
            if (o.value === current) o.selected = true;
            sel.appendChild(o);
        }
        sel.onchange = () => { const p = new URLSearchParams(location.search); p.set(key, sel.value); location.search = p.toString(); };
    };
    fill(document.getElementById('id-select'), manifest.identities, identity, 'id');
    fill(document.getElementById('seq-select'), sequences, sequence, 'seq');
    fill(document.getElementById('basis-select'), manifest.precisions, precision, 'basis');
    const setParam = (k, v) => { const p = new URLSearchParams(location.search); p.set(k, v); location.search = p.toString(); };
    document.getElementById('cam-btn').onclick = () => setParam('cam', camMode === 'tracked' ? 'free' : 'tracked');
    document.getElementById('aa-btn').onclick = () => setParam('aa', antialiased ? '0' : '1');
    document.getElementById('sort-btn').onclick = () => setParam('sort', sortMode === 'neutral' ? 'readback' : 'neutral');
    document.getElementById('mlp-btn').onclick = () => setParam('mlp', mlpMode === 'gpu' ? 'cpu' : 'gpu');
    // the config selector: sibling trees data_<tag> of this one, probed through their manifests
    {
        const ladder = manifest.ladder || LADDER;
        const sib = (k) => (/data_\w+$/.test(DATA) ? DATA.replace(/data_\w+$/, 'data_' + k) : `data_${k}`);
        const found = await Promise.all(ladder.map(async (k) => {
            if (k === rungKey) return { value: DATA, m: manifest };
            try {
                const r = await fetch(sib(k) + '/manifest.json');
                return r.ok ? { value: sib(k), m: await r.json() } : null;
            } catch (_) { return null; }
        }));
        const items = found.filter(Boolean).map(({ value, m }) => {
            const w = rungWireBytes(m, precision);
            return { value, label: `${m.rung.key} · ${(m.rung.memory_fp16_bytes / 1e6).toFixed(1)} MB fp16 · K ${m.total_coefficients} · ${((w.basis + w.regressor) / 1e6).toFixed(1)} MB ${precision} wire` };
        });
        fill(document.getElementById('data-select'), items, DATA, 'data');
    }

    // ── GL setup ──
    const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: fit });
    if (!gl) throw new Error('WebGL2 not available');
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    const maxUnits = gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS);
    {
        const dbg = gl.getExtension('WEBGL_debug_renderer_info');
        device.gpu = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
        device.gpuVendor = dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR);
        device.label = [device.label, shortGpu(device.gpu)].filter(Boolean).join(' · ');
        diag.log('device', device);
        diag.log('gl', {
            renderer: device.gpu,
            maxTex, maxUnits, maxUniformBlockSize: gl.getParameter(gl.MAX_UNIFORM_BLOCK_SIZE),
            maxFragBlocks: gl.getParameter(gl.MAX_FRAGMENT_UNIFORM_BLOCKS),
            maxDrawBuffers: gl.getParameter(gl.MAX_DRAW_BUFFERS),
            halfFloatFB: !!gl.getExtension('EXT_color_buffer_half_float'),
            floatFB: !!gl.getExtension('EXT_color_buffer_float'),
            precision, data: DATA, rung: rungKey, stored: manifest.stored_groups, mlp: mlpMode, sort: sortMode,
        });
    }
    if (maxUnits < 8) throw new Error(`the compute pass needs 8 texture units, device has ${maxUnits}`);
    if (gl.getParameter(gl.MAX_DRAW_BUFFERS) < 3) throw new Error('the compute pass needs 3 draw buffers');
    if (maxTex < Math.max(WEIGHT_W, manifest.basis_tex_width))
        throw new Error(`the export is packed ${manifest.basis_tex_width} texels wide, device MAX_TEXTURE_SIZE is ${maxTex}`);

    function compile(type, source, name) {
        const sh = gl.createShader(type);
        gl.shaderSource(sh, source);
        gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(name + ': ' + gl.getShaderInfoLog(sh));
        return sh;
    }
    function link(vs, fs, binds, name) {
        const prog = gl.createProgram();
        gl.attachShader(prog, vs);
        gl.attachShader(prog, fs);
        for (const [loc, attr] of binds) gl.bindAttribLocation(prog, loc, attr);
        gl.linkProgram(prog);
        if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(name + ': ' + gl.getProgramInfoLog(prog));
        return prog;
    }
    const U = (prog, name) => gl.getUniformLocation(prog, name);
    const quadVS = compile(gl.VERTEX_SHADER, quadVertexShaderSource, 'quadVS');

    function makeTexture(internalFormat, format, type, w, h, data) {
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, w, h, 0, format, type, data);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        const err = gl.getError();
        if (err) throw new Error(`texture upload ${w}x${h} failed: GL error 0x${err.toString(16)}`);
        return tex;
    }
    // basis texture formats per precision and channel count; fp32 needs 4 bytes/channel on the wire
    const FORMATS = {
        fp32: { 1: [gl.R32F, gl.RED], 2: [gl.RG32F, gl.RG], 3: [gl.RGB32F, gl.RGB], 4: [gl.RGBA32F, gl.RGBA] },
        fp16: { 1: [gl.R16F, gl.RED], 2: [gl.RG16F, gl.RG], 3: [gl.RGB16F, gl.RGB], 4: [gl.RGBA16F, gl.RGBA] },
        int8: { 1: [gl.R8_SNORM, gl.RED], 2: [gl.RG8_SNORM, gl.RG], 3: [gl.RGB8_SNORM, gl.RGB], 4: [gl.RGBA8_SNORM, gl.RGBA] },
    };
    const BYTES = { fp32: 4, fp16: 2, int8: 1 };
    const TYPES = { fp32: gl.FLOAT, fp16: gl.HALF_FLOAT, int8: gl.BYTE };
    const VIEWS = { fp32: Float32Array, fp16: Uint16Array, int8: Int8Array };
    const dummyTexture = makeTexture(gl.R16F, gl.RED, gl.HALF_FLOAT, 1, 1, new Uint16Array(1));

    // read a blob written by export_model_for_web.write_blob: 16-byte uint32 header + payload
    const blobHeader = (buf) => new Uint32Array(buf, 0, 4);
    function uploadBlob(buf, internal, format, type, w, h, View) {
        const bytes = buf.byteLength - 16;
        const view = new View(buf, 16, bytes / View.BYTES_PER_ELEMENT);
        return makeTexture(internal, format, type, w, h, view);
    }

    // ── shared tables (config-independent, exported order) ──
    setLabel('block index');
    const blockBuf = await fetchGz(`${DATA}/${manifest.blocks.index_file}`, 'block index');
    let hdr = blobHeader(blockBuf);
    if (hdr[0] !== G) throw new Error('block_index.bin Gaussian count mismatch');
    if (hdr[1] !== 1) throw new Error(`block_index.bin has ${hdr[1]} channels, the shader reads R16UI`);
    const blockTexture = uploadBlob(blockBuf, gl.R16UI, gl.RED_INTEGER, gl.UNSIGNED_SHORT, hdr[2], hdr[3], Uint16Array);

    let gscaleTexture = dummyTexture, coefScale = null;
    if (precision === 'int8') {
        const gsBuf = await fetchGz(`${DATA}/${manifest.int8.gscale_file}`, 'int8 scales');
        hdr = blobHeader(gsBuf);
        if (hdr[0] !== G || hdr[1] !== manifest.int8.gscale_groups.length) throw new Error('int8_gscale.bin header mismatch');
        gscaleTexture = uploadBlob(gsBuf, gl.R16F, gl.RED, gl.HALF_FLOAT, hdr[2], hdr[3], Uint16Array);
        coefScale = AgoraInfer.readCoefScale(await fetchGz(`${DATA}/${manifest.int8.coef_scale_file}`, 'int8 coefficient fold'));
        if (coefScale.length !== K_TOTAL) throw new Error('int8_coef_scale.bin does not cover total_coefficients');
    }

    // ── the regressor: this config's three layers as RGBA16F weight textures, four inputs per
    // texel (the fp16 bits go up unconverted) ──
    const regSpec = manifest.regressor;
    const layers = AgoraInfer.parseMlp(await fetchGz(`${DATA}/${regSpec.file}`, `regressor (${rungKey})`), regSpec.layers);
    if (layers[2].outDim !== K_TOTAL) throw new Error(`${regSpec.file} produces ${layers[2].outDim} coefficients, manifest says ${K_TOTAL}`);
    function weightTexture(L) {
        const nTexels = L.outDim * L.inDim / 4, rows = Math.ceil(nTexels / WEIGHT_W);
        if (rows > maxTex) throw new Error(`${L.name}: ${rows} weight rows exceed MAX_TEXTURE_SIZE`);
        const data = new Uint16Array(rows * WEIGHT_W * 4);
        data.set(L.w16);
        return makeTexture(gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, WEIGHT_W, rows, data);
    }
    function biasTexture(L, flat) {
        if (!flat) return makeTexture(gl.R16F, gl.RED, gl.HALF_FLOAT, L.outDim, 1, L.b16);
        const data = new Uint16Array(COEF_W * COEF_H);
        data.set(L.b16);
        return makeTexture(gl.R16F, gl.RED, gl.HALF_FLOAT, COEF_W, COEF_H, data);
    }
    const regTex = layers.map((L, i) => ({ w: weightTexture(L), b: biasTexture(L, i === layers.length - 1) }));

    // ── the stored bases, streamed into their textures in 64-row bands ──
    const basisTextures = {};
    const BAND_ROWS = 64;
    for (const group of GROUPS) {
        const info = manifest.groups[group];
        if (!info.stored) { basisTextures[group] = dummyTexture; continue; }
        const ch = info.channels, bpc = BYTES[precision];
        const [internal, format] = FORMATS[precision][ch];
        const type = TYPES[precision];
        const W = info.tex_width, H = info.tex_height, rowBytes = W * ch * bpc;
        if (W > maxTex || H > maxTex) throw new Error(`basis_${group} texture ${W}x${H} exceeds MAX_TEXTURE_SIZE ${maxTex}`);
        const tex = makeTexture(internal, format, type, W, H, null);
        const band = new Uint8Array(rowBytes * BAND_ROWS);
        const view = new VIEWS[precision](band.buffer);
        let bandFill = 0, row = 0, headerSeen = 0, bands = 0;
        const header = new Uint8Array(16);
        const flush = (rows) => {
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, row, W, rows, format, type, view, 0);
            row += rows; bandFill = 0;
            if (++bands % 16 === 0) gl.finish();   // bound the GPU staging queue on a fast link
        };
        await fetchGzStream(`${DATA}/basis_${group}_${precision}.bin`, `basis ${group} (${precision})`, (chunk) => {
            let off = 0;
            if (headerSeen < 16) {
                const take = Math.min(16 - headerSeen, chunk.length);
                header.set(chunk.subarray(0, take), headerSeen); headerSeen += take; off = take;
                if (headerSeen === 16) {
                    const h = new Uint32Array(header.buffer);
                    if (h[0] !== info.n_texels || h[1] !== ch || h[2] !== W || h[3] !== H)
                        throw new Error(`basis_${group}_${precision}: header/manifest mismatch`);
                }
            }
            while (off < chunk.length) {
                const take = Math.min(band.length - bandFill, chunk.length - off);
                band.set(chunk.subarray(off, off + take), bandFill);
                bandFill += take; off += take;
                if (bandFill === band.length) flush(BAND_ROWS);
            }
        });
        if (bandFill % rowBytes !== 0) throw new Error(`basis_${group}: truncated payload`);
        if (bandFill) flush(bandFill / rowBytes);
        if (row !== H) throw new Error(`basis_${group}: ${row} rows uploaded, expected ${H}`);
        basisTextures[group] = tex;
        diag.log('basis', { group, mb: +(downloadedBytes / 1e6).toFixed(1) });
    }
    const sharedBytes = downloadedBytes;

    // ── identity ──
    const IDENT = `${SHARED}/${identity}`;
    const identityJson = await (await fetch(`${IDENT}/identity.json`)).json();
    downloadedBytes += JSON.stringify(identityJson).length;
    if (identityJson.num_gaussians !== G) throw new Error('identity.json Gaussian count mismatch');
    const baseTexels = identityJson.layouts.identity_base.texels_per_gaussian;
    const colorTexels = identityJson.layouts.identity_color.texels_per_gaussian;
    if (!identityJson.sequences[sequence]) throw new Error(`${IDENT} has no camera track for ${sequence}; re-run the identities stage`);

    const baseBuf = await fetchGz(`${IDENT}/identity_base.bin`, 'identity');
    hdr = blobHeader(baseBuf);
    if (hdr[0] !== G || hdr[3] !== baseTexels) throw new Error('identity_base.bin header mismatch');
    if (hdr[1] !== manifest.base_tex_width) throw new Error('identity_base.bin width mismatch');
    const baseTexture = uploadBlob(baseBuf, gl.RGBA32F, gl.RGBA, gl.FLOAT, hdr[1], hdr[2], Float32Array);
    // the neutral xyz (floats 0..2 of the 12) is the sort worker's key and the orbit pivot
    const baseData = new Float32Array(baseBuf, 16, hdr[1] * hdr[2] * 4);
    const neutralPos = new Float32Array(3 * G);
    for (let g = 0; g < G; g++) {
        const o = g * baseTexels * 4;
        neutralPos[3 * g] = baseData[o]; neutralPos[3 * g + 1] = baseData[o + 1]; neutralPos[3 * g + 2] = baseData[o + 2];
    }
    const centroid = identityJson.centroid;

    const colorBuf = await fetchGz(`${IDENT}/identity_color.bin`, 'identity colour (SH)');
    hdr = blobHeader(colorBuf);
    if (hdr[0] !== G || hdr[3] !== colorTexels) throw new Error('identity_color.bin header mismatch');
    const colorTexture = uploadBlob(colorBuf, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, hdr[1], hdr[2], Uint16Array);

    const cams = AgoraInfer.makeCameras(await fetchGz(`${IDENT}/${identityJson.sequences[sequence].file}`, 'camera track'));
    const identityBytes = downloadedBytes - sharedBytes;
    diag.log('identity', { identity, mb: +(identityBytes / 1e6).toFixed(2) });

    const regressor = AgoraInfer.makeRegressor(layers, identityJson.w_code, coefScale);

    // ── driving sequence ──
    const seqJson = await (await fetch(`${SHARED}/sequences/${sequence}.json`)).json();
    const seq = AgoraInfer.makeSequence(await fetchGz(`${SHARED}/sequences/${sequence}.bin`, 'driving sequence'));
    const nFrames = seq.n;
    if (cams.n !== nFrames) throw new Error(`camera track has ${cams.n} frames, the sequence ${nFrames}`);
    const fps = seqJson.fps || 25;

    // ── worker ──
    const worker = new Worker(URL.createObjectURL(new Blob(['(', createWorker.toString(), ')(self)'], { type: 'application/javascript' })));
    worker.postMessage({ init: true, G, neutralPos: neutralPos.buffer.slice(0) });

    // ── programs ──
    const computeProgram = link(quadVS,
        compile(gl.FRAGMENT_SHADER, computeFragmentShaderSource(manifest, baseTexels, colorTexels, precision), 'computeFS'),
        [[0, 'a_pos']], 'compute');
    const splatProgram = link(compile(gl.VERTEX_SHADER, splatVertexShaderSource, 'splatVS'),
        compile(gl.FRAGMENT_SHADER, splatFragmentShaderSource, 'splatFS'),
        [[0, 'position'], [1, 'index']], 'splat');
    const bgProgram = link(quadVS, compile(gl.FRAGMENT_SHADER, backgroundFragmentShaderSource, 'bgFS'), [[0, 'a_pos']], 'background');
    const blitProgram = link(quadVS, compile(gl.FRAGMENT_SHADER, blitFragmentShaderSource, 'blitFS'), [[0, 'a_pos']], 'blit');
    const mlpProgram = (name, opts) => link(quadVS, compile(gl.FRAGMENT_SHADER, mlpFragmentShaderSource(opts), name), [[0, 'a_pos']], name);
    // P0..P2 in order; `out` is the target size
    const passes = [
        { name: 'net.0', prog: mlpProgram('P0', { nIn: layers[0].inDim, act: 'leaky' }), tex: regTex[0], out: [layers[0].outDim, 1] },
        { name: 'net.2', prog: mlpProgram('P1', { nIn: layers[1].inDim, act: 'leaky' }), tex: regTex[1], out: [layers[1].outDim, 1] },
        { name: 'net.4', prog: mlpProgram('P2', { nIn: layers[2].inDim, act: null, post: true, flat: true, nOut: K_TOTAL }), tex: regTex[2], out: [COEF_W, COEF_H] },
    ];

    const COMPUTE_SAMPLERS = ['u_base', 'u_color', 'u_bxyz', 'u_bscl', 'u_brot', 'u_gscale', 'u_coef', 'u_block'];
    gl.useProgram(computeProgram);
    COMPUTE_SAMPLERS.forEach((n, i) => gl.uniform1i(U(computeProgram, n), i));
    gl.uniform1i(U(computeProgram, 'u_int8'), precision === 'int8' ? 1 : 0);
    gl.uniform1i(U(computeProgram, 'u_deform'), deform ? 1 : 0);
    gl.uniformBlockBinding(computeProgram, gl.getUniformBlockIndex(computeProgram, 'Frame'), 0);
    gl.uniformBlockBinding(computeProgram, gl.getUniformBlockIndex(computeProgram, 'Blocks'), 1);

    // Frame: the sh_ref centre.  Blocks: per (group slot, block) ivec4 (texel_off, width, coef_off,
    // n_b), then the block starts.
    const frameData = new Float32Array(4);
    const frameUBO = gl.createBuffer();
    gl.bindBuffer(gl.UNIFORM_BUFFER, frameUBO);
    gl.bufferData(gl.UNIFORM_BUFFER, frameData.byteLength, gl.DYNAMIC_DRAW);
    gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, frameUBO);
    {
        const NB4 = Math.ceil(NB / 4) * 4;
        const blk = new Int32Array(3 * NB * 4 + NB4);
        GROUPS.forEach((g, s) => {
            const info = manifest.groups[g];
            if (!info.stored) return;
            for (let b = 0; b < NB; b++) {
                const o = (s * NB + b) * 4;
                blk[o] = info.texel_off[b]; blk[o + 1] = info.widths[b];
                blk[o + 2] = info.coef_off[b]; blk[o + 3] = manifest.blocks.counts[b];
            }
        });
        for (let b = 0; b < NB; b++) blk[3 * NB * 4 + b] = manifest.blocks.starts[b];
        const blocksUBO = gl.createBuffer();
        gl.bindBuffer(gl.UNIFORM_BUFFER, blocksUBO);
        gl.bufferData(gl.UNIFORM_BUFFER, blk, gl.STATIC_DRAW);
        gl.bindBufferBase(gl.UNIFORM_BUFFER, 1, blocksUBO);
    }

    for (const p of passes) {
        gl.useProgram(p.prog);
        gl.uniform1i(U(p.prog, 'u_w'), 0);
        gl.uniform1i(U(p.prog, 'u_b'), 1);
        gl.uniform1i(U(p.prog, 'u_in'), 2);
        gl.uniform1i(U(p.prog, 'u_post'), 3);
    }

    gl.useProgram(splatProgram);
    gl.uniform1i(U(splatProgram, 'u_pos_texture'), 0);
    gl.uniform1i(U(splatProgram, 'u_cov_texture'), 1);
    gl.uniform1i(U(splatProgram, 'u_col_texture'), 2);
    gl.uniform1i(U(splatProgram, 'u_antialiased'), antialiased ? 1 : 0);
    gl.uniform1f(U(splatProgram, 'u_eps2d'), eps2d);
    const u_projection = U(splatProgram, 'projection'), u_view = U(splatProgram, 'view');
    const u_focal = U(splatProgram, 'focal'), u_viewport = U(splatProgram, 'viewport');
    gl.useProgram(bgProgram);
    gl.uniform3f(U(bgProgram, 'u_bg'), bgRGB[0], bgRGB[1], bgRGB[2]);
    gl.useProgram(blitProgram);
    gl.uniform1i(U(blitProgram, 'u_accum'), 0);

    // ── geometry ──
    const vaoQuad = gl.createVertexArray();
    gl.bindVertexArray(vaoQuad);
    const quadBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    const vaoSplat = gl.createVertexArray();
    gl.bindVertexArray(vaoSplat);
    const Q = 2.36;
    const vertexBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-Q, -Q, Q, -Q, Q, Q, -Q, Q]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    const indexBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, indexBuffer);
    const identityOrder = new Uint32Array(G);
    for (let i = 0; i < G; i++) identityOrder[i] = i;
    gl.bufferData(gl.ARRAY_BUFFER, identityOrder, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribIPointer(1, 1, gl.INT, 0, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);

    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE_MINUS_DST_ALPHA, gl.ONE, gl.ONE_MINUS_DST_ALPHA, gl.ONE);
    gl.blendEquationSeparate(gl.FUNC_ADD, gl.FUNC_ADD);

    // ── regressor targets and the coefficient texture (the last target) ──
    const makeR32UI = (w, h) => makeTexture(gl.R32UI, gl.RED_INTEGER, gl.UNSIGNED_INT, w, h, null);
    const attach = (tex) => {
        const fbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
        const st = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        if (st !== gl.FRAMEBUFFER_COMPLETE) throw new Error('framebuffer incomplete: 0x' + st.toString(16));
        return fbo;
    };
    const xTexture = makeR32UI(AgoraInfer.IN_PAD, 1);                   // x[568] as float bits
    for (const p of passes) { p.target = makeR32UI(p.out[0], p.out[1]); p.fbo = attach(p.target); }
    const coefTexture = passes[passes.length - 1].target, coefFBO = passes[passes.length - 1].fbo;
    // (0, int8 coefficient fold) in one RG32F fetch, laid out like the coefficients
    const post = new Float32Array(2 * COEF_W * COEF_H);
    for (let i = 0; i < K_TOTAL; i++) { post[2 * i] = 0.0; post[2 * i + 1] = coefScale ? coefScale[i] : 1.0; }
    const postTexture = makeTexture(gl.RG32F, gl.RG, gl.FLOAT, COEF_W, COEF_H, post);
    const xHost = new Float32Array(AgoraInfer.IN_PAD);
    const coefHost = new Float32Array(COEF_W * COEF_H);

    // ── compute pass targets ──
    const outTexH = Math.ceil(G / OUT_W);
    const outputTexture = () => makeTexture(gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, OUT_W, outTexH, null);
    const posTexture = outputTexture(), covTexture = outputTexture(), colTexture = outputTexture();
    const computeFBO = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, computeFBO);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, posTexture, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, covTexture, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT2, gl.TEXTURE_2D, colTexture, 0);
    const fboStatus = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (fboStatus !== gl.FRAMEBUFFER_COMPLETE) throw new Error('MRT framebuffer incomplete: 0x' + fboStatus.toString(16));
    const readback = sortMode === 'readback' ? new Uint32Array(OUT_W * outTexH * 4) : null;
    const readbackPos = sortMode === 'readback' ? new Float32Array(3 * G) : null;

    // ── float accumulation target: an RGBA8 canvas rounds every front-to-back blend to 1/255 and
    // systematically darkens the tail (-18 dB in the FlexAvatar port) ──
    const extHalf = gl.getExtension('EXT_color_buffer_half_float') || gl.getExtension('EXT_color_buffer_float');
    const extFloat = gl.getExtension('EXT_color_buffer_float') && gl.getExtension('EXT_float_blend');
    const fbBits = fbBitsParam === 32 && extFloat ? 32 : (fbBitsParam >= 16 && extHalf ? 16 : 8);
    let accumTexture = null, accumFBO = null, accumW = 0, accumH = 0;
    function ensureAccum(w, h) {
        if (fbBits === 8 || (accumW === w && accumH === h)) return;
        if (accumTexture) { gl.deleteTexture(accumTexture); gl.deleteFramebuffer(accumFBO); }
        accumTexture = fbBits === 32 ? makeTexture(gl.RGBA32F, gl.RGBA, gl.FLOAT, w, h, null)
                                     : makeTexture(gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, w, h, null);
        accumFBO = attach(accumTexture);
        accumW = w; accumH = h;
    }

    // ── camera: the sequence's per-frame head-pose camera (w2c + K at 512^2, scaled to the canvas) ──
    let viewMatrix, projectionMatrix, focal = [1, 1], viewportCss = [1, 1];
    let cssW = 1, cssH = 1, scaleToCanvas = 1, offX = 0, offY = 0;
    let camFrame = 0;

    function resize() {
        if (fit) {
            cssW = imgW; cssH = imgH;
            canvas.style.width = cssW + 'px'; canvas.style.height = cssH + 'px';
        } else {
            cssW = innerWidth; cssH = innerHeight;
            canvas.style.width = '100%'; canvas.style.height = '100%';
        }
        canvas.width = Math.round(cssW * dpr);
        canvas.height = Math.round(cssH * dpr);
        scaleToCanvas = Math.min(cssW / imgW, cssH / imgH);
        offX = (cssW - imgW * scaleToCanvas) / 2;
        offY = (cssH - imgH * scaleToCanvas) / 2;
        viewportCss = [cssW, cssH];
        applyIntrinsics(camFrame);
    }
    function applyIntrinsics(t) {
        const c = cams.intrinsics(t), s = scaleToCanvas;
        const fx = c.fx * imgW, fy = c.fy * imgH, cx = c.cx * imgW, cy = c.cy * imgH;
        focal = [fx * s, fy * s];
        projectionMatrix = projectionFromIntrinsics(fx * s, fy * s, cx * s + offX, cy * s + offY, cssW, cssH);
        camFrame = t;
    }
    const trackedView = (t) => viewFromW2C(cams.w2c(t));
    viewMatrix = trackedView(0);
    resize();
    window.addEventListener('resize', resize);
    const pivot = [centroid[0], centroid[1], centroid[2]];
    const clampOrbit = makeOrbitClamp(invert4(viewMatrix), pivot);

    // ── orbit controls ──
    let startX = 0, startY = 0, altX = 0, altY = 0, down = 0;
    const orbit = (dx, dy) => {
        let inv = invert4(viewMatrix);
        const d = orbitDist(inv, pivot);
        inv = translate4(inv, 0, 0, d);
        inv = rotate4(inv, dx, 0, 1, 0);
        inv = rotate4(inv, -dy, 1, 0, 0);
        inv = translate4(inv, 0, 0, -d);
        viewMatrix = invert4(clampOrbit(inv));
    };
    const dolly = (dz) => { viewMatrix = invert4(translate4(invert4(viewMatrix), 0, 0, dz)); };
    if (camMode === 'free') {
        // framed in the project page, the wheel scrolls the page until the view is grabbed (ctrl / a pinch always zooms)
        let engaged = window.parent === window;
        canvas.addEventListener('mouseleave', () => { engaged = window.parent === window; });
        canvas.addEventListener('mousedown', (e) => { e.preventDefault(); engaged = true; startX = e.clientX; startY = e.clientY; down = 1; });
        canvas.addEventListener('mousemove', (e) => {
            if (down !== 1) return;
            orbit(5 * (e.clientX - startX) / cssW, 5 * (e.clientY - startY) / cssH);
            startX = e.clientX; startY = e.clientY;
        });
        window.addEventListener('mouseup', () => { down = 0; });
        canvas.addEventListener('wheel', (e) => { if (!engaged && !e.ctrlKey) return; e.preventDefault(); dolly(e.deltaY * 0.0005); }, { passive: false });
        canvas.addEventListener('touchstart', (e) => {
            e.preventDefault();
            if (e.touches.length === 1) { startX = e.touches[0].clientX; startY = e.touches[0].clientY; down = 1; }
            else if (e.touches.length === 2) { startX = e.touches[0].clientX; startY = e.touches[0].clientY; altX = e.touches[1].clientX; altY = e.touches[1].clientY; down = 2; }
        }, { passive: false });
        canvas.addEventListener('touchmove', (e) => {
            e.preventDefault();
            if (e.touches.length === 1 && down === 1) {
                orbit(4 * (e.touches[0].clientX - startX) / cssW, 4 * (e.touches[0].clientY - startY) / cssH);
                startX = e.touches[0].clientX; startY = e.touches[0].clientY;
            } else if (e.touches.length === 2) {
                const ds = Math.hypot(startX - altX, startY - altY) / Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
                dolly(0.25 * (1 - ds));
                startX = e.touches[0].clientX; startY = e.touches[0].clientY; altX = e.touches[1].clientX; altY = e.touches[1].clientY;
            }
        }, { passive: false });
        canvas.addEventListener('touchend', (e) => { e.preventDefault(); down = 0; }, { passive: false });
    }

    // ── per-frame work ──
    const pendingSortResolvers = new Map();
    worker.onmessage = (e) => {
        if (e.data.depthIndex) {
            gl.bindBuffer(gl.ARRAY_BUFFER, indexBuffer);
            gl.bufferData(gl.ARRAY_BUFFER, e.data.depthIndex, gl.DYNAMIC_DRAW);
        }
        if (e.data.frameId !== undefined && pendingSortResolvers.has(e.data.frameId)) {
            pendingSortResolvers.get(e.data.frameId)();
            pendingSortResolvers.delete(e.data.frameId);
        }
    };

    let lastFrameIdx = -1;

    // the frame's sh_ref centre into the uniform block, then the coefficients: flame55 through the
    // regressor, on the GPU or in JS
    function loadFrame(t) {
        if (t === lastFrameIdx) return;
        frameData.set(cams.shCentre(t), 0);
        gl.bindBuffer(gl.UNIFORM_BUFFER, frameUBO);
        gl.bufferSubData(gl.UNIFORM_BUFFER, 0, frameData);
        const flame55 = seq.flame55(t);
        if (mlpMode === 'cpu') {
            coefHost.set(regressor.coefficients(flame55));
            gl.bindTexture(gl.TEXTURE_2D, coefTexture);
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, COEF_W, COEF_H, gl.RED_INTEGER, gl.UNSIGNED_INT,
                             new Uint32Array(coefHost.buffer));
        } else {
            xHost.set(regressor.input(flame55));
            gl.bindTexture(gl.TEXTURE_2D, xTexture);
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, AgoraInfer.IN_PAD, 1, gl.RED_INTEGER, gl.UNSIGNED_INT,
                             new Uint32Array(xHost.buffer));
            let input = xTexture;
            for (const p of passes) { mlpPass(p, input); input = p.target; }
        }
        lastFrameIdx = t;
    }

    function mlpPass(p, inTex) {
        gl.useProgram(p.prog);
        gl.bindFramebuffer(gl.FRAMEBUFFER, p.fbo);
        gl.viewport(0, 0, p.out[0], p.out[1]);
        gl.disable(gl.BLEND);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, p.tex.w);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, p.tex.b);
        gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, inTex);
        gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, p.target === coefTexture ? postTexture : dummyTexture);
        gl.bindVertexArray(vaoQuad);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.bindVertexArray(null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.enable(gl.BLEND);
    }

    function computePass() {
        gl.useProgram(computeProgram);
        gl.bindFramebuffer(gl.FRAMEBUFFER, computeFBO);
        gl.viewport(0, 0, OUT_W, outTexH);
        gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2]);
        gl.disable(gl.BLEND);
        const bind = (unit, tex) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex); };
        bind(0, baseTexture); bind(1, colorTexture);
        bind(2, basisTextures.xyz); bind(3, basisTextures.scale); bind(4, basisTextures.rotation);
        bind(5, gscaleTexture); bind(6, coefTexture); bind(7, blockTexture);
        gl.bindVertexArray(vaoQuad);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.bindVertexArray(null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.enable(gl.BLEND);
    }

    // the exact sort: read the compute pass back and hand the worker real centres
    function exactPositions() {
        gl.bindFramebuffer(gl.FRAMEBUFFER, computeFBO);
        gl.readBuffer(gl.COLOR_ATTACHMENT0);
        gl.readPixels(0, 0, OUT_W, outTexH, gl.RGBA_INTEGER, gl.UNSIGNED_INT, readback);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        const f = new Float32Array(readback.buffer);
        for (let g = 0; g < G; g++) {
            readbackPos[3 * g] = f[4 * g]; readbackPos[3 * g + 1] = f[4 * g + 1]; readbackPos[3 * g + 2] = f[4 * g + 2];
        }
        return readbackPos;
    }

    function sortMessage(frameId) {
        const view = multiply4(projectionMatrix, viewMatrix);
        if (sortMode === 'readback') {
            const p = exactPositions().slice();
            return [{ view, exact: p.buffer, frameId }, [p.buffer]];
        }
        return [{ view, frameId }, []];
    }

    function renderPass() {
        const w = canvas.width, h = canvas.height;
        ensureAccum(w, h);
        gl.viewport(0, 0, w, h);
        gl.bindFramebuffer(gl.FRAMEBUFFER, accumFBO);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.useProgram(splatProgram);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, posTexture);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, covTexture);
        gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, colTexture);
        gl.uniformMatrix4fv(u_projection, false, projectionMatrix);
        gl.uniformMatrix4fv(u_view, false, viewMatrix);
        gl.uniform2fv(u_focal, focal);
        gl.uniform2fv(u_viewport, viewportCss);
        gl.bindVertexArray(vaoSplat);
        gl.drawArraysInstanced(gl.TRIANGLE_FAN, 0, 4, G);
        gl.bindVertexArray(null);
        // C + T*bg: one more front-to-back layer, all the way at the back
        gl.useProgram(bgProgram);
        gl.bindVertexArray(vaoQuad);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.bindVertexArray(null);
        if (accumFBO) {
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            gl.disable(gl.BLEND);
            gl.useProgram(blitProgram);
            gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, accumTexture);
            gl.bindVertexArray(vaoQuad);
            gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
            gl.bindVertexArray(null);
            gl.enable(gl.BLEND);
        }
    }

    // Render driving frame t with its tracked camera, returning RGBA bytes (top row first).
    async function captureFrame(t) {
        viewMatrix = trackedView(t);
        applyIntrinsics(t);
        loadFrame(t);
        computePass();
        await new Promise((resolve) => {
            pendingSortResolvers.set(t, resolve);
            const [msg, xfer] = sortMessage(t);
            worker.postMessage(msg, xfer);
        });
        renderPass();
        const w = canvas.width, h = canvas.height;
        const pixels = new Uint8Array(w * h * 4);
        gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
        const flipped = new Uint8Array(w * h * 4);
        for (let y = 0; y < h; y++) flipped.set(pixels.subarray(y * w * 4, (y + 1) * w * 4), (h - 1 - y) * w * 4);
        return { width: w, height: h, rgba: flipped };
    }

    // ── profiler: fps / mlp / basis / render / frame / max fps on screen; the 2-s window statistics to serve.py /log ──
    let avgFps = 0, avgMlp = 0, avgBasis = 0, avgRender = 0, lastFrame = 0;
    const el = (id) => document.getElementById(id);
    const wire = rungWireBytes(manifest, precision);
    let gaps = [], windowStart = 0, stallsTotal = 0, windowMlp = 0, windowBasis = 0, windowRender = 0, windowN = 0, lastTold = 0;
    function updateProfiler(now, mlpMs, basisMs, renderMs, t) {
        const dt = now - lastFrame;
        if (dt > 0 && lastFrame) { avgFps = avgFps * 0.9 + (1000 / dt) * 0.1; gaps.push(dt); }
        avgMlp = avgMlp * 0.9 + mlpMs * 0.1;
        avgBasis = avgBasis * 0.9 + basisMs * 0.1;
        avgRender = avgRender * 0.9 + renderMs * 0.1;
        windowMlp += mlpMs; windowBasis += basisMs; windowRender += renderMs; windowN++;
        // capped at the 60 Hz refresh the line is about: the EMA overshoots on a short frame gap
        // (rAF jitter, a resumed tab) and 61-63 reads as a measurement error rather than vsync.
        // Display only — the /log `fps` below stays the uncapped window average.
        el('fps-val').textContent = Math.min(60, Math.round(avgFps));
        // `Full latency` is the three timing lines added up — the same quantity `Max FPS` inverts.
        const busy = avgMlp + avgBasis + avgRender;
        el('full-latency-val').textContent = busy.toFixed(1);
        el('mlp-val').textContent = avgMlp.toFixed(2);
        el('basis-val').textContent = avgBasis.toFixed(1);
        el('render-val').textContent = avgRender.toFixed(1);
        el('frame-val').textContent = t;
        el('total-val').textContent = nFrames;
        el('maxfps-val').textContent = busy > 0 ? Math.round(1000 / busy) : '--';
        if (now - lastTold >= 500) { galaTell({ type: 'stats', fps: Math.min(60, Math.round(avgFps)), ms: +busy.toFixed(1) }); lastTold = now; }
        if (!windowStart) windowStart = now;
        if (now - windowStart >= 2000 && gaps.length) {
            const sorted = gaps.slice().sort((a, b) => a - b);
            const p = (q) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
            stallsTotal += gaps.filter((g) => g > 100).length;
            diag.log('frames', {
                fps: +(1000 * gaps.length / gaps.reduce((a, b) => a + b, 0)).toFixed(1),
                gapP50: +p(0.5).toFixed(0), gapP95: +p(0.95).toFixed(0), gapMax: +sorted[sorted.length - 1].toFixed(0),
                stallsTotal, mlpMs: +(windowMlp / windowN).toFixed(3), basisMs: +(windowBasis / windowN).toFixed(2),
                renderMs: +(windowRender / windowN).toFixed(2),
                canvas: [canvas.width, canvas.height], dpr, sync: syncTiming, rung: rungKey, precision, mlp: mlpMode,
                sort: sortMode, device: device.label,
            });
            gaps = []; windowStart = now; windowMlp = windowBasis = windowRender = windowN = 0;
        }
    }

    // ── main loop ──
    let animationTime = 0, lastAnimTime = 0, capturing = false;
    if (overlay) overlay.style.display = 'none';
    const frame = (now) => {
        if (capturing) { requestAnimationFrame(frame); return; }
        if (gala.hidden) { lastAnimTime = 0; lastFrame = 0; requestAnimationFrame(frame); return; }
        let t;
        if (fixedFrameParam !== null) t = Math.max(0, Math.min(nFrames - 1, fixedFrameParam));
        else {
            if (lastAnimTime === 0) lastAnimTime = now;
            if (!gala.paused) animationTime += (now - lastAnimTime) / 1000;
            lastAnimTime = now;
            t = Math.floor(animationTime * fps) % nFrames;
        }
        if (camMode === 'tracked') { viewMatrix = trackedView(t); applyIntrinsics(t); }

        const t0 = performance.now();
        loadFrame(t);
        if (syncTiming) gl.finish();
        const t1 = performance.now();
        computePass();
        const [msg, xfer] = sortMessage(t);
        worker.postMessage(msg, xfer);
        if (syncTiming) gl.finish();
        const t2 = performance.now();
        renderPass();
        if (syncTiming) gl.finish();
        const t3 = performance.now();
        updateProfiler(now, t1 - t0, t2 - t1, t3 - t2, t);
        lastFrame = now;
        requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);

    window.__agora = {
        manifest, identity, sequence, rung: rungKey, data: DATA, frames: nFrames,
        sharedBytes, identityBytes, fbBits, precision, sortMode, mlpMode, bg: bgRGB,
        resolution: [imgW, imgH], wire, device: device.label,
        // the raw coefficient vector the GPU (or infer.js) produced, for the node cross-check
        readCoefficients(t) {
            loadFrame(t);
            const buf = new Uint32Array(COEF_W * COEF_H * 4);
            gl.bindFramebuffer(gl.FRAMEBUFFER, coefFBO);
            gl.readBuffer(gl.COLOR_ATTACHMENT0);
            gl.readPixels(0, 0, COEF_W, COEF_H, gl.RGBA_INTEGER, gl.UNSIGNED_INT, buf);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            const f = new Float32Array(buf.buffer), out = new Float32Array(K_TOTAL);
            for (let i = 0; i < K_TOTAL; i++) out[i] = f[4 * i];
            return Array.from(out);
        },
        async capture(t) { capturing = true; try { return await captureFrame(t); } finally { capturing = false; } },
        async captureBase64(t) {
            const r = await this.capture(t);
            let s = '';
            for (let i = 0; i < r.rgba.length; i += 0x8000) s += String.fromCharCode.apply(null, r.rgba.subarray(i, i + 0x8000));
            return { width: r.width, height: r.height, b64: btoa(s) };
        },
    };
    diag.log('ready', {
        sharedMB: +(sharedBytes / 1e6).toFixed(1), identityMB: +(identityBytes / 1e6).toFixed(2),
        fbBits, frames: nFrames, resolution: [imgW, imgH], rung: rungKey, precision, mlp: mlpMode,
    });
    window.__agoraReady = true;
    galaTell({ type: 'ready', frames: nFrames });
}

main().catch((err) => {
    console.error(err);
    const m = document.getElementById('message');
    if (m) m.innerText = err.toString();
    const overlay = document.getElementById('loading-overlay');
    if (overlay) overlay.style.display = 'none';
    window.__agoraError = err.toString();
    galaTell({ type: 'error', message: err.toString() });
});
