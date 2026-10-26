// FlexAvatar FINAL UGB ladder (uvgrid32_m12 … m384) in WebGL2.  Structure follows
// antimatter15/splat as adapted for AGORA's web_inference viewer; the rasteriser is matched to
// gsplat 1.5.3 rasterize_mode="classic" (eps2d 0.3, no anti-aliasing compensation,
// alpha = min(0.999, o * exp(-sigma)), 1/255 cut, colour = max(C0 * c + 0.5, 0)); ?aa=1 switches
// the compensation on.  The bases are the deployed block-local layout (one shared 32-block UV
// partition, ragged per-block widths, block-contiguous texels — export_model_for_web.py), the
// per-identity MLP runs as three fragment passes on the GPU (?mlp=cpu keeps it in infer.js).
//
// Several persons at once (?n=N, the DynaAvatar viewer's methodology): every person is a full copy
// of the per-identity state — its own bed, its own MLP (the Flex MLP is per identity, so its
// weights load N times, stacked along y in each layer's weight texture), its own driving clip and
// phase — while the bases, the block partition and the int8 scales are loaded once.  The three MLP
// passes run once for all persons with their rows stacked (person p owns row p of the hidden
// targets, rows p*COEF_H .. of the coefficient texture); the compute pass draws each person into
// its own band of one stacked pos/cov target; the key pass keys every band at once, 16-bit depth
// keys on a range common to all persons, and the main thread counting-sorts every person's keys
// into one front-to-back order over the global index space (p*SLOTS + g); one instanced draw
// rasterises them all.  A Flex head has no LBS: its head pose is the tracked camera, so with
// several persons one static camera looks at them all and each person's head pose moves its
// Gaussians instead (u_head = T(formation offset) * c2w_base * w2c_p(t), rigid).  A person whose
// driving frame did not move this display frame keeps its rows/band (the MLP passes discard them,
// its compute band is not redrawn).  Odd persons are phased half a driving frame off the even ones.
//
// URL parameters:
//   data=data_m<K>   rung tree (default data_m48; the reported fp16 MB is the key: 12 24 48 96 192 384)
//   mode=2d|3d       identities enrolled at the teacher's bias-sink token 0 (monocular, default) or 1 (the 3D
//                    token, as the Ava256 rows): 3d reads the tree data_m48_3d (Ava256 subjects first, then
//                    VFHQ-Test clips re-fitted at token 1); an explicit data= wins
//   basis=fp32|fp16|int8   basis precision (default: manifest.default_precision = fp16, every device)
//   id=<clip>        identity (default: first of manifest.identities)
//   seq=<clip>       driving sequence (default: same clip)
//   n=<N>            persons at once: the first N identities of the manifest, each driving its own
//                    clip, phased 1.7 s (+ half a frame for odd persons) apart, in an auto-fitted
//                    formation (default 1)
//   ids=a,b,c        the persons by name instead of the first N
//   spacing=<m>      formation spacing along the camera's right vector (default 0.6 m)
//   elev=<deg>       the formation camera's pitch down (default 20)
//   cols=<n>         formation columns instead of the auto choice
//   dolly=<m>        camera pulled back by this much instead of the auto fit
//   table_mode=1     several persons seated round a table instead of the grid: left to right on an arc
//                    of table_arc degrees (default 180 = the far half; 360 = all round), each turned
//                    about its own vertical to face the table's centre (table_face=camera: the camera),
//                    with a plain 3D table among them (a round top on one pole, on a floor 1.22 m below
//                    the heads; table_h=<m> its height, default 0.96; table_r=<x> the top's radius scale,
//                    default 1.1; table_mesh=0 hides it) that hides what is behind it
//   mlp=gpu|cpu      coefficient MLP as GPU fragment passes (default) or in JS (infer.js)
//   sort=exact|neutral|readback|deformed   depth order: `exact` (default) keys the compute pass's own
//                    centres on the GPU (pass K) and reads the keys back through a pixel-pack buffer
//                    + fence, pipelined over a ring of geometry slots (see frameExact); the worker
//                    modes: the bed (`neutral`), the compute pass read back synchronously
//                    (`readback`), or a CPU deformation in the worker (`deformed`, m12-m96 only)
//   inflight=0..3    ?sort=exact: key requests in flight at once (default 2; 0 = the blocking loop)
//   redraw=change|auto|always   ?sort=exact: draw a display frame with nothing new? (default change: no)
//   gpu=1            GPU ms per bucket through EXT_disjoint_timer_query_webgl2, in the /log records
//   burn=k drawburn=k mlpburn=k   repeat the compute pass / the splat draw / the MLP passes k more
//                    times per update (differential timers for a device without a timer query)
//   mpack=0|1        MLP activations four per RGBA32UI texel (default 1; exact)
//   lp=0|1           mediump basis samplers in the compute pass (default 1; exact at fp16)
//   cam=tracked|free tracked eval camera per frame (several persons: the fitted formation camera),
//                    or an orbit about the pivot (the head, or the formation centre): any yaw, pitch
//                    to ±88°, pinch/wheel to dolly (default tracked for one person, free for several)
//   aa=0|1           anti-aliased rasterisation (default 0 = FlexAvatar's path)
//   fb=8|16|32       accumulation buffer bits (default 16)
//   dpr=<x>          render resolution in device pixels per CSS pixel (default: the device's ratio)
//   fit=1            fixed 512x512 canvas at dpr 1 (headless checks)
//   frame=<t>        freeze on driving-frame index t (no animation)
//   neutral=1        skip the deformation (render the DC-corrected bed)
//   nref=fp32        take the neutral anchor raw(u_neutral) from the stored fp32 file instead of the active MLP
//   sync=1           gl.finish() after each stage so the profiler shows GPU time
//   log=0            do not POST diagnostics to serve.py /log
//   name=<label>     name this device in the diagnostics (kept in localStorage)
//   vsync_overr=<hz> display only: the FPS line reads as if the screen refreshed at <hz> — the drawn fps
//                    scaled by <hz> / the detected refresh (the fastest rAF gaps, snapped to a common
//                    rate), so a 30 Hz-capped screen at its cap shows <hz>; the /log records stay true
//
// Project-page copy (gala_website/demo): data/ is the only tree — the 3D-token one (mode=3d's
// data_m48_3d, trimmed to the page's identities) — no /log, and the page that frames it
// (demo/index.html) pauses it and reads its fps through the bridge below.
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

const C0 = 0.28209479177387814;
const ATTRS = ['positions', 'scales', 'rotations', 'opacities', 'colors'];
const ZNEAR = 0.01, ZFAR = 1000.0;
const MAX_PITCH = 88 * Math.PI / 180;    // the free camera: any yaw about the pivot, pitch short of the poles
const MIN_ORBIT_R = 0.4;                 // metres; a dolly never passes into the head
const COEF_W = 4096;          // coefficient target width (K may exceed it: rows)
const WEIGHT_W = 8192;        // MLP weight textures, RGBA16F, four inputs per texel
const OUT_W = 1024;           // compute pass target width
const LADDER = [12, 24, 48, 96, 192, 384];
const DEFAULT_DATA = 'data';
const DEFAULT_SORT = 'exact';     // the compute pass's own centres, keyed on the GPU; vs the torch renders the bed order (`neutral`) reads 46.35 dB, the exact order 56.20 (flex_web_final REPORT §4)
const DEFORMED_SORT_MAX_BYTES = 150e6;   // fp32 positions basis the worker may hold whole (m12-m96)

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
    let b00 = a[0] * a[5] - a[1] * a[4];
    let b01 = a[0] * a[6] - a[2] * a[4];
    let b02 = a[0] * a[7] - a[3] * a[4];
    let b03 = a[1] * a[6] - a[2] * a[5];
    let b04 = a[1] * a[7] - a[3] * a[5];
    let b05 = a[2] * a[7] - a[3] * a[6];
    let b06 = a[8] * a[13] - a[9] * a[12];
    let b07 = a[8] * a[14] - a[10] * a[12];
    let b08 = a[8] * a[15] - a[11] * a[12];
    let b09 = a[9] * a[14] - a[10] * a[13];
    let b10 = a[9] * a[15] - a[11] * a[13];
    let b11 = a[10] * a[15] - a[11] * a[14];
    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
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
    let len = Math.hypot(x, y, z);
    x /= len; y /= len; z /= len;
    let s = Math.sin(rad), c = Math.cos(rad), t = 1 - c;
    let b00 = x * x * t + c, b01 = y * x * t + z * s, b02 = z * x * t - y * s;
    let b10 = x * y * t - z * s, b11 = y * y * t + c, b12 = z * y * t + x * s;
    let b20 = x * z * t + y * s, b21 = y * z * t - x * s, b22 = z * z * t + c;
    return [
        a[0] * b00 + a[4] * b01 + a[8] * b02,
        a[1] * b00 + a[5] * b01 + a[9] * b02,
        a[2] * b00 + a[6] * b01 + a[10] * b02,
        a[3] * b00 + a[7] * b01 + a[11] * b02,
        a[0] * b10 + a[4] * b11 + a[8] * b12,
        a[1] * b10 + a[5] * b11 + a[9] * b12,
        a[2] * b10 + a[6] * b11 + a[10] * b12,
        a[3] * b10 + a[7] * b11 + a[11] * b12,
        a[0] * b20 + a[4] * b21 + a[8] * b22,
        a[1] * b20 + a[5] * b21 + a[9] * b22,
        a[2] * b20 + a[6] * b21 + a[10] * b22,
        a[3] * b20 + a[7] * b21 + a[11] * b22,
        ...a.slice(12, 16),
    ];
}

function translate4(a, x, y, z) {
    return [
        ...a.slice(0, 12),
        a[0] * x + a[4] * y + a[8] * z + a[12],
        a[1] * x + a[5] * y + a[9] * z + a[13],
        a[2] * x + a[6] * y + a[10] * z + a[14],
        a[3] * x + a[7] * y + a[11] * z + a[15],
    ];
}

// OpenCV pinhole (fx, fy, cx, cy in the units of width/height) → GL clip space with the
// vanilla viewer's conventions (y flipped, z in [0,1]).  Principal-point terms in column 2.
function projectionFromIntrinsics(fx, fy, cx, cy, width, height) {
    return [
        (2 * fx) / width, 0, 0, 0,
        0, -(2 * fy) / height, 0, 0,
        2 * cx / width - 1, 1 - 2 * cy / height, ZFAR / (ZFAR - ZNEAR), 1,
        0, 0, -(ZFAR * ZNEAR) / (ZFAR - ZNEAR), 0,
    ];
}

// row-major OpenCV world-to-camera 4x4 (16 numbers) → column-major view matrix
function viewFromW2C(w2c) {
    const v = new Array(16);
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) v[c * 4 + r] = w2c[r * 4 + c];
    return v;
}

// The free camera as (yaw, pitch, distance) about a pivot.  `up` is the world up (the base
// camera's), yaw 0 is the horizontal direction from the pivot to `cam`, pitch > 0 is above the
// pivot; the camera always looks at the pivot with `up` upright, so a full turn never rolls.
// Stateless: `state` reads the triple off a camera-to-world matrix, `matrix` rebuilds one.
function makeOrbit(up, cam, centroid) {
    const norm = (v) => { const l = Math.hypot(v[0], v[1], v[2]); return [v[0] / l, v[1] / l, v[2] / l]; };
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const Y = norm(up);
    const v0 = [cam[0] - centroid[0], cam[1] - centroid[1], cam[2] - centroid[2]];
    const vy0 = dot(v0, Y);
    const Z = norm([v0[0] - vy0 * Y[0], v0[1] - vy0 * Y[1], v0[2] - vy0 * Y[2]]);
    const X = cross(Y, Z);
    return {
        state(inv) {
            const v = [inv[12] - centroid[0], inv[13] - centroid[1], inv[14] - centroid[2]];
            const r = Math.hypot(v[0], v[1], v[2]);
            const vx = dot(v, X), vy = dot(v, Y), vz = dot(v, Z);
            return { yaw: Math.atan2(vx, vz), pitch: Math.asin(Math.max(-1, Math.min(1, r > 1e-9 ? vy / r : 0))), r };
        },
        matrix(yaw, pitch, r) {
            pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, pitch));
            r = Math.max(MIN_ORBIT_R, r);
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
        },
    };
}

// ───────────────────────────── depth-sort worker (the legacy ?sort=neutral|readback|deformed) ─────
// The default ?sort=exact never creates a worker: the key pass keys the compute pass's own centres
// (see exactSort).  These modes are kept for comparison.  Counting-sorts the Gaussians by view
// depth.  Positions come from the neutral bed (`neutral`), from the compute pass read back per
// frame (`readback`), or from its own deformation with the ragged block-local positions basis held
// whole (`deformed`: the folded coefficients arrive per frame, the basis was decoded once from the
// streamed fp32 / fp16 / int8 bytes).  A new frameId forces a full sort (the positions moved).
// Every reply carries the request's `req` (a capture awaits its own) and `sortMs`, the worker's
// own clock from picking the message up to posting the order (the deform or the readback unpack
// plus the counting sort), which main.js charges to the "Basis + sort" line.
// `keys` mode (several persons, one worker each): the worker computes the 16-bit depth keys only,
// on the common depth range the main thread sends (dmin, dscale), and the main thread counting-
// sorts every person's keys together — one order across persons, not a concatenation.  Every
// message then carries the person's positions: the readback, or (`neutral`) the head pose `M`
// (column-major 4x4: formation offset * base camera-to-world * the driving frame's w2c) that
// places the bed in the formation.  `deformed` is one person only (main.js falls back to neutral).

function createWorker(self) {
    let G = 0, mode = 'neutral', basePos, deformed, exact = null, keysMode = false;
    let lastProj = [], positionsDirty = true, lastFrameId = null, sortRunning = false, pendingView = null;
    let sizeList = null, counts0 = null, starts0 = null;
    let NB = 0, starts, counts, widths, coefOff, texelOff, basis = null;

    function halfTable() {
        const t = new Float32Array(65536);
        for (let h = 0; h < 65536; h++) {
            const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
            t[h] = e === 0 ? s * Math.pow(2, -14) * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
        }
        return t;
    }

    function init(msg) {
        G = msg.G; mode = msg.mode; keysMode = !!msg.keys;
        basePos = new Float32Array(msg.basePos);
        deformed = basePos.slice();
        if (mode === 'deformed') {
            NB = msg.starts.length;
            starts = msg.starts; counts = msg.counts; widths = msg.widths; coefOff = msg.coefOff; texelOff = msg.texelOff;
            const n = msg.nTexels * 3;
            basis = new Float32Array(n);
            if (msg.precision === 'fp32') basis.set(new Float32Array(msg.basisRaw, 16, n));
            else if (msg.precision === 'fp16') {
                const raw = new Uint16Array(msg.basisRaw, 16, n), table = halfTable();
                for (let i = 0; i < n; i++) basis[i] = table[raw[i]];
            } else {
                // int8: q/127 * t_i (the per-component s_k is already folded into the coefficients)
                const raw = new Int8Array(msg.basisRaw, 16, n), gscale = new Float32Array(msg.gscale);
                for (let b = 0; b < NB; b++) {
                    const n_b = counts[b], w = widths[b];
                    for (let k = 0; k < w; k++) {
                        const base = texelOff[b] + k * n_b;
                        for (let i = 0; i < n_b; i++) {
                            const t = gscale[starts[b] + i] / 127.0, o = 3 * (base + i);
                            basis[o] = raw[o] * t; basis[o + 1] = raw[o + 1] * t; basis[o + 2] = raw[o + 2] * t;
                        }
                    }
                }
            }
        }
        positionsDirty = true;
    }

    function deform(coef) {
        deformed.set(basePos);
        for (let b = 0; b < NB; b++) {
            const n_b = counts[b], w = widths[b], p0 = starts[b];
            for (let k = 0; k < w; k++) {
                const c = coef[coefOff[b] + k], base = texelOff[b] + k * n_b;
                if (c === 0) continue;
                for (let i = 0; i < n_b; i++) {
                    const o = 3 * (base + i), q = 3 * (p0 + i);
                    deformed[q] += c * basis[o]; deformed[q + 1] += c * basis[o + 1]; deformed[q + 2] += c * basis[o + 2];
                }
            }
        }
    }

    // several persons, ?sort=neutral: the bed under the person's head pose + formation offset
    function place(M) {
        for (let i = 0; i < 3 * G; i += 3) {
            const x = basePos[i], y = basePos[i + 1], z = basePos[i + 2];
            deformed[i] = M[0] * x + M[4] * y + M[8] * z + M[12];
            deformed[i + 1] = M[1] * x + M[5] * y + M[9] * z + M[13];
            deformed[i + 2] = M[2] * x + M[6] * y + M[10] * z + M[14];
        }
    }

    function runSort(msg, startedAt) {
        if (!basePos) return;
        const view = msg.view, frameId = msg.frameId, req = msg.req;
        if (keysMode) {
            // no skip path: a key set is only comparable with the others' on the same range
            const pos = mode === 'readback' ? exact : deformed;
            const keys = new Uint16Array(G), dmin = msg.dmin, dscale = msg.dscale;
            for (let i = 0; i < G; i++) {
                const d = view[2] * pos[3 * i] + view[6] * pos[3 * i + 1] + view[10] * pos[3 * i + 2];
                const k = ((d - dmin) * dscale) | 0;
                keys[i] = k < 0 ? 0 : k > 65535 ? 65535 : k;
            }
            positionsDirty = false;
            self.postMessage({ keys, frameId, req, epoch: msg.epoch, sortMs: performance.now() - startedAt }, [keys.buffer]);
            return;
        }
        if (!positionsDirty && lastProj.length) {
            const dot = lastProj[2] * view[2] + lastProj[6] * view[6] + lastProj[10] * view[10];
            if (Math.abs(dot - 1) < 0.01) { self.postMessage({ sorted: true, frameId, req, skipped: true, sortMs: performance.now() - startedAt }); return; }
        }
        const pos = mode === 'readback' ? (exact || basePos) : mode === 'deformed' ? deformed : basePos;
        let maxDepth = -Infinity, minDepth = Infinity;
        if (!sizeList) { sizeList = new Int32Array(G); counts0 = new Uint32Array(256 * 256); starts0 = new Uint32Array(256 * 256); }
        for (let i = 0; i < G; i++) {
            const depth = ((view[2] * pos[3 * i] + view[6] * pos[3 * i + 1] + view[10] * pos[3 * i + 2]) * 4096) | 0;
            sizeList[i] = depth;
            if (depth > maxDepth) maxDepth = depth;
            if (depth < minDepth) minDepth = depth;
        }
        const depthInv = (256 * 256 - 1) / Math.max(maxDepth - minDepth, 1);
        counts0.fill(0);
        for (let i = 0; i < G; i++) { sizeList[i] = ((sizeList[i] - minDepth) * depthInv) | 0; counts0[sizeList[i]]++; }
        starts0[0] = 0;
        for (let i = 1; i < 256 * 256; i++) starts0[i] = starts0[i - 1] + counts0[i - 1];
        const depthIndex = new Uint32Array(G);
        for (let i = 0; i < G; i++) depthIndex[starts0[sizeList[i]]++] = i;
        lastProj = view; positionsDirty = false;
        self.postMessage({ depthIndex, frameId, req, sortMs: performance.now() - startedAt }, [depthIndex.buffer]);
    }

    function throttled() {
        if (sortRunning || !pendingView) return;
        sortRunning = true;
        const msg = pendingView; pendingView = null;
        const startedAt = performance.now();
        if (keysMode) {                  // every message carries its person's positions
            if (msg.exact) exact = new Float32Array(msg.exact);
            if (msg.M) place(msg.M);
        } else if (msg.frameId !== lastFrameId) {
            if (mode === 'deformed' && msg.coeffs) deform(new Float32Array(msg.coeffs));
            if (mode === 'readback' && msg.exact) exact = new Float32Array(msg.exact);
            lastFrameId = msg.frameId; positionsDirty = true;
        }
        runSort(msg, startedAt);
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

// One MLP pass (dense layer + GELU): weights RGBA16F WEIGHT_W wide holding W[o, i] flat at texel
// (o*nIn + i) >> 2 (nIn a multiple of 4), inputs the previous pass's R32UI target read at (i, 0),
// every target R32UI float bits (float render targets need EXT_color_buffer_float, a phone may not
// have it).  The last pass is `flat` (o = y*COEF_W + x, K may exceed the width) and applies the
// coefficient rule from the post texture (rawNeutral[o], coefficient_scale[o] * int8 fold) when
// u_post_on is set:  c = (s - rawNeutral) * scale.
//
// Persons are stacked along y: a target holds `rpp` rows per person (one for the hidden targets,
// COEF_H for the flat one), so row y belongs to person p = y / rpp at local row y - p*rpp; the
// input is row p of the input texture, the person's own weights sit `wRows` rows further down
// the weight texture per person (the Flex MLP is per identity), the hidden biases are texel
// (o, p) and the flat bias and the post texture are stacked like the flat target.  With one
// person this is the single-person shader's arithmetic exactly (p = 0 everywhere).  `masked`
// (several persons): `u_pmask` bit p clear = person p's driving frame did not move, and its rows
// are discarded (so kept).
//
// `packed` (?mpack=1, exact): the activations travel four per RGBA32UI texel — texel x holds
// inputs 4x..4x+3 — and every fragment of a packed hidden target computes outputs o..o+3 against
// one input fetch per four inputs (the weight rows o..o+3 sit NIN/4 texels apart), so the passes
// read about a quarter of the input texels (each output's own sum keeps its order: bit-identical
// per output).  The flat coefficient target stays R32UI; it reads net.2 packed.
function mlpFragmentShaderSource(o) {
    const wshift = Math.log2(WEIGHT_W) | 0;
    const P4 = !!o.packed, V4 = P4 && !o.flat;
    const RPP = o.rpp || 1;
    const mac = V4
        ? '{ vec4 x4 = in4(i); int q = base + (i >> 2); s.x += dot(w4(q), x4); s.y += dot(w4(q + STR), x4); s.z += dot(w4(q + 2 * STR), x4); s.w += dot(w4(q + 3 * STR), x4); }'
        : 's += dot(w4(base + (i >> 2)), in4(i));';
    const inputs = P4
        ? `const int STR = ${o.nIn / 4};   // one weight row in texels
vec4 in4(int i) { return uintBitsToFloat(texelFetch(u_in, ivec2(i >> 2, p), 0)); }`
        : `float inAt(int i) { return uintBitsToFloat(texelFetch(u_in, ivec2(i, p), 0).r); }
vec4 in4(int i) { return vec4(inAt(i), inAt(i + 1), inAt(i + 2), inAt(i + 3)); }`;
    const head = o.flat ? `    int o = t * ${COEF_W} + int(gl_FragCoord.x);
    if (o >= ${o.nOut}) { outV = uvec4(0u); return; }
    float s = texelFetch(u_b, ivec2(gl_FragCoord.xy), 0).r;`
        : V4 ? `    int o = int(gl_FragCoord.x) * 4;   // this fragment's outputs o..o+3
    vec4 s = vec4(texelFetch(u_b, ivec2(o, p), 0).r, texelFetch(u_b, ivec2(o + 1, p), 0).r, texelFetch(u_b, ivec2(o + 2, p), 0).r, texelFetch(u_b, ivec2(o + 3, p), 0).r);`
        : `    int o = int(gl_FragCoord.x);
    float s = texelFetch(u_b, ivec2(o, p), 0).r;`;
    return `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
uniform sampler2D u_w, u_b;
uniform usampler2D u_in;
uniform sampler2D u_post;
uniform int u_post_on;
uniform int u_pmask;            // several persons: bit p set = person p's driving frame moved
layout(location = 0) out uvec4 outV;
const int NIN = ${o.nIn};
int p;                          // the person: ${RPP} stacked row(s) each
int wrow;                       // its first row of the stacked weight texture
vec4 w4(int idx) { return texelFetch(u_w, ivec2(idx & ${WEIGHT_W - 1}, (idx >> ${wshift}) + wrow), 0); }
${inputs}
// Abramowitz-Stegun 7.1.26 (|err| <= 1.5e-7), the erf infer.js uses
float erf_(float x) {
    float sg = x < 0.0 ? -1.0 : 1.0;
    x = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * x);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
    return sg * y;
}
float gelu(float x) { return 0.5 * x * (1.0 + erf_(x / 1.4142135623730951)); }
void main() {
    int y = int(gl_FragCoord.y);
    p = y / ${RPP};
    int t = y - p * ${RPP};             // the row inside the person's band
    wrow = p * ${o.wRows};
${o.masked ? '    if (((u_pmask >> p) & 1) == 0) discard;   // unchanged person: its rows keep their values\n' : ''}${head}
    int base = o * (NIN / 4);
    for (int i = 0; i < NIN; i += 4) ${mac}
${o.gelu ? (V4 ? '    s = vec4(gelu(s.x), gelu(s.y), gelu(s.z), gelu(s.w));' : '    s = gelu(s);') : ''}
${o.flat ? '    if (u_post_on == 1) { vec2 p = texelFetch(u_post, ivec2(gl_FragCoord.xy), 0).rg; s = (s - p.r) * p.g; }' : ''}
    outV = ${V4 ? 'floatBitsToUint(s)' : 'uvec4(floatBitsToUint(s), 0u, 0u, 0u)'};
}`;
}

// The compute pass: one fragment per Gaussian.  Neutral bed + the five ragged block-local basis
// sums, animate() constraints, covariance from quaternion (wxyz) + scale, gsplat colour.  MRT: pos
// texture [x, y, z, colour 3x10 bit /255] and cov texture [Σ·2^16 as 3 half pairs, opacity bits].
// Block table: the uniform block `Blocks` carries, per (attribute, block), (texel_off, width,
// coef_off, n_b) and the block starts; a Gaussian's block id comes from block_index.bin and its
// local index is gid - start.  Every loop bound is that block's own width.
// `lowp` (?lp=1): the five basis samplers and the int8 scales in mediump — the texels are fp16 (or
// 8-bit) already, so a device that honours mediump returns them without a highp conversion; the
// coefficients, the block sums and the attributes stay highp.
// Several persons: one draw per person into its own band of the stacked targets (u_outRow, the
// viewport's first row), reading its own coefficient rows (u_coefRow); `head` (several persons
// only) applies the person's rigid head pose + formation offset u_head to the centre and the
// covariance — one person's head pose is its tracked camera, so its shader has no u_head at all.
function computeFragmentShaderSource(m, precision, { lowp = 0, head = false } = {}) {
    const W = m.basis_tex_width;
    const shift = Math.log2(W) | 0;
    if ((1 << shift) !== W) throw new Error('basis texture width must be a power of two');
    const BW = m.base_tex_width, bshift = Math.log2(BW) | 0;
    if ((1 << bshift) !== BW) throw new Error('identity texture width must be a power of two');
    const cshift = Math.log2(COEF_W) | 0;
    const NB = m.blocks.n_blocks, NB4 = Math.ceil(NB / 4) * 4;
    const plane = (a) => m.int8.gscale_groups.indexOf(a);
    const gsc = (a) => (precision === 'int8' ? `gscale(${plane(a)})` : '1.0');
    const blockSum = (a, tex, swz, T, target) => `
        {
            ivec4 B = u_blk[${ATTRS.indexOf(a) * NB} + blk];
            ${T} d = ${T}(0.0);
            for (int k = 0; k < B.y; k++) d += coefAt(B.z + k) * texelFetch(${tex}, tc(B.x + k * B.w + lb), 0)${swz};
            ${target} += d * ${gsc(a)};
        }`;
    return `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
${lowp ? `uniform sampler2D u_base;
uniform mediump sampler2D u_bpos, u_bscl, u_brot, u_bopa, u_bcol, u_gscale;`
      : 'uniform sampler2D u_base, u_bpos, u_bscl, u_brot, u_bopa, u_bcol, u_gscale;'}
uniform usampler2D u_coef;     // coefficients as float bits, COEF_W wide
uniform usampler2D u_block;    // block id per Gaussian (R16UI)
layout(std140) uniform Blocks { ivec4 u_blk[${ATTRS.length * NB}]; ivec4 u_bstart[${NB4 / 4}]; };
uniform int u_int8;
uniform int u_deform;
uniform int u_coefRow;         // this person's first row of the stacked coefficient texture
uniform int u_outRow;          // this person's first row of the stacked pos/cov targets (the viewport's)
${head ? 'uniform mat4 u_head;           // this person\'s head pose + formation offset (rigid)\n' : ''}layout(location = 0) out uvec4 outPos;
layout(location = 1) out uvec4 outCov;
const int G = ${m.num_gaussians};
const float C0 = ${C0};
int gid;
ivec2 tc(int i) { return ivec2(i & ${W - 1}, i >> ${shift}); }
ivec2 bc(int i) { return ivec2(i & ${BW - 1}, i >> ${bshift}); }
float coefAt(int i) { return uintBitsToFloat(texelFetch(u_coef, ivec2(i & ${COEF_W - 1}, (i >> ${cshift}) + u_coefRow), 0).r); }
float gscale(int p) { return u_int8 == 1 ? texelFetch(u_gscale, tc(p * G + gid), 0).r : 1.0; }
void main() {
    gid = (int(gl_FragCoord.y) - u_outRow) * ${OUT_W} + int(gl_FragCoord.x);
    if (gid >= G) { outPos = uvec4(0u); outCov = uvec4(0u); return; }
    int bi = gid * 4;
    vec4 b0 = texelFetch(u_base, bc(bi), 0);
    vec4 b1 = texelFetch(u_base, bc(bi + 1), 0);
    vec4 b2 = texelFetch(u_base, bc(bi + 2), 0);
    vec4 b3 = texelFetch(u_base, bc(bi + 3), 0);
    vec3 pos = b0.xyz;
    vec3 scl = vec3(b0.w, b1.x, b1.y);
    vec4 rot = vec4(b1.z, b1.w, b2.x, b2.y);
    float opa = b2.z;
    vec3 col = vec3(b2.w, b3.x, b3.y);
    if (u_deform == 1) {
        int blk = int(texelFetch(u_block, tc(gid), 0).r);
        int lb = gid - u_bstart[blk >> 2][blk & 3];
${blockSum('positions', 'u_bpos', '.xyz', 'vec3', 'pos')}
${blockSum('scales', 'u_bscl', '.xyz', 'vec3', 'scl')}
${blockSum('rotations', 'u_brot', '', 'vec4', 'rot')}
${blockSum('opacities', 'u_bopa', '.r', 'float', 'opa')}
${blockSum('colors', 'u_bcol', '.xyz', 'vec3', 'col')}
    }
    scl = clamp(scl, 1e-8, 0.01);
    rot = normalize(rot);            // hemisphere sign (animate) does not change R(q)
    opa = clamp(opa, 0.0, 1.0);
    vec3 rgb = max(C0 * col + 0.5, 0.0);
    float w = rot.x, x = rot.y, y = rot.z, z = rot.w;
    mat3 R = mat3(
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y),
        2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x),
        2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y));
${head ? `    pos = (u_head * vec4(pos, 1.0)).xyz;
    R = mat3(u_head) * R;
` : ''}    mat3 M = R * mat3(scl.x, 0.0, 0.0, 0.0, scl.y, 0.0, 0.0, 0.0, scl.z);
    mat3 S = M * transpose(M);
    uvec3 q = min(uvec3(round(rgb * 255.0)), uvec3(1023u));
    outPos = uvec4(floatBitsToUint(pos.x), floatBitsToUint(pos.y), floatBitsToUint(pos.z), q.r | (q.g << 10) | (q.b << 20));
    outCov = uvec4(
        packHalf2x16(vec2(S[0][0], S[1][0]) * 65536.0),
        packHalf2x16(vec2(S[2][0], S[1][1]) * 65536.0),
        packHalf2x16(vec2(S[2][1], S[2][2]) * 65536.0),
        floatBitsToUint(opa));
}`;
}

const splatVertexShaderSource = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform usampler2D u_pos_texture;
uniform usampler2D u_cov_texture;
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
    uvec4 cen = texelFetch(u_pos_texture, ivec2(uint(index) & 0x3ffu, uint(index) >> 10), 0);
    vec4 cam = view * vec4(uintBitsToFloat(cen.xyz), 1.0);
    vec4 pos2d = projection * cam;
    float clip = 1.2 * pos2d.w;
    if (cam.z < ${ZNEAR} || pos2d.x < -clip || pos2d.x > clip || pos2d.y < -clip || pos2d.y > clip) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
    }
    uvec4 cov = texelFetch(u_cov_texture, ivec2(uint(index) & 0x3ffu, uint(index) >> 10), 0);
    float opa = uintBitsToFloat(cov.w);
    if (opa < 1.0 / 255.0) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
    }
    float s = 4.0 / 65536.0;      // vanilla quad math expects Vrk = 4 * Sigma
    vec2 u1 = unpackHalf2x16(cov.x) * s, u2 = unpackHalf2x16(cov.y) * s, u3 = unpackHalf2x16(cov.z) * s;
    mat3 Vrk = mat3(u1.x, u1.y, u2.x, u1.y, u2.y, u3.x, u2.x, u3.x, u3.y);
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
    if (lambda2 < 0.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }     // culled, never undefined
    vec2 diagonalVector = normalize(vec2(cov2d[0][1], lambda1 - cov2d[0][0]));
    vec2 majorAxis = min(sqrt(2.0 * lambda1), 1024.0) * diagonalVector;
    vec2 minorAxis = min(sqrt(2.0 * lambda2), 1024.0) * vec2(diagonalVector.y, -diagonalVector.x);
    vColor = vec3(cen.w & 1023u, (cen.w >> 10) & 1023u, (cen.w >> 20) & 1023u) / 255.0;
    vOpacity = opa * compensation;
    vPosition = position;
    vec2 vCenter = vec2(pos2d) / pos2d.w;
    gl_Position = vec4(vCenter + position.x * majorAxis / viewport + position.y * minorAxis / viewport, 0.0, 1.0);
}`;

// |vPosition|^2 = sigma of gsplat (0.5 d^T Sigma^-1 d); quad half-width 2.36 covers alpha >= 1/255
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

// Pass K: one texel per four slots of the stacked pos target (texel (x, y) = slots y*OUT_W + 4x ..
// 4x+3, the same band rows), the 16-bit depth key of each — the z row of proj*view applied to
// the centre the compute pass wrote, as the worker measures depth, on the common range (dmin,
// dscale) — clamped into [0, 65535] by two comparisons (no isnan: a NaN centre, unreachable
// today, fails the first and keys to the back).  Slots past G in a band hold the zeros the
// compute pass wrote there and are never read.
const keyFragmentShaderSource = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform usampler2D u_pos;
uniform vec3 u_z;
uniform float u_dmin, u_dscale;
out uvec4 outKeys;
uint key(ivec2 t) {
    float q = (dot(u_z, uintBitsToFloat(texelFetch(u_pos, t, 0).xyz)) - u_dmin) * u_dscale;
    return q < 65535.0 ? (q > 0.0 ? uint(q) : 0u) : 65535u;    // a NaN fails the first test: the back
}
void main () {
    int x = 4 * int(gl_FragCoord.x), y = int(gl_FragCoord.y);
    outKeys = uvec4(key(ivec2(x, y)), key(ivec2(x + 1, y)), key(ivec2(x + 2, y)), key(ivec2(x + 3, y)));
}`;

// ?table_mode: the splat shaders with the table's depth test — a splat whose centre lies behind the
// table at this pixel is discarded (the table is drawn under the splats afterwards).  Injected only
// when the table is on, so every other page compiles the shaders above unchanged.
function withTableDepth(vs, fs) {
    const edit = (src, from, to) => {
        if (!src.includes(from)) throw new Error('table depth: splat shader has no ' + JSON.stringify(from));
        return src.replace(from, to);
    };
    vs = edit(vs, 'out vec2 vPosition;', 'out vec2 vPosition;\nflat out float vDepth;');
    vs = edit(vs, '    vec2 vCenter =', '    vDepth = 0.5 * pos2d.z / pos2d.w + 0.5;\n    vec2 vCenter =');
    fs = edit(fs, 'in vec2 vPosition;', 'in vec2 vPosition;\nflat in float vDepth;\nuniform highp sampler2D u_tableDepth;');
    fs = edit(fs, 'void main () {\n', 'void main () {\n    if (texelFetch(u_tableDepth, ivec2(gl_FragCoord.xy), 0).r < vDepth) discard;\n');
    return [vs, fs];
}

// ?table_mode: the table — flat-shaded triangles in world space; the depth pass fills the table's
// depth texture, the colour pass keeps only the nearest table fragment (that depth, same program)
// and is blended under the splats already accumulated
const tableVertexShaderSource = `#version 300 es
precision highp float;
invariant gl_Position;
uniform mat4 projection, view;
in vec3 a_pos;
in vec3 a_nrm;
in vec3 a_col;
out vec3 vNrm;
out vec3 vCol;
void main() {
    vNrm = a_nrm;
    vCol = a_col;
    gl_Position = projection * view * vec4(a_pos, 1.0);
}`;
const tableFragmentShaderSource = `#version 300 es
precision highp float;
uniform highp sampler2D u_tableDepth;
uniform bool u_colorPass;
uniform vec3 u_light;
in vec3 vNrm;
in vec3 vCol;
out vec4 fragColor;
void main() {
    if (u_colorPass && gl_FragCoord.z > texelFetch(u_tableDepth, ivec2(gl_FragCoord.xy), 0).r + 2e-7) discard;
    fragColor = vec4(vCol * (0.55 + 0.45 * max(dot(normalize(vNrm), u_light), 0.0)), 1.0);
}`;

// ?table_mode: a plain table in the formation's world — a top (the circular segment of radius rTop
// spanning `extent` radians about the far direction, 3 cm thick) on one pole with a round foot —
// as triangles of [position, normal, colour]; C = the table's axis at head height, `drop` = the
// top's depth below it and `floor` the foot's, all along the base camera's down axis; the pole
// stands under the top's centroid
function tableMesh(C, right, down, fwd, rTop, extent, drop, floor) {
    const out = [];
    const up = down.map((v) => -v);
    const at = (s, a, b) => [0, 1, 2].map((k) => C[k] + s * down[k] + a * right[k] + b * fwd[k]);
    const tri = (p, q, r, n, col) => { for (const v of [p, q, r]) out.push(...v, ...n, ...col); };
    // a convex outline ([a, b] along right / fwd) extruded from s0 down to s1: top, bottom, sides
    const slab = (outline, s0, s1, col) => {
        const ca = outline.reduce((s, p) => s + p[0], 0) / outline.length;
        const cb = outline.reduce((s, p) => s + p[1], 0) / outline.length;
        outline.forEach((p, i) => {
            const q = outline[(i + 1) % outline.length];
            tri(at(s0, ca, cb), at(s0, ...p), at(s0, ...q), up, col);
            tri(at(s1, ca, cb), at(s1, ...q), at(s1, ...p), down, col);
            let na = q[1] - p[1], nb = p[0] - q[0];
            if (na * (p[0] - ca) + nb * (p[1] - cb) < 0) { na = -na; nb = -nb; }
            const l = Math.hypot(na, nb), n = [0, 1, 2].map((k) => (na * right[k] + nb * fwd[k]) / l);
            tri(at(s0, ...p), at(s0, ...q), at(s1, ...q), n, col);
            tri(at(s0, ...p), at(s1, ...q), at(s1, ...p), n, col);
        });
        return [ca, cb];
    };
    const circle = (ca, cb, r, k) => Array.from({ length: k }, (_, i) => [ca + r * Math.cos(2 * Math.PI * i / k), cb + r * Math.sin(2 * Math.PI * i / k)]);
    const full = extent >= 2 * Math.PI - 1e-6, K = 72;
    const top = Array.from({ length: full ? K : K + 1 }, (_, i) => {
        const th = -extent / 2 + extent * i / K;
        return [rTop * Math.sin(th), rTop * Math.cos(th)];
    });
    const WOOD = [0.72, 0.54, 0.38], METAL = [0.33, 0.33, 0.36];
    const [ca, cb] = slab(top, drop, drop + 0.03, WOOD);
    slab(circle(ca, cb, 0.035, 20), drop + 0.03, floor - 0.02, METAL);
    slab(circle(ca, cb, 0.22, 36), floor - 0.02, floor, METAL);
    return new Float32Array(out);
}

const blitFragmentShaderSource = `#version 300 es
precision highp float;
uniform sampler2D u_accum;
out vec4 fragColor;
void main() { fragColor = texelFetch(u_accum, ivec2(gl_FragCoord.xy), 0); }`;

// gzipped wire bytes of one rung tree at one basis precision (what the first load streams)
function rungWireBytes(m, precision) {
    const gz = (k) => (m.sizes_bytes[k] ? (m.sizes_bytes[k].gz ?? m.sizes_bytes[k].raw) : 0);
    let basis = 0;
    for (const a of ATTRS) basis += gz(`basis_${a}_${precision}.bin`);
    if (precision === 'int8') basis += gz('int8_gscale.bin') + gz('int8_coef_scale.bin');
    return { basis, blockIndex: gz('shared/block_index.bin') };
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
    const antialiased = parseInt(params.get('aa') ?? '0') !== 0;
    // several persons: ?n=N (the first N identities) or ?ids=a,b,c; the formation knobs
    const nParam = Math.max(1, parseInt(params.get('n') ?? '1') || 1);
    const idsParam = params.has('ids') ? params.get('ids').split(',').map((s) => s.trim()).filter(Boolean) : null;
    const spacingParam = params.has('spacing') ? parseFloat(params.get('spacing')) : null;
    const dollyParam = params.has('dolly') ? parseFloat(params.get('dolly')) : null;
    const elevParam = params.has('elev') ? parseFloat(params.get('elev')) : null;
    const colsParam = params.has('cols') ? parseInt(params.get('cols')) : null;
    const tableMode = params.get('table_mode') === '1';
    const tableArc = Math.min(360, Math.max(10, parseFloat(params.get('table_arc')) || 180));
    const tableFace = params.get('table_face') === 'camera' ? 'camera' : 'center';
    const tableMeshOn = tableMode && params.get('table_mesh') !== '0';
    // the table stands on a floor 1.22 m below the heads' centres; its height above that floor
    // (default 0.96 m) and a scale on the top's radius (default 1.1) — Ramazan's tuning of the first draft
    // (0.77 m, 1.0): "25% higher, radius 10% bigger"
    const TABLE_FLOOR = 1.22;
    const tableHeight = params.has('table_h') ? parseFloat(params.get('table_h')) : 0.9625;
    const tableRScale = params.has('table_r') ? parseFloat(params.get('table_r')) : 1.1;
    const tableDrop = TABLE_FLOOR - tableHeight;
    // one person: its tracked eval camera (the page as it was); several: the orbit about the
    // formation, starting from the fitted camera (the DynaAvatar demo's default)
    const severalAsked = (idsParam && idsParam.length > 1) || (!idsParam && nParam > 1);
    const camMode = ['free', 'tracked'].includes(params.get('cam')) ? params.get('cam') : severalAsked ? 'free' : 'tracked';
    let sortMode = ['exact', 'neutral', 'readback', 'deformed'].includes(params.get('sort')) ? params.get('sort') : DEFAULT_SORT;
    const exact = sortMode === 'exact';     // the key pass; the other modes run the worker
    const fit = parseInt(params.get('fit') ?? '0') !== 0;
    const fixedFrameParam = params.has('frame') ? parseInt(params.get('frame')) : null;
    const deform = parseInt(params.get('neutral') ?? '0') === 0;
    const nrefMode = params.get('nref') === 'fp32' ? 'fp32' : 'mlp';
    const fbBitsParam = params.has('fb') ? parseInt(params.get('fb')) : 16;   // accumulation buffer: 8 (canvas) / 16 / 32 bit float
    const DATA = (params.get('data') || DEFAULT_DATA).replace(/\/+$/, '');
    const isMobile = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);
    // the device's own ratio everywhere (a phone at 3x rendered at 1x reads as blur); ?dpr=1 to trade it for fill rate
    const dpr = fit ? 1 : params.has('dpr') ? parseFloat(params.get('dpr')) : Math.max(devicePixelRatio || 1, 1);
    // the splat VS works in CSS pixels (focal and viewport are CSS), the rasteriser adds 0.3 device
    // px^2 (gsplat's eps2d on the 512² render): 0.3 / dpr^2 CSS px^2, exactly 0.3 at dpr 1 (fit)
    const eps2d = 0.3 / (dpr * dpr);
    const syncTiming = parseInt(params.get('sync') ?? '0') !== 0;   // gl.finish() after each stage → profiler shows GPU time
    const logEnabled = parseInt(params.get('log') ?? '0') !== 0;     // POST diagnostics to serve.py /log
    // ?sort=exact pipelining (see frameExact): key requests that may fly at once, each with its
    // own geometry slot (0 = the blocking loop: one request, nothing drawn while it flies); whether
    // a display frame with nothing new draws again (auto: while the GPU keeps up); GPU time per
    // bucket through EXT_disjoint_timer_query_webgl2 where the browser has it; ?burn=k repeats the
    // compute pass k more times per update — a GPU load that stands in for a phone on a desktop
    const inflight = Math.max(0, Math.min(3, parseInt(params.get('inflight') ?? '2') || 0));
    const redraw = ['auto', 'always', 'change'].includes(params.get('redraw')) ? params.get('redraw') : 'change';
    const gpuTiming = parseInt(params.get('gpu') ?? '0') !== 0;
    const burn = Math.max(0, Math.min(1000, parseInt(params.get('burn') ?? '0') || 0));
    // ?drawburn=k: the splat draw k extra times per frame — the render-pass timer a phone without a
    // timer query lacks: (draw time at k − at 0) / k, read off the draws/s in the frames records
    const drawBurn = Math.max(0, Math.min(100, parseInt(params.get('drawburn') ?? '0') || 0));
    // ?mlpburn=k: the three MLP passes repeated k extra times per update (the same input) — the
    // regressor's own differential timer on a phone
    const mlpBurn = Math.max(0, Math.min(100, parseInt(params.get('mlpburn') ?? '0') || 0));
    // The compute cuts (README, the knob table).  Both on by default: mpack is exact (the GPU
    // coefficients bit-identical with it on and off), lp is exact at the default fp16 bases and
    // 0.001-0.002 mm mean on the centres at int8 / fp32 (measured on ANGLE-vulkan, which honours
    // mediump; Dyna's tolerance 0.001-0.003 mm); ?mpack=0 / ?lp=0 reach the old paths.  Dyna's
    // pack4 / sfix / vskip / pack3 / cubo have no Flex analogue or no gain here (no LBS; see the
    // README) and are logged as null.
    const lowp = parseInt(params.get('lp') ?? '1') !== 0 ? 1 : 0;   // mediump for the basis samplers
    const mpack = parseInt(params.get('mpack') ?? '1') !== 0;     // MLP activations four per texel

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
            try { localStorage.setItem('flex_last_log', JSON.stringify(this.entries)); } catch (_) {}
            if (logEnabled) fetch('log', { method: 'POST', body: JSON.stringify(e), keepalive: true }).catch(() => {});
        },
    };
    let previousLog = null;
    try {
        previousLog = JSON.parse(localStorage.getItem('flex_last_log') || 'null');
        localStorage.removeItem('flex_last_log');
    } catch (_) {}
    if (logEnabled && previousLog && previousLog.length && previousLog[previousLog.length - 1].stage !== 'unload') {
        const last = previousLog[previousLog.length - 1];
        diag.log('previous_session_died', { at: last.stage, detail: last, entries: previousLog.slice(-12) });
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
        if (deviceName) localStorage.setItem('flex_device_name', deviceName);
        else deviceName = localStorage.getItem('flex_device_name');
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
    // to the consumer, so a 300 MB basis never exists as one JS buffer (the iOS memory-pressure fix)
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

    // ── manifest (one rung tree), identity / sequence choice ──
    const manifest = await (await fetch(DATA + '/manifest.json')).json();
    if (manifest.format !== 'flexavatar_web_final' || manifest.version !== 2)
        throw new Error(`${DATA}/manifest.json is ${manifest.format} v${manifest.version}; this viewer reads flexavatar_web_final v2 (re-run export_model_for_web.py bases)`);
    const SHARED = `${DATA}/shared`;
    const seqIndex = await (await fetch(`${SHARED}/sequences/index.json`)).json();
    const sequences = Array.isArray(seqIndex) ? seqIndex : seqIndex.sequences;
    const rungKey = manifest.rung.key;
    const precision = manifest.precisions.includes(params.get('basis')) ? params.get('basis') : manifest.default_precision;
    // the persons: ?ids=a,b,c names them, ?n=N takes the first N of the manifest, else the
    // single-person form (?id=, ?seq=).  Each person drives its own clip; ?seq only applies to one.
    const MAX_PERSONS = 31;                  // the dirty-person masks are 32-bit
    let takes;
    if (idsParam) takes = idsParam.filter((t, i) => idsParam.indexOf(t) === i).slice(0, MAX_PERSONS);
    else if (nParam > 1) takes = manifest.identities.slice(0, Math.min(nParam, MAX_PERSONS));
    else takes = [params.get('id') || manifest.identities[0]];
    if (!takes.length || !takes[0]) throw new Error(`${DATA}/manifest.json lists no identities: run the identities stage for this rung, or pass ?id=<clip>`);
    for (const t of takes) if (!manifest.identities.includes(t)) {
        if (takes.length > 1) throw new Error(`identity ${t} is not in ${DATA}/manifest.json`);
        console.warn(`identity ${t} is not in ${DATA}/manifest.json; loading it anyway`);
    }
    if (!idsParam && nParam > takes.length) console.warn(`?n=${nParam}: only ${takes.length} identities are exported (at most ${MAX_PERSONS} at once)`);
    const NP = takes.length, multi = NP > 1;
    const identity = takes[0];
    // a person drives its own clip, else the tree's default for it (an Ava256 subject: a VFHQ-Test clip)
    const defaultSeqs = manifest.default_sequences || {};
    const seqOf = (take) => (sequences.includes(take) ? take
        : sequences.includes(defaultSeqs[take]) ? defaultSeqs[take] : sequences[0]);
    const sequence = !multi && params.get('seq') ? params.get('seq') : seqOf(identity);
    const G = manifest.num_gaussians;
    if (G > OUT_W * OUT_W) throw new Error(`${G} Gaussians exceed the ${OUT_W}-wide compute target`);
    const K_TOTAL = manifest.total_coefficients;
    const COEF_H = Math.ceil(K_TOTAL / COEF_W);
    const NB = manifest.blocks.n_blocks;
    const posInfo = manifest.groups.positions;
    if (sortMode === 'deformed' && posInfo.n_texels * 12 > DEFORMED_SORT_MAX_BYTES) {
        diag.log('sort_fallback', { from: 'deformed', to: 'neutral', positionsFp32MB: +(posInfo.n_texels * 12 / 1e6).toFixed(0) });
        sortMode = 'neutral';
    }
    if (sortMode === 'deformed' && multi) {   // the worker's own deformation holds one person's basis whole
        diag.log('sort_fallback', { from: 'deformed', to: 'neutral', persons: NP });
        sortMode = 'neutral';
    }
    // the stacked pos/cov targets: person p owns rows p*outTexH .., i.e. slots p*SLOTS .. p*SLOTS+G-1
    const outTexH = Math.ceil(G / OUT_W), SLOTS = outTexH * OUT_W;

    const fill = (sel, items, current, key) => {
        sel.innerHTML = '';
        for (const it of items) {
            const o = document.createElement('option');
            o.value = it.value ?? it; o.textContent = it.label ?? String(it).replace(/^Clip\+/, '');
            if (o.value === current) o.selected = true;
            sel.appendChild(o);
        }
        sel.onchange = () => { const p = new URLSearchParams(location.search); p.set(key, sel.value); location.search = p.toString(); };
    };
    fill(document.getElementById('id-select'), manifest.identities, identity, 'id');
    document.getElementById('id-select').onchange = () => {      // a one-name ?ids= must not outrank the pick
        const p = new URLSearchParams(location.search);
        p.set('id', document.getElementById('id-select').value); p.delete('ids');
        location.search = p.toString();
    };
    fill(document.getElementById('seq-select'), sequences, sequence, 'seq');
    fill(document.getElementById('basis-select'), manifest.precisions, precision, 'basis');
    {
        // persons: 1 .. every exported identity (at most MAX_PERSONS); picking a count drops
        // ?id/?ids/?seq so the first N drive themselves
        const sel = document.getElementById('persons-select');
        fill(sel, manifest.identities.slice(0, MAX_PERSONS).map((_, i) => String(i + 1)), String(NP), 'n');
        sel.onchange = () => {
            const p = new URLSearchParams(location.search);
            p.set('n', sel.value); p.delete('id'); p.delete('ids'); p.delete('seq');
            location.search = p.toString();
        };
        // with several persons each drives its own clip, so the id / seq menus go
        for (const id of ['id-ctl', 'seq-ctl']) document.getElementById(id).style.display = multi ? 'none' : '';
    }
    {
        // takes: a checklist of every exported identity; apply reloads with ?ids= in manifest order
        // (one name = the single-person viewer of that clip)
        const list = document.getElementById('takes-list');
        for (const t of manifest.identities) {
            const l = document.createElement('label'), c = document.createElement('input');
            c.type = 'checkbox'; c.value = t; c.checked = takes.includes(t);
            l.appendChild(c); l.appendChild(document.createTextNode(' ' + t.replace(/^Clip\+/, '')));
            list.appendChild(l);
        }
        document.getElementById('takes-apply').onclick = () => {
            const picked = Array.from(list.querySelectorAll('input:checked')).map((c) => c.value);
            if (!picked.length) return;
            const p = new URLSearchParams(location.search);
            p.set('ids', picked.join(',')); p.delete('n'); p.delete('id'); p.delete('seq');
            location.search = p.toString();
        };
    }
    const setParam = (k, v) => { const p = new URLSearchParams(location.search); p.set(k, v); location.search = p.toString(); };
    document.getElementById('cam-btn').onclick = () => setParam('cam', camMode === 'tracked' ? 'free' : 'tracked');
    document.getElementById('aa-btn').onclick = () => setParam('aa', antialiased ? '0' : '1');
    {
        // the two trees hold different identities: switching drops the tree and the person picks (not ?n)
        const modeBtn = document.getElementById('mode-btn');
        const is3d = manifest.mode === '3d';
        modeBtn.textContent = is3d ? 'token 3d' : 'token 2d';
        modeBtn.onclick = () => {
            const p = new URLSearchParams(location.search);
            p.set('mode', is3d ? '2d' : '3d');
            for (const k of ['data', 'id', 'ids', 'seq']) p.delete(k);
            location.search = p.toString();
        };
    }
    document.getElementById('mlp-btn').onclick = () => setParam('mlp', mlpMode === 'gpu' ? 'cpu' : 'gpu');
    {
        const cycle = ['exact', 'neutral', 'readback', 'deformed'];
        const sortBtn = document.getElementById('sort-btn');
        sortBtn.textContent = 'sort ' + sortMode;
        sortBtn.onclick = () => setParam('sort', cycle[(cycle.indexOf(sortMode) + 1) % cycle.length]);
    }
    // the rung selector: sibling trees data_m<key> of this one, probed through their manifests
    {
        const ladder = manifest.ladder || LADDER;
        const suffix = manifest.mode === '3d' ? '_3d' : '';
        const sib = (k) => (/m\d+(_3d)?$/.test(DATA) ? DATA.replace(/m\d+(_3d)?$/, 'm' + k + suffix) : `data_m${k}${suffix}`);
        const found = await Promise.all(ladder.map(async (k) => {
            if (k === rungKey) return { value: DATA, m: manifest };
            try {
                const r = await fetch(sib(k) + '/manifest.json');
                return r.ok ? { value: sib(k), m: await r.json() } : null;
            } catch (_) { return null; }
        }));
        const items = found.filter(Boolean).map(({ value, m }) => {
            const w = rungWireBytes(m, precision);
            const ms = m.rung.cpu_ms_maksat ? ` · ${m.rung.cpu_ms_maksat.toFixed(1)} ms cpu` : '';
            return { value, label: `m${m.rung.key} · ${m.total_coefficients} coeffs · ${(w.basis / 1e6).toFixed(0)} MB ${precision}${ms}` };
        });
        fill(document.getElementById('data-select'), items, DATA, 'data');
    }

    // ── GL setup ──
    const gl = canvas.getContext('webgl2', { antialias: false, depth: false, preserveDrawingBuffer: fit });
    if (!gl) throw new Error('WebGL2 not available');
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    if (outTexH * NP > maxTex) throw new Error(`the ${OUT_W}-wide compute target needs ${outTexH * NP} rows for ${NP} persons, device MAX_TEXTURE_SIZE is ${maxTex}`);
    const maxVp = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
    if (outTexH * NP > maxVp[1]) throw new Error(`the key pass viewport needs ${outTexH * NP} rows, device MAX_VIEWPORT_DIMS is ${maxVp[0]}x${maxVp[1]}`);
    const maxUnits = gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS);
    const maxUBO = gl.getParameter(gl.MAX_UNIFORM_BLOCK_SIZE);
    {
        const dbg = gl.getExtension('WEBGL_debug_renderer_info');
        device.gpu = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
        device.gpuVendor = dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR);
        device.label = [device.label, shortGpu(device.gpu)].filter(Boolean).join(' · ');
        diag.log('device', device);
        diag.log('gl', {
            renderer: device.gpu, maxTex, maxUnits, maxUniformBlockSize: maxUBO,
            maxFragBlocks: gl.getParameter(gl.MAX_FRAGMENT_UNIFORM_BLOCKS),
            halfFloatFB: !!gl.getExtension('EXT_color_buffer_half_float'),
            floatFB: !!gl.getExtension('EXT_color_buffer_float'),
            gpuTimer: !!gl.getExtension('EXT_disjoint_timer_query_webgl2'),
            precision, data: DATA, rung: rungKey, mlp: mlpMode, sort: sortMode, ranks: manifest.attribute_ranks,
            persons: NP, inflight, redraw, burn, drawBurn, mlpBurn, lowp, mpack,
        });
    }
    if (maxUnits < 9) throw new Error(`the compute pass needs 9 texture units, device has ${maxUnits}`);
    if (maxTex < Math.max(WEIGHT_W, manifest.basis_tex_width))
        throw new Error(`the export is packed ${manifest.basis_tex_width} texels wide, device MAX_TEXTURE_SIZE is ${maxTex}`);
    const NB4 = Math.ceil(NB / 4) * 4;
    if ((ATTRS.length * NB + NB4 / 4) * 16 > maxUBO) throw new Error(`the Blocks uniform block exceeds MAX_UNIFORM_BLOCK_SIZE ${maxUBO}`);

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
        fp32: { 1: [gl.R32F, gl.RED], 3: [gl.RGB32F, gl.RGB], 4: [gl.RGBA32F, gl.RGBA] },
        fp16: { 1: [gl.R16F, gl.RED], 3: [gl.RGB16F, gl.RGB], 4: [gl.RGBA16F, gl.RGBA] },
        int8: { 1: [gl.R8_SNORM, gl.RED], 3: [gl.RGB8_SNORM, gl.RGB], 4: [gl.RGBA8_SNORM, gl.RGBA] },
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

    // ── shared partition: block id per exported Gaussian ──
    const blockBuf = await fetchGz(`${DATA}/${manifest.blocks.index_file}`, 'block index');
    let hdr = blobHeader(blockBuf);
    if (hdr[0] !== G) throw new Error('block_index.bin Gaussian count mismatch');
    if (hdr[1] !== 1) throw new Error(`block_index.bin has ${hdr[1]} channels, the shader reads R16UI`);
    const blockTexture = uploadBlob(blockBuf, gl.R16UI, gl.RED_INTEGER, gl.UNSIGNED_SHORT, hdr[2], hdr[3], Uint16Array);

    let gscaleTexture = dummyTexture, coefScale = null, gscalePositions = null;
    if (precision === 'int8') {
        const gsBuf = await fetchGz(`${DATA}/${manifest.int8.gscale_file}`, 'int8 scales');
        hdr = blobHeader(gsBuf);
        if (hdr[0] !== G || hdr[1] !== manifest.int8.gscale_groups.length) throw new Error('int8_gscale.bin header mismatch');
        gscaleTexture = uploadBlob(gsBuf, gl.R16F, gl.RED, gl.HALF_FLOAT, hdr[2], hdr[3], Uint16Array);
        gscalePositions = FlexInfer.halfArrayToFloat(new Uint16Array(gsBuf, 16 + 2 * G * manifest.int8.gscale_groups.indexOf('positions'), G));
        coefScale = FlexInfer.readFloatBlob(await fetchGz(`${DATA}/${manifest.int8.coef_scale_file}`, 'int8 coefficient fold'));
        if (coefScale.length !== K_TOTAL) throw new Error('int8_coef_scale.bin does not cover total_coefficients');
    }

    // ── the five bases, streamed into their textures in 64-row bands (the positions bytes are also
    // kept whole for the worker in `deformed` sort mode) ──
    const basisTextures = {};
    let positionsRaw = null;
    const BAND_ROWS = 64;
    for (const attr of ATTRS) {
        const info = manifest.groups[attr];
        const ch = info.channels, bpc = BYTES[precision];
        const [internal, format] = FORMATS[precision][ch];
        const type = TYPES[precision];
        const W = info.tex_width, H = info.tex_height, rowBytes = W * ch * bpc;
        if (W > maxTex || H > maxTex) throw new Error(`basis_${attr} texture ${W}x${H} exceeds MAX_TEXTURE_SIZE ${maxTex}`);
        const tex = makeTexture(internal, format, type, W, H, null);
        const band = new Uint8Array(rowBytes * BAND_ROWS);
        const view = new VIEWS[precision](band.buffer);
        let bandFill = 0, row = 0, headerSeen = 0, bands = 0;
        const header = new Uint8Array(16);
        const keepWhole = attr === 'positions' && sortMode === 'deformed' ? [] : null;
        const flush = (rows) => {
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, row, W, rows, format, type, view, 0);
            row += rows; bandFill = 0;
            if (++bands % 16 === 0) gl.finish();   // bound the GPU staging queue on a fast link
        };
        await fetchGzStream(`${DATA}/basis_${attr}_${precision}.bin`, `basis ${attr} (${precision})`, (chunk) => {
            if (keepWhole) keepWhole.push(chunk.slice());
            let off = 0;
            if (headerSeen < 16) {
                const take = Math.min(16 - headerSeen, chunk.length);
                header.set(chunk.subarray(0, take), headerSeen); headerSeen += take; off = take;
                if (headerSeen === 16) {
                    const h = new Uint32Array(header.buffer);
                    if (h[0] !== info.n_texels || h[1] !== ch || h[2] !== W || h[3] !== H)
                        throw new Error(`basis_${attr}_${precision}: header/manifest mismatch`);
                }
            }
            while (off < chunk.length) {
                const take = Math.min(band.length - bandFill, chunk.length - off);
                band.set(chunk.subarray(off, off + take), bandFill);
                bandFill += take; off += take;
                if (bandFill === band.length) flush(BAND_ROWS);
            }
        });
        if (bandFill % rowBytes !== 0) throw new Error(`basis_${attr}: truncated payload`);
        if (bandFill) flush(bandFill / rowBytes);
        if (row !== H) throw new Error(`basis_${attr}: ${row} rows uploaded, expected ${H}`);
        basisTextures[attr] = tex;
        if (keepWhole) {
            const total = keepWhole.reduce((s, c) => s + c.length, 0);
            const whole = new Uint8Array(total);
            let o = 0;
            for (const c of keepWhole) { whole.set(c, o); o += c.length; }
            positionsRaw = whole.buffer;
        }
        diag.log('basis', { attr, mb: +(downloadedBytes / 1e6).toFixed(1) });
    }
    const sharedBytes = downloadedBytes;

    // ── the persons: DC-corrected neutral bed (exported order), the per-identity MLP, the
    // embedding, the driving clip (tracked codes + eval cameras), the sort worker — one set each ──
    const workerURL = exact ? null : URL.createObjectURL(new Blob(['(', createWorker.toString(), ')(self)'], { type: 'application/javascript' }));
    const layers = manifest.mlp.layers;
    const persons = [];
    let identityBytes = 0;
    for (let p = 0; p < NP; p++) {
        const take = takes[p], IDENT = `${DATA}/${encodeURIComponent(take)}`;
        const who = multi ? `person ${p + 1}/${NP} ` : '';
        const bytes0 = downloadedBytes;
        const baseBuf = await fetchGz(`${IDENT}/base_attributes.bin`, who + 'neutral bed');
        hdr = blobHeader(baseBuf);
        if (hdr[0] !== G) throw new Error(`${take}: base_attributes.bin Gaussian count mismatch`);
        const baseTexW = hdr[1], baseTexH = hdr[2];
        if (baseTexW !== manifest.base_tex_width) throw new Error(`${take}: base_attributes.bin width differs from the manifest`);
        const baseData = new Float32Array(baseBuf, 16, baseTexW * baseTexH * 4);
        const baseTexture = makeTexture(gl.RGBA32F, gl.RGBA, gl.FLOAT, baseTexW, baseTexH, baseData);
        const basePos = new Float32Array(G * 3);
        const centroid = [0, 0, 0];
        for (let g = 0; g < G; g++) {
            basePos[3 * g] = baseData[16 * g]; basePos[3 * g + 1] = baseData[16 * g + 1]; basePos[3 * g + 2] = baseData[16 * g + 2];
            centroid[0] += basePos[3 * g]; centroid[1] += basePos[3 * g + 1]; centroid[2] += basePos[3 * g + 2];
        }
        centroid[0] /= G; centroid[1] /= G; centroid[2] /= G;
        let rmax = 0;                      // the bed's radius about its centroid (the sort key range's scale)
        for (let g = 0; g < G; g++) {
            const r = Math.hypot(basePos[3 * g] - centroid[0], basePos[3 * g + 1] - centroid[1], basePos[3 * g + 2] - centroid[2]);
            if (r > rmax) rmax = r;
        }

        const mlp = FlexInfer.parseMlp(await fetchGz(`${IDENT}/mlp_fp16.bin`, who + 'identity MLP'));
        const identityJson = await (await fetch(`${IDENT}/identity.json`)).json();
        downloadedBytes += JSON.stringify(identityJson).length;
        if (mlp.layers.length !== 3 || mlp.layers[0].inDim !== FlexInfer.IN_DIM || mlp.layers[2].outDim !== K_TOTAL)
            throw new Error(`${take}: mlp_fp16.bin is not the ${layers.join('→')} MLP of the manifest`);
        let storedNeutral = null;
        if (nrefMode === 'fp32') storedNeutral = FlexInfer.readFloatBlob(await fetchGz(`${IDENT}/${identityJson.neutral_raw_file}`, who + 'neutral anchor'));

        // the driving clip: this person's own (?seq applies to the single-person form)
        const seqName = p === 0 ? sequence : seqOf(take);
        const seqJson = await (await fetch(`${SHARED}/sequences/${encodeURIComponent(seqName)}.json`)).json();
        const inputFrameIndex = Math.max(0, seqJson.frames.findIndex((f) => f.t === seqJson.input_frame));

        // the legacy sort worker (none under ?sort=exact); several persons: keys on the common range
        let worker = null;
        if (!exact) {
            worker = new Worker(workerURL);
            const init = { init: true, G, mode: sortMode, keys: multi, basePos: basePos.buffer.slice(0) };
            const xfer = [];
            if (sortMode === 'deformed') {
                Object.assign(init, {
                    starts: manifest.blocks.starts, counts: manifest.blocks.counts, widths: posInfo.widths,
                    coefOff: posInfo.coef_off, texelOff: posInfo.texel_off, nTexels: posInfo.n_texels, precision,
                    basisRaw: positionsRaw, gscale: gscalePositions ? gscalePositions.buffer : null,
                });
                xfer.push(positionsRaw);
            }
            worker.postMessage(init, xfer);
            positionsRaw = null;
        }

        identityBytes += downloadedBytes - bytes0;
        diag.log('identity', { identity: take, person: p, sequence: seqName, mb: +((downloadedBytes - bytes0) / 1e6).toFixed(2) });
        persons.push({
            // What the sort needs of a person — its index p (its slots are p*SLOTS .. p*SLOTS+G-1 of
            // the stacked targets), the centre and radius of its key range (keyRange), its keys and
            // order — and what the passes need: its bed, its MLP, its clip
            p, take, baseTexture, centroid, rmax, mlp, identityJson, storedNeutral,
            seqName, seqJson, frames: seqJson.frames, nFrames: seqJson.frames.length, inputFrameIndex, worker,
            order: null, keys: multi || exact ? new Uint16Array(G) : null, keysEpoch: -1, sortAccum: 0,
            // the head's path under the pose alone (several persons; its mid-range point is where
            // the formation puts the person, `wander` how far it gets from there), the formation
            // slot (world), the offset that puts the person there, the head pose of the frame
            // posed last (u_head), and the phase into its clip in seconds: ~1.7 s apart in whole
            // driving frames, the odd persons another half a driving frame so the even and the odd
            // persons move on alternate display frames (1.7 s alone is 42.5 frames of a 25 fps
            // clip: the half frame must not be left to it)
            headMid: centroid.slice(), wander: 0, slot: centroid.slice(), offset: [0, 0, 0], head: null,
            yaw: 0, place: null,       // ?table_mode: the turn about its head (radians) and T(slot) R(yaw) T(-headMid)
            phase: multi ? (Math.round(p * 1.7 * seqJson.fps) + (p % 2) * 0.5) / seqJson.fps : 0,
            t: -1, lastFrameIdx: -1, pending: -1, changed: false, capturePending: null, coefCpu: null,
        });
    }
    const P0 = persons[0];
    const seqJson = P0.seqJson, frames = P0.frames, nFrames = P0.nFrames;
    const imgW = seqJson.width, imgH = seqJson.height;
    // The base camera: person 0's input-frame eval camera.  One person is drawn with its tracked
    // camera (its head pose); several share one camera, so each person's Gaussians carry their own
    // head pose instead — M_p(t) = T(offset_p) * c2w_base * w2c_p(t), which shows the head to the
    // base camera exactly as its own tracked camera sees it at frame t, shifted into its slot.
    const baseView = viewFromW2C(frames[P0.inputFrameIndex].w2c);
    const c2wBase = invert4(baseView);
    const headPose = (P, t) => multiply4(c2wBase, viewFromW2C(P.frames[t].w2c));   // without the offset
    if (multi) {
        for (const P of persons) {
            const cs = P.frames.map((_, t) => {
                const M = headPose(P, t), c = P.centroid;
                return [0, 1, 2].map((k) => M[k] * c[0] + M[4 + k] * c[1] + M[8 + k] * c[2] + M[12 + k]);
            });
            P.headMid = [0, 1, 2].map((k) => (Math.min(...cs.map((c) => c[k])) + Math.max(...cs.map((c) => c[k]))) / 2);
            P.wander = Math.max(...cs.map((c) => Math.hypot(c[0] - P.headMid[0], c[1] - P.headMid[1], c[2] - P.headMid[2])));
        }
    }

    // ── programs ──
    const computeProgram = link(quadVS, compile(gl.FRAGMENT_SHADER, computeFragmentShaderSource(manifest, precision, { lowp, head: multi }), 'computeFS'), [[0, 'a_pos']], 'compute');
    const tableOn = multi && tableMeshOn;
    const [splatVS, splatFS] = tableOn ? withTableDepth(splatVertexShaderSource, splatFragmentShaderSource)
                                       : [splatVertexShaderSource, splatFragmentShaderSource];
    const splatProgram = link(compile(gl.VERTEX_SHADER, splatVS, 'splatVS'),
                              compile(gl.FRAGMENT_SHADER, splatFS, 'splatFS'), [[0, 'position'], [1, 'index']], 'splat');
    const tableProgram = tableOn ? link(compile(gl.VERTEX_SHADER, tableVertexShaderSource, 'tableVS'),
                                        compile(gl.FRAGMENT_SHADER, tableFragmentShaderSource, 'tableFS'),
                                        [[0, 'a_pos'], [1, 'a_nrm'], [2, 'a_col']], 'table') : null;
    const blitProgram = link(quadVS, compile(gl.FRAGMENT_SHADER, blitFragmentShaderSource, 'blitFS'), [[0, 'a_pos']], 'blit');
    // The MLP as three passes: P0 392→512 GELU, P1 512→512 GELU, P2 512→K flat (+ the coefficient
    // rule), once for every person.  The Flex MLP is per identity, so every layer's weight texture
    // holds the persons' weights one after another along y (person p from row p * wRows), the
    // hidden biases are an [outDim, N] texture (texel (o, p)) and the flat bias is stacked like the
    // coefficient target.  With several persons every pass carries the dirty-person mask: the
    // rows of a person whose driving frame did not move are discarded (so kept), and a pass costs
    // only the persons that moved this display frame.  With one person the shader is the single-
    // person one.
    const mlpProgram = (name, opts) => link(quadVS, compile(gl.FRAGMENT_SHADER, mlpFragmentShaderSource({ ...opts, masked: multi, packed: mpack }), name), [[0, 'a_pos']], name);
    const IN_PAD = FlexInfer.IN_PAD;
    const inPads = [IN_PAD, P0.mlp.layers[1].inDim, P0.mlp.layers[2].inDim];
    const weightRows = (l) => Math.ceil(P0.mlp.layers[l].outDim * inPads[l] / 4 / WEIGHT_W);
    for (const P of persons) P.mlp.layers.forEach((L, l) => {
        if (L.inDim !== P0.mlp.layers[l].inDim || L.outDim !== P0.mlp.layers[l].outDim) throw new Error(`${P.take}: ${L.name} is ${L.inDim}→${L.outDim}, ${P0.take}'s is ${P0.mlp.layers[l].inDim}→${P0.mlp.layers[l].outDim}`);
    });
    function weightTexture(l) {
        const rows = weightRows(l);
        if (rows * NP > maxTex) throw new Error(`${P0.mlp.layers[l].name}: ${rows * NP} weight rows for ${NP} persons exceed MAX_TEXTURE_SIZE ${maxTex}`);
        const tex = makeTexture(gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, WEIGHT_W, rows * NP, null);
        const data = new Uint16Array(rows * WEIGHT_W * 4);
        for (const P of persons) {
            const L = P.mlp.layers[l];
            data.fill(0);
            data.set(FlexInfer.padColumns(L.w16, L.outDim, L.inDim, inPads[l]));
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, P.p * rows, WEIGHT_W, rows, gl.RGBA, gl.HALF_FLOAT, data);
        }
        return tex;
    }
    function biasTexture(l, flat) {
        const w = flat ? COEF_W : P0.mlp.layers[l].outDim, h = flat ? COEF_H : 1;
        const data = new Uint16Array(w * h * NP);
        for (const P of persons) data.set(P.mlp.layers[l].b16, P.p * w * h);
        return makeTexture(gl.R16F, gl.RED, gl.HALF_FLOAT, w, h * NP, data);
    }
    const [L0, L1, L2] = P0.mlp.layers;
    if (mpack && (IN_PAD % 4 || L0.outDim % 4 || L1.outDim % 4)) throw new Error('mpack: the MLP widths are not multiples of 4');
    // `out` is the target size with the persons stacked along y
    const passes = mlpMode === 'gpu' ? [
        { name: 'net.0', prog: mlpProgram('P0', { nIn: IN_PAD, gelu: true, wRows: weightRows(0) }), tex: { w: weightTexture(0), b: biasTexture(0, false) }, out: [L0.outDim, NP] },
        { name: 'net.2', prog: mlpProgram('P1', { nIn: L1.inDim, gelu: true, wRows: weightRows(1) }), tex: { w: weightTexture(1), b: biasTexture(1, false) }, out: [L1.outDim, NP] },
        { name: 'net.4', prog: mlpProgram('P2', { nIn: L2.inDim, gelu: false, flat: true, nOut: K_TOTAL, rpp: COEF_H, wRows: weightRows(2) }), tex: { w: weightTexture(2), b: biasTexture(2, true) }, out: [COEF_W, COEF_H * NP], flat: true },
    ] : [];

    const COMPUTE_SAMPLERS = ['u_base', 'u_bpos', 'u_bscl', 'u_brot', 'u_bopa', 'u_bcol', 'u_gscale', 'u_coef', 'u_block'];
    gl.useProgram(computeProgram);
    COMPUTE_SAMPLERS.forEach((n, i) => gl.uniform1i(U(computeProgram, n), i));
    gl.uniform1i(U(computeProgram, 'u_int8'), precision === 'int8' ? 1 : 0);
    gl.uniform1i(U(computeProgram, 'u_deform'), deform ? 1 : 0);
    const u_coefRow = U(computeProgram, 'u_coefRow'), u_outRow = U(computeProgram, 'u_outRow'), u_head = U(computeProgram, 'u_head');
    gl.uniformBlockBinding(computeProgram, gl.getUniformBlockIndex(computeProgram, 'Blocks'), 0);
    {
        // Blocks: per (attribute, block) ivec4 (texel_off, width, coef_off, n_b), then the block starts
        const blk = new Int32Array(ATTRS.length * NB * 4 + NB4);
        ATTRS.forEach((a, s) => {
            const info = manifest.groups[a];
            for (let b = 0; b < NB; b++) {
                const o = (s * NB + b) * 4;
                blk[o] = info.texel_off[b]; blk[o + 1] = info.widths[b];
                blk[o + 2] = info.coef_off[b]; blk[o + 3] = manifest.blocks.counts[b];
            }
        });
        for (let b = 0; b < NB; b++) blk[ATTRS.length * NB * 4 + b] = manifest.blocks.starts[b];
        const blocksUBO = gl.createBuffer();
        gl.bindBuffer(gl.UNIFORM_BUFFER, blocksUBO);
        gl.bufferData(gl.UNIFORM_BUFFER, blk, gl.STATIC_DRAW);
        gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, blocksUBO);
    }
    for (const p of passes) {
        gl.useProgram(p.prog);
        gl.uniform1i(U(p.prog, 'u_w'), 0);
        gl.uniform1i(U(p.prog, 'u_b'), 1);
        gl.uniform1i(U(p.prog, 'u_in'), 2);
        gl.uniform1i(U(p.prog, 'u_post'), 3);
        p.postLoc = U(p.prog, 'u_post_on');
        gl.uniform1i(p.postLoc, 0);
        p.u_pmask = multi ? U(p.prog, 'u_pmask') : null;
    }

    gl.useProgram(splatProgram);
    gl.uniform1i(U(splatProgram, 'u_pos_texture'), 0);
    gl.uniform1i(U(splatProgram, 'u_cov_texture'), 1);
    gl.uniform1i(U(splatProgram, 'u_antialiased'), antialiased ? 1 : 0);
    gl.uniform1f(U(splatProgram, 'u_eps2d'), eps2d);
    const u_projection = U(splatProgram, 'projection'), u_view = U(splatProgram, 'view');
    const u_focal = U(splatProgram, 'focal'), u_viewport = U(splatProgram, 'viewport');
    // the table's depth rides on texture unit 9 (past the compute pass's 0-8) in the splat and the table programs
    const TABLE_UNIT = 9;
    if (tableOn) {
        gl.uniform1i(U(splatProgram, 'u_tableDepth'), TABLE_UNIT);
        gl.useProgram(tableProgram);
        gl.uniform1i(U(tableProgram, 'u_tableDepth'), TABLE_UNIT);
    }
    gl.useProgram(blitProgram);
    gl.uniform1i(U(blitProgram, 'u_accum'), 0);

    // ── geometry: fullscreen quad (compute / MLP / blit) and the splat quad (±2.36 in the eigenframe, instanced over depth order) ──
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
    // every person's slots, exported order until the sorts arrive; refilled with bufferSubData
    const mergedOrder = new Uint32Array(NP * G);
    for (const P of persons) for (let i = 0; i < G; i++) mergedOrder[P.p * G + i] = P.p * SLOTS + i;
    gl.bufferData(gl.ARRAY_BUFFER, mergedOrder, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribIPointer(1, 1, gl.INT, 0, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);

    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE_MINUS_DST_ALPHA, gl.ONE, gl.ONE_MINUS_DST_ALPHA, gl.ONE);
    gl.blendEquationSeparate(gl.FUNC_ADD, gl.FUNC_ADD);

    // ?gpu=1: GPU time of one bucket at a time (the queries cannot nest), collected when the
    // results are in, a few display frames later; per window the mean per pass in the /log record
    const gpuExt = gpuTiming ? gl.getExtension('EXT_disjoint_timer_query_webgl2') : null;
    const gpuQ = { active: null, pending: [], sum: {}, n: {} };
    function gpuBegin(name) {
        if (!gpuExt || gpuQ.active) return;
        const q = gl.createQuery();
        gl.beginQuery(gpuExt.TIME_ELAPSED_EXT, q);
        gpuQ.active = { q, name };
    }
    function gpuEnd() {
        if (!gpuQ.active) return;
        gl.endQuery(gpuExt.TIME_ELAPSED_EXT);
        gpuQ.pending.push(gpuQ.active);
        gpuQ.active = null;
    }
    function gpuCollect() {
        if (!gpuExt) return;
        if (gl.getParameter(gpuExt.GPU_DISJOINT_EXT)) {   // a clock discontinuity: every query issued before it is void, available or not
            for (const { q } of gpuQ.pending) gl.deleteQuery(q);
            gpuQ.pending.length = 0;
            return;
        }
        while (gpuQ.pending.length && gl.getQueryParameter(gpuQ.pending[0].q, gl.QUERY_RESULT_AVAILABLE)) {
            const { q, name } = gpuQ.pending.shift();
            const ns = gl.getQueryParameter(q, gl.QUERY_RESULT);
            gl.deleteQuery(q);
            gpuQ.sum[name] = (gpuQ.sum[name] || 0) + ns / 1e6;
            gpuQ.n[name] = (gpuQ.n[name] || 0) + 1;
        }
    }
    function gpuWindow() {           // { pass: mean ms per pass } of the window, then reset
        const out = {};
        for (const k in gpuQ.sum) out[k] = +(gpuQ.sum[k] / gpuQ.n[k]).toFixed(3);
        gpuQ.sum = {}; gpuQ.n = {};
        return out;
    }

    // ── MLP targets and the coefficient texture (the last target; written directly in cpu mode) ──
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
    // ?mpack: the input and the hidden activations four per RGBA32UI texel (a quarter of the columns); the flat target stays R32UI
    const makeRGBA32UI = (w, h) => makeTexture(gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, w, h, null);
    const uW = mpack ? IN_PAD / 4 : IN_PAD;
    // u = [embedding, normalised code, 0] as float bits, row p = person p
    const uTexture = mpack ? makeRGBA32UI(uW, NP) : makeR32UI(uW, NP);
    for (const p of passes) {
        const packed = mpack && !p.flat;
        p.tw = packed ? p.out[0] / 4 : p.out[0];                      // the target's width in texels
        p.target = packed ? makeRGBA32UI(p.tw, p.out[1]) : makeR32UI(p.tw, p.out[1]);
        p.fbo = attach(p.target);
    }
    // the coefficients of person p in rows p*COEF_H ..
    const coefTexture = passes.length ? passes[passes.length - 1].target : makeR32UI(COEF_W, COEF_H * NP);
    const coefFBO = passes.length ? passes[passes.length - 1].fbo : attach(coefTexture);
    const uHost = new Float32Array(IN_PAD * NP);       // entry IN_DIM of every row stays the zero pad
    const coefHost = new Float32Array(COEF_W * COEF_H);
    const coefRead = new Uint32Array(COEF_W * COEF_H * 4);

    function mlpPass(p, inTex, mask) {
        gl.useProgram(p.prog);
        if (p.u_pmask) gl.uniform1i(p.u_pmask, mask);
        gl.bindFramebuffer(gl.FRAMEBUFFER, p.fbo);
        gl.viewport(0, 0, p.tw, p.out[1]);
        gl.disable(gl.BLEND);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, p.tex.w);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, p.tex.b);
        gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, inTex);
        gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, postTexture || dummyTexture);
        gl.bindVertexArray(vaoQuad);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.bindVertexArray(null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.enable(gl.BLEND);
    }
    // the three passes, every person's rows at once; bit p of `mask` = person p moved, and the
    // shaders write only those persons' rows
    function runMlp(mask) {
        gl.bindTexture(gl.TEXTURE_2D, uTexture);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, uW, NP, mpack ? gl.RGBA_INTEGER : gl.RED_INTEGER, gl.UNSIGNED_INT,
                         new Uint32Array(uHost.buffer));      // the same bytes: four per texel under mpack
        gpuBegin('mlp');
        for (let rep = 0; rep <= mlpBurn; rep++) {
            let tex = uTexture;
            for (const p of passes) { mlpPass(p, tex, mask); tex = p.target; }
        }
        gpuEnd();
    }
    function readCoefTexture(p = 0) {        // person p's coefficient rows
        gl.bindFramebuffer(gl.FRAMEBUFFER, coefFBO);
        gl.readBuffer(gl.COLOR_ATTACHMENT0);
        gl.readPixels(0, p * COEF_H, COEF_W, COEF_H, gl.RGBA_INTEGER, gl.UNSIGNED_INT, coefRead);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        const f = new Float32Array(coefRead.buffer), out = new Float32Array(K_TOTAL);
        for (let i = 0; i < K_TOTAL; i++) out[i] = f[4 * i];
        return out;
    }

    // the neutral anchors raw(u_neutral), one per person: the active MLP path at load (fp16-weight
    // consistent; the passes run once for everyone), or the stored fp32
    let postTexture = null;
    for (const P of persons)
        P.regressor = FlexInfer.makeRegressor(P.mlp, manifest, P.identityJson, P.storedNeutral || (mlpMode === 'gpu' ? new Float32Array(K_TOTAL) : null));
    if (mlpMode === 'gpu' && !persons.every((P) => P.storedNeutral)) {
        for (const P of persons) P.regressor.input(manifest.neutral_expression, uHost.subarray(P.p * IN_PAD, P.p * IN_PAD + FlexInfer.IN_DIM));
        runMlp((1 << NP) - 1);
        for (const P of persons) if (!P.storedNeutral) P.regressor.rawNeutral.set(readCoefTexture(P.p));
    }
    for (const P of persons) P.rawNeutral = P.regressor.rawNeutral;
    {
        // (rawNeutral, coefficient_scale * int8 fold) in one RG32F fetch, laid out like the coefficients, per person
        const post = new Float32Array(2 * COEF_W * COEF_H * NP);
        for (const P of persons) {
            const o = 2 * COEF_W * COEF_H * P.p;
            for (let i = 0; i < K_TOTAL; i++) { post[o + 2 * i] = P.rawNeutral[i]; post[o + 2 * i + 1] = manifest.coefficient_scale[i] * (coefScale ? coefScale[i] : 1.0); }
        }
        postTexture = makeTexture(gl.RG32F, gl.RG, gl.FLOAT, COEF_W, COEF_H * NP, post);
        for (const p of passes) { gl.useProgram(p.prog); gl.uniform1i(p.postLoc, 1); }
    }
    diag.log('mlp', { mode: mlpMode, nref: nrefMode === 'fp32' ? 'fp32' : mlpMode, layers, K: K_TOTAL, persons: NP });

    // ── compute pass targets: pairs (pos, cov).  ?sort=exact keeps a ring of them (`inflight` + 1
    // slots): a request's geometry stays readable for the draw while the next driving frame is
    // computed into another slot (see frameExact) ──
    const outputTexture = () => makeTexture(gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, OUT_W, outTexH * NP, null);
    const NBUF = exact && inflight > 0 ? inflight + 1 : 1;
    const slots = [];
    for (let b = 0; b < NBUF; b++) {
        const pos = outputTexture(), cov = outputTexture(), fbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, pos, 0);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, cov, 0);
        const fboStatus = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        if (fboStatus !== gl.FRAMEBUFFER_COMPLETE) throw new Error('MRT framebuffer incomplete: 0x' + fboStatus.toString(16));
        slots.push({ pos, cov, fbo });
    }
    const computeFBO = slots[0].fbo;      // the legacy modes' one target
    for (const P of persons) P.geomSlot = -1;  // the slot holding this person's newest geometry (none yet; `P.slot` is its place in the formation)
    const readback = sortMode === 'readback' ? new Uint32Array(OUT_W * outTexH * 4) : null;
    const readbackPos = sortMode === 'readback' ? new Float32Array(3 * G) : null;

    // ── the key pass target (?sort=exact): four keys per texel over every person's band, read
    // back into one slot-indexed buffer (keyBuf[p * SLOTS + g]) ──
    const KEY_W = OUT_W / 4;
    const keyProgram = exact ? link(quadVS, compile(gl.FRAGMENT_SHADER, keyFragmentShaderSource, 'keyFS'), [[0, 'a_pos']], 'key') : null;
    const keyTexture = exact ? makeTexture(gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, KEY_W, outTexH * NP, null) : null;
    const keyFBO = exact ? attach(keyTexture) : null;
    const keyBuf = exact ? new Uint32Array(SLOTS * NP) : null;
    // the keys come back through a pixel-pack buffer and a fence, one display frame or more later:
    // a synchronous readPixels costs 8-9 ms of GPU-process round trip per call in chrome, whatever
    // its size (measured on ANGLE-vulkan in the DynaAvatar viewer), the asynchronous route 0.1 ms.
    // One buffer per request that may fly.
    const NREQ = exact ? Math.max(1, inflight) : 0;
    const keyPBOs = [];
    let u_z = null, u_dmin = null, u_dscale = null;
    if (exact) {
        gl.useProgram(keyProgram);
        gl.uniform1i(U(keyProgram, 'u_pos'), 0);
        u_z = U(keyProgram, 'u_z'); u_dmin = U(keyProgram, 'u_dmin'); u_dscale = U(keyProgram, 'u_dscale');
        for (let i = 0; i < NREQ; i++) {
            const pbo = gl.createBuffer();
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
            gl.bufferData(gl.PIXEL_PACK_BUFFER, keyBuf.byteLength, gl.STREAM_READ);
            keyPBOs.push(pbo);
        }
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    }

    // Float accumulation target: the canvas is RGBA8, so every front-to-back blend would round the
    // running sum to 1/255 and tail contributions below ~0.002 vanish (a systematic darkening vs
    // gsplat's fp32 accumulation). Splats are rendered into a float texture and blitted afterwards.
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
    // ?table_mode: the table's depth target (canvas-sized, depth only) and its mesh (rebuilt with the formation)
    let tableDepthTex = null, tableDepthFBO = null, tableW = 0, tableH = 0, tableCount = 0, tableLight = [0, 0, 1];
    const tableVAO = tableOn ? gl.createVertexArray() : null, tableVBO = tableOn ? gl.createBuffer() : null;
    function ensureTableDepth(w, h) {
        if (tableW === w && tableH === h) return;
        if (tableDepthTex) { gl.deleteTexture(tableDepthTex); gl.deleteFramebuffer(tableDepthFBO); }
        tableDepthTex = makeTexture(gl.DEPTH_COMPONENT32F, gl.DEPTH_COMPONENT, gl.FLOAT, w, h, null);
        tableDepthFBO = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, tableDepthFBO);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, tableDepthTex, 0);
        gl.drawBuffers([gl.NONE]);
        const st = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        if (st !== gl.FRAMEBUFFER_COMPLETE) throw new Error('table depth framebuffer incomplete: 0x' + st.toString(16));
        tableW = w; tableH = h;
    }
    function setTableMesh(data) {
        gl.bindVertexArray(tableVAO);
        gl.bindBuffer(gl.ARRAY_BUFFER, tableVBO);
        gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
        for (let a = 0; a < 3; a++) { gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 3, gl.FLOAT, false, 36, 12 * a); }
        gl.bindVertexArray(null);
        tableCount = data.length / 9;
    }
    function drawTable(cam, colorPass) {
        gl.useProgram(tableProgram);
        gl.uniformMatrix4fv(U(tableProgram, 'projection'), false, cam.proj);
        gl.uniformMatrix4fv(U(tableProgram, 'view'), false, cam.view);
        gl.uniform1i(U(tableProgram, 'u_colorPass'), colorPass ? 1 : 0);
        gl.uniform3fv(U(tableProgram, 'u_light'), tableLight);
        gl.bindVertexArray(tableVAO);
        gl.drawArrays(gl.TRIANGLES, 0, tableCount);
        gl.bindVertexArray(null);
    }
    // the table's depth: the target's depth attachment, so unit 9 is emptied first (no feedback loop)
    function tableDepthPass(cam, w, h) {
        ensureTableDepth(w, h);
        gl.activeTexture(gl.TEXTURE0 + TABLE_UNIT); gl.bindTexture(gl.TEXTURE_2D, null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, tableDepthFBO);
        gl.viewport(0, 0, w, h);
        gl.disable(gl.BLEND);
        gl.enable(gl.DEPTH_TEST);
        gl.depthMask(true);
        gl.clearDepth(1);
        gl.clear(gl.DEPTH_BUFFER_BIT);
        drawTable(cam, false);
        gl.disable(gl.DEPTH_TEST);
        gl.enable(gl.BLEND);
        gl.activeTexture(gl.TEXTURE0 + TABLE_UNIT); gl.bindTexture(gl.TEXTURE_2D, tableDepthTex);
    }

    // ── camera ──
    // One person: the clip's tracked eval camera per driving frame with its 512² image letterboxed
    // into the canvas (the headless parity path, unchanged).  Several: person 0's input-frame
    // camera and focal length as the base, but the projection covers the whole canvas (a portrait
    // phone gets a tall field, not a letterboxed square), and the camera is static — pitched down
    // about the formation centre and pulled straight back until the formation fits (`formationView`,
    // what `tracked` shows then); the heads move with their own head pose instead.
    let viewMatrix, projectionMatrix, focal = [1, 1], viewportCss = [1, 1];
    let cssW = 1, cssH = 1;
    let scaleToCanvas = 1, offX = 0, offY = 0;      // 512² image → letterboxed CSS px
    let needDraw = false;                // the canvas was cleared (a resize): draw again even with nothing new (?sort=exact)
    let camFrame = null;                 // the frame whose intrinsics the projection holds
    let formationView = null, orbitFrame = null;

    function resize() {
        needDraw = true;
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
        if (camFrame) applyIntrinsics(camFrame);     // the free camera keeps the input frame's intrinsics
        if (multi && camFrame) {
            fitFormation();
            if (camMode === 'free') viewMatrix = formationView.slice();     // the refitted camera, not the old orbit
        }
    }
    window.addEventListener('resize', resize);
    resize();

    function applyIntrinsics(f) {
        camFrame = f;
        const s = scaleToCanvas;
        const fx = f.fx * s, fy = f.fy * s, cx = f.cx * s + offX, cy = f.cy * s + offY;
        focal = [fx, fy];
        projectionMatrix = multi ? projectionFromIntrinsics(fx, fy, cssW / 2, cssH / 2, cssW, cssH)
                                 : projectionFromIntrinsics(fx, fy, cx, cy, cssW, cssH);
    }
    const trackedView = (t) => viewFromW2C(frames[t].w2c);
    const inputFrameIndex = P0.inputFrameIndex;
    // The formation: a staggered grid of heads — columns along the base camera's right vector,
    // rows 1.2 spacings deeper along its (horizontal) view direction, every other row shifted by
    // half a spacing — anchored at person 0's mid-path head position; every person's slot is its
    // own mid-path position (`headMid`, the middle of its centroid's path under its head pose),
    // so a head that sways stays within ± its half-range (`wander`) of the slot, and two
    // neighbours get at least 0.45 m + both half-ranges between centres (a head is ~0.40 m wide).
    // The camera keeps the base orientation pitched down by `elev` degrees, aimed at the formation
    // centre from the base distance, then backed off along its view direction until every
    // person's clearance sphere (the bed's radius + its half-range) fits 92 % of the canvas in
    // both axes.  The column count is the one that needs the least backing off — never 1 for
    // several persons (a single file hides everyone behind person 0; ?cols= forces one).
    // Translations only (DynaAvatar's fitFormation with head-sized constants).
    const formation = { cols: 1, rows: 1, spacing: spacingParam || 0.6, elev: elevParam ?? 20, dolly: 0, dist: 0 };
    let tableFit = [];                   // ?table_mode: [point, radius] the camera fit frames besides the heads
    function fitFormation() {
        const c2w0 = c2wBase;
        const right = [c2w0[0], c2w0[1], c2w0[2]], down0 = [c2w0[4], c2w0[5], c2w0[6]], fwd0 = [c2w0[8], c2w0[9], c2w0[10]];
        const cam0 = [c2w0[12], c2w0[13], c2w0[14]];
        const anchor = P0.headMid;
        const e = formation.elev * Math.PI / 180, ce = Math.cos(e), se = Math.sin(e);
        const fwd = [0, 1, 2].map((k) => ce * fwd0[k] + se * down0[k]);       // pitched down: OpenCV axes (right, down, forward)
        const down = [0, 1, 2].map((k) => ce * down0[k] - se * fwd0[k]);
        const dist0 = (anchor[0] - cam0[0]) * fwd0[0] + (anchor[1] - cam0[1]) * fwd0[1] + (anchor[2] - cam0[2]) * fwd0[2];
        const sx = formation.spacing, sz = 1.2 * sx;
        const gap = (A, B) => Math.max(sx, 0.45 + A.wander + B.wander);
        const place = (cols) => {
            const rows = Math.ceil(NP / cols);
            for (let row = 0; row < rows; row++) {
                const members = persons.slice(row * cols, (row + 1) * cols);
                const xs = [0];
                for (let i = 1; i < members.length; i++) xs.push(xs[i - 1] + gap(members[i - 1], members[i]));
                const mid = xs[members.length - 1] / 2;
                const stagger = members.length === cols && cols > 1 && row % 2 ? sx / 2 : 0;
                members.forEach((P, i) => {
                    const x = xs[i] - mid + stagger, z = row * sz;
                    for (let k = 0; k < 3; k++) {
                        P.slot[k] = anchor[k] + right[k] * x + fwd0[k] * z;
                        P.offset[k] = P.slot[k] - P.headMid[k];
                    }
                });
            }
            return rows;
        };
        // the camera on the pitched axis through the formation centre at the base distance, and
        // how much further back the tightest person needs it
        const fit = () => {
            const ctr = [0, 0, 0];
            for (const P of persons) for (let k = 0; k < 3; k++) ctr[k] += P.slot[k] / NP;
            const c2w = c2w0.slice();
            for (let k = 0; k < 3; k++) { c2w[4 + k] = down[k]; c2w[8 + k] = fwd[k]; c2w[12 + k] = ctr[k] - fwd[k] * dist0; }
            const view = invert4(c2w);
            const fx = focal[0], fy = focal[1], hw = 0.92 * cssW / 2, hh = 0.92 * cssH / 2;
            let d = 0;
            for (const [c, R] of persons.map((P) => [P.slot, P.rmax + P.wander]).concat(tableFit)) {
                const x = view[0] * c[0] + view[4] * c[1] + view[8] * c[2] + view[12];
                const y = view[1] * c[0] + view[5] * c[1] + view[9] * c[2] + view[13];
                const z = view[2] * c[0] + view[6] * c[1] + view[10] * c[2] + view[14];
                d = Math.max(d, fx * (Math.abs(x) + R) / hw + R - z, fy * (Math.abs(y) + R) / hh + R - z);
            }
            return { c2w, ctr, d: Math.max(0, d) };
        };
        // ?table_mode=1: the persons left to right on an arc of `table_arc` degrees (default 180, the
        // far half of a round table; 360 = all round) about a centre at person 0's mid-path head, the
        // middle of the arc furthest from the camera; the radius gives the tightest neighbours the
        // grid's gap along the chord
        const placeTable = () => {
            const full = tableArc >= 360, arc = tableArc * Math.PI / 180;
            const step = full ? arc / NP : arc / (NP - 1);
            let need = sx;
            for (let i = 1; i < NP; i++) need = Math.max(need, gap(persons[i - 1], persons[i]));
            if (full) need = Math.max(need, gap(persons[NP - 1], persons[0]));
            const radius = need / (2 * Math.sin(Math.min(step, Math.PI) / 2));
            persons.forEach((P, i) => {
                const phi = (full ? 0 : -arc / 2) + i * step, s = Math.sin(phi), c = Math.cos(phi);
                for (let k = 0; k < 3; k++) {
                    P.slot[k] = anchor[k] + radius * (s * right[k] + c * fwd0[k]);
                    P.offset[k] = P.slot[k] - P.headMid[k];
                }
                P.yaw = phi;
            });
            formation.table = { arc: tableArc, face: tableFace, radius: +radius.toFixed(3) };
            if (tableOn) {       // the top: 0.3 m inside the seats, the seats' arc + 10 deg each side
                const rTop = tableRScale * Math.max(0.3, radius - 0.3), extent = full ? 2 * Math.PI : Math.min(2 * Math.PI, arc + 20 * Math.PI / 180);
                setTableMesh(tableMesh(anchor, right, down0, fwd0, rTop, extent, tableDrop, TABLE_FLOOR));
                const L = [0, 1, 2].map((k) => -0.8 * down0[k] - 0.45 * fwd0[k] + 0.25 * right[k]), l = Math.hypot(...L);
                tableLight = L.map((v) => v / l);
                formation.table.top = { radius: +rTop.toFixed(3), drop: +tableDrop.toFixed(4), height: tableHeight };
                // the camera fit frames the top too (every 10 deg of its rim), not the foot: framing the
                // foot doubles the camera distance on a landscape screen (n=5: 4.7 -> 9.3 m) and halves the heads
                const at = (s, a, b) => [0, 1, 2].map((k) => anchor[k] + s * down0[k] + a * right[k] + b * fwd0[k]);
                tableFit = Array.from({ length: Math.ceil(extent / (Math.PI / 18)) + 1 }, (_, i) => {
                    const th = -extent / 2 + Math.min(extent, i * Math.PI / 18);
                    return [at(tableDrop + 0.03, rTop * Math.sin(th), rTop * Math.cos(th)), 0.05];
                });
            }
        };
        // each person turned about the vertical (the base camera's down axis) through its mid-path
        // head: to face the table's centre (its arc angle; a head faces -fwd0 as posed), or with
        // ?table_face=camera the fitted camera's position; placement = T(slot) R(yaw) T(-headMid)
        const orientTable = (cam) => {
            const B = [right, down0, fwd0];
            for (const P of persons) {
                if (tableFace === 'camera') {
                    const v = [0, 1, 2].map((k) => cam[k] - P.slot[k]);
                    P.yaw = Math.atan2(-(v[0] * right[0] + v[1] * right[1] + v[2] * right[2]),
                                       -(v[0] * fwd0[0] + v[1] * fwd0[1] + v[2] * fwd0[2]));
                }
                const s = Math.sin(P.yaw), c = Math.cos(P.yaw);
                const RB = [[0, 1, 2].map((k) => c * right[k] - s * fwd0[k]), down0, [0, 1, 2].map((k) => s * right[k] + c * fwd0[k])];
                const M = new Array(16).fill(0);
                M[15] = 1;
                for (let r = 0; r < 3; r++) for (let q = 0; q < 3; q++) M[q * 4 + r] = RB[0][r] * B[0][q] + RB[1][r] * B[1][q] + RB[2][r] * B[2][q];
                for (let r = 0; r < 3; r++) M[12 + r] = P.slot[r] - (M[r] * P.headMid[0] + M[4 + r] * P.headMid[1] + M[8 + r] * P.headMid[2]);
                P.place = M;
            }
        };
        let best = null;
        if (tableMode) {
            placeTable();
            best = { cols: NP, rows: 1, ...fit() };
        } else {
            for (let cols = Math.min(NP, 2); cols <= NP; cols++) {
                if (colsParam !== null && cols !== colsParam) continue;
                const rows = place(cols);
                const f = fit();
                if (!best || f.d < best.d - 1e-6) best = { cols, rows, ...f };
            }
            if (!best) { place(colsParam); best = { cols: colsParam, rows: Math.ceil(NP / colsParam), ...fit() }; }
            place(best.cols);
        }
        const dolly = dollyParam !== null ? dollyParam : best.d;
        formation.cols = best.cols; formation.rows = best.rows;
        formation.dolly = +dolly.toFixed(3); formation.dist = +(dist0 + dolly).toFixed(3);
        const c2w = best.c2w;
        for (let k = 0; k < 3; k++) c2w[12 + k] -= fwd[k] * dolly;
        formationView = invert4(c2w);
        if (tableMode) orientTable([c2w[12], c2w[13], c2w[14]]);
        // the orbit turns about the formation centre with the base camera's up (the pitched
        // camera's own up would tilt the turntable)
        orbitFrame = makeOrbit([-down0[0], -down0[1], -down0[2]], [c2w[12], c2w[13], c2w[14]], best.ctr);
        for (const P of persons) P.lastFrameIdx = -1;      // the offsets moved: re-pose and re-sort everyone
    }
    viewMatrix = trackedView(inputFrameIndex);
    applyIntrinsics(frames[inputFrameIndex]);
    if (multi) {
        fitFormation();
        viewMatrix = formationView.slice();
    } else {
        // the orbit pivot: the bed's centroid (the head pose is the camera's), yaw 0 = the input frame's camera
        const c2w = invert4(viewMatrix);
        orbitFrame = makeOrbit([-c2w[4], -c2w[5], -c2w[6]], [c2w[12], c2w[13], c2w[14]], P0.centroid);
    }

    // ── orbit controls (free camera) ──
    // A drag to the right walks the camera to the left around the pivot (the scene turns with the
    // finger); a drag down raises it.  Any number of turns; the pitch stops short of the poles.
    let startX = 0, startY = 0, altX = 0, altY = 0, down = 0;
    const orbit = (dx, dy) => {
        const s = orbitFrame.state(invert4(viewMatrix));
        viewMatrix = invert4(orbitFrame.matrix(s.yaw - dx, s.pitch + dy, s.r));
    };
    const dolly = (dz) => {
        const s = orbitFrame.state(invert4(viewMatrix));
        viewMatrix = invert4(orbitFrame.matrix(s.yaw, s.pitch, s.r - dz));
    };
    const orbitTo = (yawDeg, pitchDeg, r) => {          // absolute, for the headless checks
        const s = orbitFrame.state(invert4(viewMatrix));
        viewMatrix = invert4(orbitFrame.matrix(yawDeg * Math.PI / 180, pitchDeg == null ? s.pitch : pitchDeg * Math.PI / 180, r == null ? s.r : r));
    };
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
        canvas.addEventListener('wheel', (e) => { if (!engaged && !e.ctrlKey) return; e.preventDefault(); dolly(e.deltaY * 0.001); }, { passive: false });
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
                const dscale = Math.hypot(startX - altX, startY - altY) / Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
                dolly(0.5 * (1 - dscale));
                startX = e.touches[0].clientX; startY = e.touches[0].clientY; altX = e.touches[1].clientX; altY = e.touches[1].clientY;
            }
        }, { passive: false });
        canvas.addEventListener('touchend', (e) => { e.preventDefault(); down = 0; }, { passive: false });
    }

    // ── per-frame work ──
    // ?sort=exact (default): after the compute pass, the key pass keys every person's band of the
    // centres it just wrote — 16-bit depth keys on a range common to all persons (each person's
    // centre depth ± its radius under proj*view) — the keys are read back (asynchronously in the
    // frame loop, synchronously in a capture) and the main thread counting-sorts them into one
    // front-to-back order over the global index space.  Geometry and order come from the same
    // driving frame, by construction (see frameExact).
    // The legacy modes (`neutral | readback | deformed`) keep the workers: one person, its worker
    // posts the order itself; several, every worker posts keys on the common range and the main
    // thread merges them whenever new keys arrived (`uploadOrders`) — the approximation is the
    // bed's (or the worker's own) centres and the asynchronous arrival.  `sortEpoch` counts the
    // views the sorts were made on (+1 on every view change, every capture); keys of two persons
    // are merged only when they are from the same epoch.  `sortReq` numbers the worker requests,
    // so a capture awaits its own replies and not an older frame's.
    let ordersDirty = true, sortEpoch = 0, sortReq = 0;
    for (const P of persons) {
        if (!P.worker) continue;
        P.worker.onmessage = (e) => {
            if (e.data.sortMs !== undefined) P.sortAccum += e.data.sortMs;     // charged once, next display frame
            if (e.data.depthIndex) { P.order = e.data.depthIndex; ordersDirty = true; }
            if (e.data.keys) { P.keys = e.data.keys; P.keysEpoch = e.data.epoch; ordersDirty = true; }
            if (P.capturePending && e.data.req === P.capturePending.req) {
                P.capturePending.resolve(); P.capturePending = null;
            }
        };
    }
    const gcounts = multi || exact ? new Uint32Array(65536) : null, gstarts = multi || exact ? new Uint32Array(65536) : null;
    let mergeMs = 0;                 // main-thread time of the last global sort (0 on frames without one)
    function globalSort() {
        const s0 = performance.now();
        gcounts.fill(0);
        for (const P of persons) { const k = P.keys; for (let g = 0; g < G; g++) gcounts[k[g]]++; }
        let s = 0;
        for (let b = 0; b < 65536; b++) { gstarts[b] = s; s += gcounts[b]; }
        for (const P of persons) {
            const k = P.keys, base = P.p * SLOTS;
            for (let g = 0; g < G; g++) mergedOrder[gstarts[k[g]]++] = base + g;
        }
        mergeMs = performance.now() - s0;
    }
    function uploadOrders() {        // the legacy modes: the workers' arrived orders / keys -> the index buffer
        mergeMs = 0;
        if (!ordersDirty) return;
        if (multi) {
            // keys from an older view are not comparable with the current ones: the last complete
            // order stays on screen until every person's keys are from this epoch
            for (const P of persons) if (P.keysEpoch !== sortEpoch) return;
            globalSort();
        } else if (!P0.order) return;
        else mergedOrder.set(P0.order, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, indexBuffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, mergedOrder);
        ordersDirty = false;
    }
    // the key range of one sort: every person's centre depth (one person: the bed's centroid;
    // several: its formation slot, where its head pose + offset keep the centroid within its
    // wander) ± its radius (1.25 x the bed's radius + its wander; 65536 bins over ~0.7 m per
    // person = 0.01 mm), measured the way the keys measure depth (the z row of proj*view)
    function keyRange(view) {
        const len = Math.hypot(view[2], view[6], view[10]);
        let dmin = Infinity, dmax = -Infinity;
        for (const P of persons) {
            const c = multi ? P.slot : P.centroid, R = (1.25 * P.rmax + P.wander) * len;
            const d = view[2] * c[0] + view[6] * c[1] + view[10] * c[2];
            if (d - R < dmin) dmin = d - R;
            if (d + R > dmax) dmax = d + R;
        }
        return { dmin, dscale: 65535 / Math.max(dmax - dmin, 1e-6) };
    }

    // The head pose of one person — several: its u_head, the formation offset included; one
    // person's head pose is its tracked camera — false when its driving frame did not move
    function posePerson(P, t) {
        if (t === P.lastFrameIdx) return false;
        if (multi && P.place) {
            P.head = new Float32Array(multiply4(P.place, headPose(P, t)));
        } else if (multi) {
            const M = headPose(P, t);          // T(offset) * M: the offset adds to the translation column
            for (let k = 0; k < 3; k++) M[12 + k] += P.offset[k];
            P.head = new Float32Array(M);
        }
        P.pending = t;
        return true;
    }
    // the coefficients of one person's driving frame: its row of the MLP input (the passes run
    // for every moved person at once, runMlp), or infer.js (every driving frame; no cache across
    // loops) uploaded into its rows of the coefficient texture
    function inputPerson(P) {
        const t = P.pending;
        if (mlpMode === 'cpu') {
            let c = P.regressor.coefficients(P.frames[t].code);
            if (coefScale) c = FlexInfer.foldCoefScale(c, coefScale);
            P.coefCpu = c;
            coefHost.fill(0);
            coefHost.set(c);
            gl.bindTexture(gl.TEXTURE_2D, coefTexture);
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, P.p * COEF_H, COEF_W, COEF_H, gl.RED_INTEGER, gl.UNSIGNED_INT, new Uint32Array(coefHost.buffer));
        } else {
            P.regressor.input(P.frames[t].code, uHost.subarray(P.p * IN_PAD, P.p * IN_PAD + FlexInfer.IN_DIM));
        }
        P.lastFrameIdx = t;
    }
    // Returns the two halves the profiler keeps apart: `fkMs` is the posing step the DynaAvatar
    // viewer spends on forward kinematics — here the head poses of the persons whose driving frame
    // moved (several only; one person's head pose is the camera: ~0) — `mlpMs` the coefficient
    // computation alone: the inputs, their normalisation and the three passes over all moved
    // persons at once (or infer.js + the uploads per person).  A repeated driving frame does
    // neither, so both are genuinely 0 and the EMA must see the 0.
    function loadFrames(times) {
        const c0 = performance.now();
        let any = false, mask = 0;
        for (const P of persons) {
            P.changed = posePerson(P, times[P.p]);
            if (P.changed) { any = true; mask |= 1 << P.p; }
        }
        const c1 = performance.now();
        if (any) {
            for (const P of persons) if (P.changed) inputPerson(P);
            if (mlpMode === 'gpu') runMlp(mask);
        }
        if (syncTiming) gl.finish();        // the MLP | basis boundary, so each side owns its GPU time
        const c2 = performance.now();
        return { fkMs: c1 - c0, mlpMs: c2 - c1, any };
    }

    // The compute pass: neutral bed + the five bases, one fragment per Gaussian, one render pass
    // over the stacked targets, one draw per person into its own band (viewport rows
    // p*outTexH ..).  The shared samplers are bound once; between draws only the bed, the row
    // offsets and (several) u_head change.  Only the persons whose driving frame moved are drawn
    // (`all` forces everyone): world space — the camera is not an input — so a repeated driving
    // frame is never recomputed.  Into `slot` of the ring (the legacy modes have one); the
    // persons not drawn get their band copied from the slot holding their newest geometry
    // (`copyBands`), so every slot a request keys is complete.
    function computePass(all, slot = 0) {
        gl.useProgram(computeProgram);
        gl.bindFramebuffer(gl.FRAMEBUFFER, slots[slot].fbo);
        gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
        gl.disable(gl.BLEND);
        const bind = (unit, tex) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex); };
        bind(1, basisTextures.positions); bind(2, basisTextures.scales); bind(3, basisTextures.rotations);
        bind(4, basisTextures.opacities); bind(5, basisTextures.colors); bind(6, gscaleTexture); bind(7, coefTexture); bind(8, blockTexture);
        gl.bindVertexArray(vaoQuad);
        gpuBegin('basis');
        let drawn = 0;
        for (const P of persons) {
            if (!all && !P.changed && P.geomSlot >= 0) continue;
            gl.viewport(0, P.p * outTexH, OUT_W, outTexH);
            bind(0, P.baseTexture);
            gl.uniform1i(u_coefRow, P.p * COEF_H);
            gl.uniform1i(u_outRow, P.p * outTexH);
            if (multi) gl.uniformMatrix4fv(u_head, false, P.head);
            for (let rep = 0; rep <= burn; rep++) gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
            P.geomSlot = slot;
            drawn++;
        }
        gpuEnd();
        gl.bindVertexArray(null);
        copyBands(slot);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.enable(gl.BLEND);
        return drawn;
    }
    // the persons not computed into `slot`: their band (both attachments) blitted from the slot
    // holding their newest geometry, against a recompute of a person whose driving frame did not move
    function copyBands(slot) {
        if (!persons.some((P) => P.geomSlot !== slot)) return;
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, slots[slot].fbo);
        for (let att = 0; att < 2; att++) {
            gl.drawBuffers(att === 0 ? [gl.COLOR_ATTACHMENT0, gl.NONE] : [gl.NONE, gl.COLOR_ATTACHMENT1]);
            for (const P of persons) {
                if (P.geomSlot === slot) continue;
                gl.bindFramebuffer(gl.READ_FRAMEBUFFER, slots[P.geomSlot].fbo);
                gl.readBuffer(gl.COLOR_ATTACHMENT0 + att);
                const y0 = P.p * outTexH, y1 = y0 + outTexH;
                gl.blitFramebuffer(0, y0, OUT_W, y1, 0, y0, OUT_W, y1, gl.COLOR_BUFFER_BIT, gl.NEAREST);
            }
        }
        gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
        for (const P of persons) P.geomSlot = slot;
    }
    // pos + cov of every person's band in one slot, for geomCheck
    function readSlot(slot) {
        const n = OUT_W * outTexH * NP * 4, out = new Uint32Array(2 * n);
        gl.bindFramebuffer(gl.FRAMEBUFFER, slots[slot].fbo);
        for (let att = 0; att < 2; att++) {
            gl.readBuffer(gl.COLOR_ATTACHMENT0 + att);
            gl.readPixels(0, 0, OUT_W, outTexH * NP, gl.RGBA_INTEGER, gl.UNSIGNED_INT, out.subarray(att * n, (att + 1) * n));
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        return out;
    }

    // ?sort=readback: read one person's band of the compute pass back and hand its worker real centres
    function exactPositions(P) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, computeFBO);
        gl.readBuffer(gl.COLOR_ATTACHMENT0);
        gl.readPixels(0, P.p * outTexH, OUT_W, outTexH, gl.RGBA_INTEGER, gl.UNSIGNED_INT, readback);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        const f = new Float32Array(readback.buffer);
        for (let g = 0; g < G; g++) {
            readbackPos[3 * g] = f[4 * g]; readbackPos[3 * g + 1] = f[4 * g + 1]; readbackPos[3 * g + 2] = f[4 * g + 2];
        }
        return readbackPos;
    }

    // one person's sort request; several persons add the common key range and (?sort=neutral)
    // the head pose + offset the worker puts the bed under
    function sortMessage(P, frameId, view, range) {
        const head = { view, frameId, req: ++sortReq, epoch: sortEpoch };
        if (range) { head.dmin = range.dmin; head.dscale = range.dscale; }
        if (sortMode === 'readback') {
            const p = exactPositions(P).slice();
            return [{ ...head, exact: p.buffer }, [p.buffer]];
        }
        if (sortMode === 'deformed') {       // one person only (the worker holds its positions basis)
            const c = (mlpMode === 'cpu' ? P.coefCpu : readCoefTexture()).slice();
            return [{ ...head, coeffs: c.buffer }, [c.buffer]];
        }
        if (multi) { const M = P.head.slice(); return [{ ...head, M }, [M.buffer]]; }
        return [head, []];
    }
    // did the view change since the last sort?  (+1 epoch when it did)
    let lastSortViewKey = '';
    function viewMoved() {
        const key = camMode === 'free' ? viewMatrix.join(',') : 'tracked';
        const moved = key !== lastSortViewKey;
        lastSortViewKey = key;
        if (moved) sortEpoch++;
        return moved;
    }
    // The camera a draw uses: the view, the projection and the focal length together — one Flex
    // person's tracked camera has per-frame intrinsics, so a key request keeps all three of the
    // driving frame it keyed (the DynaAvatar viewer's intrinsics are static and it keeps the view).
    const currentCam = () => ({ view: viewMatrix, proj: projectionMatrix, focal });
    // ?sort=exact: pass K over every person's band of one geometry slot (the centres the compute
    // pass wrote) into the key target, the keys read back into a pixel-pack buffer behind a fence,
    // and the order sorted + uploaded once the fence signalled, a display frame or more later
    // (`landRequests`).  A request = { slot, cam, times }; up to `inflight` of them fly at once.
    // A geometry request owns a slot of the ring that no draw reads (`shown` is the slot the index
    // buffer's order is for), so a landed request is always drawn with its own geometry — never a
    // stale pairing; a view-only request (the free camera moved, or nothing consistent to draw)
    // re-keys the newest geometry in place.  Requests land in issue order (one GL queue); when
    // several have landed by the time the main thread looks, only the newest is sorted.
    // `exactSort` is the synchronous version for captures (a readPixels straight into `keyBuf`);
    // `sortKeys` is the counting sort + index-buffer upload both share.
    let captureSortMs = 0;               // the last synchronous (capture) sort, exactSort: total and
    const captureSortParts = [0, 0, 0, 0];  // [compute wait (?sync=1 only) + key pass issue, readback, counting sort, upload] ms
    const reqs = [];                     // in flight, oldest first: { sync, pbo, slot, geom, cam, times, epoch, issued, waits }
    const freePBOs = keyPBOs.slice();
    let shown = 0;                       // the slot the index buffer's order (and the last draw) is for
    let haveOrder = false;               // ... and whether there is one (false until the first landing, and after a cancel)
    let drawCam = null;                  // the camera that order was keyed for (the tracked camera draws with it)
    const slotIssued = new Array(NBUF).fill(0);   // when each slot's geometry was requested (its age is what a landing reports)
    let lastLandAge = 0;                 // the age of the geometry the newest landing put on screen, ms: compute issue -> sorted
    const FENCE_PATIENCE_MS = 1000;      // a request unsignalled this long is read back blocking (a fence that never signals: lost context, a driver quirk)
    let forcedLands = 0;                 // ... how often that happened
    let landMs = [];                     // that age for every landing of the window (the order's age when first drawn)
    let windowUpdates = 0, windowSkipped = 0;   // landings that put new geometry on screen; requests superseded before sorting
    let drawsTotal = 0, updatesTotal = 0;   // since load (__flex.stats(), for the headless checks)
    const slotBusy = (b) => reqs.some((r) => r.geom && r.slot === b);
    function freeSlot() {                // a slot no draw and no request reads: the next geometry goes there
        for (let b = 0; b < NBUF; b++) if ((b !== shown || NBUF === 1) && !slotBusy(b)) return b;
        return -1;
    }
    function newestSlot() {              // the slot the newest geometry is (or will be) in
        for (let i = reqs.length - 1; i >= 0; i--) if (reqs[i].geom) return reqs[i].slot;
        return shown;
    }
    function keyPass(slot) {
        const view = multiply4(projectionMatrix, viewMatrix), range = keyRange(view);
        gl.useProgram(keyProgram);
        gl.bindFramebuffer(gl.FRAMEBUFFER, keyFBO);
        gl.viewport(0, 0, KEY_W, outTexH * NP);
        gl.disable(gl.BLEND);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, slots[slot].pos);
        gl.uniform3f(u_z, view[2], view[6], view[10]);
        gl.uniform1f(u_dmin, range.dmin);
        gl.uniform1f(u_dscale, range.dscale);
        gl.bindVertexArray(vaoQuad);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.bindVertexArray(null);
        gl.readBuffer(gl.COLOR_ATTACHMENT0);
    }
    function sortKeys(epoch) {
        for (const P of persons) { P.keys = keyBuf.subarray(P.p * SLOTS, P.p * SLOTS + G); P.keysEpoch = epoch; }
        globalSort();
        gl.bindBuffer(gl.ARRAY_BUFFER, indexBuffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, mergedOrder);
        ordersDirty = false;
    }
    function requestKeys(slot, geom, times) {
        const issued = performance.now();
        if (geom) slotIssued[slot] = issued;
        gpuBegin('key');                 // the key pass and its copy into the pack buffer
        keyPass(slot);
        const pbo = freePBOs.pop();
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
        gl.readPixels(0, 0, KEY_W, outTexH * NP, gl.RGBA_INTEGER, gl.UNSIGNED_INT, 0);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        gpuEnd();
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.enable(gl.BLEND);
        const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        gl.flush();
        reqs.push({ sync, pbo, slot, geom, cam: { view: viewMatrix.slice(), proj: projectionMatrix.slice(), focal: focal.slice() },
                    times: times.slice(), epoch: ++sortEpoch, issued, waits: 0 });
    }
    function landRequests(now) {         // the newest signalled request -> the order; true when one landed
        let j = -1;
        for (let i = 0; i < reqs.length; i++) {
            const r = reqs[i];
            // the documented poll (timeout 0 is all WebGL allows); past the patience the readback is
            // forced — getBufferSubData then blocks until the data is there instead of the viewer freezing
            const status = gl.clientWaitSync(r.sync, gl.SYNC_FLUSH_COMMANDS_BIT, 0);
            if (status === gl.TIMEOUT_EXPIRED && now - r.issued < FENCE_PATIENCE_MS) { r.waits++; break; }   // in order: the younger ones are not done either
            if (status === gl.TIMEOUT_EXPIRED || status === gl.WAIT_FAILED) forcedLands++;
            j = i;
        }
        if (j < 0) return false;
        let geom = false;                // new geometry reaches the screen if any request of the batch carried some (the newest slot holds it all)
        for (let i = 0; i <= j; i++) {
            const r = reqs[i];
            gl.deleteSync(r.sync);
            freePBOs.push(r.pbo);
            geom = geom || r.geom;
            if (i < j) { windowSkipped++; continue; }
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, r.pbo);
            gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, keyBuf);
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
            sortKeys(r.epoch);
            shown = r.slot; drawCam = r.cam; haveOrder = true;
            lastLandAge = performance.now() - (slotIssued[r.slot] || r.issued);   // the geometry's age now that its order is ready to draw
            landMs.push(lastLandAge);
        }
        if (geom) { windowUpdates++; updatesTotal++; }
        reqs.splice(0, j + 1);
        return true;
    }
    function cancelRequests() {      // the geometry was replaced under them (a capture): their keys are void
        for (const r of reqs) { gl.deleteSync(r.sync); freePBOs.push(r.pbo); }
        reqs.length = 0;
        haveOrder = false; drawCam = null;
    }
    function exactSort(slot) {
        const s0 = performance.now();
        if (syncTiming) gl.finish();     // the compute pass's GPU time on its own, so the readback stall below is the readback's
        gpuBegin('key');
        keyPass(slot);
        const s1 = performance.now();
        gl.readPixels(0, 0, KEY_W, outTexH * NP, gl.RGBA_INTEGER, gl.UNSIGNED_INT, keyBuf);
        gpuEnd();
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.enable(gl.BLEND);
        const s2 = performance.now();
        for (const P of persons) { P.keys = keyBuf.subarray(P.p * SLOTS, P.p * SLOTS + G); P.keysEpoch = sortEpoch; }
        globalSort();
        const s3 = performance.now();
        gl.bindBuffer(gl.ARRAY_BUFFER, indexBuffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, mergedOrder);
        ordersDirty = false;
        shown = slot; drawCam = { view: viewMatrix.slice(), proj: projectionMatrix.slice(), focal: focal.slice() }; haveOrder = true;
        const s4 = performance.now();
        captureSortParts[0] = s1 - s0; captureSortParts[1] = s2 - s1; captureSortParts[2] = s3 - s2; captureSortParts[3] = s4 - s3;
        captureSortMs = s4 - s0;
    }
    // The legacy modes: a sort is posted to each person whose driving frame moved, or to everyone
    // when the view did (the worker throttles: one sort in flight, the newest pending view wins).
    // Under the tracked camera that is once per driving frame per person, not once per display
    // frame.  The key range only changes with the view, and a view change posts to everyone, so
    // the keys the main thread merges are on one range.
    function dispatchSorts(frameId) {
        const moved = viewMoved();
        let view = null, range = null;
        for (const P of persons) {
            if (!P.changed && !moved) continue;
            if (!view) { view = multiply4(projectionMatrix, viewMatrix); range = multi ? keyRange(view) : null; }
            const [msg, xfer] = sortMessage(P, frameId, view, range);
            P.worker.postMessage(msg, xfer);
        }
    }

    // `cam` is the camera the index buffer's order was made for (the current one unless said
    // otherwise), `slot` the geometry it was keyed on
    function renderPass(cam = currentCam(), slot = shown) {
        const w = canvas.width, h = canvas.height;
        ensureAccum(w, h);
        gpuBegin('render');
        if (tableOn) tableDepthPass(cam, w, h);
        gl.viewport(0, 0, w, h);
        gl.bindFramebuffer(gl.FRAMEBUFFER, accumFBO);
        gl.useProgram(splatProgram);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, slots[slot].pos);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, slots[slot].cov);
        gl.uniformMatrix4fv(u_projection, false, cam.proj);
        gl.uniformMatrix4fv(u_view, false, cam.view);
        gl.uniform2fv(u_focal, cam.focal);
        gl.uniform2fv(u_viewport, viewportCss);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.bindVertexArray(vaoSplat);
        for (let rep = 0; rep <= drawBurn; rep++)
            gl.drawArraysInstanced(gl.TRIANGLE_FAN, 0, 4, NP * G);   // every person, one draw, the merged order
        gl.bindVertexArray(null);
        if (tableOn) drawTable(cam, true);   // front-to-back blend: under every splat left in front of it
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
        gpuEnd();
    }

    // Render driving frame t (of every person, clamped to its clip) with the tracked camera — one
    // person: its eval camera of frame t; several: the formation camera — or, `keepView`, with
    // the view as it stands (an orbited free camera), returning RGBA bytes (top row first).
    const clampT = (P, t) => Math.max(0, Math.min(P.nFrames - 1, t));
    async function captureFrame(t, keepView = false) {
        if (!keepView) {
            if (multi) viewMatrix = formationView.slice();
            else { viewMatrix = trackedView(t); applyIntrinsics(frames[t]); }
        }
        loadFrames(persons.map((P) => clampT(P, t)));
        if (exact) cancelRequests();        // the slot on screen is free to recompute once nothing flies
        computePass(true, shown);
        sortEpoch++;                        // a fresh, complete set of keys for this view
        if (exact) exactSort(shown);
        else {
            const view = multiply4(projectionMatrix, viewMatrix), range = multi ? keyRange(view) : null;
            await Promise.all(persons.map((P) => new Promise((resolve) => {
                const [msg, xfer] = sortMessage(P, t, view, range);
                P.capturePending = { req: msg.req, resolve };
                P.worker.postMessage(msg, xfer);
            })));
            uploadOrders();
        }
        renderPass();
        const w = canvas.width, h = canvas.height;
        const pixels = new Uint8Array(w * h * 4);
        gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
        const flipped = new Uint8Array(w * h * 4);
        for (let y = 0; y < h; y++) flipped.set(pixels.subarray(y * w * 4, (y + 1) * w * 4), (h - 1 - y) * w * 4);
        return { width: w, height: h, rgba: flipped };
    }

    // ── profiler: fps / mlp / basis+sort / render / frame / max fps on screen; the 2-s window statistics to serve.py /log ──
    // Three timing buckets on screen.  `mlp` is the coefficient regressor alone; `basis` is
    // everything else the frame does before the rasteriser — the block-local compute pass (bed +
    // the five basis sums + activation) and the sort: under ?sort=exact the landing of last
    // frame's keys (getBufferSubData, counting sort, upload) and this frame's key pass + readback
    // request, all on the main thread and so already inside the measured span (`sort` in the
    // /log record is that cost); under the legacy worker modes the sort hand-off plus the
    // worker's own measurement of the sort it ran off-thread, which makes mlp + basis + render a
    // serial-equivalent cost, not a wall-clock frame time.  `infer` keeps the old single-bucket
    // number (main thread, everything but the draw) so the two accountings stay comparable inside
    // one /log record.
    let avgFps = 0, avgMlp = 0, avgBasis = 0, avgRender = 0, lastFrame = 0;
    const el = (id) => document.getElementById(id);
    const wire = rungWireBytes(manifest, precision);
    let gaps = [], windowStart = 0, stallsTotal = 0, windowN = 0, windowRafs = 0;
    let windowMlp = 0, windowBasis = 0, windowRender = 0, windowInfer = 0, windowSort = 0, windowFk = 0, windowMerge = 0;
    let lastTold = 0;
    // a display frame is charged when it draws; the main-thread work of the frames before it that
    // drew nothing (?sort=exact: a landing, a request issued, nothing new to show) is carried into
    // it, so the lines stay the cost per drawn frame and the fps the rate of drawn frames
    let carry = null;
    // ?vsync_overr: the screen's refresh = the 10th-percentile rAF gap snapped to a common rate
    // (dropped frames only lengthen gaps), re-detected every window and once early in the first
    const vsyncOverr = parseFloat(params.get('vsync_overr')) || 0;
    let vsyncHz = 0, lastRafP = 0, rafGaps = [];
    function detectVsync() {
        const g = rafGaps.slice().sort((a, b) => a - b)[Math.floor(0.1 * rafGaps.length)];
        vsyncHz = [24, 30, 40, 48, 60, 72, 90, 120, 144].reduce((a, b) => (Math.abs(b - 1000 / g) < Math.abs(a - 1000 / g) ? b : a));
    }
    function updateProfiler(now, ms, t) {
        windowRafs++;
        if (lastRafP) rafGaps.push(now - lastRafP);
        lastRafP = now;
        if (vsyncOverr && !vsyncHz && rafGaps.length === 20) detectVsync();
        if (!carry) carry = { mlp: 0, basis: 0, render: 0, infer: 0, sort: 0, fk: 0, merge: 0 };
        for (const k in carry) carry[k] += ms[k];
        if (ms.drew) {
            drawsTotal++;
            ms = carry; carry = null;
            windowMerge += ms.merge;
            const dt = now - lastFrame;
            if (dt > 0 && lastFrame) { avgFps = avgFps * 0.9 + (1000 / dt) * 0.1; gaps.push(dt); }
            lastFrame = now;
            avgMlp = avgMlp * 0.9 + ms.mlp * 0.1;
            avgBasis = avgBasis * 0.9 + ms.basis * 0.1;
            avgRender = avgRender * 0.9 + ms.render * 0.1;
            windowMlp += ms.mlp; windowBasis += ms.basis; windowRender += ms.render;
            windowInfer += ms.infer; windowSort += ms.sort; windowFk += ms.fk; windowN++;
            // capped at the 60 Hz refresh the line is about: the EMA overshoots on a short frame gap
            // (rAF jitter, a resumed tab) and 61-63 reads as a measurement error rather than vsync.
            // Display only — the /log `fps` below stays the uncapped window average.
            el('fps-val').textContent = vsyncOverr && vsyncHz
                ? Math.min(vsyncOverr, Math.round(avgFps * vsyncOverr / vsyncHz)) : Math.min(60, Math.round(avgFps));
            // `Full latency` is the three timing lines added up — the same quantity `Max FPS` inverts.
            const busy = avgMlp + avgBasis + avgRender;
            el('latency-val').textContent = busy.toFixed(1);
            el('mlp-val').textContent = avgMlp.toFixed(2);
            el('basis-val').textContent = avgBasis.toFixed(1);
            el('render-val').textContent = avgRender.toFixed(1);
            el('frame-val').textContent = t;
            el('total-val').textContent = nFrames;
            el('maxfps-val').textContent = busy > 0 ? Math.round(1000 / busy) : '--';
        }
        if (now - lastTold >= 500) {
            galaTell({ type: 'stats', fps: Math.min(60, Math.round(avgFps)), ms: +(avgMlp + avgBasis + avgRender).toFixed(1) });
            lastTold = now;
        }
        if (!windowStart) windowStart = now;
        if (now - windowStart < 2000) return;
        // the window closes on the clock whether anything drew or not (a fixed frame, a GPU behind
        // by seconds — the stall is reported while it happens, and the fps line drops to 0)
        const winMs = now - windowStart;
        const sorted = gaps.slice().sort((a, b) => a - b);
        const p = (q) => (sorted.length ? +sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))].toFixed(0) : null);
        const per = (sum, d = 2) => (windowN ? +(sum / windowN).toFixed(d) : null);
        stallsTotal += gaps.filter((g) => g > 100).length;
        if (vsyncOverr && rafGaps.length >= 10) detectVsync();
        rafGaps = [];
        if (!windowN) { avgFps = 0; el('fps-val').textContent = '0'; }
        // the pose rate: updates (new geometry on screen) per second of the window — the number
        // the fps line is not under the free camera, which draws every display frame it moves in
        el('ups-val').textContent = (1000 * windowUpdates / winMs).toFixed(1);
        diag.log('frames', {
            // drawn display frames per second of the window, and the landings that put new geometry
            // on screen per second (the rate the avatar moves at; equal to fps under ?redraw=change
            // with the tracked camera, below it by the duplicate draws under auto / always)
            fps: +(1000 * windowN / winMs).toFixed(1), ups: +(1000 * windowUpdates / winMs).toFixed(1), winMs: +winMs.toFixed(0),
            gapP50: p(0.5), gapP95: p(0.95), gapMax: sorted.length ? +sorted[sorted.length - 1].toFixed(0) : null,
            stallsTotal,
            mlpMs: per(windowMlp, 3),
            basisSortMs: per(windowBasis),
            renderMs: per(windowRender),
            // the audit trail for the split; `inferMs` is the old single bucket, still measured
            // the old way.  Legacy worker modes: the off-thread sort is the piece that moved out
            // of it, so mlpMs + basisSortMs = inferMs + sortMs.  ?sort=exact: `sortMs` (the
            // landing, the counting sort, the request) is main-thread time already inside
            // `inferMs` and `basisSortMs` — never add it again.  `fkMs` is 0 (no forward kinematics).
            fkMs: per(windowFk, 3), sortMs: per(windowSort),
            inferMs: per(windowInfer),
            // the main-thread counting sort (inside basisSortMs; under ?sort=exact inside sortMs too)
            mergeMs: per(windowMerge, 3), persons: NP,
            // display frames of the window (the refresh the page saw) and those that drew nothing
            // (?sort=exact: no landing, no camera move — under ?redraw=change most of them); the
            // landings that put new geometry on screen, the requests superseded before sorting, the
            // forced readbacks so far; the geometry's age when its order was first drawn (compute
            // issue -> sorted, ms)
            rafs: windowRafs, noDraw: windowRafs - windowN,
            updates: windowUpdates, skipped: windowSkipped, forcedLands,
            landP50: landMs.length ? +landMs.slice().sort((a, b) => a - b)[landMs.length >> 1].toFixed(1) : null,
            landMax: landMs.length ? +Math.max(...landMs).toFixed(1) : null,
            // Dyna's pack4 / pack3 / sfix / vskip / cubo have no Flex analogue (README, the knob table): null
            inflight: exact ? inflight : null, redraw: exact ? redraw : null, burn, drawBurn, mlpBurn, lowp,
            pack4: null, pack3: null, sfix: null, vskip: null, mpack, cubo: null,
            gpuMs: gpuExt ? gpuWindow() : null,
            canvas: [canvas.width, canvas.height], dpr, sync: syncTiming, rung: rungKey, precision, mlp: mlpMode, sort: sortMode,
            device: device.label,
        });
        gaps = []; windowStart = now; windowN = 0; windowRafs = 0; windowUpdates = 0; windowSkipped = 0; landMs = [];
        windowMlp = windowBasis = windowRender = windowInfer = windowSort = windowFk = windowMerge = 0;
    }

    // ── main loop ──
    // Every person runs its own clip at its own phase: t_p = (animationTime + phase_p) * fps mod
    // its length, so they drift apart by design.  Per display frame: head pose + MLP for the
    // persons whose driving frame moved, their compute bands, their sorts, then one render of all.
    let animationTime = 0, lastAnimTime = 0, capturing = false;
    let rafPeriod = 1000 / 60, lastRaf = 0;   // the display frame period the page sees (an EMA of the rAF gaps)
    const times = new Array(NP).fill(0);
    if (overlay) overlay.style.display = 'none';
    const frame = (now) => {
        if (capturing) { requestAnimationFrame(frame); return; }
        if (gala.hidden) { lastAnimTime = 0; lastFrame = 0; lastRaf = 0; requestAnimationFrame(frame); return; }
        if (lastRaf && now > lastRaf) rafPeriod = 0.9 * rafPeriod + 0.1 * Math.min(now - lastRaf, 250);
        lastRaf = now;
        if (fixedFrameParam === null) {
            if (lastAnimTime === 0) lastAnimTime = now;
            if (!gala.paused) animationTime += (now - lastAnimTime) / 1000;
            lastAnimTime = now;
        }
        for (const P of persons) {
            times[P.p] = fixedFrameParam !== null ? clampT(P, fixedFrameParam)
                       : Math.floor((animationTime + P.phase) * P.seqJson.fps) % P.nFrames;
            P.t = times[P.p];
        }
        const t = times[0];
        if (camMode === 'tracked') {
            if (multi) viewMatrix = formationView.slice();
            else { viewMatrix = trackedView(t); applyIntrinsics(frames[t]); }
        }
        gpuCollect();
        const ms = exact ? frameExact(now) : frameLegacy();
        updateProfiler(now, ms, t);
        requestAnimationFrame(frame);
    };
    // ?sort=exact, pipelined.  Per display frame: (1) land — the newest signalled request's keys
    // are sorted and uploaded and its slot becomes `shown`; (2) draw `shown` with that order when
    // there is something new (a landing, the free camera moved, a cleared canvas) — ?redraw=change,
    // the default: a duplicate draw of the same geometry under the same view shows nothing new and
    // costs the GPU a draw that delays the next update, so the fps line reads the rate the picture
    // changes at; =always draws every display frame, =auto while the GPU keeps up (the newest
    // landing within a display frame or two and the oldest request in flight younger than that),
    // both for the frame counter's sake only; (3) issue — the driving frame, if it moved, is
    // regressed and computed into a free slot and its keys requested; or the moved view (nothing
    // consistent to draw after a cancel) re-keys the newest geometry.  Up to `inflight` requests
    // fly, so the GPU always has the next update queued while the main thread sorts.  The tracked
    // camera draws a request with its own camera (view + per-frame intrinsics: the eval camera
    // belongs to its driving frame); the free camera draws the current view over the newest order
    // — a few degrees stale for a request's flight, refreshed by the next one — so it answers
    // every display frame.  ?inflight=0 is the blocking loop: one request, one slot, nothing drawn
    // while it flies, the next driving frame computed in place behind the draw.  A driving frame
    // that arrives while every request slot is taken is dropped (the animation clock is real time).
    let viewDirty = false;               // the free camera moved and no request has keyed that view yet
    function frameExact(now) {
        const t0 = performance.now();
        mergeMs = 0;
        const landed = landRequests(now);
        const t1 = performance.now();
        const moved = viewMoved();       // the free camera only (the tracked view is its driving frame's)
        viewDirty = viewDirty || moved;
        let drew = false;
        if (haveOrder && !slotBusy(shown)) {
            // auto: the newest request landed within a display frame or two of its issue (the fence
            // is observed a frame late at best), not after a queue of GPU work — and the oldest
            // request in flight is not past that either (a GPU that fell behind since the last landing)
            const quick = Math.min(Math.max(3 * rafPeriod, 40), 60);
            const again = redraw === 'always' || (redraw === 'auto' && lastLandAge < quick && (!reqs.length || now - reqs[0].issued < quick));
            if (landed || moved || again || needDraw) { renderPass(camMode === 'free' ? currentCam() : drawCam, shown); drew = true; needDraw = false; }
        }
        if (syncTiming) gl.finish();
        const t2 = performance.now();
        let load = { fkMs: 0, mlpMs: 0, any: false }, reqMs = 0;
        if (reqs.length < NREQ) {
            const slot = freeSlot();
            if (slot >= 0) {
                load = loadFrames(times);       // { fkMs, mlpMs, any }, with its own gl.finish under ?sync=1
                if (load.any) {
                    computePass(false, slot);
                    const r0 = performance.now(); requestKeys(slot, true, times); reqMs = performance.now() - r0;
                    viewDirty = false;
                }
            }
            if (!load.any && (viewDirty || !haveOrder) && !reqs.some((r) => !r.geom)) {
                const r0 = performance.now(); requestKeys(newestSlot(), false, times); reqMs = performance.now() - r0;
                viewDirty = false;
            }
            if (syncTiming) gl.finish();
        }
        const t3 = performance.now();
        const inferMs = (t1 - t0) + (t3 - t2);                    // the old single bucket: everything but the draw
        return { mlp: load.mlpMs, basis: inferMs - load.mlpMs, render: t2 - t1,
                 infer: inferMs, sort: (t1 - t0) + reqMs, fk: load.fkMs, merge: mergeMs, drew };
    }
    // the legacy worker modes: head pose + MLP, compute, sort dispatch, the arrived orders, draw
    function frameLegacy() {
        const t0 = performance.now();
        const load = loadFrames(times);     // { fkMs, mlpMs, any }, with its own gl.finish under ?sync=1
        if (load.any) { computePass(false); windowUpdates++; updatesTotal++; }   // the persons whose driving frame moved
        dispatchSorts(times[0]);
        uploadOrders();                     // the arrived order / keys → the index buffer (sort work, so before t1)
        if (syncTiming) gl.finish();
        const t1 = performance.now();
        renderPass();
        if (syncTiming) gl.finish();
        const t2 = performance.now();
        const inferMs = t1 - t0;                                  // the old single bucket, unchanged
        // the workers' own clocks: every finished sort is charged to the display frame it
        // arrived in, once (they run in parallel, so this is serial-equivalent, not wall-clock)
        let sortMs = 0;
        for (const P of persons) { sortMs += P.sortAccum; P.sortAccum = 0; }
        const basisMs = inferMs - load.mlpMs + sortMs;            // + the off-thread sorts
        return { mlp: load.mlpMs, basis: basisMs, render: t2 - t1,
                 infer: inferMs, sort: sortMs, fk: load.fkMs, merge: mergeMs, drew: true };
    }
    requestAnimationFrame(frame);

    window.__flex = {
        manifest, identity, sequence, rung: rungKey, data: DATA, frames: nFrames, evalFrames: seqJson.eval_frames,
        sharedBytes, identityBytes, fbBits, precision, sortMode, mlpMode, camMode, wire, resolution: [imgW, imgH],
        inflight: exact ? inflight : null, redraw: exact ? redraw : null, burn, drawBurn, mlpBurn, lowp, mpack,
        // the free camera from a script: relative (radians) and absolute (degrees, metres) about the pivot
        orbit(dx, dy) { if (camMode === 'free') orbit(dx, dy); },
        dolly(dz) { if (camMode === 'free') dolly(dz); },
        orbitTo(yawDeg, pitchDeg, r) { if (camMode === 'free') orbitTo(yawDeg, pitchDeg, r); },
        orbitState() { return orbitFrame.state(invert4(viewMatrix)); },
        stats() { return { draws: drawsTotal, updates: updatesTotal, pending: exact ? reqs.length : null, forcedLands }; },
        persons: persons.map((P) => ({ take: P.take, sequence: P.seqName, frames: P.nFrames, phase: P.phase,
                                       slot: P.slot.slice(), offset: P.offset.slice(), wander: +P.wander.toFixed(3),
                                       yaw: +(P.yaw * 180 / Math.PI).toFixed(2) })),
        formation: multi ? formation : null,
        // is the index buffer's order non-decreasing in the keys it was sorted on (exact, or the
        // legacy workers' with several persons)?  `clamped` counts keys pinned to the range's ends
        // (a Gaussian outside the key range; 0 means every key is a real depth)
        sortCheck() {
            if (!multi && !exact) return { ok: true, inversions: 0, n: G };
            let inversions = 0, last = -1;
            for (let i = 0; i < NP * G; i++) {
                const s = mergedOrder[i], k = persons[(s / SLOTS) | 0].keys[s % SLOTS];
                if (k < last) inversions++;
                last = k;
            }
            const clamped = gcounts[0] + gcounts[65535];
            return { ok: inversions === 0 && clamped === 0, inversions, clamped, n: NP * G, mergeMs: +mergeMs.toFixed(3),
                     captureSortMs: +captureSortMs.toFixed(3), captureSortParts: captureSortParts.map((v) => +v.toFixed(3)),
                     pending: reqs.length, forcedLands };
        },
        // ?sort=exact with a ring: does the slot holding the newest geometry hold every person's
        // newest geometry — the bands `copyBands` blitted against a recompute of everyone, bit for
        // bit?  Voids the requests in flight (the recompute goes into the shown slot, which then
        // holds the newest geometry, as after a capture); the loop re-keys on its next frame.
        geomCheck() {
            if (!exact || NBUF < 2) return { ok: true, skipped: true };
            const newest = newestSlot();
            cancelRequests();
            const a = readSlot(newest);
            computePass(true, shown);
            const b = readSlot(shown);
            let mismatched = 0;
            for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) mismatched++;
            return { ok: mismatched === 0, mismatched, of: a.length, newest, shown, persons: NP };
        },
        // the coefficient vector the GPU passes (or infer.js) produced for person p at frame t
        // (clamped to its clip), after the coefficient rule
        readCoefficients(t, p = 0) {
            loadFrames(persons.map((P) => clampT(P, t)));
            if (exact) cancelRequests();  // the orders in flight are void; the next frame re-keys
            computePass(true, shown);     // the geometry follows the frame it just loaded
            return Array.from(readCoefTexture(p));
        },
        // the centres of every person at driving frame t — fp32 xyz, Gaussian g of person p at
        // 3 * (p * G + g) — as base64 (the quality checks of the compute cuts against the plain path)
        readPositionsBase64(t) {
            loadFrames(persons.map((P) => clampT(P, t)));
            if (exact) cancelRequests();
            computePass(true, shown);
            const n = OUT_W * outTexH * NP * 4, out = new Uint32Array(n);
            gl.bindFramebuffer(gl.FRAMEBUFFER, slots[shown].fbo);
            gl.readBuffer(gl.COLOR_ATTACHMENT0);
            gl.readPixels(0, 0, OUT_W, outTexH * NP, gl.RGBA_INTEGER, gl.UNSIGNED_INT, out);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            const f = new Float32Array(out.buffer), xyz = new Float32Array(3 * NP * G);
            for (let p = 0; p < NP; p++) for (let g = 0; g < G; g++) {
                const s = (p * SLOTS + g) * 4, d = 3 * (p * G + g);
                xyz[d] = f[s]; xyz[d + 1] = f[s + 1]; xyz[d + 2] = f[s + 2];
            }
            const bytes = new Uint8Array(xyz.buffer);
            let s = '';
            for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
            return { persons: NP, gaussians: G, b64: btoa(s) };
        },
        rawNeutral: Array.from(P0.rawNeutral),
        // `keepView`: the view as it stands (after orbitTo) instead of the tracked camera
        async capture(t, keepView = false) { capturing = true; try { return await captureFrame(t, keepView); } finally { capturing = false; } },
        async captureBase64(t, keepView = false) {
            const r = await this.capture(t, keepView);
            let s = '';
            for (let i = 0; i < r.rgba.length; i += 0x8000) s += String.fromCharCode.apply(null, r.rgba.subarray(i, i + 0x8000));
            return { width: r.width, height: r.height, b64: btoa(s) };
        },
    };
    diag.log('ready', {
        sharedMB: +(sharedBytes / 1e6).toFixed(1), identityMB: +(identityBytes / 1e6).toFixed(2),
        fbBits, frames: nFrames, rung: rungKey, precision, mlp: mlpMode, sort: sortMode,
        persons: NP, inflight: exact ? inflight : null, lowp, mpack, takes, formation: multi ? formation : null,
    });
    window.__flexReady = true;
    galaTell({ type: 'ready', frames: nFrames });
}

main().catch((err) => {
    console.error(err);
    const m = document.getElementById('message');
    if (m) m.innerText = err.toString();
    const overlay = document.getElementById('loading-overlay');
    if (overlay) overlay.style.display = 'none';
    window.__flexError = err.toString();
    galaTell({ type: 'error', message: err.toString() });
});
