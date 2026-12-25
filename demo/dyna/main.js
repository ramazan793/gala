// The FINAL DynaAvatar UGB student (encoder-free rawtemp regressor on the metric-PCA block
// packages, rungs 535 … 523) in WebGL2.
//
// The reference for every number here is ugb_distillation/web_inference/reference_impl.py, which
// reads the same exported files in numpy and is itself pinned against the torch `--posing v5`
// student that produced eval_paper/renders_full/ours_v2@<rung>_v5_rawtemp*.  If this file and
// reference_impl disagree, this file is wrong.
//
// Per frame:
//   JS       the raw 16-frame SMPL-X window of the driving frame -> x[16, 80] = [window_k, betas, 0]
//            FK on 55 joints -> A[55], into a uniform block with T_neutral, expr and trans
//   P0..P7   the regressor as eight fragment passes writing float bits into R32UI targets:
//            embed.0 (SiLU) · embed.2 · tconv.0 (SiLU) · tconv.2 (SiLU) · trunk.0 partials per
//            window position · sum + b_id (SiLU) · trunk.2 (SiLU) · trunk.4 - c_ref (x int8 fold)
//   pass C   one fragment per Gaussian: the ragged block-local basis sum of every stored group
//            (each Gaussian reads only its own block's components), the teacher's activations,
//            then V5 LBS -> MRT pos/cov RGBA32UI
//   pass K   the exact depth key of every Gaussian from pass C's own centres (RGBA32UI, four 16-bit
//            keys per texel), read back through a pixel-pack buffer + fence (160 KB per person, no
//            stall) and counting-sorted on the main thread one display frame later; pass D then
//            draws that frame's centres with that order — geometry, view and order are always one
//            request's (frameExact)
//   pass D   instanced-quad splats into a float accumulation FBO
//   pass E   background quad (C + T*bg, as the rasteriser composites it) + blit
//
// Gaussians are stored in the exporter's block-sorted order (shared/gaussian_order.bin maps back);
// block b owns the contiguous range [start_b, start_b + n_b) and, per group g, its w_g[b]
// components sit at texel off_g[b] + k*n_b + i (dim channels; the 55-channel skinning group packs
// four scalars per RGBA texel at scalar off + (k*55 + ch)*n_b + i).
//
// The rasteriser is the original Inria diff_gaussian_rasterization the repo renders with
// (gs_renderer.py:928): eps2d 0.3 added to the 2D covariance with no compensation, alpha =
// min(0.99, o * exp(-sigma)) cut at 1/255, colours taken straight from the sigmoid head
// (gs_use_rgb, so no SH is ever evaluated).  ?aa=1 switches on gsplat's compensation for comparison.
//
// Several persons at once (?n=N): every person is a full copy of the per-identity state above —
// its own identity textures, FK, driving sequence and phase — while the bases, the regressor
// weights and the SMPL-X tables are loaded once.  The eight regressor passes run once for all
// persons with their rows stacked (person p owns rows p*16 .. p*16+15, the coefficient texture
// rows p*COEF_H ..); the compute pass draws each person into its own 40-row band of one stacked
// pos/cov target; the key pass keys every band at once, 16-bit depth keys on a range common to
// all persons, and the main thread counting-sorts every person's keys into one front-to-back
// order over the global index space (p*40960 + g); one instanced draw rasterises them all.
// Nothing is precomputed: every person's regressor, basis sum, LBS and sort run on the device,
// per driving frame; a person whose driving frame did not move this display frame keeps its
// rows/band (the regressor passes discard them, its compute band is not redrawn) — the same
// values would be rewritten.  Odd persons are phased half a driving frame off the even ones, so
// the per-frame work spreads over two display frames instead of bursting.
//
// URL parameters:
//   data=<dir>       rung tree, data_r535 … data_r523 (default data_r531)
//   basis=fp32|fp16|int8   basis texture precision (default: the manifest's, fp16)
//   id=<take>        identity (default: first of manifest.identities)
//   seq=<take>       driving sequence (default: the same take)
//   n=<N>            persons at once: the first N identities of the manifest, each driving its own
//                    take, phased 1.7 s (+ half a frame for odd persons) apart, in an auto-fitted
//                    formation (default 1)
//   ids=a,b,c        the persons by name instead of the first N
//   spacing=<m>      formation spacing along the camera's right vector (default 1.7 m)
//   elev=<deg>       the formation camera's pitch down (default 20)
//   cols=<n>         formation columns instead of the auto choice
//   dolly=<m>        camera pulled back by this much instead of the auto fit
//   mlp=gpu|cpu      coefficient regressor in the eight passes (default) or in JS via infer.js
//   coef=deployed|oracle   the regressor's coefficients (default) or the take's ground-truth ones
//                    (shared/oracle/<take>_r<key>.bin, one row per frame: the regressor is skipped
//                    and the row uploaded instead; self-reenactment only)
//   sort=exact|joint|neutral|readback   depth-sort keys (default exact: the compute pass's own centres
//                    through pass K).  The three others are the legacy worker paths kept for
//                    comparison: joint = every Gaussian carried rigidly by its heaviest reference
//                    joint (the 8767 demo's sort; it ignores the xyz basis residual and the LBS
//                    blend and lags the geometry a driving frame, which paints interior Gaussians
//                    over the surface on takes with a big residual), neutral = the rest pose,
//                    readback = the exact centres unpacked in the worker
//   cam=tracked|free tracked eval camera, or an orbit about the pivot (the body, or the formation
//                    centre): any yaw, pitch to ±88°, pinch/wheel to dolly (default tracked)
//   nice_camera_work=<s>   the free camera turns about the pivot by itself, s full turns per 30 s
//                    (a bare flag = 1; 0.5 = a turn a minute; negative turns the other way), at
//                    the fitted camera's pitch and distance (elev, dolly); drag / wheel still steer
//   aa=0|1           anti-aliased rasterisation (default 0 = the repo's path)
//   fb=8|16|32       accumulation buffer bit depth (default 16)
//   bg=<v>           background grey the render composites onto (default: the sequence's)
//   fit=1            canvas fixed at the eval resolution, dpr 1 (headless parity)
//   frame=<t>        freeze on driving-frame index t
//   neutral=1        skip the basis deltas (render phi_ref)
//   canonical=1      skip the LBS (render the canonical mean)
//   dpr, sync, log   render scale, gl.finish() at every profiler bucket boundary (FK+UBO | MLP |
//                    basis+sort | render), POST diagnostics to serve.py /log
//   name=<label>     names this device in the diagnostics (remembered in localStorage)
//   vsync_overr=<F>  the corner fps line only: fps x F/30, at most F (a 30-fps cap reads F); the
//                    /log keeps the measured rate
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

const GROUPS = ['xyz', 'scaling', 'rotation', 'opacity', 'shs', 'skinning'];
const NJ = 55;                       // SMPL-X joints
const OUT_W = 1024;                  // compute-pass target width (the pos/cov and key textures)
const OUT_SHIFT = Math.log2(OUT_W) | 0;
const COEF_W = 4096;                 // coefficient / post / head-bias texture width (K up to 20302)
const WEIGHT_W = 8192;               // regressor weight textures: RGBA16F, four inputs per texel
const ZNEAR = 0.01, ZFAR = 100.0;    // gs_renderer.Camera
const MAX_PITCH = 88 * Math.PI / 180;    // the free camera: any yaw about the pivot, pitch short of the poles
const MIN_ORBIT_R = 0.3;                 // metres; a dolly never passes through the pivot
const NICE_TURN_S = 30;                  // ?nice_camera_work=1: one full turn about the pivot per 30 s
const LADDER = [535, 534, 533, 532, 531, 527, 523];   // probed as data_r<key> when the manifest has no `ladder`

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

// OpenCV pinhole -> GL clip space with the vanilla viewer's conventions (y flipped so that NDC -1
// is the bottom row, z in [0,1]).  gs_renderer.intrinsic_to_projection_matrix mirrors the principal
// point (it puts it at H - cy); that is invisible here because every 4D-DRESS eval camera has
// cx = W/2, cy = H/2, and this form is the one that is right in general.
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

// ───────────────────────────── forward kinematics (posing_fast.fk) ───────────
// pytorch3d's axis_angle_to_matrix, then SMPL's batch_rigid_transform.  The homogeneous coordinate
// of the joint there is ZERO (F.pad(J, [0,0,0,1]) appends a zero), so A only subtracts R_j . J_j
// from the translation column and keeps the bottom row (0,0,0,1) — assuming a one instead leaves
// every attribute exact and puts the posed centres a metre out.
function makeFK(parents, jZero) {
    const n = parents.length;
    const rel = new Float32Array(n * 3);
    for (let j = 0; j < n; j++) {
        rel[3 * j] = jZero[3 * j]; rel[3 * j + 1] = jZero[3 * j + 1]; rel[3 * j + 2] = jZero[3 * j + 2];
        if (j > 0) {
            const p = parents[j];
            rel[3 * j] -= jZero[3 * p]; rel[3 * j + 1] -= jZero[3 * p + 1]; rel[3 * j + 2] -= jZero[3 * p + 2];
        }
    }
    const local = new Float32Array(n * 12);      // per joint: 3 rows of a 3x4
    const glob = new Float32Array(n * 12);
    // out: [n, 12] rows of A's top 3x4, the layout the uniform block expects
    return function fk(aa, out) {
        for (let j = 0; j < n; j++) {
            const x = aa[3 * j], y = aa[3 * j + 1], z = aa[3 * j + 2];
            const angle = Math.hypot(x, y, z);
            const half = angle * 0.5;
            // pytorch3d's small-angle branch, verbatim
            const sinOver = angle < 1e-6 ? 0.5 - (angle * angle) / 48.0 : Math.sin(half) / angle;
            const qw = Math.cos(half), qx = x * sinOver, qy = y * sinOver, qz = z * sinOver;
            const twoS = 2.0 / (qw * qw + qx * qx + qy * qy + qz * qz);
            const o = j * 12;
            local[o] = 1 - twoS * (qy * qy + qz * qz);
            local[o + 1] = twoS * (qx * qy - qz * qw);
            local[o + 2] = twoS * (qx * qz + qy * qw);
            local[o + 3] = rel[3 * j];
            local[o + 4] = twoS * (qx * qy + qz * qw);
            local[o + 5] = 1 - twoS * (qx * qx + qz * qz);
            local[o + 6] = twoS * (qy * qz - qx * qw);
            local[o + 7] = rel[3 * j + 1];
            local[o + 8] = twoS * (qx * qz - qy * qw);
            local[o + 9] = twoS * (qy * qz + qx * qw);
            local[o + 10] = 1 - twoS * (qx * qx + qy * qy);
            local[o + 11] = rel[3 * j + 2];
        }
        glob.set(local.subarray(0, 12));
        for (let j = 1; j < n; j++) {
            const a = parents[j] * 12, b = j * 12, c = j * 12;
            for (let r = 0; r < 3; r++) {
                const a0 = glob[a + 4 * r], a1 = glob[a + 4 * r + 1], a2 = glob[a + 4 * r + 2];
                glob[c + 4 * r] = a0 * local[b] + a1 * local[b + 4] + a2 * local[b + 8];
                glob[c + 4 * r + 1] = a0 * local[b + 1] + a1 * local[b + 5] + a2 * local[b + 9];
                glob[c + 4 * r + 2] = a0 * local[b + 2] + a1 * local[b + 6] + a2 * local[b + 10];
                glob[c + 4 * r + 3] = a0 * local[b + 3] + a1 * local[b + 7] + a2 * local[b + 11]
                                    + glob[a + 4 * r + 3];
            }
        }
        for (let j = 0; j < n; j++) {
            const o = j * 12, jx = jZero[3 * j], jy = jZero[3 * j + 1], jz = jZero[3 * j + 2];
            for (let r = 0; r < 3; r++) {
                out[o + 4 * r] = glob[o + 4 * r];
                out[o + 4 * r + 1] = glob[o + 4 * r + 1];
                out[o + 4 * r + 2] = glob[o + 4 * r + 2];
                out[o + 4 * r + 3] = glob[o + 4 * r + 3]
                    - (glob[o + 4 * r] * jx + glob[o + 4 * r + 1] * jy + glob[o + 4 * r + 2] * jz);
            }
        }
        return out;
    };
}

// ───────────────────────────── depth-sort worker (the legacy ?sort=joint|neutral|readback) ─────
// The default ?sort=exact never creates a worker: the key pass keys the compute pass's own centres
// (see exactSort).  These modes are kept for comparison.  ?sort=joint: every Gaussian is rigidly
// carried by its single heaviest reference weight (identity_sort.bin), whose neutral-posed centre
// is precomputed once — off by the xyz basis residual and the 55-joint blend (up to 21 cm on
// 00152_outer_16), and the order arrives a driving frame late.  ?sort=neutral sorts the rest pose,
// ?sort=readback reads the compute pass back and sorts the exact centres in the worker.
function createWorker(self) {
    let G = 0, jointPos = null, neutralPos = null, dom = null, deformed = null, mode = 'joint';
    let lastProj = [], positionsDirty = true, sortRunning = false, pendingView = null;
    let sizeList = null, counts0 = null, starts0 = null;
    let base = 0;      // this person's first slot in the stacked pos/cov textures (p * 40960)
    // `keys` mode (several persons): the worker does the deform and the 16-bit depth keys only, on
    // the common depth range the main thread sends (dmin, dscale), and the main thread counting-
    // sorts every person's keys together — one order across persons, not a concatenation.
    let keysMode = false;

    function init(msg) {
        G = msg.G; mode = msg.mode; base = msg.base || 0; keysMode = !!msg.keys;
        jointPos = new Float32Array(msg.jointPos);
        neutralPos = new Float32Array(msg.neutralPos);
        dom = new Uint8Array(msg.dom);
        deformed = neutralPos.slice();
        positionsDirty = true;
    }

    function deform(A, trans) {
        for (let g = 0; g < G; g++) {
            const o = dom[g] * 12, p = 3 * g;
            const x = jointPos[p], y = jointPos[p + 1], z = jointPos[p + 2];
            deformed[p] = A[o] * x + A[o + 1] * y + A[o + 2] * z + A[o + 3] + trans[0];
            deformed[p + 1] = A[o + 4] * x + A[o + 5] * y + A[o + 6] * z + A[o + 7] + trans[1];
            deformed[p + 2] = A[o + 8] * x + A[o + 9] * y + A[o + 10] * z + A[o + 11] + trans[2];
        }
    }

    // `startedAt` is the worker's own clock reading from the moment this frame's message was picked
    // up, so `sortMs` covers the whole off-thread cost — the dominant-joint deform (or the readback
    // unpack) plus the counting sort — and not only the counting sort.  main.js folds the most
    // recent one into the "Basis + sort" line; see README, "The profiler block", for why an
    // off-thread cost is added into a main-thread sum and what that makes the sum mean.
    // every reply carries the request's `req` (the main thread awaits exact requests) and, in keys
    // mode, its `epoch` (the view + range the keys were made on)
    function runSort(pos, msg, startedAt) {
        if (!pos) return;
        const view = msg.view, frameId = msg.frameId, req = msg.req;
        if (keysMode) {
            // no skip path: a key set is only comparable with the others' on the same range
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
            const d = lastProj[2] * view[2] + lastProj[6] * view[6] + lastProj[10] * view[10];
            if (Math.abs(d - 1) < 0.01) {
                self.postMessage({ sorted: true, frameId, req, skipped: true, sortMs: performance.now() - startedAt });
                return;
            }
        }
        let maxDepth = -Infinity, minDepth = Infinity;
        if (!sizeList) { sizeList = new Int32Array(G); counts0 = new Uint32Array(65536); starts0 = new Uint32Array(65536); }
        for (let i = 0; i < G; i++) {
            const depth = ((view[2] * pos[3 * i] + view[6] * pos[3 * i + 1] + view[10] * pos[3 * i + 2]) * 4096) | 0;
            sizeList[i] = depth;
            if (depth > maxDepth) maxDepth = depth;
            if (depth < minDepth) minDepth = depth;
        }
        const depthInv = 65535 / Math.max(maxDepth - minDepth, 1);
        counts0.fill(0);
        for (let i = 0; i < G; i++) { sizeList[i] = ((sizeList[i] - minDepth) * depthInv) | 0; counts0[sizeList[i]]++; }
        starts0[0] = 0;
        for (let i = 1; i < 65536; i++) starts0[i] = starts0[i - 1] + counts0[i - 1];
        const depthIndex = new Uint32Array(G);
        for (let i = 0; i < G; i++) depthIndex[starts0[sizeList[i]]++] = i + base;
        lastProj = view; positionsDirty = false;
        const sortMs = performance.now() - startedAt;
        self.postMessage({ depthIndex, frameId, req, sortMs }, [depthIndex.buffer]);
    }

    function throttled() {
        if (sortRunning || !pendingView) return;
        sortRunning = true;
        const msg = pendingView; pendingView = null;
        const startedAt = performance.now();
        let pos = neutralPos;
        if (msg.exact) { pos = new Float32Array(msg.exact); positionsDirty = true; }
        else if (mode === 'joint' && msg.A) { deform(new Float32Array(msg.A), msg.trans); pos = deformed; positionsDirty = true; }
        else if (keysMode && msg.trans) {
            // ?sort=neutral with several persons: the rest pose at the person's formation slot
            const tr = msg.trans;
            for (let i = 0; i < 3 * G; i += 3) {
                deformed[i] = neutralPos[i] + tr[0]; deformed[i + 1] = neutralPos[i + 1] + tr[1]; deformed[i + 2] = neutralPos[i + 2] + tr[2];
            }
            pos = deformed; positionsDirty = true;
        }
        runSort(pos, msg, startedAt);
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
// (o*nIn + i) >> 2 (nIn a multiple of 4, in the re-ordered column layouts infer.js builds); inputs
// are the previous pass's R32UI target read as a grid (i, t); every target is R32UI float bits
// (float render targets need EXT_color_buffer_float, which a phone may not have).
//   mode 'dense'  : s = b[o] + sum_i in[t, i] W[o, i]                     (embed.0/.2, trunk.2/.4)
//   mode 'conv'   : s = b[o] + sum_tap sum_i in[t+tap-1, i] W[o, tap*C + i]   zero padded in t
//   mode 'trunk0' : s = sum_ch in[t, ch] W[o, t*C + ch]                   the partial of position t
//   mode 'sum'    : s = b[o] + sum_t in[o, t]                             b = b_id
// `flat` targets index o = y*COEF_W + x (the coefficient layout, K may exceed the texture width).
//
// Persons are stacked along y: a target holds `rpp` rows per person (16 window positions for
// P0..P4, one for the sum and trunk.2, COEF_H for the flat head), so row y belongs to person
// y / rpp at local row y - p*rpp.  The convolutions zero-pad inside the person's own 16 rows, the
// sum reads its person's 16 partials, b_id is per person (`biasPerPerson`: texel (o, p)), and the
// head's `post` texture is stacked the same way as its target.  With one person this is the
// single-person shader exactly (p = 0 everywhere).
//
// `packed` (?mpack=1, exact): the activations travel four per RGBA32UI texel — texel (x, y) holds
// outputs 4x..4x+3 of row y — and every fragment of a packed target computes those four outputs
// against one input fetch per four inputs (the weight rows o..o+3 sit NIN/4 texels apart), so
// the eight passes read about a quarter of the texels (each output's own sum keeps its order:
// bit-identical per output).  The head's flat coefficient target stays R32UI; it reads trunk.2
// packed.
function mlpFragmentShaderSource(o) {
    const wshift = Math.log2(WEIGHT_W) | 0;
    const NT = o.nT || 1, RPP = o.rpp || 1;
    // packed inputs (mpack); four outputs per fragment: a hidden target under mpack, the head's
    // coefficient target under cubo (texel x of row t = coefficients t*COEF_W + 4x .. +3)
    const P4 = !!o.packed, V4 = o.flat ? !!o.cpack : P4;
    // one input group of four against this fragment's output row(s) of the weights
    const mac = (q, x) => (V4
        ? `{ vec4 x4 = ${x}; int q = ${q}; s.x += dot(w4(q), x4); s.y += dot(w4(q + STR), x4); s.z += dot(w4(q + 2 * STR), x4); s.w += dot(w4(q + 3 * STR), x4); }`
        : `s += dot(w4(${q}), ${x});`);
    const body = {
        dense: `
    int base = o * (NIN / 4);
    for (int i = 0; i < NIN; i += 4) ${mac('base + (i >> 2)', 'in4(i, irow)')}`,
        conv: `
    int base = o * (NIN / 4);
    for (int tap = 0; tap < ${o.taps}; tap++) {
        int tt = t + tap - ${(o.taps - 1) / 2};
        if (tt < 0 || tt >= ${NT}) continue;
        int b0 = base + tap * (C / 4);
        for (int i = 0; i < C; i += 4) ${mac('b0 + (i >> 2)', 'in4(i, row0 + tt)')}
    }`,
        trunk0: `
    int base = o * (NIN / 4) + t * (C / 4);
    for (int i = 0; i < C; i += 4) ${mac('base + (i >> 2)', 'in4(i, irow)')}`,
        sum: V4 ? `
    for (int tt = 0; tt < ${NT}; tt++) s += in4(o, p * ${NT} + tt);` : `
    for (int tt = 0; tt < ${NT}; tt++) s += inAt(o, p * ${NT} + tt);`,
    }[o.mode];
    const BP = o.biasPerPerson ? 'p' : '0';
    const bias4 = o.noBias ? 'vec4(0.0)'
        : `vec4(texelFetch(u_b, ivec2(o, ${BP}), 0).r, texelFetch(u_b, ivec2(o + 1, ${BP}), 0).r, texelFetch(u_b, ivec2(o + 2, ${BP}), 0).r, texelFetch(u_b, ivec2(o + 3, ${BP}), 0).r)`;
    return `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
uniform sampler2D u_w, u_b;
uniform usampler2D u_in;
uniform sampler2D u_post;       // (c_ref, int8 coefficient fold) — the last pass only
uniform int u_pmask;            // several persons: bit p set = person p's driving frame moved
layout(location = 0) out uvec4 outV;
const int NIN = ${o.nIn};
const int C = ${o.ch || 4};
const int STR = ${o.nIn / 4};   // one weight row in texels
vec4 w4(int idx) { return texelFetch(u_w, ivec2(idx & ${WEIGHT_W - 1}, idx >> ${wshift}), 0); }
${P4 ? `vec4 in4(int i, int t) { return uintBitsToFloat(texelFetch(u_in, ivec2(i >> 2, t), 0)); }
float inAt(int i, int t) { return in4(i, t)[i & 3]; }`
     : `float inAt(int i, int t) { return uintBitsToFloat(texelFetch(u_in, ivec2(i, t), 0).r); }
vec4 in4(int i, int t) { return vec4(inAt(i, t), inAt(i + 1, t), inAt(i + 2, t), inAt(i + 3, t)); }`}
void main() {
    int y = int(gl_FragCoord.y);
    int p = y / ${RPP};                 // the person: RPP stacked rows each
    int t = y - p * ${RPP};             // the row inside the person's band
    int row0 = p * ${RPP};
${o.masked ? '    if (((u_pmask >> p) & 1) == 0) discard;   // unchanged person: its rows keep their values\n' : ''}${o.flat && V4 ? `    int x4 = int(gl_FragCoord.x) * 4;
    int o = t * ${COEF_W} + x4;         // this fragment's coefficients o..o+3
    int irow = p;                       // the head reads trunk.2's one row per person
    if (o >= ${o.nOut}) { outV = uvec4(0u); return; }
    vec4 s = vec4(texelFetch(u_b, ivec2(x4, t), 0).r, texelFetch(u_b, ivec2(x4 + 1, t), 0).r, texelFetch(u_b, ivec2(x4 + 2, t), 0).r, texelFetch(u_b, ivec2(x4 + 3, t), 0).r);`
         : o.flat ? `    int o = t * ${COEF_W} + int(gl_FragCoord.x);
    int irow = p;                       // the head reads trunk.2's one row per person
    if (o >= ${o.nOut}) { outV = uvec4(0u); return; }
    float s = texelFetch(u_b, ivec2(int(gl_FragCoord.x), t), 0).r;`
         : V4 ? `    int o = int(gl_FragCoord.x) * 4;   // this fragment's outputs o..o+3
    int irow = y;
    vec4 s = ${bias4};`
         : `    int o = int(gl_FragCoord.x);
    int irow = y;
    float s = ${o.noBias ? '0.0' : `texelFetch(u_b, ivec2(o, ${BP}), 0).r`};`}
${body}
${o.silu ? '    s = s / (1.0 + exp(-s));' : ''}
${o.post ? (V4 ? `    for (int c = 0; c < 4; c++) { vec2 pc = texelFetch(u_post, ivec2(x4 + c, y), 0).rg; s[c] = o + c < ${o.nOut} ? (s[c] - pc.r) * pc.g : 0.0; }`
                : '    vec2 pc = texelFetch(u_post, ivec2(gl_FragCoord.xy), 0).rg; s = (s - pc.r) * pc.g;') : ''}
    outV = ${V4 ? 'floatBitsToUint(s)' : 'uvec4(floatBitsToUint(s), 0u, 0u, 0u)'};
}`;
}

// The compute pass: one fragment per Gaussian.  Reconstructs the stored attribute groups from
// their ragged block-local bases, applies dyna_teacher.activate, then posing_fast.pose_v5 in the
// same fragment.
//
// Two things make this fit a phone.  Fifteen samplers, because WebGL2 only guarantees sixteen: the
// exporter interleaves phi_ref with mean_ref/blend_offset, w_jac with w_field_ref, query_points with
// the mask bits and the sparse expression slot.  And the 55-weight vector never exists: L1
// normalisation is linear, so S, T1 and T2 accumulate unnormalised in one pass over the joints and
// are divided at the end — 32 accumulator floats instead of a 55-float local array that would spill.
//
// Block table: the uniform block `Blocks` carries, per (group slot, block), (texel_off, width,
// coef_off, n_b), and the block starts; a Gaussian's block id comes from block_index.bin and its
// local index is gid - start.  Every loop bound below is that block's own width.
//
// The cuts of the LBS loop, for a phone whose compute pass pays for the bytes it pulls through
// the texture path (README "The depth sort", the phone paragraph).  `lowp` keeps the loop's
// scalars (the weights, the ds sum) and the 16-bit table samplers in mediump (the positions, the
// accumulators and the L1 norm stay highp; 0.003 mm).
//
// Exact cuts (the same arithmetic, fewer texel fetches): `pack4` reads the skinning basis and
// the reference skinning table four joints per texel (`[k][j>>2][g]` RGBA texels repacked at load,
// the block's texel offset in the Blocks UBO; the dense loop runs over the 14 joint groups and
// fetches one basis texel per (k, group) instead of one per (k, joint), 318 -> 81 for the mean
// block) and `sfix` walks the fixed (hands/face) Gaussians' nonzero w_orig entries only (an
// RGBA32UI table of (joint << 16 | half bits), `fixK` entries per Gaussian) instead of all 55.
// A third, `vskip`, fetches a free Gaussian's v5 texel only for the joints where it is nonzero
// (70 % of the table is exact zeros; a 55-bit per-person mask, u_vmask RG32UI, fetched once per
// Gaussian) — a zero texel gives wf = 0 either way.
// `pack3` packs the vec3 bases (xyz, shs) four components per three RGBA texels (an RGB texture
// is RGBA on the GPU; the block sum keeps its k order).  `cubo` serves the person's coefficients
// from a uniform block instead of the texture: the block sums' reads are block-uniform, so they
// leave the per-lane texture path for the constant path.
function computeFragmentShaderSource(m, shared, baseTexels, precision, { lowp = 0, pack4 = false, pack3 = false, sfix = false, fixK = 0, cpack = false, vskip = false, cubo = 0 } = {}) {
    const W = m.basis_tex_width;
    // lowp: the fetched tables and what is computed straight from them (v5, wf, sk, the ds sum)
    // in mediump.  The per-joint weight, the six accumulators, S (one scalar, the L1 norm the
    // whole position is divided by) and the final rows stay highp: an fp16 S is a 1e-3 scale
    // error on the world position, 1-2 mm at the body's distance from the origin (mediump
    // accumulators measured 1.2-2.7 mm and were dropped).
    const LP1 = lowp ? 'mediump' : 'highp';
    const shift = Math.log2(W) | 0;
    if ((1 << shift) !== W) throw new Error('basis texture width must be a power of two');
    const BW = m.base_tex_width, bshift = Math.log2(BW) | 0;
    if ((1 << bshift) !== BW) throw new Error('identity texture width must be a power of two');
    const cshift = Math.log2(COEF_W) | 0;
    const NB = m.blocks.n_blocks, NB4 = Math.ceil(NB / 4) * 4;
    const stored = {};
    for (const g of GROUPS) stored[g] = !!m.groups[g].stored;
    const slot = (g) => GROUPS.indexOf(g) * NB;
    const plane = (g) => (m.int8 && m.int8.gscale_groups ? m.int8.gscale_groups.indexOf(g) : -1);
    const gsc = (g) => (precision === 'int8' && plane(g) >= 0 ? `gscale(${plane(g)})` : '1.0');
    // the ragged block-local sum of a dim <= 4 group: sum_k c[coef_off + k] * B[off + k*n_b + lb]
    // (cpack: the coefficients four per texel — one fetch per four k, the block's offset is not
    // aligned so the texel rolls over inside the loop; block-uniform, no divergence)
    // pack3 (the vec3 groups): four components' xyz in three RGBA texels — texel off3 + (3*(k>>2)
    // + t)*n_b + lb holds scalars 4t..4t+3 of the group's twelve; the k order of the sum is kept
    const cNext = `ci++; if ((ci & 3) == 0 && ci < B.z + B.y) c4 = coef4(ci);`;
    const cTake = (v) => (cpack ? `float ${v} = uintBitsToFloat(c4[ci & 3]); ${cNext}` : '');
    const cAt = (v, i) => (cpack ? v : `coefAt(B.z + k${i ? ` + ${i}` : ''})`);
    const blockSum3 = (g, tex) => `
        {
            ivec4 B = u_blk[${slot(g)} + blk];
            vec3 d = vec3(0.0);
            int a = B.x + lb;${cpack ? `
            int ci = B.z;
            uvec4 c4 = coef4(ci);` : ''}
            for (int k = 0; k < B.y; k += 4) {
                vec4 t0 = texelFetch(${tex}, tc(a), 0), t1 = texelFetch(${tex}, tc(a + B.w), 0), t2 = texelFetch(${tex}, tc(a + 2 * B.w), 0);
                a += 3 * B.w;
                ${cTake('c0')}${cTake('c1')}${cTake('c2')}${cTake('c3')}
                d += ${cAt('c0', 0)} * t0.xyz;
                if (k + 1 < B.y) d += ${cAt('c1', 1)} * vec3(t0.w, t1.xy);
                if (k + 2 < B.y) d += ${cAt('c2', 2)} * vec3(t1.zw, t2.x);
                if (k + 3 < B.y) d += ${cAt('c3', 3)} * t2.yzw;
            }
            phi_${g} += d * ${gsc(g)};
        }`;
    const blockSum = (g, tex, swz, T) => !stored[g] ? '' : pack3 && m.groups[g].channels === 3 ? blockSum3(g, tex) : `
        {
            ivec4 B = u_blk[${slot(g)} + blk];
            ${T} d = ${T}(0.0);${cpack ? `
            int ci = B.z;
            uvec4 c4 = coef4(ci);
            for (int k = 0; k < B.y; k++) {
                d += uintBitsToFloat(c4[ci & 3]) * texelFetch(${tex}, tc(B.x + k * B.w + lb), 0)${swz};
                ci++;
                if ((ci & 3) == 0 && k + 1 < B.y) c4 = coef4(ci);
            }` : `
            for (int k = 0; k < B.y; k++) d += coefAt(B.z + k) * texelFetch(${tex}, tc(B.x + k * B.w + lb), 0)${swz};`}
            phi_${g} += d * ${gsc(g)};
        }`;
    const skinW = stored.skinning ? Math.max(...m.groups.skinning.widths) : 0;
    const skinArray = stored.skinning && skinW <= 32;     // wider blocks re-fetch the coefficients per joint
    const CLIP = shared.activation.clip_scaling;
    const UP = shared.activation.upper_body_scaling_max;
    const M = shared.expr_supported_gaussians, EDIM = shared.expr_dim;
    const NO_SLOT = shared.no_expr_slot;
    if (EDIM % 4) throw new Error(`expression dimension ${EDIM} is not a multiple of 4`);
    // ── the LBS loop, assembled from: the accumulate of joint j's weight `w`, the free (posed)
    // weight, the fixed weight, and the loop shapes ──
    const NG = Math.ceil(NJ / 4);                        // joint groups of four (pack4)
    const cs = skinArray ? 'cskin[k]' : 'coefAt(BS.z + k)';
    if (sfix && (fixK <= 0 || fixK % 4)) throw new Error(`sfix: ${fixK} entries per Gaussian is not a positive multiple of 4`);
    const accum = `
            S += w;
            int o = j * 3;
            highp vec4 n0 = u_Tn[o], n1 = u_Tn[o + 1], n2 = u_Tn[o + 2];
            highp vec4 a0 = u_A[o], a1 = u_A[o + 1], a2 = u_A[o + 2];
            t1r0 += w * n0; t1r1 += w * n1; t1r2 += w * n2;
            t2r0 += w * a0; t2r1 += w * a1; t2r2 += w * a2;`;
    // joint j's skinning-basis delta: scalar layout off + (k*55 + j)*n_b + lb, four scalars per
    // RGBA texel; pack4 layout texel off4 + (k*14 + (j>>2))*n_b + lb, channel j & 3
    const dsJoint = !stored.skinning ? '' : `
                if (u_deform == 1) {
                    ${LP1} float ds = 0.0;
                    for (int k = 0; k < BS.y; k++) {${pack4 ? `
                        int idx = BS.x + (k * ${NG} + (j >> 2)) * BS.w + lb;
                        ds += ${cs} * texelFetch(u_bskin, tc(idx), 0)[j & 3];` : `
                        int idx = BS.x + (k * ${NJ} + j) * BS.w + lb;
                        ds += ${cs} * texelFetch(u_bskin, tc(idx >> 2), 0)[idx & 3];`}
                    }
                    sk += ds * ${gsc('skinning')};
                }`;
    const skJoint = pack4 ? `texelFetch(u_skin, tc((j >> 2) * G + gid), 0)[j & 3]` : `texelFetch(u_skin, tc(j * G + gid), 0).r`;
    // vskip: the fetch (and the weight) only for the joints set in the Gaussian's v5 mask `vm`;
    // an `if`, not a select, so the fetch is not speculated for the zero joints
    const wFree = (skExpr) => (vskip ? `
                ${LP1} float wf = 0.0;
                if (((j < 32 ? vm.x >> uint(j) : vm.y >> uint(j - 32)) & 1u) != 0u) {
                    ${LP1} vec4 v5 = texelFetch(u_v5, tc(j * G + gid), 0);
                    wf = max(v5.w + dot(v5.xyz, dml), 0.0);
                }
                w = abs(wf + 0.1 * ${skExpr});` : `
                ${LP1} vec4 v5 = texelFetch(u_v5, tc(j * G + gid), 0);
                ${LP1} float wf = max(v5.w + dot(v5.xyz, dml), 0.0);
                w = abs(wf + 0.1 * ${skExpr});`);
    const vmaskFetch = vskip ? `
        uvec2 vm = texelFetch(u_vmask, tc(gid), 0).xy;` : '';
    const wFixed = `w = texelFetch(u_worig, tc(j * G + gid), 0).r;`;
    // the per-joint body: the weight, then the accumulate.  `sfix` handles the fixed Gaussians in
    // an outer branch, so the free body carries no isFix test there.
    const perJoint = (free) => (sfix ? `
            highp float w;
            {${free}
            }${accum}` : `
            highp float w;
            if (isFix) {
                ${wFixed}
            } else {${free}
            }${accum}`);
    const freeScalar = `
                ${LP1} float sk = ${skJoint};${dsJoint}${wFree('sk')}`;
    // the joint loop around a per-joint body: the 14 groups of four (pack4: one basis texel per
    // (k, group), one skin texel per group) or the 55 joints
    let loop;
    if (pack4) loop = `${vmaskFetch}
        for (int jg = 0; jg < ${NG}; jg++) {
            ${LP1} vec4 sk4 = vec4(0.0);
            ${sfix ? '{' : 'if (!isFix) {'}
                sk4 = texelFetch(u_skin, tc(jg * G + gid), 0);${!stored.skinning ? '' : `
                if (u_deform == 1) {
                    ${LP1} vec4 ds4 = vec4(0.0);
                    int a = BS.x + jg * BS.w + lb;
                    for (int k = 0; k < BS.y; k++) { ds4 += ${cs} * texelFetch(u_bskin, tc(a), 0); a += ${NG} * BS.w; }
                    sk4 += ds4 * ${gsc('skinning')};
                }`}
            }
            for (int c = 0; c < 4; c++) {
                int j = jg * 4 + c;
${NJ % 4 ? `                if (j >= ${NJ}) break;\n` : ''}${perJoint(wFree('sk4[c]'))}
            }
        }`;
    else loop = `${vmaskFetch}
        for (int j = 0; j < ${NJ}; j++) {
${perJoint(freeScalar)}
        }`;
    // sfix: the fixed Gaussians' nonzero entries (joint << 16 | half bits, four per RGBA32UI texel
    // at (e >> 2) * G + gid, zero-weight padding), the free Gaussians' loop otherwise
    const lbsLoop = !sfix ? loop : `
        if (isFix) {
            for (int e = 0; e < ${fixK / 4}; e++) {
                uvec4 e4 = texelFetch(u_fix, tc(e * G + gid), 0);
                for (int c = 0; c < 4; c++) {
                    int j = int(e4[c] >> 16);
                    highp float w = unpackHalf2x16(e4[c] & 0xffffu).x;${accum}
                }
            }
        } else {${loop}
        }`;

    return `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;

uniform sampler2D u_base;      // identity_base   RGBA32F, 5 texels/Gaussian: phi_ref, mean_ref, blend_offset
uniform sampler2D u_geom;      // shared_geom     RGBA32F, (query_points.xyz, mask | slot << 3)
uniform ${LP1} sampler2D u_v5;        // identity_v5     RGBA16F, 55 planes of (w_jac.xyz, w_field_ref)
uniform ${LP1} sampler2D u_skin;      // identity_skin   R16F,    55 planes of the reference skinning attribute
${sfix ? 'uniform highp usampler2D u_fix;      // sfix: RGBA32UI, the fixed Gaussians\' nonzero w_orig entries (joint << 16 | half bits)'
       : `uniform ${LP1} sampler2D u_worig;     // shared_w_orig   R16F,    55 planes of nearest-vertex weights`}
uniform sampler2D u_expr;      // shared_expr_dirs RGB16F,  sparse blendshapes, idx = e*M + slot
uniform sampler2D u_bxyz, u_bscl, u_brot, u_bopa, u_bshs;   // ragged block-contiguous bases
uniform ${LP1} sampler2D u_bskin;     // the 55-channel skinning basis, four scalars per texel
uniform ${LP1} sampler2D u_gscale;    // int8 per-Gaussian scale, one plane per stored group
uniform usampler2D u_coef;     // coefficients as float bits, COEF_W wide
uniform usampler2D u_block;    // block id per Gaussian (R16UI)
${vskip ? 'uniform highp usampler2D u_vmask;  // vskip: RG32UI, per Gaussian the 55-bit mask of the joints with a nonzero v5 texel (bit j, .x = 0..31, .y = 32..54)' : ''}

layout(std140) uniform Ident { vec4 u_Tn[${3 * NJ}]; };
layout(std140) uniform Frame { vec4 u_A[${3 * NJ}]; vec4 u_expr_c[${EDIM / 4}]; vec4 u_trans; };
layout(std140) uniform Blocks { ivec4 u_blk[${6 * NB}]; ivec4 u_bstart[${NB4 / 4}]; };

uniform int u_int8, u_deform, u_pose;
uniform int u_coefRow;         // this person's first row of the stacked coefficient texture
uniform int u_outRow;          // this person's first row of the stacked pos/cov targets (the viewport's)
layout(location = 0) out uvec4 outPos;
layout(location = 1) out uvec4 outCov;

const int G = ${m.num_gaussians};
int gid;

ivec2 tc(int i) { return ivec2(i & ${W - 1}, i >> ${shift}); }
${cubo ? `layout(std140) uniform Coef { uvec4 u_cf[${cubo}]; };   // cubo: this person's coefficients as float bits, four per uvec4
uvec4 coef4(int i) { return u_cf[i >> 2]; }
float coefAt(int i) { return uintBitsToFloat(coef4(i)[i & 3]); }`
       : cpack ? `uvec4 coef4(int i) { return texelFetch(u_coef, ivec2((i & ${COEF_W - 1}) >> 2, (i >> ${cshift}) + u_coefRow), 0); }   // coefficients i & ~3 .. +3
float coefAt(int i) { return uintBitsToFloat(coef4(i)[i & 3]); }`
       : `float coefAt(int i) { return uintBitsToFloat(texelFetch(u_coef, ivec2(i & ${COEF_W - 1}, (i >> ${cshift}) + u_coefRow), 0).r); }`}
float gscale(int p) { return u_int8 == 1 ? texelFetch(u_gscale, tc(p * G + gid), 0).r : 1.0; }

// posing_fast's CUDA-graph-safe matrix_to_quaternion (pytorch3d's, real part first): four
// candidates, the largest wins, the sign is fixed to w >= 0.  A near-tie can flip the sign against
// torch; R(-q) = R(q), so the rasteriser cannot tell.
vec4 mat2quat(mat3 m) {
    float m00 = m[0][0], m01 = m[1][0], m02 = m[2][0];
    float m10 = m[0][1], m11 = m[1][1], m12 = m[2][1];
    float m20 = m[0][2], m21 = m[1][2], m22 = m[2][2];
    vec4 s = vec4(1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22,
                  1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22);
    vec4 qa = sqrt(max(s, 0.0));
    float mx = max(max(qa.x, qa.y), max(qa.z, qa.w));
    vec4 q;
    if (qa.x >= mx)      q = vec4(qa.x * qa.x, m21 - m12, m02 - m20, m10 - m01);
    else if (qa.y >= mx) q = vec4(m21 - m12, qa.y * qa.y, m10 + m01, m02 + m20);
    else if (qa.z >= mx) q = vec4(m02 - m20, m10 + m01, qa.z * qa.z, m12 + m21);
    else                 q = vec4(m10 - m01, m20 + m02, m21 + m12, qa.w * qa.w);
    q /= 2.0 * max(mx, 0.1);
    return q.x < 0.0 ? -q : q;
}

vec4 quatMul(vec4 a, vec4 b) {
    return vec4(a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
                a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
                a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
                a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x);
}

void main() {
    gid = (int(gl_FragCoord.y) - u_outRow) * ${OUT_W} + int(gl_FragCoord.x);
    if (gid >= G) { outPos = uvec4(0u); outCov = uvec4(0u); return; }

    int bi = gid * ${baseTexels};
    vec4 b0 = texelFetch(u_base, ivec2( bi      & ${BW - 1}, (bi)     >> ${bshift}), 0);
    vec4 b1 = texelFetch(u_base, ivec2((bi + 1) & ${BW - 1}, (bi + 1) >> ${bshift}), 0);
    vec4 b2 = texelFetch(u_base, ivec2((bi + 2) & ${BW - 1}, (bi + 2) >> ${bshift}), 0);
    vec4 b3 = texelFetch(u_base, ivec2((bi + 3) & ${BW - 1}, (bi + 3) >> ${bshift}), 0);
    vec4 b4 = texelFetch(u_base, ivec2((bi + 4) & ${BW - 1}, (bi + 4) >> ${bshift}), 0);
    vec3 phi_xyz      = b0.xyz;
    vec3 phi_scaling  = vec3(b0.w, b1.x, b1.y);
    vec4 phi_rotation = vec4(b1.z, b1.w, b2.x, b2.y);
    float phi_opacity = b2.z;
    vec3 phi_shs      = vec3(b2.w, b3.x, b3.y);
    vec3 mean_ref     = vec3(b3.z, b3.w, b4.x);
    vec3 blend_offset = b4.yzw;

    vec4 geom = texelFetch(u_geom, tc(gid), 0);
    int packed = int(geom.w);
    bool isFix       = (packed & 1) != 0;      // hands/face: W comes straight from w_orig
    bool isConstrain = (packed & 2) != 0;      // identity rotation
    bool isUpper     = (packed & 4) != 0;      // scaling clamped harder
    int slot = packed >> 3;

    // this Gaussian's block and its index inside the block's contiguous range
    int blk = int(texelFetch(u_block, tc(gid), 0).r);
    int lb = gid - u_bstart[blk >> 2][blk & 3];
${stored.skinning ? `    ivec4 BS = u_blk[${slot('skinning')} + blk];` : ''}
${skinArray ? `    ${LP1} float cskin[${skinW}];` : ''}

    if (u_deform == 1) {
${blockSum('xyz', 'u_bxyz', '.xyz', 'vec3')}
${blockSum('scaling', 'u_bscl', '.xyz', 'vec3')}
${blockSum('rotation', 'u_brot', '', 'vec4')}
${blockSum('opacity', 'u_bopa', '.r', 'float')}
${blockSum('shs', 'u_bshs', '.xyz', 'vec3')}
${!skinArray ? '' : cpack ? `        {
            int ci = BS.z;
            uvec4 c4 = coef4(ci);
            for (int k = 0; k < BS.y; k++) { cskin[k] = uintBitsToFloat(c4[ci & 3]); ci++; if ((ci & 3) == 0 && k + 1 < BS.y) c4 = coef4(ci); }
        }` : `        for (int k = 0; k < BS.y; k++) cskin[k] = coefAt(BS.z + k);`}
    }

    // dyna_teacher.activate: sigmoid / exp with the clip / sigmoid / l2-normalise, and the extra
    // upper-body clamp.  offset_xyz is the identity activation.
    vec3 scaling = exp(phi_scaling);
${CLIP === null ? '' : `    scaling = clamp(scaling, 0.0, ${CLIP.toFixed(8)});`}
    if (isUpper) scaling = min(scaling, ${UP.toFixed(8)});
    float opacity = 1.0 / (1.0 + exp(-phi_opacity));
    vec3 rgb = 1.0 / (1.0 + exp(-phi_shs));
    vec4 rot = normalize(phi_rotation);

    // canonical mean = query_points + offset_xyz + expr_dirs . expr + blend_offset
    vec3 e = vec3(0.0);
    if (slot != ${NO_SLOT}) {
        // The block's vec4 is copied into a local before its component is taken.  Indexing a uniform-block
        // vec4 and a local vec4 (sk4[c] below) with a non-constant index in one shader makes ANGLE's
        // Direct3D translator emit its helper function twice, and Windows then cannot compile the shader.
        for (int i = 0; i < ${EDIM}; i++) {
            vec4 ec = u_expr_c[i >> 2];
            e += ec[i & 3] * texelFetch(u_expr, tc(i * ${M} + slot), 0).xyz;
        }
    }
    vec3 mean = geom.xyz + phi_xyz + e + blend_offset;
    vec3 pos = mean;

    if (u_pose == 1) {
        vec3 dm = mean - mean_ref;
        ${LP1} vec3 dml = dm;
        highp float S = 0.0;
        highp vec4 t1r0 = vec4(0.0), t1r1 = vec4(0.0), t1r2 = vec4(0.0);
        highp vec4 t2r0 = vec4(0.0), t2r1 = vec4(0.0), t2r2 = vec4(0.0);
${lbsLoop}
        // the hands/face rows are w_orig verbatim, not an L1-normalised blend
        highp float inv = isFix ? 1.0 : 1.0 / max(S, 1e-12);
        highp vec4 T1r0 = vec4(t1r0) * inv, T1r1 = vec4(t1r1) * inv, T1r2 = vec4(t1r2) * inv;
        highp vec4 T2r0 = vec4(t2r0) * inv, T2r1 = vec4(t2r1) * inv, T2r2 = vec4(t2r2) * inv;
        vec3 x0 = vec3(dot(T1r0.xyz, mean) + T1r0.w,
                       dot(T1r1.xyz, mean) + T1r1.w,
                       dot(T1r2.xyz, mean) + T1r2.w);
        pos = vec3(dot(T2r0.xyz, x0) + T2r0.w,
                   dot(T2r1.xyz, x0) + T2r1.w,
                   dot(T2r2.xyz, x0) + T2r2.w) + u_trans.xyz;
        mat3 R1 = mat3(T1r0.x, T1r1.x, T1r2.x, T1r0.y, T1r1.y, T1r2.y, T1r0.z, T1r1.z, T1r2.z);
        mat3 R2 = mat3(T2r0.x, T2r1.x, T2r2.x, T2r0.y, T2r1.y, T2r2.y, T2r0.z, T2r1.z, T2r2.z);
        vec4 q = isConstrain ? vec4(1.0, 0.0, 0.0, 0.0) : normalize(mat2quat(R2 * R1));
        rot = quatMul(q, rot);
    } else {
        pos += u_trans.xyz;          // canonical: u_trans is the formation offset alone (0 for one person)
    }

    float w = rot.x, x = rot.y, y = rot.z, z = rot.w;
    mat3 R = mat3(
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y),
        2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x),
        2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y));
    mat3 Mx = R * mat3(scaling.x, 0.0, 0.0, 0.0, scaling.y, 0.0, 0.0, 0.0, scaling.z);
    mat3 Sg = Mx * transpose(Mx);

    // colour is the sigmoid head straight through (gs_use_rgb), so the full 10-bit range is exact
    uvec3 c10 = min(uvec3(round(rgb * 1023.0)), uvec3(1023u));
    outPos = uvec4(floatBitsToUint(pos.x), floatBitsToUint(pos.y), floatBitsToUint(pos.z),
                   c10.r | (c10.g << 10) | (c10.b << 20));
    outCov = uvec4(
        packHalf2x16(vec2(Sg[0][0], Sg[1][0]) * 65536.0),
        packHalf2x16(vec2(Sg[2][0], Sg[1][1]) * 65536.0),
        packHalf2x16(vec2(Sg[2][1], Sg[2][2]) * 65536.0),
        floatBitsToUint(opacity));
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
    uvec4 cen = texelFetch(u_pos_texture, ivec2(uint(index) & ${OUT_W - 1}u, uint(index) >> ${OUT_SHIFT}), 0);
    vec4 cam = view * vec4(uintBitsToFloat(cen.xyz), 1.0);
    vec4 pos2d = projection * cam;
    float clip = 1.2 * pos2d.w;
    if (cam.z < ${ZNEAR} || pos2d.x < -clip || pos2d.x > clip || pos2d.y < -clip || pos2d.y > clip) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
    }
    uvec4 cov = texelFetch(u_cov_texture, ivec2(uint(index) & ${OUT_W - 1}u, uint(index) >> ${OUT_SHIFT}), 0);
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
    vColor = vec3(cen.w & 1023u, (cen.w >> 10) & 1023u, (cen.w >> 20) & 1023u) / 1023.0;
    vOpacity = opa * compensation;
    vPosition = position;
    vec2 vCenter = vec2(pos2d) / pos2d.w;
    gl_Position = vec4(vCenter + position.x * majorAxis / viewport + position.y * minorAxis / viewport, 0.0, 1.0);
}`;

// |vPosition|^2 = the rasteriser's sigma (0.5 d^T Sigma^-1 d); the quad half-width 2.36 covers the
// whole alpha >= 1/255 footprint, which is what a 16x16 tile actually rasterises.  The 0.99 cap is
// diff_gaussian_rasterization's (gsplat's is 0.999).
const splatFragmentShaderSource = `#version 300 es
precision highp float;
in vec3 vColor;
in float vOpacity;
in vec2 vPosition;
out vec4 fragColor;
void main () {
    float B = exp(-dot(vPosition, vPosition)) * vOpacity;
    if (B < 1.0 / 255.0) discard;
    B = min(B, 0.99);
    fragColor = vec4(B * vColor, B);
}`;

// The rasteriser writes C + T*bg, so the background is one more front-to-back layer at the back.
const backgroundFragmentShaderSource = `#version 300 es
precision highp float;
uniform vec3 u_bg;
out vec4 fragColor;
void main () { fragColor = vec4(u_bg, 1.0); }`;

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

const blitFragmentShaderSource = `#version 300 es
precision highp float;
uniform sampler2D u_accum;
out vec4 fragColor;
void main() { fragColor = texelFetch(u_accum, ivec2(gl_FragCoord.xy), 0); }`;

// gzipped wire bytes of one rung tree at one basis precision (what the first load streams)
function rungWireBytes(m, precision) {
    const gz = (k) => (m.sizes_bytes[k] ? (m.sizes_bytes[k].gz ?? m.sizes_bytes[k].raw) : 0);
    let basis = 0;
    for (const g of GROUPS) if (m.groups[g].stored) basis += gz(`basis_${g}_${precision}.bin`);
    if (precision === 'int8') basis += gz('int8_gscale.bin') + gz('int8_coef_scale.bin');
    return { basis, head: gz('head_fp16.bin'), regressor: gz('shared/regressor_shared_fp16.bin') };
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
    // deployed = the on-device regressor; oracle = the take's ground-truth per-frame coefficients
    // (a reference, nothing a phone would have)
    const coefMode = params.get('coef') === 'oracle' ? 'oracle' : 'deployed';
    const antialiased = parseInt(params.get('aa') ?? '0') !== 0;
    const camMode = params.get('cam') === 'tracked' ? 'tracked' : 'free';   // the orbit by default (the owner's choice, 09-22)
    // ?nice_camera_work=<s>: the free camera turns by itself, s turns per NICE_TURN_S (a bare flag = 1)
    const niceRaw = params.get('nice_camera_work');
    const niceSpeed = niceRaw === null ? 0 : Number.isFinite(parseFloat(niceRaw)) ? parseFloat(niceRaw) : 1;
    const sortMode = ['exact', 'joint', 'neutral', 'readback'].includes(params.get('sort')) ? params.get('sort') : 'exact';
    const exact = sortMode === 'exact';     // the key pass; the other modes run a worker per person
    const fit = parseInt(params.get('fit') ?? '0') !== 0;
    const fixedFrameParam = params.has('frame') ? parseInt(params.get('frame')) : null;
    const deform = parseInt(params.get('neutral') ?? '0') === 0;
    const posed = parseInt(params.get('canonical') ?? '0') === 0;
    const fbBitsParam = params.has('fb') ? parseInt(params.get('fb')) : 16;
    const DATA = (params.get('data') || 'data').replace(/\/+$/, '');
    const isMobile = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);
    // the device's own ratio everywhere (a phone at 3x rendered at 1x reads as blur); ?dpr=1 to trade it for fill rate
    const dpr = fit ? 1 : params.has('dpr') ? parseFloat(params.get('dpr')) : Math.max(devicePixelRatio || 1, 1);
    // the splat VS works in CSS pixels (focal and viewport are CSS), the rasteriser adds 0.3 device
    // px^2: 0.3 / dpr^2 CSS px^2, exactly 0.3 at dpr 1 (fit)
    const eps2d = 0.3 / (dpr * dpr);
    const syncTiming = parseInt(params.get('sync') ?? '0') !== 0;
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
    // ?mlpburn=k: the eight regressor passes repeated k extra times per update (the same input,
    // the same rows) — the regressor's own differential timer on a phone
    const mlpBurn = Math.max(0, Math.min(100, parseInt(params.get('mlpburn') ?? '0') || 0));
    // The compute cuts (README, the knob table).  The defaults are the setup the phone accepted
    // (09-22: 25-27 updates/s at n=5 on the Adreno 830 against 10-12 before): pack4, sfix and
    // mpack are exact, lp is mediump in the LBS loop (0.003 mm); ?pack4=0 etc. reach the old
    // paths.  vskip, pack3 and cubo are exact too and cut the bytes further, but the phone did
    // not run faster with them (they sat inside A's noise, hot) — opt-in.
    const pack4 = parseInt(params.get('pack4') ?? '1') !== 0;    // four joints per skinning-basis / skin-table texel
    const sfix = parseInt(params.get('sfix') ?? '1') !== 0;      // the fixed Gaussians' nonzero w_orig entries only
    const lowp = parseInt(params.get('lp') ?? '1') !== 0 ? 1 : 0;   // mediump for the LBS loop's tables and weights
    const mpack = parseInt(params.get('mpack') ?? '1') !== 0;     // regressor activations four per texel
    const vskip = parseInt(params.get('vskip') ?? '0') !== 0;    // the free Gaussians fetch v5 for their nonzero joints only
    const pack3 = parseInt(params.get('pack3') ?? '0') !== 0;    // the vec3 bases (xyz, shs) four components per three RGBA texels
    const cubo = parseInt(params.get('cubo') ?? '0') !== 0;       // coefficients served from a uniform block
    const cpack = cubo;                                           // cubo packs the coefficient texture four per texel (the head writes it so, the readbacks unpack)
    const logEnabled = parseInt(params.get('log') ?? '0') !== 0;
    // ?vsync_overr=<F>: display only — the fps line scaled so its 30-fps cap reads F
    const vsyncOverr = parseFloat(params.get('vsync_overr')) > 0 ? parseFloat(params.get('vsync_overr')) : null;
    // several persons: ?n=N (the first N identities) or ?ids=a,b,c; the formation knobs
    const nParam = Math.max(1, parseInt(params.get('n') ?? '1') || 1);
    const idsParam = params.has('ids') ? params.get('ids').split(',').map((s) => s.trim()).filter(Boolean) : null;
    const spacingParam = params.has('spacing') ? parseFloat(params.get('spacing')) : null;
    const dollyParam = params.has('dolly') ? parseFloat(params.get('dolly')) : null;
    const elevParam = params.has('elev') ? parseFloat(params.get('elev')) : null;
    const colsParam = params.has('cols') ? parseInt(params.get('cols')) : null;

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
            try { localStorage.setItem('dyna_last_log', JSON.stringify(this.entries)); } catch (_) {}
            if (logEnabled) fetch('log', { method: 'POST', body: JSON.stringify(e), keepalive: true }).catch(() => {});
        },
    };
    let previousLog = null;
    try {
        previousLog = JSON.parse(localStorage.getItem('dyna_last_log') || 'null');
        localStorage.removeItem('dyna_last_log');
    } catch (_) {}
    if (logEnabled && previousLog && previousLog.length && previousLog[previousLog.length - 1].stage !== 'unload') {
        const last = previousLog[previousLog.length - 1];
        diag.log('previous_session_died', { at: last.stage, detail: last, entries: previousLog.slice(-12) });   // the log only, nothing on screen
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
        if (deviceName) localStorage.setItem('dyna_device_name', deviceName);
        else deviceName = localStorage.getItem('dyna_device_name');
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
    if (manifest.format !== 'dynaavatar_web_final' || manifest.version !== 2)
        throw new Error(`${DATA}/manifest.json is ${manifest.format} v${manifest.version}; this viewer reads dynaavatar_web_final v2 (re-run export_model_for_web.py bases)`);
    const SHARED = `${DATA}/shared`;
    const shared = await (await fetch(`${SHARED}/shared_smplx.json`)).json();
    const seqIndex = await (await fetch(`${SHARED}/sequences/index.json`)).json();
    const sequences = Array.isArray(seqIndex) ? seqIndex : seqIndex.sequences;
    const rungKey = manifest.rung.key;
    const precision = manifest.precisions.includes(params.get('basis')) ? params.get('basis') : manifest.default_precision;
    // manifest.identities is a directory scan taken when the bases stage ran, so a tree whose
    // identity folders were added afterwards lists none.  Say that, rather than fetching
    // ".../undefined/identity.json" and dying on the 404 page.
    // the persons: ?ids=a,b,c names them, ?n=N takes the first N of the manifest, else the
    // single-person form (?id=, ?seq=).  Each person drives its own take; ?seq only applies to one.
    const MAX_PERSONS = 31;                  // the dirty-person masks are 32-bit
    let takes;
    if (idsParam) takes = idsParam.filter((t, i) => idsParam.indexOf(t) === i).slice(0, MAX_PERSONS);
    else if (nParam > 1) takes = manifest.identities.slice(0, Math.min(nParam, MAX_PERSONS));
    else takes = [params.get('id') || manifest.identities[0]];
    if (!takes.length || !takes[0]) throw new Error(
        `${DATA}/manifest.json lists no identities. Re-run the identities stage (it refreshes every ` +
        `rung's manifest), or pass ?id=<take>.`);
    // several persons must be listed; a single ?id= may name an identity folder the manifest scan
    // predates (its own files decide)
    for (const t of takes) if (!manifest.identities.includes(t)) {
        if (takes.length > 1) throw new Error(`identity ${t} is not in ${DATA}/manifest.json (${manifest.identities.join(', ')})`);
        console.warn(`identity ${t} is not in ${DATA}/manifest.json; loading it anyway`);
    }
    if (!idsParam && nParam > takes.length)
        console.warn(`?n=${nParam}: only ${takes.length} identities are exported`);
    const NP = takes.length, multi = NP > 1;
    const identity = takes[0];
    const seqOf = (take) => (sequences.includes(take) ? take : sequences[0]);
    const sequence = !multi && params.get('seq') ? params.get('seq') : seqOf(identity);
    const G = manifest.num_gaussians;
    if (Math.ceil(G / OUT_W) > 4096) throw new Error(`${G} Gaussians exceed the ${OUT_W}-wide compute target`);
    const K_TOTAL = manifest.total_coefficients;
    const COEF_H = Math.ceil(K_TOTAL / COEF_W);
    // ?cubo: one person's coefficients as a uniform block of uvec4 (four float bits each)
    const CU4 = Math.ceil(K_TOTAL / 4), CU_BYTES = 16 * CU4;
    if (cubo && COEF_H !== 1) throw new Error(`cubo: ${K_TOTAL} coefficients span ${COEF_H} texture rows; one row is supported`);
    const NB = manifest.blocks.n_blocks;
    // the stacked pos/cov targets: person p owns rows p*outTexH .., i.e. slots p*SLOTS .. p*SLOTS+G-1
    const outTexH = Math.ceil(G / OUT_W), SLOTS = outTexH * OUT_W;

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
    document.getElementById('id-select').onchange = () => {      // a one-name ?ids= must not outrank the pick
        const p = new URLSearchParams(location.search);
        p.set('id', document.getElementById('id-select').value); p.delete('ids');
        location.search = p.toString();
    };
    fill(document.getElementById('seq-select'), sequences, sequence, 'seq');
    fill(document.getElementById('basis-select'), manifest.precisions, precision, 'basis');
    {
        // persons: 1 .. every exported identity; picking a count drops ?id/?ids/?seq so the first N drive themselves
        const sel = document.getElementById('persons-select');
        fill(sel, manifest.identities.map((_, i) => String(i + 1)), String(NP), 'n');
        sel.onchange = () => {
            const p = new URLSearchParams(location.search);
            p.set('n', sel.value); p.delete('id'); p.delete('ids'); p.delete('seq');
            location.search = p.toString();
        };
        // with several persons each drives its own take, so the id / seq menus go
        for (const id of ['id-ctl', 'seq-ctl']) document.getElementById(id).style.display = multi ? 'none' : '';
    }
    {
        // takes: a checklist of every exported identity; apply reloads with ?ids= in manifest order
        // (one name = the single-person viewer of that take)
        const list = document.getElementById('takes-list');
        for (const t of manifest.identities) {
            const l = document.createElement('label'), c = document.createElement('input');
            c.type = 'checkbox'; c.value = t; c.checked = takes.includes(t);
            l.appendChild(c); l.appendChild(document.createTextNode(' ' + t));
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
    document.getElementById('coef-btn').onclick = () => setParam('coef', coefMode === 'deployed' ? 'oracle' : 'deployed');
    if (coefMode === 'oracle') document.getElementById('mlp-label').textContent = 'MLP (oracle upload)';
    document.getElementById('aa-btn').onclick = () => setParam('aa', antialiased ? '0' : '1');
    document.getElementById('sort-btn').onclick = () => setParam('sort', { exact: 'joint', joint: 'neutral', neutral: 'readback', readback: 'exact' }[sortMode]);
    // the rung selector: sibling trees data_r<key> of this one, probed through their manifests
    {
        const ladder = manifest.ladder || LADDER;
        const sib = (k) => (/r\d+$/.test(DATA) ? DATA.replace(/r\d+$/, 'r' + k) : `data_r${k}`);
        const found = await Promise.all(ladder.map(async (k) => {
            if (k === rungKey) return { value: DATA, m: manifest };
            try {
                const r = await fetch(sib(k) + '/manifest.json');
                return r.ok ? { value: sib(k), m: await r.json() } : null;
            } catch (_) { return null; }
        }));
        const items = found.filter(Boolean).map(({ value, m }) => {
            const w = rungWireBytes(m, precision);
            return { value, label: `${m.rung.key} · ${m.stored_components} comps · ${((w.basis + w.head) / 1e6).toFixed(1)} MB ${precision}` };
        });
        fill(document.getElementById('data-select'), items, DATA, 'data');
    }

    // ── GL setup ──
    // no depth buffer on the canvas: depth testing is off, the splats blend in their own FBO
    const gl = canvas.getContext('webgl2', { antialias: false, depth: false, preserveDrawingBuffer: fit });
    if (!gl) throw new Error('WebGL2 not available');
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    if (outTexH * NP > maxTex) throw new Error(`the ${OUT_W}-wide compute target needs ${outTexH * NP} rows for ${NP} persons, device MAX_TEXTURE_SIZE is ${maxTex}`);
    const maxVp = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
    if (outTexH * NP > maxVp[1]) throw new Error(`the key pass viewport needs ${outTexH * NP} rows, device MAX_VIEWPORT_DIMS is ${maxVp[0]}x${maxVp[1]}`);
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
            halfFloatFB: !!gl.getExtension('EXT_color_buffer_half_float'),
            floatFB: !!gl.getExtension('EXT_color_buffer_float'),
            gpuTimer: !!gl.getExtension('EXT_disjoint_timer_query_webgl2'),
            precision, data: DATA, rung: rungKey, stored: manifest.stored_groups, mlp: mlpMode, coef: coefMode, sort: sortMode,
            inflight, redraw, burn, drawBurn, mlpBurn, lowp, pack4, pack3, sfix, vskip, mpack, cubo,
        });
    }
    const computeUnits = 15 + (vskip ? 1 : 0);
    if (maxUnits < computeUnits) throw new Error(`the compute pass needs ${computeUnits} texture units, device has ${maxUnits}`);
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

    // ── shared tables (rung-independent, exported order) ──
    setLabel('shared tables');
    const geomBuf = await fetchGz(`${SHARED}/shared_geom.bin`, 'geometry');
    let hdr = blobHeader(geomBuf);
    if (hdr[0] !== G) throw new Error('shared_geom.bin Gaussian count mismatch');
    const geomTexture = uploadBlob(geomBuf, gl.RGBA32F, gl.RGBA, gl.FLOAT, hdr[2], hdr[3], Float32Array);

    const worigBuf = await fetchGz(`${SHARED}/shared_w_orig.bin`, 'skinning weights');
    hdr = blobHeader(worigBuf);
    const worigTexture = uploadBlob(worigBuf, gl.R16F, gl.RED, gl.HALF_FLOAT, hdr[2], hdr[3], Uint16Array);
    // ?sfix: w_orig's half bits and the fix bit of every Gaussian (bit 0 of the packed geom .w),
    // decoded once on the CPU
    const needRef = sfix;
    const worigHalf = needRef ? new Uint16Array(worigBuf, 16, (worigBuf.byteLength - 16) / 2) : null;
    const geomFix = needRef ? new Uint8Array(G) : null;
    if (needRef) {
        const gf = new Float32Array(geomBuf, 16, (geomBuf.byteLength - 16) / 4);
        for (let g = 0; g < G; g++) geomFix[g] = gf[4 * g + 3] & 1;
    }
    // ?sfix: the fixed Gaussians' nonzero w_orig entries as (joint << 16 | half bits), fixK per
    // Gaussian (the largest count, rounded up to four), four per RGBA32UI texel at (e >> 2) * G + gid;
    // the padding is joint 0 with a zero weight.  Replaces u_worig on its texture unit.
    let fixTexture = worigTexture, fixK = 0;
    if (sfix) {
        const t0 = performance.now();
        let nFix = 0, maxNz = 0;
        for (let g = 0; g < G; g++) {
            if (!geomFix[g]) continue;
            nFix++;
            let nz = 0;
            for (let j = 0; j < NJ; j++) if (worigHalf[j * G + g] & 0x7fff) nz++;
            if (nz > maxNz) maxNz = nz;
        }
        fixK = Math.max(4, Math.ceil(maxNz / 4) * 4);
        const WT = manifest.basis_tex_width, rows = Math.ceil((fixK / 4) * G / WT);
        const ent = new Uint32Array(WT * rows * 4);
        for (let g = 0; g < G; g++) {
            if (!geomFix[g]) continue;
            let n = 0;
            for (let j = 0; j < NJ; j++) {
                const h = worigHalf[j * G + g];
                if (h & 0x7fff) { ent[4 * ((n >> 2) * G + g) + (n & 3)] = (j << 16) | h; n++; }
            }
        }
        fixTexture = makeTexture(gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, WT, rows, ent);
        diag.log('sfix', { fixed: nFix, maxNonzero: maxNz, k: fixK, rows, ms: +(performance.now() - t0).toFixed(0) });
    }

    const exprBuf = await fetchGz(`${SHARED}/shared_expr_dirs.bin`, 'blendshapes');
    hdr = blobHeader(exprBuf);
    if (hdr[0] !== shared.expr_supported_gaussians || hdr[1] !== shared.expr_dim)
        throw new Error('shared_expr_dirs.bin does not match shared_smplx.json');
    const exprTexture = uploadBlob(exprBuf, gl.RGB16F, gl.RGB, gl.HALF_FLOAT, hdr[2], hdr[3], Uint16Array);

    const blockBuf = await fetchGz(`${DATA}/${manifest.blocks.index_file}`, 'block index');
    hdr = blobHeader(blockBuf);
    if (hdr[0] !== G) throw new Error('block_index.bin Gaussian count mismatch');
    if (hdr[1] !== 1) throw new Error(`block_index.bin has ${hdr[1]} channels, the shader reads R16UI`);
    const blockTexture = uploadBlob(blockBuf, gl.R16UI, gl.RED_INTEGER, gl.UNSIGNED_SHORT, hdr[2], hdr[3], Uint16Array);

    let gscaleTexture = dummyTexture, coefScale = null;
    if (precision === 'int8') {
        const gsBuf = await fetchGz(`${DATA}/${manifest.int8.gscale_file}`, 'int8 scales');
        hdr = blobHeader(gsBuf);
        if (hdr[0] !== G || hdr[1] !== manifest.int8.gscale_groups.length) throw new Error('int8_gscale.bin header mismatch');
        gscaleTexture = uploadBlob(gsBuf, gl.R16F, gl.RED, gl.HALF_FLOAT, hdr[2], hdr[3], Uint16Array);
        coefScale = DynaInfer.readCoefScale(await fetchGz(`${DATA}/${manifest.int8.coef_scale_file}`, 'int8 coefficient fold'));
        if (coefScale.length !== K_TOTAL) throw new Error('int8_coef_scale.bin does not cover total_coefficients');
    }

    // ── the regressor: the six shared layers (once per session) + this rung's head, as RGBA16F
    // weight textures four inputs per texel (the fp16 bits go up unconverted) ──
    const regSpec = manifest.regressor;
    const sharedReg = DynaInfer.parseSharedRegressor(await fetchGz(`${DATA}/${regSpec.shared_file}`, 'regressor (shared)'), regSpec.shared_layers);
    const head = DynaInfer.parseHead(await fetchGz(`${DATA}/${regSpec.head_file}`, `regressor head (rung ${rungKey})`));
    if (head.outDim !== K_TOTAL) throw new Error(`head_fp16.bin produces ${head.outDim} coefficients, manifest says ${K_TOTAL}`);
    if (head.inDim !== sharedReg.hidden) throw new Error('head_fp16.bin does not take the trunk width');
    function weightTexture(L) {
        if (L.inDim % 4) throw new Error(`${L.name}: input width ${L.inDim} is not a multiple of 4`);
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
    const regTex = {};
    for (const n of ['embed0', 'embed2', 'tconv0', 'tconv2', 'trunk0', 'trunk2'])
        regTex[n] = { w: weightTexture(sharedReg[n]), b: biasTexture(sharedReg[n], false) };
    regTex.head = { w: weightTexture(head), b: biasTexture(head, true) };
    const sharedNoBasisBytes = downloadedBytes;

    // ── the stored bases, streamed into their textures in 64-row bands ──
    const basisTextures = {};
    const BAND_ROWS = 64;
    let skinTexelOff4 = null;                 // ?pack4: the skinning group's per-block texel offsets
    const pack3Off = {};                      // ?pack3: the vec3 groups' per-block packed texel offsets
    for (const group of GROUPS) {
        const info = manifest.groups[group];
        if (!info.stored) { basisTextures[group] = dummyTexture; continue; }
        const ch = info.channels, bpc = BYTES[precision];
        const [internal, format] = FORMATS[precision][ch];
        const type = TYPES[precision];
        const W = info.tex_width, H = info.tex_height, rowBytes = W * ch * bpc;
        if (W > maxTex || H > maxTex) throw new Error(`basis_${group} texture ${W}x${H} exceeds MAX_TEXTURE_SIZE ${maxTex}`);
        if (pack3 && ch === 3 && info.units === 'texel') {
            // ?pack3: the whole payload buffered, then the block's [k][lb] RGB texels (texel off +
            // k*n_b + lb; a GPU stores RGB as RGBA, a quarter of every fetch wasted) repacked four
            // components per three RGBA texels: texel off3 + (3*(k>>2) + t)*n_b + lb, channel c,
            // holds scalar 4t + c of the group's twelve (3*(k&3) + xyz); the last group of a block
            // is zero-padded.  66 -> 50 fetches per Gaussian for the mean xyz block
            const nTex = W * H;
            const raw = new Uint8Array(16 + nTex * 3 * bpc);
            let fill = 0;
            await fetchGzStream(`${DATA}/basis_${group}_${precision}.bin`, `basis ${group} (${precision})`, (chunk) => {
                if (fill + chunk.length > raw.length) throw new Error(`basis_${group}: payload longer than the manifest's ${info.n_texels} texels`);
                raw.set(chunk, fill); fill += chunk.length;
            });
            if (fill !== raw.length) throw new Error(`basis_${group}: ${fill} bytes, expected ${raw.length}`);
            const h = new Uint32Array(raw.buffer, 0, 4);
            if (h[0] !== info.n_texels || h[1] !== ch || h[2] !== W || h[3] !== H)
                throw new Error(`basis_${group}_${precision}: header/manifest mismatch`);
            const t0 = performance.now();
            const NB = manifest.blocks.n_blocks;
            const widths = info.widths, counts = manifest.blocks.counts, toff = info.texel_off;
            const off3 = new Int32Array(NB);
            let run = 0;
            for (let b = 0; b < NB; b++) { off3[b] = run; run += 3 * Math.ceil(widths[b] / 4) * counts[b]; }
            const H3 = Math.ceil(run / W);
            if (H3 > maxTex) throw new Error(`pack3: basis_${group} ${W}x${H3} exceeds MAX_TEXTURE_SIZE ${maxTex}`);
            const src = new VIEWS[precision](raw.buffer, 16, nTex * 3);
            const dst = new VIEWS[precision](W * H3 * 4);
            for (let b = 0; b < NB; b++) {
                const n = counts[b];
                for (let k = 0; k < widths[b]; k++) {
                    const s = (toff[b] + k * n) * 3, q = k >> 2, r = k & 3;
                    for (let c = 0; c < 3; c++) {
                        const sc = 3 * r + c;
                        const d = (off3[b] + (3 * q + (sc >> 2)) * n) * 4 + (sc & 3);
                        for (let lb = 0; lb < n; lb++) dst[d + 4 * lb] = src[s + 3 * lb + c];
                    }
                }
            }
            const [internal4, format4] = FORMATS[precision][4];
            basisTextures[group] = makeTexture(internal4, format4, type, W, H3, dst);
            pack3Off[group] = off3;
            diag.log('pack3', { group, texels: run, rows: H3, ms: +(performance.now() - t0).toFixed(0), mb: +(downloadedBytes / 1e6).toFixed(1) });
            continue;
        }
        if (group === 'skinning' && pack4) {
            // ?pack4: the whole payload buffered, then the block's [k][j][g] scalars (scalar
            // off + (k*55 + j)*n_b + lb, four per texel) repacked into [k][j>>2][g] RGBA texels
            // (texel off4 + (k*14 + (j>>2))*n_b + lb, channel j & 3; joint 55 is a zero pad),
            // one texel per (k, joint group) — 55 -> 14 fetches per k in the dense loop
            if (ch !== 4 || info.units !== 'scalar') throw new Error(`pack4: basis_skinning is ${ch}-channel ${info.units}, expected packed scalars`);
            const nScal = W * H * ch;             // the payload is the whole W x H texture, n_texels of it used
            const raw = new Uint8Array(16 + nScal * bpc);
            let fill = 0;
            await fetchGzStream(`${DATA}/basis_${group}_${precision}.bin`, `basis ${group} (${precision})`, (chunk) => {
                if (fill + chunk.length > raw.length) throw new Error(`basis_${group}: payload longer than the manifest's ${info.n_texels} texels`);
                raw.set(chunk, fill); fill += chunk.length;
            });
            if (fill !== raw.length) throw new Error(`basis_${group}: ${fill} bytes, expected ${raw.length}`);
            const h = new Uint32Array(raw.buffer, 0, 4);
            if (h[0] !== info.n_texels || h[1] !== ch || h[2] !== W || h[3] !== H)
                throw new Error(`basis_${group}_${precision}: header/manifest mismatch`);
            const t0 = performance.now();
            const NG = Math.ceil(NJ / 4), NB = manifest.blocks.n_blocks;
            const widths = info.widths, counts = manifest.blocks.counts, toff = info.texel_off;
            const off4 = new Int32Array(NB);
            let run = 0;
            for (let b = 0; b < NB; b++) { off4[b] = run; run += widths[b] * NG * counts[b]; }
            const H4 = Math.ceil(run / W);
            if (H4 > maxTex) throw new Error(`pack4: basis_skinning ${W}x${H4} exceeds MAX_TEXTURE_SIZE ${maxTex}`);
            const src = new VIEWS[precision](raw.buffer, 16, nScal);
            const dst = new VIEWS[precision](W * H4 * 4);
            for (let b = 0; b < NB; b++) {
                const n = counts[b];
                for (let k = 0; k < widths[b]; k++) {
                    for (let j = 0; j < NJ; j++) {
                        const s = toff[b] + (k * NJ + j) * n;
                        const d = (off4[b] + (k * NG + (j >> 2)) * n) * 4 + (j & 3);
                        for (let lb = 0; lb < n; lb++) dst[d + 4 * lb] = src[s + lb];
                    }
                }
            }
            basisTextures[group] = makeTexture(internal, format, type, W, H4, dst);
            skinTexelOff4 = off4;
            diag.log('pack4', { texels: run, rows: H4, scalars: nScal, ms: +(performance.now() - t0).toFixed(0), mb: +(downloadedBytes / 1e6).toFixed(1) });
            continue;
        }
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

    // ── the persons: identity tables, constants, driving sequence, sort worker — one set each ──
    const workerURL = URL.createObjectURL(new Blob(['(', createWorker.toString(), ')(self)'], { type: 'application/javascript' }));
    const exprDim = shared.expr_dim;
    const FRAME_FLOATS = NJ * 12 + exprDim + 4;
    const persons = [];
    let identityBytes = 0;
    for (let p = 0; p < NP; p++) {
        const take = takes[p], IDENT = `${SHARED}/${take}`;
        const who = multi ? `person ${p + 1}/${NP} ` : '';
        const bytes0 = downloadedBytes;
        const identityJson = await (await fetch(`${IDENT}/identity.json`)).json();
        downloadedBytes += JSON.stringify(identityJson).length;
        if (identityJson.num_gaussians !== G) throw new Error(`${take}: identity.json Gaussian count mismatch`);
        const baseTexels = identityJson.layouts.identity_base.texels_per_gaussian;
        if (p > 0 && baseTexels !== persons[0].baseTexels) throw new Error(`${take}: identity_base layout differs from ${takes[0]}`);
        const crefFile = identityJson.c_ref_files && identityJson.c_ref_files[String(rungKey)];
        if (!crefFile) throw new Error(`${IDENT}/identity.json has no c_ref for rung ${rungKey}; re-run the identities stage`);
        const cRef = DynaInfer.readCRef(await fetchGz(`${IDENT}/${crefFile}`, who + 'c_ref'));
        if (cRef.length !== K_TOTAL) throw new Error(`${crefFile} is ${cRef.length} wide, the rung has ${K_TOTAL} coefficients`);

        const baseBuf = await fetchGz(`${IDENT}/identity_base.bin`, who + 'identity');
        hdr = blobHeader(baseBuf);
        if (hdr[0] !== G || hdr[3] !== baseTexels) throw new Error(`${take}: identity_base.bin header mismatch`);
        if (hdr[1] !== manifest.base_tex_width) throw new Error(`${take}: identity_base.bin width mismatch`);
        const baseTexture = uploadBlob(baseBuf, gl.RGBA32F, gl.RGBA, gl.FLOAT, hdr[1], hdr[2], Float32Array);
        // mean_ref (floats 14..16 of the 20) is the sort worker's rest-pose centre and the orbit pivot
        const baseData = new Float32Array(baseBuf, 16, hdr[1] * hdr[2] * 4);
        const meanRef = new Float32Array(3 * G);
        const centroid = [0, 0, 0];
        for (let g = 0; g < G; g++) {
            const o = g * baseTexels * 4;
            meanRef[3 * g] = baseData[o + 14]; meanRef[3 * g + 1] = baseData[o + 15]; meanRef[3 * g + 2] = baseData[o + 16];
            centroid[0] += meanRef[3 * g]; centroid[1] += meanRef[3 * g + 1]; centroid[2] += meanRef[3 * g + 2];
        }
        centroid[0] /= G; centroid[1] /= G; centroid[2] /= G;

        const v5Buf = await fetchGz(`${IDENT}/identity_v5.bin`, who + 'V5 posing tables');
        hdr = blobHeader(v5Buf);
        const v5Texture = uploadBlob(v5Buf, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, hdr[2], hdr[3], Uint16Array);
        // ?vskip: per Gaussian the 55-bit mask of the joints whose v5 texel is not all zeros (half
        // bits & 0x7fff; -0 counts as zero) — RG32UI at tc(gid), bit j in .x (j < 32) or .y
        let vmaskTexture = dummyTexture;
        if (vskip) {
            const t0 = performance.now();
            if (hdr[0] !== G || hdr[1] !== NJ) throw new Error(`${take}: identity_v5.bin header mismatch`);
            const v5h = new Uint16Array(v5Buf, 16, (v5Buf.byteLength - 16) / 2);
            const WT = manifest.basis_tex_width, rows = Math.ceil(G / WT);
            const vm = new Uint32Array(WT * rows * 2);
            let set = 0;
            for (let j = 0; j < NJ; j++) {
                const s = 4 * j * G, word = j < 32 ? 0 : 1, bit = 1 << (j & 31);
                for (let g = 0; g < G; g++) {
                    const o = s + 4 * g;
                    if ((v5h[o] | v5h[o + 1] | v5h[o + 2] | v5h[o + 3]) & 0x7fff) { vm[2 * g + word] |= bit; set++; }
                }
            }
            vmaskTexture = makeTexture(gl.RG32UI, gl.RG_INTEGER, gl.UNSIGNED_INT, WT, rows, vm);
            diag.log('vskip', { identity: take, person: p, jointsMean: +(set / G).toFixed(2), ms: +(performance.now() - t0).toFixed(0) });
        }

        const skinBuf = await fetchGz(`${IDENT}/identity_skin.bin`, who + 'reference skinning');
        hdr = blobHeader(skinBuf);
        let skinTexture;
        if (pack4) {
            // the 55 R16F planes as 14 RGBA16F planes: texel (j >> 2) * G + gid, channel j & 3
            if (hdr[0] !== G || hdr[1] !== NJ) throw new Error(`${take}: identity_skin.bin header mismatch`);
            const skh = new Uint16Array(skinBuf, 16, (skinBuf.byteLength - 16) / 2);
            const WT = manifest.basis_tex_width, NG = Math.ceil(NJ / 4), rows = Math.ceil(NG * G / WT);
            const sk4 = new Uint16Array(WT * rows * 4);
            for (let j = 0; j < NJ; j++) {
                const s = j * G, d = (j >> 2) * G * 4 + (j & 3);
                for (let g = 0; g < G; g++) sk4[d + 4 * g] = skh[s + g];
            }
            skinTexture = makeTexture(gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, WT, rows, sk4);
        } else {
            skinTexture = uploadBlob(skinBuf, gl.R16F, gl.RED, gl.HALF_FLOAT, hdr[2], hdr[3], Uint16Array);
        }

        const sortBuf = await fetchGz(`${IDENT}/identity_sort.bin`, who + 'sort keys');
        const dominant = new Uint8Array(sortBuf, 16, G);

        // per-identity constants
        const parents = identityJson.parents;
        const jZero = new Float32Array(identityJson.J_zero);
        const TnFlat = new Float32Array(identityJson.T_neutral);            // [55, 16]
        const Tn34 = new Float32Array(NJ * 12);                             // top 3 rows, the UBO layout
        for (let j = 0; j < NJ; j++) for (let i = 0; i < 12; i++) Tn34[j * 12 + i] = TnFlat[j * 16 + i];
        const fk = makeFK(parents, jZero);
        const regressor = DynaInfer.makeRegressor(sharedReg, head, identityJson, cRef, coefScale);
        if (regressor.bId.length !== sharedReg.hidden) throw new Error(`${take}: b_id is ${regressor.bId.length} wide, the trunk is ${sharedReg.hidden}`);

        // the driving sequence: this person's own take (?seq applies to the single-person form)
        const seqName = p === 0 ? sequence : seqOf(take);
        const seqJson = await (await fetch(`${SHARED}/sequences/${seqName}.json`)).json();
        const seqBuf = await fetchGz(`${SHARED}/sequences/${seqName}.bin`, who + 'driving sequence');
        if (!seqJson.motion || !['raw_window_rows', 'raw_windows'].includes(seqJson.motion.kind))
            throw new Error(`this viewer consumes raw SMPL-X windows; the sequence is ${seqJson.motion && seqJson.motion.kind}`);
        const seq = DynaInfer.makeSequence(seqBuf, seqJson);
        if (seq.exprDim !== exprDim) throw new Error(`${seqName}: sequence expression is ${seq.exprDim}, shared says ${exprDim}`);
        // ?coef=oracle: the take's ground-truth coefficients (export_oracle_coefficients.py), fp32
        // [n, K] with row t the vector the regressor is trained to produce at driving frame t
        let oracle = null;
        if (coefMode === 'oracle') {
            if (seqName !== take) throw new Error(`oracle coefficients exist for self-reenactment only; ${take} is driven by ${seqName}`);
            const buf = await fetchGz(`${SHARED}/oracle/${take}_r${rungKey}.bin`, who + 'oracle coefficients').catch((e) => {
                throw new Error(`no oracle coefficients for ${take} at rung ${rungKey} (${e.message}); run export_oracle_coefficients.py`);
            });
            const hdr = new Uint32Array(buf, 0, 2);
            if (hdr[0] !== seq.n || hdr[1] !== K_TOTAL)
                throw new Error(`oracle/${take}_r${rungKey}.bin is [${hdr[0]}, ${hdr[1]}]; the sequence has ${seq.n} frames, the rung ${K_TOTAL} coefficients`);
            oracle = new Float32Array(buf, 16, seq.n * K_TOTAL);
        }
        // the root's walk over the take: its mid-range position is where the formation puts the
        // person, `wander` how far it gets from there — the clearance around the person
        const trans0 = Float32Array.from(seq.pose(0).trans);
        const tMin = Float32Array.from(trans0), tMax = Float32Array.from(trans0);
        for (let t = 1; t < seq.n; t++) {
            const tr = seq.pose(t).trans;
            for (let k = 0; k < 3; k++) { tMin[k] = Math.min(tMin[k], tr[k]); tMax[k] = Math.max(tMax[k], tr[k]); }
        }
        const transMid = Float32Array.from([0, 1, 2].map((k) => (tMin[k] + tMax[k]) / 2));
        let wander = 0;
        for (let t = 0; t < seq.n; t++) {
            const tr = seq.pose(t).trans;
            wander = Math.max(wander, Math.hypot(tr[0] - transMid[0], tr[1] - transMid[1], tr[2] - transMid[2]));
        }

        // Ident: T_neutral[55] as 165 vec4, static.  Frame: A[55] (165 vec4) + expr + trans, per driving frame.
        const identUBO = gl.createBuffer();
        gl.bindBuffer(gl.UNIFORM_BUFFER, identUBO);
        gl.bufferData(gl.UNIFORM_BUFFER, Tn34, gl.STATIC_DRAW);
        const frameData = new Float32Array(FRAME_FLOATS);
        const frameUBO = gl.createBuffer();
        gl.bindBuffer(gl.UNIFORM_BUFFER, frameUBO);
        gl.bufferData(gl.UNIFORM_BUFFER, frameData.byteLength, gl.DYNAMIC_DRAW);

        // the legacy sort worker (none under ?sort=exact): the dominant joint carries the Gaussian
        // rigidly, so its neutral-posed centre is static; the worker sorts in the slot space of the
        // stacked targets (base p*SLOTS)
        let worker = null;
        if (!exact) {
            const jointPos = new Float32Array(3 * G);
            for (let g = 0; g < G; g++) {
                const o = dominant[g] * 12, q = 3 * g;
                const x = meanRef[q], y = meanRef[q + 1], z = meanRef[q + 2];
                jointPos[q] = Tn34[o] * x + Tn34[o + 1] * y + Tn34[o + 2] * z + Tn34[o + 3];
                jointPos[q + 1] = Tn34[o + 4] * x + Tn34[o + 5] * y + Tn34[o + 6] * z + Tn34[o + 7];
                jointPos[q + 2] = Tn34[o + 8] * x + Tn34[o + 9] * y + Tn34[o + 10] * z + Tn34[o + 11];
            }
            worker = new Worker(workerURL);
            worker.postMessage({
                init: true, G, mode: sortMode, base: p * SLOTS, keys: multi,
                jointPos: jointPos.buffer.slice(0), neutralPos: meanRef.buffer.slice(0),
                dom: dominant.slice().buffer,
            });
        }
        // this person's slots in exported order, until its first sort arrives
        const order = new Uint32Array(G);
        for (let i = 0; i < G; i++) order[i] = p * SLOTS + i;

        identityBytes += downloadedBytes - bytes0;
        diag.log('identity', { identity: take, person: p, sequence: seqName, mb: +((downloadedBytes - bytes0) / 1e6).toFixed(2) });
        persons.push({
            p, take, baseTexels, cRef, baseTexture, v5Texture, vmaskTexture, skinTexture, centroid,
            fk, regressor, oracle, seqName, seqJson, seq, nFrames: seq.n, trans0, transMid, wander,
            identUBO, frameUBO, frameData, worker, order,
            // the latest depth keys (exact: a view into the key readback; legacy several persons:
            // the worker's) and the epoch they were made in; the worker time not yet charged to a
            // display frame
            keys: multi || exact ? new Uint16Array(G) : null, keysEpoch: -1, sortAccum: 0,
            // the formation slot (world, the mid-walk root position), the offset that puts the
            // person there, and its phase into its take, in seconds: 1.7 s apart, the odd persons
            // another half a driving frame so that at 60 Hz the even and the odd persons move on
            // alternate display frames
            slot: [0, 0, 0], offset: [0, 0, 0], phase: multi ? p * 1.7 + (p % 2) * 0.5 / seqJson.fps : 0,
            A34: new Float32Array(NJ * 12), trans: new Float32Array(3),
            t: -1, lastFrameIdx: -1, pending: -1, changed: false, capturePending: null,
        });
    }
    const P0 = persons[0];
    const baseTexels = P0.baseTexels;
    const seqJson = P0.seqJson, nFrames = P0.nFrames;
    const imgW = seqJson.camera.width, imgH = seqJson.camera.height;
    const bgValue = params.has('bg') ? parseFloat(params.get('bg')) : (seqJson.bg ?? 1.0);
    // every person's b_id in one [HID, NP] texture: the sum pass reads texel (o, p)
    const bIdAll = new Float32Array(sharedReg.hidden * NP);
    for (const P of persons) bIdAll.set(P.regressor.bId, P.p * sharedReg.hidden);
    const bIdTexture = makeTexture(gl.R32F, gl.RED, gl.FLOAT, sharedReg.hidden, NP, bIdAll);

    // ── programs ──
    const computeProgram = link(quadVS,
        compile(gl.FRAGMENT_SHADER, computeFragmentShaderSource(manifest, shared, baseTexels, precision, { lowp, pack4, pack3, sfix, fixK, cpack, vskip, cubo: cubo ? CU4 : 0 }), 'computeFS'),
        [[0, 'a_pos']], 'compute');
    const splatProgram = link(compile(gl.VERTEX_SHADER, splatVertexShaderSource, 'splatVS'),
        compile(gl.FRAGMENT_SHADER, splatFragmentShaderSource, 'splatFS'),
        [[0, 'position'], [1, 'index']], 'splat');
    const bgProgram = link(quadVS, compile(gl.FRAGMENT_SHADER, backgroundFragmentShaderSource, 'bgFS'), [[0, 'a_pos']], 'background');
    const blitProgram = link(quadVS, compile(gl.FRAGMENT_SHADER, blitFragmentShaderSource, 'blitFS'), [[0, 'a_pos']], 'blit');
    const NT = DynaInfer.N_FRAMES, CH = sharedReg.channels, HID = sharedReg.hidden;
    // With several persons every pass carries the dirty-person mask: the rows of a person whose
    // driving frame did not move are discarded (so kept), and the batched passes cost only the
    // persons that moved this display frame.  With one person the shader is the single-person one.
    const mlpProgram = (name, opts) => link(quadVS, compile(gl.FRAGMENT_SHADER, mlpFragmentShaderSource({ ...opts, masked: multi, packed: mpack }), name), [[0, 'a_pos']], name);
    // P0..P7 in order, once for every person: `out` is the target size with the persons stacked
    // along y, `rpp` the rows each person owns in it
    const passes = [
        { name: 'embed.0', prog: mlpProgram('P0', { mode: 'dense', nIn: DynaInfer.FEAT_PAD, rpp: NT, silu: true }), tex: regTex.embed0, out: [CH, NT * NP] },
        { name: 'embed.2', prog: mlpProgram('P1', { mode: 'dense', nIn: CH, rpp: NT, silu: false }), tex: regTex.embed2, out: [CH, NT * NP] },
        { name: 'tconv.0', prog: mlpProgram('P2', { mode: 'conv', nIn: 3 * CH, ch: CH, taps: 3, nT: NT, rpp: NT, silu: true }), tex: regTex.tconv0, out: [CH, NT * NP] },
        { name: 'tconv.2', prog: mlpProgram('P3', { mode: 'conv', nIn: 3 * CH, ch: CH, taps: 3, nT: NT, rpp: NT, silu: true }), tex: regTex.tconv2, out: [CH, NT * NP] },
        { name: 'trunk.0', prog: mlpProgram('P4', { mode: 'trunk0', nIn: CH * NT, ch: CH, rpp: NT, noBias: true, silu: false }), tex: regTex.trunk0, out: [HID, NT * NP] },
        { name: 'sum', prog: mlpProgram('P5', { mode: 'sum', nIn: 4, nT: NT, rpp: 1, biasPerPerson: true, silu: true }), tex: { w: dummyTexture, b: bIdTexture }, out: [HID, NP] },
        { name: 'trunk.2', prog: mlpProgram('P6', { mode: 'dense', nIn: HID, rpp: 1, silu: true }), tex: regTex.trunk2, out: [HID, NP] },
        { name: 'trunk.4', prog: mlpProgram('P7', { mode: 'dense', nIn: HID, rpp: COEF_H, silu: false, post: true, flat: true, nOut: K_TOTAL, cpack }), tex: regTex.head, out: [COEF_W, COEF_H * NP], flat: true },
    ];

    const COMPUTE_SAMPLERS = ['u_base', 'u_geom', 'u_v5', 'u_skin', sfix ? 'u_fix' : 'u_worig', 'u_expr',
                              'u_bxyz', 'u_bscl', 'u_brot', 'u_bopa', 'u_bshs', 'u_bskin',
                              'u_gscale', 'u_coef', 'u_block', ...(vskip ? ['u_vmask'] : [])];
    const vmaskUnit = COMPUTE_SAMPLERS.indexOf('u_vmask');
    gl.useProgram(computeProgram);
    COMPUTE_SAMPLERS.forEach((n, i) => gl.uniform1i(U(computeProgram, n), i));
    gl.uniform1i(U(computeProgram, 'u_int8'), precision === 'int8' ? 1 : 0);
    gl.uniform1i(U(computeProgram, 'u_deform'), deform ? 1 : 0);
    gl.uniform1i(U(computeProgram, 'u_pose'), posed ? 1 : 0);
    gl.uniformBlockBinding(computeProgram, gl.getUniformBlockIndex(computeProgram, 'Ident'), 0);
    gl.uniformBlockBinding(computeProgram, gl.getUniformBlockIndex(computeProgram, 'Frame'), 1);
    gl.uniformBlockBinding(computeProgram, gl.getUniformBlockIndex(computeProgram, 'Blocks'), 2);
    if (cubo) gl.uniformBlockBinding(computeProgram, gl.getUniformBlockIndex(computeProgram, 'Coef'), 3);

    // Ident (binding 0) and Frame (binding 1) are per person, rebound at every compute draw.
    // Blocks: per (group slot, block) ivec4 (texel_off, width, coef_off, n_b), then the block starts.
    gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, P0.identUBO);
    gl.bindBufferBase(gl.UNIFORM_BUFFER, 1, P0.frameUBO);
    const u_coefRow = U(computeProgram, 'u_coefRow'), u_outRow = U(computeProgram, 'u_outRow');
    {
        const NB4 = Math.ceil(NB / 4) * 4;
        const blk = new Int32Array(6 * NB * 4 + NB4);
        GROUPS.forEach((g, s) => {
            const info = manifest.groups[g];
            if (!info.stored) return;
            for (let b = 0; b < NB; b++) {
                const o = (s * NB + b) * 4;
                blk[o] = g === 'skinning' && skinTexelOff4 ? skinTexelOff4[b] : pack3Off[g] ? pack3Off[g][b] : info.texel_off[b];
                blk[o + 1] = info.widths[b];
                blk[o + 2] = info.coef_off[b]; blk[o + 3] = manifest.blocks.counts[b];
            }
        });
        for (let b = 0; b < NB; b++) blk[6 * NB * 4 + b] = manifest.blocks.starts[b];
        const blocksUBO = gl.createBuffer();
        gl.bindBuffer(gl.UNIFORM_BUFFER, blocksUBO);
        gl.bufferData(gl.UNIFORM_BUFFER, blk, gl.STATIC_DRAW);
        gl.bindBufferBase(gl.UNIFORM_BUFFER, 2, blocksUBO);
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
    gl.uniform1i(U(splatProgram, 'u_antialiased'), antialiased ? 1 : 0);
    gl.uniform1f(U(splatProgram, 'u_eps2d'), eps2d);
    const u_projection = U(splatProgram, 'projection'), u_view = U(splatProgram, 'view');
    const u_focal = U(splatProgram, 'focal'), u_viewport = U(splatProgram, 'viewport');
    gl.useProgram(bgProgram);
    gl.uniform3f(U(bgProgram, 'u_bg'), bgValue, bgValue, bgValue);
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
    // every person's slots, exported order until the sorts arrive; refilled with bufferSubData
    const mergedOrder = new Uint32Array(NP * G);
    for (const P of persons) mergedOrder.set(P.order, P.p * G);
    gl.bufferData(gl.ARRAY_BUFFER, mergedOrder, gl.DYNAMIC_DRAW);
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
    // ?mpack: the activations four per RGBA32UI texel (a quarter of the columns); the head stays flat
    const makeRGBA32UI = (w, h) => makeTexture(gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, w, h, null);
    if (mpack && (DynaInfer.FEAT_PAD % 4 || CH % 4 || HID % 4)) throw new Error('mpack: the regressor widths are not multiples of 4');
    const xW = mpack ? DynaInfer.FEAT_PAD / 4 : DynaInfer.FEAT_PAD;
    const xTexture = mpack ? makeRGBA32UI(xW, NT * NP) : makeR32UI(xW, NT * NP);   // x[16, 80] per person as float bits
    for (const p of passes) {
        const packed = p.flat ? cpack : mpack;                        // ?cubo packs the head's target
        p.tw = packed ? p.out[0] / 4 : p.out[0];                      // the target's width in texels
        p.target = packed ? makeRGBA32UI(p.tw, p.out[1]) : makeR32UI(p.tw, p.out[1]);
        p.fbo = attach(p.target);
        p.u_pmask = multi ? gl.getUniformLocation(p.prog, 'u_pmask') : null;
    }
    const coefTexture = passes[passes.length - 1].target, coefFBO = passes[passes.length - 1].fbo;
    // ?cubo: every update copies the persons' coefficient rows out of the (cpack) texture into a
    // pack buffer (`readPixels`, GPU-side) and on into a uniform buffer, one aligned range per
    // person, bound as the compute pass's Coef block (binding 3).  The CPU regressor and the
    // oracle still upload into the texture, so they take the same route.
    let coefPBO = null, coefUBO = null, cuStride = 0;
    if (cubo) {
        const maxBlock = gl.getParameter(gl.MAX_UNIFORM_BLOCK_SIZE), align = gl.getParameter(gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT);
        if (CU_BYTES > maxBlock) throw new Error(`cubo: ${CU_BYTES} B of coefficients exceed the ${maxBlock} B uniform block limit`);
        cuStride = Math.ceil(CU_BYTES / align) * align;
        coefPBO = gl.createBuffer();
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, coefPBO);
        gl.bufferData(gl.PIXEL_PACK_BUFFER, NP * cuStride, gl.STREAM_COPY);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        coefUBO = gl.createBuffer();
        gl.bindBuffer(gl.UNIFORM_BUFFER, coefUBO);
        gl.bufferData(gl.UNIFORM_BUFFER, NP * cuStride, gl.DYNAMIC_COPY);
        gl.bindBuffer(gl.UNIFORM_BUFFER, null);
        diag.log('cubo', { uvec4: CU4, bytes: CU_BYTES, stride: cuStride, align, maxBlock });
    }
    // (c_ref, int8 coefficient fold) in one RG32F fetch, laid out like the coefficients, per person
    const post = new Float32Array(2 * COEF_W * COEF_H * NP);
    for (const P of persons) {
        const o = 2 * COEF_W * COEF_H * P.p;
        for (let i = 0; i < K_TOTAL; i++) { post[o + 2 * i] = P.cRef[i]; post[o + 2 * i + 1] = coefScale ? coefScale[i] : 1.0; }
    }
    const postTexture = makeTexture(gl.RG32F, gl.RG, gl.FLOAT, COEF_W, COEF_H * NP, post);
    const windowHost = new Float32Array(NT * DynaInfer.ROW_DIM);
    const xHost = new Float32Array(NT * DynaInfer.FEAT_PAD * NP);
    const coefHost = new Float32Array(COEF_W * COEF_H);

    // ── compute pass targets: stacked pairs (pos, cov), outTexH rows per person.  ?sort=exact
    // keeps a ring of them (`inflight` + 1 slots): a request's geometry stays readable for the
    // draw while the next driving frame is computed into another slot (see frameExact) ──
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
    // its size (measured on ANGLE-vulkan), the asynchronous route 0.1 ms.  One buffer per request
    // that may fly.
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

    // ── camera ──
    // One person: the take's tracked camera with its 1920² image letterboxed into the canvas (the
    // headless parity path, unchanged).  Several: the same camera and focal length, but the
    // projection covers the whole canvas (a portrait phone gets a tall field, not a letterboxed
    // square), and the camera is pulled straight back until the formation fits.
    let viewMatrix, projectionMatrix, focal = [1, 1], viewportCss = [1, 1];
    let cssW = 1, cssH = 1, scaleToCanvas = 1, offX = 0, offY = 0;
    let needDraw = false;                // the canvas was cleared (a resize): draw again even with nothing new (?sort=exact)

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
        applyIntrinsics();
        if (multi) {
            // ?nice_camera_work goes on turning from its yaw, not from the fitted view (a refit keeps
            // the base orientation, so the yaw means the same direction about the new pivot)
            const keepYaw = niceSpeed && camMode === 'free' && orbitFrame ? orbitFrame.state(invert4(viewMatrix)).yaw : null;
            fitFormation();
            if (camMode === 'free') viewMatrix = trackedView.slice();     // the refitted camera, not the old orbit
            if (keepYaw !== null) {
                const s = orbitFrame.state(invert4(viewMatrix));
                viewMatrix = invert4(orbitFrame.matrix(keepYaw, s.pitch, s.r));
            }
        }
    }
    function applyIntrinsics() {
        const c = seqJson.camera, s = scaleToCanvas;
        focal = [c.fx * s, c.fy * s];
        projectionMatrix = multi
            ? projectionFromIntrinsics(c.fx * s, c.fy * s, cssW / 2, cssH / 2, cssW, cssH)
            : projectionFromIntrinsics(c.fx * s, c.fy * s, c.cx * s + offX, c.cy * s + offY, cssW, cssH);
    }
    const baseView = viewFromW2C(seqJson.camera.w2c);
    let trackedView = baseView.slice();
    // the orbit pivot: one person, its body at the take's first frame (canonical centroid +
    // first-frame trans); several, the person's formation slot (its mid-walk position)
    const pivotOf = (P) => (multi ? P.slot : [P.centroid[0] + P.trans0[0] + P.offset[0], P.centroid[1] + P.trans0[1] + P.offset[1],
                                              P.centroid[2] + P.trans0[2] + P.offset[2]]);
    let pivot = pivotOf(P0);
    let orbitFrame = null;
    // The formation: a staggered grid on the ground — columns along the base camera's right
    // vector, rows 1.2 spacings deeper along its (horizontal) view direction, every other row
    // shifted by half a spacing — anchored at person 0's mid-walk root position; every person's
    // slot is its own mid-walk position, so a take that walks stays within ± its half-range of the
    // slot, and two neighbours that both walk get a wider gap (0.8 m + both half-ranges).  The
    // camera keeps the base orientation pitched down by `elev` degrees, aimed at the formation
    // centre from the base distance, then backed off along its view direction until every
    // person's clearance sphere (1.1 m + its half-range) fits 92 % of the canvas in both axes.
    // The column count is the one that needs the least backing off — never 1 for several persons,
    // a single file hides everyone behind person 0 (?cols= forces one).  Translations only.
    const formation = { cols: 1, rows: 1, spacing: spacingParam || 1.7, elev: elevParam ?? 20, dolly: 0, dist: 0 };
    function fitFormation() {
        const c2w0 = invert4(baseView);
        const right = [c2w0[0], c2w0[1], c2w0[2]], down0 = [c2w0[4], c2w0[5], c2w0[6]], fwd0 = [c2w0[8], c2w0[9], c2w0[10]];
        const cam0 = [c2w0[12], c2w0[13], c2w0[14]];
        const anchor = [0, 1, 2].map((k) => P0.centroid[k] + P0.transMid[k]);
        const e = formation.elev * Math.PI / 180, ce = Math.cos(e), se = Math.sin(e);
        const fwd = [0, 1, 2].map((k) => ce * fwd0[k] + se * down0[k]);       // pitched down: OpenCV axes (right, down, forward)
        const down = [0, 1, 2].map((k) => ce * down0[k] - se * fwd0[k]);
        const dist0 = (anchor[0] - cam0[0]) * fwd0[0] + (anchor[1] - cam0[1]) * fwd0[1] + (anchor[2] - cam0[2]) * fwd0[2];
        const sx = formation.spacing, sz = 1.2 * sx;
        const gap = (A, B) => Math.max(sx, 0.8 + A.wander + B.wander);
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
                        P.offset[k] = P.slot[k] - P.centroid[k] - P.transMid[k];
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
            for (const P of persons) {
                const c = P.slot, R = 1.1 + P.wander;
                const x = view[0] * c[0] + view[4] * c[1] + view[8] * c[2] + view[12];
                const y = view[1] * c[0] + view[5] * c[1] + view[9] * c[2] + view[13];
                const z = view[2] * c[0] + view[6] * c[1] + view[10] * c[2] + view[14];
                d = Math.max(d, fx * (Math.abs(x) + R) / hw + R - z, fy * (Math.abs(y) + R) / hh + R - z);
            }
            return { c2w, ctr, d: Math.max(0, d) };
        };
        let best = null;
        for (let cols = Math.min(NP, 2); cols <= NP; cols++) {
            if (colsParam !== null && cols !== colsParam) continue;
            const rows = place(cols);
            const f = fit();
            if (!best || f.d < best.d - 1e-6) best = { cols, rows, ...f };
        }
        if (!best) { place(colsParam); best = { cols: colsParam, rows: Math.ceil(NP / colsParam), ...fit() }; }
        place(best.cols);
        const dolly = dollyParam !== null ? dollyParam : best.d;
        formation.cols = best.cols; formation.rows = best.rows;
        formation.dolly = +dolly.toFixed(3); formation.dist = +(dist0 + dolly).toFixed(3);
        const c2w = best.c2w;
        for (let k = 0; k < 3; k++) c2w[12 + k] -= fwd[k] * dolly;
        trackedView = invert4(c2w);
        pivot = best.ctr;
        // the orbit turns about the formation centre with the base camera's up (the pitched
        // camera's own up would tilt the turntable)
        orbitFrame = makeOrbit([-down0[0], -down0[1], -down0[2]], [c2w[12], c2w[13], c2w[14]], pivot);
        for (const P of persons) P.lastFrameIdx = -1;      // the offsets moved: re-pose and re-sort everyone
    }
    viewMatrix = trackedView.slice();
    resize();
    viewMatrix = trackedView.slice();
    if (!multi) {
        const c2w = invert4(viewMatrix);
        orbitFrame = makeOrbit([-c2w[4], -c2w[5], -c2w[6]], [c2w[12], c2w[13], c2w[14]], pivot);
    }
    window.addEventListener('resize', resize);

    // ── orbit controls ──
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
                const ds = Math.hypot(startX - altX, startY - altY) / Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
                dolly(0.5 * (1 - ds));
                startX = e.touches[0].clientX; startY = e.touches[0].clientY; altX = e.touches[1].clientX; altY = e.touches[1].clientY;
            }
        }, { passive: false });
        canvas.addEventListener('touchend', (e) => { e.preventDefault(); down = 0; }, { passive: false });
    }

    // ── per-frame work ──
    // ?sort=exact (default): after the compute pass, the key pass keys every person's band of the
    // centres it just wrote — 16-bit depth keys on a range common to all persons (each person's
    // mid-walk pivot depth ± its clearance radius under proj*view) — the keys are read back
    // (asynchronously in the frame loop, synchronously in a capture) and the main thread
    // counting-sorts them into one front-to-back order over the global index space.  Geometry and
    // order come from the same driving frame, by construction (see frameExact).
    // The legacy modes (`joint | neutral | readback`) keep the workers: one person, its worker
    // posts the order itself; several, every worker posts keys on the common range and the main
    // thread merges them whenever new keys arrived (`uploadOrders`) — the approximation is the
    // dominant-joint centres and the asynchronous arrival.  `sortEpoch` counts the views the
    // sorts were made on (+1 on every view change, every capture); keys of two persons are merged
    // only when they are from the same epoch.  `sortReq` numbers the worker requests, so a capture
    // awaits its own replies and not an older frame's.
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
    function uploadOrders() {
        mergeMs = 0;
        if (!ordersDirty) return;
        if (multi) {
            // keys from an older view are not comparable with the current ones: the last complete
            // order stays on screen until every person's keys are from this epoch
            for (const P of persons) if (P.keysEpoch !== sortEpoch) return;
            globalSort();
        } else mergedOrder.set(P0.order, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, indexBuffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, mergedOrder);
        ordersDirty = false;
    }
    // the key range of one sort: every person's mid-walk pivot depth (canonical centroid + mid-walk
    // trans + formation offset = its slot when several) ± its clearance radius, 1.6 m + the take's
    // walk half-range (the whole body from any pitch; 65536 bins over >= 3.2 m = 0.05 mm),
    // measured the way the keys measure depth (the z row of proj*view)
    function keyRange(view) {
        const len = Math.hypot(view[2], view[6], view[10]);
        let dmin = Infinity, dmax = -Infinity;
        for (const P of persons) {
            // ?canonical=1 poses nothing: the compute pass places the body at mean + offset, without the trans
            const c = [0, 1, 2].map((k) => P.centroid[k] + (posed ? P.transMid[k] : 0) + P.offset[k]), R = (1.6 + P.wander) * len;
            const d = view[2] * c[0] + view[6] * c[1] + view[10] * c[2];
            if (d - R < dmin) dmin = d - R;
            if (d + R > dmax) dmax = d + R;
        }
        return { dmin, dscale: 65535 / Math.max(dmax - dmin, 1e-6) };
    }

    // FK + the frame uniform block of one person; false when its driving frame did not move
    function posePerson(P, t) {
        if (t === P.lastFrameIdx) return false;
        const pose = P.seq.pose(t);
        P.fk(pose.aa, P.A34);
        for (let k = 0; k < 3; k++) P.trans[k] = (posed ? pose.trans[k] : 0) + P.offset[k];
        P.frameData.set(P.A34, 0);
        P.frameData.set(pose.expr, NJ * 12);
        P.frameData[NJ * 12 + exprDim] = P.trans[0];
        P.frameData[NJ * 12 + exprDim + 1] = P.trans[1];
        P.frameData[NJ * 12 + exprDim + 2] = P.trans[2];
        gl.bindBuffer(gl.UNIFORM_BUFFER, P.frameUBO);
        gl.bufferSubData(gl.UNIFORM_BUFFER, 0, P.frameData);
        P.pending = t;
        return true;
    }
    // the raw window of one person: its rows of the regressor input, or under ?mlp=cpu its
    // coefficients straight into its rows of the coefficient texture; under ?coef=oracle the
    // take's ground-truth row goes into those rows instead and the regressor never runs
    function inputPerson(P) {
        const t = P.pending;
        if (coefMode === 'oracle') {
            const row = P.oracle.subarray(t * K_TOTAL, (t + 1) * K_TOTAL);
            if (coefScale) for (let i = 0; i < K_TOTAL; i++) coefHost[i] = row[i] * coefScale[i];   // the int8 fold, as infer.js
            else coefHost.set(row);
            uploadCoefficients(P);
            P.lastFrameIdx = t;
            return;
        }
        P.seq.window(t, windowHost);
        if (mlpMode === 'cpu') {
            coefHost.set(P.regressor.coefficients(windowHost));     // every driving frame; no cache across loops
            uploadCoefficients(P);
        } else {
            xHost.set(P.regressor.input(windowHost), P.p * NT * DynaInfer.FEAT_PAD);
        }
        P.lastFrameIdx = t;
    }
    function uploadCoefficients(P) {
        gl.bindTexture(gl.TEXTURE_2D, coefTexture);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, P.p * COEF_H, cpack ? COEF_W / 4 : COEF_W, COEF_H, cpack ? gl.RGBA_INTEGER : gl.RED_INTEGER, gl.UNSIGNED_INT,
                         new Uint32Array(coefHost.buffer));       // the same bytes: four per texel under cpack
    }
    // the eight passes, every person's rows at once; bit p of `mask` = person p moved, and the
    // shaders write only those persons' rows
    function runRegressor(mask) {
        gl.bindTexture(gl.TEXTURE_2D, xTexture);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, xW, NT * NP, mpack ? gl.RGBA_INTEGER : gl.RED_INTEGER, gl.UNSIGNED_INT,
                         new Uint32Array(xHost.buffer));
        gpuBegin('mlp');
        for (let rep = 0; rep <= mlpBurn; rep++) {
            let input = xTexture;
            for (const p of passes) { mlpPass(p, input, mask); input = p.target; }
        }
        gpuEnd();
    }

    // Returns the two halves the profiler keeps apart: `fkMs` is the SMPL-X forward kinematics and
    // the frame-UBO uploads of every person whose driving frame moved (posing input — it belongs
    // to the basis line, not to the regressor), `mlpMs` the coefficient computation alone: the raw
    // windows, their normalisation, and either the eight fragment passes over all persons at once
    // or infer.js's `regressor.coefficients` per person plus the coefficient uploads.  A repeated
    // driving frame does neither, so both are genuinely 0 and the EMA must see the 0.
    function loadFrames(times) {
        const c0 = performance.now();
        let any = false, mask = 0;
        for (const P of persons) {
            P.changed = posePerson(P, times[P.p]);
            if (P.changed) { any = true; mask |= 1 << P.p; }
        }
        if (syncTiming) gl.finish();        // else the UBO upload's GPU time lands on the MLP line
        const c1 = performance.now();
        if (any) {
            for (const P of persons) if (P.changed) inputPerson(P);
            if (mlpMode === 'gpu' && coefMode !== 'oracle') runRegressor(mask);
        }
        if (syncTiming) gl.finish();        // the MLP | basis boundary, so each side owns its GPU time
        const c2 = performance.now();
        return { fkMs: c1 - c0, mlpMs: c2 - c1, any };
    }

    function mlpPass(p, inTex, mask) {
        gl.useProgram(p.prog);
        if (p.u_pmask) gl.uniform1i(p.u_pmask, mask);
        gl.bindFramebuffer(gl.FRAMEBUFFER, p.fbo);
        gl.viewport(0, 0, p.tw, p.out[1]);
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

    // The compute pass: one render pass over the stacked targets, one draw per person into its
    // own band (viewport rows p*outTexH ..).  The shared samplers are bound once; between draws
    // only the three identity samplers, the two per-person uniform blocks and the row offsets
    // change — no framebuffer switch, which is what a tile-based phone GPU charges for.  Only the
    // persons whose driving frame moved are drawn (`all` forces everyone): the camera is not an
    // input here, the pass is world space, so a repeated frame would only rewrite the same band.
    // Into `slot` of the ring; the persons not drawn get their band copied from the slot holding
    // their newest geometry (`copyBands`), so every slot a request keys is complete.
    function computePass(all, slot = 0) {
        gl.useProgram(computeProgram);
        if (cubo) {
            gl.bindFramebuffer(gl.FRAMEBUFFER, coefFBO);
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, coefPBO);
            for (const P of persons) gl.readPixels(0, P.p * COEF_H, CU4, 1, gl.RGBA_INTEGER, gl.UNSIGNED_INT, P.p * cuStride);
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
            gl.bindBuffer(gl.COPY_READ_BUFFER, coefPBO);
            gl.bindBuffer(gl.COPY_WRITE_BUFFER, coefUBO);
            gl.copyBufferSubData(gl.COPY_READ_BUFFER, gl.COPY_WRITE_BUFFER, 0, 0, NP * cuStride);
            gl.bindBuffer(gl.COPY_READ_BUFFER, null);
            gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, slots[slot].fbo);
        gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
        gl.disable(gl.BLEND);
        const bind = (unit, tex) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex); };
        bind(1, geomTexture); bind(4, sfix ? fixTexture : worigTexture); bind(5, exprTexture);
        bind(6, basisTextures.xyz); bind(7, basisTextures.scaling); bind(8, basisTextures.rotation);
        bind(9, basisTextures.opacity); bind(10, basisTextures.shs); bind(11, basisTextures.skinning);
        bind(12, gscaleTexture); bind(13, coefTexture); bind(14, blockTexture);
        gl.bindVertexArray(vaoQuad);
        gpuBegin('basis');
        let drawn = 0;
        for (const P of persons) {
            if (!all && !P.changed && P.geomSlot >= 0) continue;
            gl.viewport(0, P.p * outTexH, OUT_W, outTexH);
            bind(0, P.baseTexture); bind(2, P.v5Texture); bind(3, P.skinTexture);
            if (vskip) bind(vmaskUnit, P.vmaskTexture);
            gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, P.identUBO);
            gl.bindBufferBase(gl.UNIFORM_BUFFER, 1, P.frameUBO);
            if (cubo) gl.bindBufferRange(gl.UNIFORM_BUFFER, 3, coefUBO, P.p * cuStride, CU_BYTES);
            gl.uniform1i(u_coefRow, P.p * COEF_H);
            gl.uniform1i(u_outRow, P.p * outTexH);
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
    // holding their newest geometry — 2 x 640 KB per person, against a recompute of a person whose
    // driving frame did not move (~10 ms on a phone)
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
    // pos + cov of every person's band in one slot, for the check below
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

    // the exact sort: read one person's band of the compute pass back and hand its worker real centres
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

    function sortMessage(P, frameId, view, range) {
        const head = { view, frameId, req: ++sortReq, epoch: sortEpoch };
        if (range) { head.dmin = range.dmin; head.dscale = range.dscale; }
        if (sortMode === 'readback') {
            const p = exactPositions(P).slice();
            return [{ ...head, exact: p.buffer }, [p.buffer]];
        }
        const a = P.A34.slice();
        return [{ ...head, A: a.buffer, trans: [P.trans[0], P.trans[1], P.trans[2]] }, [a.buffer]];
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
    // ?sort=exact: pass K over every person's band of one geometry slot (the centres pass D draws)
    // into the key target, the keys read back into a pixel-pack buffer behind a fence, and the
    // order sorted + uploaded once the fence signalled, a display frame or more later
    // (`landRequests`).  A request = { slot, view, times }; up to `inflight` of them fly at once.
    // A geometry request owns a slot of the ring that no draw reads (`shown` is the slot the index
    // buffer's order is for), so a landed request is always drawn with its own geometry — never a
    // stale pairing; a view-only request (the free camera moved, or nothing consistent to draw)
    // re-keys the newest geometry in place.  Requests land in issue order (one GL queue); when
    // several have landed by the time the main thread looks, only the newest is sorted.
    // `exactSort` is the synchronous version for captures (a readPixels straight into `keyBuf`);
    // `sortKeys` is the counting sort + index-buffer upload both share.
    let captureSortMs = 0;               // the last synchronous (capture) sort, exactSort: total and
    const captureSortParts = [0, 0, 0, 0];  // [compute wait (?sync=1 only) + key pass issue, readback, counting sort, upload] ms
    const reqs = [];                     // in flight, oldest first: { sync, pbo, slot, geom, view, times, epoch, issued, waits }
    const freePBOs = keyPBOs.slice();
    let shown = 0;                       // the slot the index buffer's order (and the last draw) is for
    let haveOrder = false;               // ... and whether there is one (false until the first landing, and after a cancel)
    let drawView = null;                 // the view that order was keyed for (the tracked camera draws with it)
    const slotIssued = new Array(NBUF).fill(0);   // when each slot's geometry was requested (its age is what a landing reports)
    let lastLandAge = 0;                 // the age of the geometry the newest landing put on screen, ms: compute issue -> sorted (the GPU's headroom: a display frame or two when it keeps up, the whole queue when it is behind)
    const FENCE_PATIENCE_MS = 1000;      // a request unsignalled this long is read back blocking (a fence that never signals: lost context, a driver quirk)
    let forcedLands = 0;                 // ... how often that happened
    let landMs = [];                     // that age for every landing of the window (the order's age when first drawn)
    let windowUpdates = 0, windowSkipped = 0;   // landings that put new geometry on screen; requests superseded before sorting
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
        reqs.push({ sync, pbo, slot, geom, view: viewMatrix.slice(), times: times.slice(), epoch: ++sortEpoch, issued, waits: 0 });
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
            shown = r.slot; drawView = r.view; haveOrder = true;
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
        haveOrder = false; drawView = null;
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
        shown = slot; drawView = viewMatrix.slice(); haveOrder = true;
        const s4 = performance.now();
        captureSortParts[0] = s1 - s0; captureSortParts[1] = s2 - s1; captureSortParts[2] = s3 - s2; captureSortParts[3] = s4 - s3;
        captureSortMs = s4 - s0;
    }
    // The legacy modes: a sort is posted to a person when its pose moved, and to everyone when the
    // view did (the worker throttles: one sort in flight, the newest pending view wins).  Under
    // the tracked camera that is once per driving frame per person, not once per display frame.
    // The key range only changes with the view, and a view change posts to everyone, so the keys
    // the main thread merges are on one range (bar the frames while a view change's keys are still
    // arriving, one or two under the free camera).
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

    // `view` is the one the index buffer's order was made for (the current one unless said
    // otherwise), `slot` the geometry it was keyed on
    function renderPass(view = viewMatrix, slot = shown) {
        const w = canvas.width, h = canvas.height;
        ensureAccum(w, h);
        gpuBegin('render');
        gl.viewport(0, 0, w, h);
        gl.bindFramebuffer(gl.FRAMEBUFFER, accumFBO);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.useProgram(splatProgram);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, slots[slot].pos);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, slots[slot].cov);
        gl.uniformMatrix4fv(u_projection, false, projectionMatrix);
        gl.uniformMatrix4fv(u_view, false, view);
        gl.uniform2fv(u_focal, focal);
        gl.uniform2fv(u_viewport, viewportCss);
        gl.bindVertexArray(vaoSplat);
        for (let rep = 0; rep <= drawBurn; rep++)
            gl.drawArraysInstanced(gl.TRIANGLE_FAN, 0, 4, NP * G);  // every person, one draw, the merged order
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
        gpuEnd();
    }

    // Render driving frame t (of every person, clamped to its take) with the tracked camera — or,
    // `keepView`, with the view as it stands (an orbited free camera) — returning RGBA bytes (top
    // row first).
    const clampT = (P, t) => Math.max(0, Math.min(P.nFrames - 1, t));
    async function captureFrame(t, keepView = false) {
        if (!keepView) viewMatrix = trackedView.slice();
        applyIntrinsics();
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
    // everything else the frame does before the rasteriser — FK, the frame UBO, the block-local
    // compute pass (basis reconstruct + activate + pose_v5 LBS) and the sort: under ?sort=exact
    // the landing of last frame's keys (getBufferSubData, counting sort, upload) and this frame's
    // key pass + readback request, all on the main thread and so already inside the measured span
    // (`sort` in the /log record is that cost); under the legacy worker modes the sort hand-off
    // plus the worker's own measurement of the sort it ran off-thread, which makes mlp + basis +
    // render a serial-equivalent cost, not a wall-clock frame time.  `infer` keeps the old
    // single-bucket number (main thread, everything but the draw) so the two accountings stay
    // comparable inside one /log record.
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
    let drawsTotal = 0, updatesTotal = 0;   // since load (__dyna.stats(), for the headless checks)
    function updateProfiler(now, ms, t) {
        windowRafs++;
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
            el('fps-val').textContent = vsyncOverr ? Math.min(vsyncOverr, Math.round(avgFps * vsyncOverr / 30))
                                                   : Math.min(60, Math.round(avgFps));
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
        if (!windowN) { avgFps = 0; el('fps-val').textContent = '0'; }
        // the pose rate: updates (new geometry on screen) per second of the window — the number
        // the fps line is not under the free camera, which draws every display frame it moves in
        el('ups-val').textContent = (1000 * windowUpdates / winMs).toFixed(1);
        diag.log('frames', {
            // drawn display frames per second of the window, and the landings that put new geometry
            // on screen per second (the rate the avatars move at; equal to fps under ?redraw=change
            // with the tracked camera, below it by the duplicate draws under auto / always)
            fps: +(1000 * windowN / winMs).toFixed(1), ups: +(1000 * windowUpdates / winMs).toFixed(1), winMs: +winMs.toFixed(0),
            gapP50: p(0.5), gapP95: p(0.95), gapMax: sorted.length ? +sorted[sorted.length - 1].toFixed(0) : null,
            stallsTotal,
            mlpMs: per(windowMlp, 3),
            basisSortMs: per(windowBasis),
            renderMs: per(windowRender),
            // the audit trail for the split; `inferMs` is the old single bucket, still measured
            // the old way.  Legacy worker modes: fk+UBO and the off-thread sort are the two
            // pieces that moved out of it, so mlpMs + basisSortMs = inferMs + sortMs.  ?sort=exact:
            // `sortMs` (the landing, the counting sort, the request) is main-thread time already
            // inside `inferMs` and `basisSortMs` — never add it again.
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
            inflight: exact ? inflight : null, redraw: exact ? redraw : null, burn, drawBurn, mlpBurn, lowp, pack4, pack3, sfix, vskip, mpack, cubo,
            gpuMs: gpuExt ? gpuWindow() : null,
            canvas: [canvas.width, canvas.height], dpr, sync: syncTiming, rung: rungKey, precision, device: device.label,
        });
        gaps = []; windowStart = now; windowN = 0; windowRafs = 0; windowUpdates = 0; windowSkipped = 0; landMs = [];
        windowMlp = windowBasis = windowRender = windowInfer = windowSort = windowFk = windowMerge = 0;
    }

    // ── main loop ──
    // Every person runs its own take at its own phase: t_p = (animationTime + phase_p) * fps mod
    // its length, so they drift apart by design.  Per display frame: pose + regressor for the
    // persons whose driving frame moved, their compute bands, their sorts, then one render of all.
    let animationTime = 0, lastAnimTime = 0, capturing = false;
    let rafPeriod = 1000 / 60, lastRaf = 0;   // the display frame period the page sees (an EMA of the rAF gaps)
    let lastNice = 0;                         // ?nice_camera_work: the previous turned display frame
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
        if (camMode === 'tracked') viewMatrix = trackedView.slice();
        // ?nice_camera_work: the turn by real time (a gap past 250 ms, a hidden tab, is not caught up)
        if (niceSpeed && camMode === 'free') {
            if (lastNice) orbit(-niceSpeed * 2 * Math.PI / NICE_TURN_S * Math.min(now - lastNice, 250) / 1000, 0);
            lastNice = now;
        }
        gpuCollect();
        const ms = exact ? frameExact(now) : frameLegacy();
        updateProfiler(now, ms, times[0]);
        requestAnimationFrame(frame);
    };
    // ?sort=exact, pipelined.  Per display frame: (1) land — the newest signalled request's keys
    // are sorted and uploaded and its slot becomes `shown`; (2) draw `shown` with that order when
    // there is something new (a landing, the free camera moved, a cleared canvas) — ?redraw=change,
    // the default: a duplicate draw of the same geometry under the same view shows nothing new and
    // costs the GPU a draw that delays the next update, so the fps line reads the rate the picture
    // changes at; =always draws every display frame, =auto while the GPU keeps up (the newest
    // landing within a display frame or two and the oldest request in flight younger than that),
    // both for the frame counter's sake only; (3) issue — the driving frames that moved are posed,
    // regressed and computed into a free slot and its keys requested; or the moved view (nothing
    // consistent to draw after a cancel) re-keys the newest geometry.  Up to `inflight` requests
    // fly, so the GPU always has the next update queued while the main thread sorts.  The tracked
    // camera draws a request with its own view (the take's camera belongs to its driving frame);
    // the free camera draws the current view over the newest order — a few degrees stale for a
    // request's flight, refreshed by the next one — so it answers every display frame.
    // ?inflight=0 is the blocking loop: one request, one slot, nothing drawn while it flies, the
    // next driving frame computed in place behind the draw.  A driving frame that arrives while
    // every request slot is taken is dropped (the animation clock is real time).  A resize between
    // a request and its landing draws that one frame with the request's view through the new
    // intrinsics: cosmetic, one frame.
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
            if (landed || moved || again || needDraw) { renderPass(camMode === 'free' ? viewMatrix : drawView, shown); drew = true; needDraw = false; }
        }
        if (syncTiming) gl.finish();
        const t2 = performance.now();
        let load = { fkMs: 0, mlpMs: 0, any: false }, reqMs = 0;
        if (reqs.length < NREQ) {
            const slot = freeSlot();
            if (slot >= 0) {
                load = loadFrames(times);       // { fkMs, mlpMs, any }, with its own gl.finish under ?sync=1
                if (load.any) {
                    computePass(false, slot);   // the persons whose driving frame moved (+ any whose band there is old)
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
    // the legacy worker modes: pose + regressor, compute, sort dispatch, the arrived orders, draw
    function frameLegacy() {
        const t0 = performance.now();
        const load = loadFrames(times);     // { fkMs, mlpMs, any }, with its own gl.finish under ?sync=1
        if (load.any) { computePass(false); windowUpdates++; updatesTotal++; }   // the persons whose driving frame moved
        dispatchSorts(times[0]);
        uploadOrders();                     // the arrived keys → one order (sort work, so before t1)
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

    window.__dyna = {
        manifest, identity, sequence, rung: rungKey, data: DATA, frames: nFrames, evalFrames: seqJson.frames,
        sharedBytes, identityBytes, fbBits, precision, sortMode, mlpMode, coefMode, camMode, niceSpeed, bg: bgValue,
        resolution: [imgW, imgH], wire, burn, drawBurn, mlpBurn, lowp, pack4, pack3, sfix, vskip, mpack, cubo,
        // the free camera from a script: relative (radians) and absolute (degrees, metres) about the pivot
        orbit(dx, dy) { if (camMode === 'free') orbit(dx, dy); },
        dolly(dz) { if (camMode === 'free') dolly(dz); },
        orbitTo(yawDeg, pitchDeg, r) { if (camMode === 'free') orbitTo(yawDeg, pitchDeg, r); },
        orbitState() { return orbitFrame.state(invert4(viewMatrix)); },
        stats() { return { draws: drawsTotal, updates: updatesTotal, pending: exact ? reqs.length : null, forcedLands }; },
        persons: persons.map((P) => ({ take: P.take, sequence: P.seqName, frames: P.nFrames, phase: P.phase,
                                       slot: P.slot.slice(), offset: P.offset.slice(), wander: +P.wander.toFixed(3) })),
        formation: multi ? formation : null,
        // is the index buffer's order non-decreasing in the keys it was sorted on (exact, or the
        // legacy workers' with several persons)?  `clamped` counts keys pinned to the range's ends
        // (a Gaussian outside the clearance sphere; 0 means every key is a real depth)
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
        // the raw coefficient vector the GPU (or infer.js) produced for person p, for the node cross-check
        readCoefficients(t, p = 0) {
            loadFrames(persons.map((P) => clampT(P, t)));
            if (exact) cancelRequests();  // the orders in flight are void; the next frame re-keys
            computePass(true, shown);     // the geometry follows the frame it just loaded
            const buf = new Uint32Array(COEF_W * COEF_H * (cpack ? 1 : 4));
            gl.bindFramebuffer(gl.FRAMEBUFFER, coefFBO);
            gl.readBuffer(gl.COLOR_ATTACHMENT0);
            gl.readPixels(0, p * COEF_H, cpack ? COEF_W / 4 : COEF_W, COEF_H, gl.RGBA_INTEGER, gl.UNSIGNED_INT, buf);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            const f = new Float32Array(buf.buffer), out = new Float32Array(K_TOTAL);
            for (let i = 0; i < K_TOTAL; i++) out[i] = f[cpack ? i : 4 * i];   // R32UI reads back as RGBA slots
            return Array.from(out);
        },
        // the posed centres of every person at driving frame t — fp32 xyz, Gaussian g of person p
        // at 3 * (p * G + g) — as base64 (the quality checks of the compute cuts against the plain loop)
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
        fbBits, frames: nFrames, resolution: [imgW, imgH], rung: rungKey, precision, coef: coefMode,
        persons: NP, takes, formation: multi ? formation : null,
    });
    window.__dynaReady = true;
    galaTell({ type: 'ready', frames: nFrames });
}

main().catch((err) => {
    console.error(err);
    const m = document.getElementById('message');
    if (m) m.innerText = err.toString();
    const overlay = document.getElementById('loading-overlay');
    if (overlay) overlay.style.display = 'none';
    window.__dynaError = err.toString();
    galaTell({ type: 'error', message: err.toString() });
});
