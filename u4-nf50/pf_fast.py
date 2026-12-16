r"""Faster evaluation of the pf_state.py Pfaffian backflow on the QMBL verifier path; the same function to float64 rounding.

    op_verify.py score --state jax:neuralhubbard/pf_fast.py:build --params state.npz ...

Same parameter file and same psi as pf_state.build; only how it is computed changes:

1. Each call deduplicates its rows (the verifier's padded connections repeat x; with chunk_size samples per local
   energy call about 44% of the 6x48 rows are copies), then evaluates the unique rows in fixed chunks of PF_CHUNK
   (lax.map, chunks past the last unique row skipped by lax.cond; a chunk with at most PF_SMALL rows left runs a
   PF_SMALL-row program). Rows of a chunk never mix, so log psi of a configuration does not depend on the rest of
   the call beyond float64 rounding of the chunk shape.
2. The 3x3 circular convolutions run as one GEMM per layer over rows of the short lattice axis:
   (B*LY, 3*LX*C) x (3*LX*C, LX*C), the LX-direction taps folded into a block-circulant weight, so the im2col copy
   is 3x the activations instead of 9x.
3. The pairing matrix is built only on the occupied orbitals (n_up + n_dn rows instead of 2N).
Projected parameter files (perms, chars) evaluate every image row through the same path.
Env: PF_CHUNK (1024), PF_SMALL (64), PF_DEDUP (1).
"""
import os
import re
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pf_state  # noqa: E402

load_params = pf_state.load_params


def row_weights(w, LX):
    """(O, C, 3, 3) conv weight -> (3 * LX * C, LX * O): out[y, x', o] = sum_b in[y + b - 1, x, c] M[(b, x, c), (x', o)]."""
    O, C = w.shape[0], w.shape[1]
    sel = np.zeros((3, LX, LX), np.float64)                       # sel[a, x, x'] = [x == x' + a - 1 mod LX]
    for a in range(3):
        for xp in range(LX):
            sel[a, (xp + a - 1) % LX, xp] += 1.0
    M = jnp.einsum("axz,ocab->bxczo", jnp.asarray(sel, w.dtype), w)   # (3b, LX x, C, LX x', O)
    return M.reshape(3 * LX * C, LX * O)


def make_logpsi(LX, LY, n_up, n_dn, dtype=jnp.float64):
    """(params, s (B, 2N) quantax order [up, down] 0/1) -> (sign, log|psi|), unprojected base of pf_state."""
    N = LX * LY
    disp_idx, neg_idx, dist = pf_state._tables(LX, LY)
    disp_idx = jnp.asarray(disp_idx)
    dist = jnp.asarray(dist, dtype)

    def features(p, Ms, s):
        B = s.shape[0]
        idx = s[:, :N] + 2 * s[:, N:]
        x = jnp.transpose(p["PE"][:, idx, 0, 0], (1, 2, 0))           # (B, N, C), site n = x * LY + y
        C = x.shape[-1]
        x = jnp.transpose(x.reshape(B, LX, LY, C), (0, 2, 1, 3))      # (B, LY, LX, C)

        def conv(h, M, b):
            pt = jnp.stack([jnp.roll(h, 1 - k, axis=1) for k in range(3)], axis=2)   # (B, LY, 3, LX, C): in[y + k - 1]
            pt = pt.reshape(B * LY, 3 * LX * C)
            return (pt @ M).reshape(B, LY, LX, C) + b.reshape(1, 1, 1, -1)

        for M1, b1, M2, b2 in Ms:
            r = x
            x = x * jax.lax.rsqrt(jnp.mean(x * x, axis=(1, 2, 3), keepdims=True) + 1e-5)
            x = conv(jax.nn.gelu(x), M1, b1)
            x = conv(jax.nn.gelu(x), M2, b2)
            x = x + r
        x = x / jnp.sqrt(len(Ms) + 1.0)
        x = jnp.transpose(x, (0, 2, 1, 3)).reshape(B, N, 2, C // 2)
        return jnp.transpose(x, (0, 2, 1, 3))                         # (B, 2, N, d)

    def pairing(p, y, s):
        W = p["W"]
        W_ud, W_uu, W_dd = W[0], (W[1] - W[1][neg_idx]) / 2, (W[2] - W[2][neg_idx]) / 2
        ou = jnp.flatnonzero(s[:N] > 0, size=n_up)
        od = jnp.flatnonzero(s[N:] > 0, size=n_dn)
        yu, yd = y[0][ou], y[1][od]
        f_uu = jnp.einsum("ia,ija,ja->ij", yu, W_uu[disp_idx[ou][:, ou]], yu)
        f_ud = jnp.einsum("ia,ija,ja->ij", yu, W_ud[disp_idx[ou][:, od]], yd)
        f_dd = jnp.einsum("ia,ija,ja->ij", yd, W_dd[disp_idx[od][:, od]], yd)
        pref = jnp.exp(-jax.nn.softplus(p["theta"]) * dist)
        pref = pref / jnp.sum(pref)
        P = jnp.block([[pref[ou][:, ou], pref[ou][:, od]], [pref[od][:, ou], pref[od][:, od]]])
        f = jnp.block([[f_uu, f_ud], [-f_ud.T, f_dd]]) * P
        return pf_state.slogpf_shrink((f - f.T) / 2)

    def prepare(p):
        p = {k: (v.astype(dtype) if jnp.issubdtype(v.dtype, jnp.floating) else v) for k, v in p.items()}
        nb = sum(1 for k in p if k.startswith("b") and k.endswith("_w1"))
        Ms = [(row_weights(p[f"b{i}_w1"], LX), p[f"b{i}_b1"], row_weights(p[f"b{i}_w2"], LX), p[f"b{i}_b2"])
              for i in range(nb)]
        return p, Ms

    def base(pM, s):
        p, Ms = pM
        return jax.vmap(lambda yi, si: pairing(p, yi, si))(features(p, Ms, s), s)

    return prepare, base


def _pack(x):
    """(b, d) 0/1 -> tuple of uint64 key words."""
    d = x.shape[1]
    nw = -(-d // 64)
    xp = jnp.pad(x.astype(jnp.uint64), ((0, 0), (0, nw * 64 - d)))
    sh = jnp.arange(64, dtype=jnp.uint64)
    return tuple(jnp.sum(xp[:, 64 * w:64 * (w + 1)] << sh, axis=1, dtype=jnp.uint64) for w in range(nw))


def _unpack(K, d):
    """(c, nw) uint64 key words -> (c, d) 0/1 int32 rows (inverse of _pack)."""
    sh = jnp.arange(64, dtype=jnp.uint64)
    return ((K[:, :, None] >> sh) & 1).reshape(K.shape[0], -1)[:, :d].astype(jnp.int32)


def _chunk_map(fn, U, n_u, chunk, small):
    """fn on the first n_u rows of U (bp, ...) in fixed chunks; chunks past n_u give zeros, the one holding the
    last rows runs on its first `small` rows when they suffice."""
    bp = U.shape[0]
    small = min(small, chunk)
    proto = jax.eval_shape(fn, jax.ShapeDtypeStruct((small,) + U.shape[1:], U.dtype))

    def zeros(c):
        return tuple(jnp.zeros((c,), o.dtype) for o in proto)

    def one(args):
        k, xc = args
        left = n_u - k * chunk

        def run_small(xc):
            return tuple(jnp.concatenate([o, z]) for o, z in zip(fn(xc[:small]), zeros(chunk - small)))

        if small < chunk:
            sel = jnp.where(left <= 0, 0, jnp.where(left <= small, 1, 2))
            return jax.lax.switch(sel, [lambda xc: zeros(chunk), run_small, lambda xc: tuple(fn(xc))], xc)
        return jax.lax.cond(left <= 0, lambda xc: zeros(chunk), lambda xc: tuple(fn(xc)), xc)

    outs = jax.lax.map(one, (jnp.arange(bp // chunk), U.reshape((bp // chunk, chunk) + U.shape[1:])))
    return tuple(o.reshape(bp) for o in outs)


def unique_eval(fn, keys, d, chunk, small):
    """fn((c, d) int32 rows) -> tuple of (c,) arrays, evaluated once per distinct key (tuple of (b,) uint64 words,
    as _pack gives) in fixed-shape chunks; rows are unpacked from the keys chunk by chunk."""
    b = keys[0].shape[0]
    bp = -(-b // chunk) * chunk
    *sk, perm = jax.lax.sort((*keys, jnp.arange(b, dtype=jnp.int32)), num_keys=len(keys))
    first = jnp.zeros((b,), bool).at[0].set(True)
    for k in sk:
        first = first | jnp.concatenate([jnp.ones((1,), bool), k[1:] != k[:-1]])
    rank = jnp.cumsum(first.astype(jnp.int32)) - 1
    K = jnp.zeros((bp, len(sk)), jnp.uint64).at[jnp.where(first, rank, bp)].set(jnp.stack(sk, 1), mode="drop")
    outs = _chunk_map(lambda kc: fn(_unpack(kc, d)), K, rank[-1] + 1, chunk, small)
    return tuple(jnp.zeros((b,), o.dtype).at[perm].set(o[rank]) for o in outs)


def chunked_unique(fn, x, chunk, small, dedup=True):
    """fn((c, d)) -> tuple of (c,) arrays, evaluated once per distinct 0/1 row of x (b, d) in fixed-shape chunks."""
    b, d = x.shape
    if dedup:
        return unique_eval(fn, _pack(x), d, chunk, small)
    bp = -(-b // chunk) * chunk
    outs = _chunk_map(fn, jnp.pad(x, ((0, bp - b), (0, 0))), jnp.asarray(b, jnp.int32), chunk, small)
    return tuple(o[:b] for o in outs)


def build(instance):
    n = int(instance.get("n_sites", 64))
    m = re.fullmatch(r"rectangular-(\d+)x(\d+)", str(instance.get("lattice", "")))
    LX, LY = (int(m[1]), int(m[2])) if m else (int(round(n ** 0.5)),) * 2
    assert LX * LY == n, (instance.get("lattice"), n)
    n_up = n_dn = int(instance.get("params", {}).get("Nf", 28))
    N = LX * LY
    ne = n_up + n_dn
    chunk = int(os.environ.get("PF_CHUNK", 1024))
    small = int(os.environ.get("PF_SMALL", 64))
    dedup = os.environ.get("PF_DEDUP", "1") == "1"
    prepare, base = make_logpsi(LX, LY, n_up, n_dn)

    def apply_fn(params, x):
        x = jnp.asarray(x).astype(jnp.int32)
        s = jnp.concatenate([x[:, N:], x[:, :N]], axis=1)              # quantax order [up, down]
        pM = prepare(params)
        if "perms" not in params:
            sign, logabs = chunked_unique(lambda c: base(pM, c), s, chunk, small, dedup)
        else:
            perms, chars = params["perms"], params["chars"]
            B, G = s.shape[0], perms.shape[0]

            def fsign(si):
                occ = jnp.flatnonzero(si > 0, size=ne)
                return jax.vmap(lambda pm: pf_state_parity(jnp.argsort(pm)[occ]))(perms)

            sg = jax.vmap(fsign)(s)
            imgs = s[:, perms].reshape(B * G, -1)
            sgn, la = chunked_unique(lambda c: base(pM, c), imgs, chunk, small, dedup)
            sgn, la = sgn.reshape(B, G), la.reshape(B, G)
            c = chars[None] * sg * sgn
            mx = jnp.max(la, axis=1, keepdims=True)
            tot = jnp.sum(c * jnp.exp(la - mx), axis=1)
            sign, logabs = jnp.sign(tot), jnp.log(jnp.abs(tot)) + mx[:, 0]
        return logabs.astype(jnp.complex128) + jnp.where(sign < 0, 1j * jnp.pi, 0.0)

    return apply_fn


def pf_state_parity(q):
    inv = jnp.sum(jnp.triu(q[:, None] > q[None, :], k=1))
    return 1 - 2 * (inv % 2)
