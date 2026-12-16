r"""One-Lanczos-step NeuralHubbard Pfaffian psi_LS(x) = psi(x) (1 + alpha E_loc(x)) as a pure-JAX verifier state.

    op_verify.py score --state jax:neuralhubbard/ls_fast.py:build --params ls_state.npz --instance-file inst.json

Same parameter file and same psi_LS as ls_host.build (a pf_state npz plus `alpha`, optional `U`, `nup`), but the
whole amplitude is one exported StableHLO function, so it runs in the verifier's isolated child on the GPU with no
host round trip per call: the one-hop neighbours of every row (verifier order [down sites, up sites], Jordan-Wigner
sign over the orbitals between, invalid hops masked) are formed as 64-bit keys (row key XOR hop mask, no row copies),
deduplicated together with the rows on the GPU
and psi is evaluated once per distinct configuration in fixed chunks (pf_fast.chunked_unique), then
psi_LS = psi(x) (1 + alpha U D(x)) + alpha sum_x' H_xx' psi(x') is summed relative to the largest |psi| involved.
Env: PF_CHUNK (1024), PF_SMALL (64), PF_DEDUP (1).
"""
import os
import re
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pf_fast  # noqa: E402

_EXTRA = ("alpha", "U", "nup")


def load_params(path):
    d = dict(np.load(path))
    return {k: jnp.asarray(v) for k, v in d.items()}


def hop_table(LX, LY):
    """Directed nearest-neighbour hops (from, to) on the LX x LY torus, site n = x * LY + y, both directions."""
    i = np.arange(LX * LY)
    x, y = i // LY, i % LY
    right, up = ((x + 1) % LX) * LY + y, x * LY + (y + 1) % LY
    a = np.concatenate([i, i]); b = np.concatenate([right, up])
    return np.concatenate([a, b]), np.concatenate([b, a])


def build(instance):
    n = int(instance.get("n_sites", 64))
    m = re.fullmatch(r"rectangular-(\d+)x(\d+)", str(instance.get("lattice", "")))
    LX, LY = (int(m[1]), int(m[2])) if m else (int(round(n ** 0.5)),) * 2
    assert LX * LY == n, (instance.get("lattice"), n)
    prm = instance.get("params", {})
    if float(prm.get("t1", 1)) != 1 or float(prm.get("t2", 0)) != 0:
        raise NotImplementedError(f"ls_fast: nearest-neighbour t=1 only, got {prm}")
    N = n
    chunk = int(os.environ.get("PF_CHUNK", 1024))
    small = int(os.environ.get("PF_SMALL", 64))
    dedup = os.environ.get("PF_DEDUP", "1") == "1"
    fr, to = hop_table(LX, LY)
    fr = np.concatenate([fr, fr + N]); to = np.concatenate([to, to + N])          # down hops, up hops
    lo, hi = np.minimum(fr, to), np.maximum(fr, to)
    H = len(fr)
    qpos = lambda i: (i + N) % (2 * N)                                            # noqa: E731  verifier -> quantax order
    nw = -(-2 * N // 64)
    hopmask = np.zeros((H, nw), np.uint64)
    for h in range(H):
        for i in (qpos(fr[h]), qpos(to[h])):
            hopmask[h, i // 64] |= np.uint64(1) << np.uint64(i % 64)

    def apply_fn(params, x):
        p = {k: v for k, v in params.items() if k not in _EXTRA}
        alpha = params["alpha"].astype(jnp.float64) if "alpha" in params else jnp.float64(0.0)
        U = params["U"].astype(jnp.float64) if "U" in params else jnp.float64(prm.get("U", 4.0))
        n_up = int(prm.get("Nf", 25))
        prepare, fb = pf_fast.make_logpsi(LX, LY, n_up, n_up)
        pM = prepare(p)
        x = jnp.asarray(x).astype(jnp.int32)
        b = x.shape[0]
        valid = (x[:, fr] == 1) & (x[:, to] == 0)                               # (b, H)
        cs = jnp.cumsum(x, axis=1)
        between = cs[:, hi - 1] - cs[:, lo]
        mel = jnp.where(valid, -(1 - 2 * (between & 1)).astype(jnp.float64), 0.0)
        if "perms" in p:
            raise NotImplementedError("ls_fast is unprojected only")
        kx = jnp.stack(pf_fast._pack(jnp.concatenate([x[:, N:], x[:, :N]], axis=1)), 1)   # quantax order [up, down]
        ky = kx[:, None, :] ^ jnp.where(valid[:, :, None], jnp.asarray(hopmask)[None], jnp.uint64(0))  # x itself if invalid
        kall = jnp.concatenate([kx, ky.reshape(b * H, -1)])
        if dedup:
            sg, la = pf_fast.unique_eval(lambda c: fb(pM, c), tuple(kall.T), 2 * N, chunk, small)
        else:
            sg, la = pf_fast.chunked_unique(lambda c: fb(pM, c), pf_fast._unpack(kall, 2 * N), chunk, small, False)
        su, lu = sg[:b], la[:b]
        sy, ly = sg[b:].reshape(b, H), la[b:].reshape(b, H)
        mx = jnp.maximum(lu, jnp.max(jnp.where(valid, ly, -jnp.inf), axis=1))
        D = jnp.sum(x[:, :N] * x[:, N:], axis=1).astype(jnp.float64)
        amp = su * jnp.exp(lu - mx) * (1 + alpha * U * D)
        amp = amp + alpha * jnp.sum(mel * sy * jnp.exp(jnp.where(valid, ly - mx[:, None], -jnp.inf)), axis=1)
        return (mx + jnp.log(jnp.abs(amp))).astype(jnp.complex128) + jnp.where(amp < 0, 1j * jnp.pi, 0.0)

    return apply_fn
