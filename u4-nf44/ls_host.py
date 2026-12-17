r"""QMBL verifier host state for the one-Lanczos-step NeuralHubbard Pfaffian, psi_LS(x) = psi(x) (1 + alpha E_loc(x)).

    op_verify.py score --state python:neuralhubbard/ls_host.py:build --params ls_state.npz --instance-file inst.json

--params: a pf_state npz (sq_tools.py dump, unprojected or projected) plus `alpha` (0 or missing: plain psi).
E_loc(x) = U D(x) + sum_<ij>,s (-t) sign psi(x')/psi(x) over the valid one-hop configurations x' (verifier
convention: NetKet SpinOrbitalFermions [down sites, up sites], Jordan-Wigner sign over the orbitals between).
Each call deduplicates the configurations it is given (the verifier's padded connections repeat x) and the union of
their one-hop neighbours, then evaluates the unique ones in float64 in fixed chunks of PF_CHUNK (one compilation;
rows of a chunk never mix, so log psi of a configuration does not depend on what else is in the batch).
Env: PF_CHUNK (4096), PF_CONV (cl | matmul), PF_PFAFF (shrink | loop), LS_CHILD_JAX_PLATFORMS (the child's JAX_PLATFORMS).
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("QMBL_IN_CHILD") and os.environ.get("LS_CHILD_JAX_PLATFORMS"):
    os.environ["JAX_PLATFORMS"] = os.environ["LS_CHILD_JAX_PLATFORMS"]   # e.g. scorer on cpu, this child on cuda


def slogpf_shrink(A):
    """Parlett-Reid sign, log|pf| unrolled on the shrinking trailing block (as qmbl-hubbard PR #48)."""
    import jax.numpy as jnp
    sign = jnp.ones((), A.dtype)
    logabs = jnp.zeros((), A.dtype)
    M = A
    while M.shape[0] > 2:
        m = M.shape[0]
        ar = jnp.arange(m)
        kp = jnp.argmax(jnp.where(ar > 0, jnp.abs(M[:, 0]), -1.0))
        p = ar.at[1].set(kp).at[kp].set(1)
        M = M[p][:, p]
        sign = jnp.where(kp != 1, -sign, sign)
        piv = M[0, 1]
        sign = sign * jnp.sign(piv)
        logabs = logabs + jnp.log(jnp.abs(piv))
        tau = M[0, 2:] / jnp.where(piv == 0, 1.0, piv)
        c = M[2:, 1]
        M = M[2:, 2:] + jnp.outer(tau, c) - jnp.outer(c, tau)
    piv = M[0, 1]
    return sign * jnp.sign(piv), logabs + jnp.log(jnp.abs(piv))


def make_base(L, n_up, conv="cl", pfaff="shrink"):
    """(params, s (B, 2N) quantax order [up, down]) -> (sign, log|psi|) of the unprojected/projected pf_state."""
    import jax
    import jax.numpy as jnp
    sys.path.insert(0, HERE)
    import pf_state
    if pfaff == "shrink":
        pf_state.slogpf = slogpf_shrink
    if conv not in ("cl", "acc"):
        return pf_state.make_logpsi(L, L, n_up, n_up, conv_impl=conv)
    lp_ref = pf_state.make_logpsi(L, L, n_up, n_up)
    conv_impl = conv
    N = L * L
    shifts = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]

    def features_cl(p, s):
        idx = s[:, :N] + 2 * s[:, N:]
        x = jnp.transpose(p["PE"][:, idx, 0, 0], (1, 2, 0)).reshape(s.shape[0], L, L, -1)   # (B, X, Y, C)
        B, C = x.shape[0], x.shape[-1]

        def conv(x, w, b):
            if conv_impl == "acc":                  # nine accumulated (B*N, C) x (C, O) GEMMs, no 9C-wide copy
                y = 0
                for k, (a, c) in enumerate(shifts):
                    xs = jnp.roll(x, (-a, -c), axis=(1, 2)).reshape(B * N, -1)
                    y = y + xs @ jnp.transpose(w[:, :, k // 3, k % 3])
                return y.reshape(B, L, L, -1) + b.reshape(1, 1, 1, -1)
            pt = jnp.concatenate([jnp.roll(x, (-a, -c), axis=(1, 2)) for a, c in shifts], axis=-1)
            wk = jnp.transpose(w, (2, 3, 1, 0)).reshape(9 * w.shape[1], w.shape[0])
            return (pt.reshape(B * N, -1) @ wk).reshape(B, L, L, -1) + b.reshape(1, 1, 1, -1)

        nb = sum(1 for k in p if k.endswith("_w1"))
        for i in range(nb):
            r = x
            x = x * jax.lax.rsqrt(jnp.mean(x * x, axis=(1, 2, 3), keepdims=True) + 1e-5)
            x = conv(jax.nn.gelu(x), p[f"b{i}_w1"], p[f"b{i}_b1"])
            x = conv(jax.nn.gelu(x), p[f"b{i}_w2"], p[f"b{i}_b2"])
            x = x + r
        x = x / jnp.sqrt(nb + 1.0)
        return jnp.transpose(x.reshape(B, N, 2, C // 2), (0, 2, 1, 3))   # (B, 2, N, d)

    # reuse pf_state's pairing/projection by swapping in the channels-last features
    code = lp_ref.__code__
    cells = dict(zip(code.co_freevars, (c.cell_contents for c in lp_ref.__closure__)))
    base_fn = cells["base"]
    bcells = dict(zip(base_fn.__code__.co_freevars, (c.cell_contents for c in base_fn.__closure__)))
    pairing = bcells["pairing_slogpf"]
    dtype = jnp.float64

    def logpsi(p, s):
        p = {k: (v.astype(dtype) if jnp.issubdtype(v.dtype, jnp.floating) else v) for k, v in p.items()}
        s = s.astype(jnp.int32)
        if "perms" in p:
            raise NotImplementedError("PF_CONV=cl/acc is unprojected only; use PF_CONV=matmul for projected states")
        return jax.vmap(lambda yi, si: pairing(p, yi, si))(features_cl(p, s), s)

    logpsi.features, logpsi.pairing = features_cl, pairing
    return logpsi


MINC = int(os.environ.get("PF_MIN_CHUNK", 512))


def hop_table(L):
    """Directed nearest-neighbour hops (from, to) on the L x L torus, both directions of every bond."""
    i = np.arange(L * L)
    x, y = i // L, i % L
    right, up = ((x + 1) % L) * L + y, x * L + (y + 1) % L
    a = np.concatenate([i, i]); b = np.concatenate([right, up])
    return np.concatenate([a, b]), np.concatenate([b, a])


def unique_rows(X):
    """np.unique(X, axis=0, return_inverse=True) for 0/1 rows, on the packed bytes (one 1-D sort, not a lexsort)."""
    k = np.packbits(X.astype(bool), axis=1)
    v = np.ascontiguousarray(k).view(np.dtype((np.void, k.shape[1]))).ravel()
    _, first, inv = np.unique(v, return_index=True, return_inverse=True)
    return X[first], inv.ravel()


class LSHost:
    """Host log psi_LS(x) (int8 (n, 2N) verifier order -> complex128 (n,))."""

    def __init__(self, params, L, n_up, U, alpha, t=1.0, chunk=4096, conv="cl", pfaff="shrink"):
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        self.jnp = jnp
        self.L, self.N, self.U, self.alpha, self.t, self.chunk = L, L * L, U, alpha, t, chunk
        self.n_up = n_up
        self.p = {k: jnp.asarray(v) for k, v in params.items()}
        lp = make_base(L, n_up, conv, pfaff)
        N = self.N
        # verifier [down, up] -> quantax [up, down]; the two bases differ by a global sign only (pf_state docstring)
        self._f = jax.jit(lambda p, x: lp(p, jnp.concatenate([x[:, N:], x[:, :N]], 1).astype(jnp.int32)))
        fr, to = hop_table(L)
        self.fr = np.concatenate([fr, fr + N]); self.to = np.concatenate([to, to + N])   # down hops, up hops
        self.stats = dict(calls=0, rows=0, unique=0, evals=0, t_eval=0.0, t_host=0.0)
        self.t_start = time.perf_counter()

    def base(self, X):
        """(sign, log|psi|) of rows X (n, 2N) int8 in float64, in chunks of a few fixed sizes (chunk / 2^k, at
        least 512): the tail goes in the smallest size that holds it, so little is padded."""
        sg, la = np.empty(len(X)), np.empty(len(X))
        C, k, outs = self.chunk, 0, []
        while k < len(X):
            m = min(C, len(X) - k)
            c = C
            while c // 2 >= max(m, MINC):
                c //= 2
            part = X[k:k + m]
            if m < c:
                part = np.concatenate([part, np.repeat(part[:1], c - m, 0)])
            outs.append((k, m, self._f(self.p, self.jnp.asarray(part))))      # async dispatch
            k += m
        for k, m, (s, l) in outs:
            sg[k:k + m], la[k:k + m] = np.asarray(s)[:m], np.asarray(l)[:m]
        return sg, la

    def warm(self):
        """Compile every chunk size base() uses (chunk / 2^k, at least 512) before scoring starts."""
        x = np.zeros((1, 2 * self.N), np.int8)
        x[0, :self.n_up] = 1
        x[0, self.N:self.N + self.n_up] = 1
        c = self.chunk
        while True:
            self.base(np.repeat(x, c, 0))
            if c // 2 < MINC:
                break
            c //= 2

    def neighbours(self, X):
        """Valid one-hop configurations of rows X: (row index, config, matrix element)."""
        occ = X.astype(bool)
        r, h = np.nonzero(occ[:, self.fr] & ~occ[:, self.to])
        a, b = self.fr[h], self.to[h]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        cs = np.cumsum(X, axis=1, dtype=np.int32)
        between = cs[r, hi - 1] - cs[r, lo]                              # occupied orbitals strictly between
        Y = X[r]
        k = np.arange(len(r))
        Y[k, a] = 0
        Y[k, b] = 1
        return r, Y, -self.t * (1 - 2 * (between & 1)).astype(np.float64)

    def eloc(self, u):
        """(sign, log|psi|) of unique rows u, the connections (row, matrix element, sign, log|psi| of x'), and the
        number of unique configurations evaluated."""
        r, Y, mel = self.neighbours(u)
        allc, pos = unique_rows(np.concatenate([u, Y]))
        te = time.perf_counter()
        sg, la = self.base(allc)
        self.stats["t_eval"] += time.perf_counter() - te
        n = len(u)
        return sg[pos[:n]], la[pos[:n]], (r, mel, sg[pos[n:]], la[pos[n:]]), len(allc)

    def __call__(self, x):
        """log psi_LS = log(psi(x) (1 + alpha U D(x)) + alpha sum_x' H_xx' psi(x')), summed relative to the largest
        |psi| involved, so a node of psi (psi(x) = 0, e.g. of a projected state) still gets its Lanczos amplitude."""
        g = int(os.environ.get("LS_GROUP", 4096))
        if len(x) > g:          # big calls (padded connections) in groups of rows, in order: a sample's rows stay together
            return np.concatenate([self(x[i:i + g]) for i in range(0, len(x), g)])
        t0 = time.perf_counter()
        x = np.ascontiguousarray(np.asarray(x, np.int8))
        u, inv = unique_rows(x)
        if self.alpha:
            su, lu, (r, mel, sy, ly), ne = self.eloc(u)
        else:
            (su, lu), ne = self.base(u), len(u)
        if self.alpha:
            m = lu.copy()
            np.maximum.at(m, r, ly)
            amp = su * np.exp(lu - m) * (1 + self.alpha * self.U * (u[:, :self.N] & u[:, self.N:]).sum(1))
            np.add.at(amp, r, self.alpha * mel * sy * np.exp(ly - m[r]))
            out = m + np.log(np.abs(amp)) + 1j * np.pi * (amp < 0)
        else:
            out = lu + 1j * np.pi * (su < 0)
        st = self.stats
        st["calls"] += 1; st["rows"] += len(x); st["unique"] += len(u); st["evals"] += ne
        st["t_host"] += time.perf_counter() - t0
        every = int(os.environ.get("LS_STATS_EVERY", 0))
        if every and st["calls"] % every == 0:
            print("ls_host stats", {k: round(v, 3) if isinstance(v, float) else v for k, v in st.items()},
                  f"wall {time.perf_counter() - self.t_start:.1f}s", file=sys.stderr, flush=True)
        return out[inv]


def build(params_path, instance):
    d = dict(np.load(params_path))
    alpha = float(d.pop("alpha", 0.0))
    prm = (instance or {}).get("params", {})
    U = float(d.pop("U", prm.get("U", 4.0)))
    n = int((instance or {}).get("n_sites", 64))
    L = int(round(n ** 0.5))
    nup = int(d.pop("nup", prm.get("Nf", 25)))
    h = LSHost(d, L, nup, U, alpha, chunk=int(os.environ.get("PF_CHUNK", 4096)),
               conv=os.environ.get("PF_CONV", "cl"), pfaff=os.environ.get("PF_PFAFF", "shrink"))
    h.warm()
    print(f"ls_host: L={L} nup={nup} U={U} alpha={alpha} chunk={h.chunk}", file=sys.stderr)
    return h
