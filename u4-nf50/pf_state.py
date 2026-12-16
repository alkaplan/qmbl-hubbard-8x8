r"""Pure-JAX Caltech Pfaffian backflow (arXiv:2610.30321, github ChenAo-Phys/NeuralHubbard) for the QMBL verifier.

Same function as NeuralHubbard's `PfaffianBackflow` (ResConv 16x64 3x3 circular, RMSNorm, GELU;
f_ij = p_ij sum_a W_{i-j,a} y_i,a y_j,a; psi = pf[n * (f - f^T)/2 * n]) on an LX x LY periodic
square lattice, optionally projected with a quantax symmetry group stored in the parameter file
(`perms`, `chars`): psi_G(s) = sum_g chars_g sign(s, g) psi(s[perms_g]), sign = parity of the
permuted occupied modes (quantax `_permutation_sign`). No quantax/equinox/fermix needed, so it runs
on the verifier's pinned stack:

    op_verify.py score --state jax:neuralhubbard/pf_state.py:build --params state.npz ...

Verifier input: x int8 (B, 2N), 0/1, NetKet SpinOrbitalFermions order [down sites, up sites].
quantax order is [up, down]; for a spin-conserving Hubbard Hamiltonian the two bases differ by a
global sign only.
"""
import re
import jax
import jax.numpy as jnp
import numpy as np


def load_params(path):
    z = np.load(path)
    return {k: jnp.asarray(z[k]) for k in z.files}


def slogpf(A):
    """sign, log|pf A| of a real antisymmetric (n, n) matrix, n even (Parlett-Reid, partial pivoting)."""
    n = A.shape[0]
    ar = jnp.arange(n)

    def body(j, carry):
        A, sign, logabs = carry
        k = 2 * j
        col = jnp.where(ar > k, jnp.abs(A[:, k]), -1.0)
        kp = jnp.argmax(col)
        p = ar.at[k + 1].set(kp).at[kp].set(k + 1)
        A = A[p][:, p]
        sign = jnp.where(kp != k + 1, -sign, sign)
        piv = A[k, k + 1]
        sign = sign * jnp.sign(piv)
        logabs = logabs + jnp.log(jnp.abs(piv))
        tau = jnp.where(ar >= k + 2, A[k, :] / jnp.where(piv == 0, 1.0, piv), 0.0)
        c = jnp.where(ar >= k + 2, A[:, k + 1], 0.0)
        A = A + jnp.outer(tau, c) - jnp.outer(c, tau)
        return A, sign, logabs

    one = jnp.ones((), A.dtype)
    _, sign, logabs = jax.lax.fori_loop(0, n // 2, body, (A, one, jnp.zeros((), A.dtype)))
    return sign, logabs


def slogpf_shrink(A):
    """slogpf by the same Parlett-Reid pivoting, unrolled on the shrinking trailing block: each step swaps one
    row/column pair and updates only the (m-2, m-2) remainder (about n^3/6 memory traffic instead of n^3)."""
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


def _tables(LX, LY):
    xy = np.stack(np.meshgrid(np.arange(LX), np.arange(LY), indexing="ij"), -1).reshape(-1, 2)
    shape = np.array([LX, LY])
    dxy = (xy[:, None, :] - xy[None, :, :]) % shape
    disp_idx = dxy[..., 0] * LY + dxy[..., 1]
    neg_idx = ((-xy[:, 0]) % LX) * LY + (-xy[:, 1]) % LY
    dmin = np.minimum(dxy, shape - dxy)
    return disp_idx, neg_idx, np.sqrt((dmin ** 2).sum(-1))


def make_logpsi(LX, LY, n_up, n_dn, nblocks=16, dtype=jnp.float64, conv_impl="matmul", pf_impl="loop"):
    """(params, s (B, 2N) quantax-ordered 0/1) -> (sign, log|psi|) of the (projected) state.

    conv_impl "matmul": each 3x3 circular convolution of the whole batch is one (B*N, 9C) x (9C, C) GEMM over
    rolled copies (float64 GEMMs run on H100 tensor cores; XLA's float64 convolution does not); "conv": lax conv."""
    N = LX * LY
    ne = n_up + n_dn
    disp_idx, neg_idx, dist = _tables(LX, LY)
    shifts = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]

    def conv(x, w, b):                                      # x (B, C, LX, LY), w (O, C, 3, 3)
        if conv_impl == "conv":
            xp = jnp.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="wrap")
            y = jax.lax.conv_general_dilated(xp, w, (1, 1), "VALID")
        else:
            # out[i, j] = sum_ab w[a, b] x[i + a - 1, j + b - 1]
            pt = jnp.stack([jnp.roll(x, (-a, -b), axis=(2, 3)) for a, b in shifts], axis=2)  # (B, C, 9, LX, LY)
            wk = w.reshape(w.shape[0], w.shape[1], 9)
            y = jnp.einsum("bckxy,ock->boxy", pt, wk)
        return y if b is None else y + b[None]

    def features(p, s):
        """(B, 2N) -> (B, 2, N, d) backflow features."""
        idx = s[:, :N] + 2 * s[:, N:]
        x = jnp.moveaxis(p["PE"][:, idx, 0, 0], 0, 1).reshape(s.shape[0], -1, LX, LY)
        for i in range(nblocks):
            r = x
            x = x * jax.lax.rsqrt(jnp.mean(x * x, axis=(1, 2, 3), keepdims=True) + 1e-5)
            x = conv(jax.nn.gelu(x), p[f"b{i}_w1"], p[f"b{i}_b1"])
            x = conv(jax.nn.gelu(x), p[f"b{i}_w2"], p[f"b{i}_b2"])
            x = x + r
        x = x / jnp.sqrt(nblocks + 1.0)
        d = x.shape[1] // 2
        return jnp.swapaxes(x.reshape(s.shape[0], 2, d, N), 2, 3)

    def pairing_slogpf(p, y, s):
        W = p["W"]
        W_ud, W_uu, W_dd = W[0], (W[1] - W[1][neg_idx]) / 2, (W[2] - W[2][neg_idx]) / 2
        f_ud = jnp.einsum("ia,ija,ja->ij", y[0], W_ud[disp_idx], y[1])
        f_uu = jnp.einsum("ia,ija,ja->ij", y[0], W_uu[disp_idx], y[0])
        f_dd = jnp.einsum("ia,ija,ja->ij", y[1], W_dd[disp_idx], y[1])
        pref = jnp.exp(-jax.nn.softplus(p["theta"]) * jnp.asarray(dist, dtype))
        pref = pref / jnp.sum(pref)
        f = jnp.block([[f_uu, f_ud], [-f_ud.T, f_dd]]) * jnp.tile(pref, (2, 2))
        F = (f - f.T) / 2
        occ = jnp.flatnonzero(s > 0, size=ne)
        return (slogpf_shrink if pf_impl == "shrink" else slogpf)(F[occ][:, occ])

    def base(p, s):
        return jax.vmap(lambda yi, si: pairing_slogpf(p, yi, si))(features(p, s), s)

    def parity(q):
        inv = jnp.sum(jnp.triu(q[:, None] > q[None, :], k=1))
        return 1 - 2 * (inv % 2)

    def logpsi_quantax(p, s):
        p = {k: (v.astype(dtype) if jnp.issubdtype(v.dtype, jnp.floating) else v) for k, v in p.items()}
        s = s.astype(jnp.int32)
        if "perms" not in p:
            return base(p, s)
        perms = p["perms"]
        B, G = s.shape[0], perms.shape[0]

        def fsign(si):
            occ = jnp.flatnonzero(si > 0, size=ne)
            return jax.vmap(lambda pm: parity(jnp.argsort(pm)[occ]))(perms)

        sg = jax.vmap(fsign)(s)                                            # (B, G)
        imgs = s[:, perms].reshape(B * G, -1)
        sgn, la = base(p, imgs)
        sgn, la = sgn.reshape(B, G), la.reshape(B, G)
        c = p["chars"][None] * sg * sgn
        m = jnp.max(la, axis=1, keepdims=True)
        tot = jnp.sum(c * jnp.exp(la - m), axis=1)
        return jnp.sign(tot), jnp.log(jnp.abs(tot)) + m[:, 0]

    return logpsi_quantax


def build(instance):
    LX = LY = 8
    n_up = n_dn = 28
    if instance:
        n = int(instance.get("n_sites", 64))
        m = re.fullmatch(r"rectangular-(\d+)x(\d+)", str(instance.get("lattice", "")))
        LX, LY = (int(m[1]), int(m[2])) if m else (int(round(n ** 0.5)),) * 2
        assert LX * LY == n, (instance.get("lattice"), n)
        Nf = int(instance.get("params", {}).get("Nf", n_up))
        n_up = n_dn = Nf
    N = LX * LY
    lp = make_logpsi(LX, LY, n_up, n_dn, pf_impl="shrink")

    def apply_fn(params, x):
        x = jnp.asarray(x).astype(jnp.int32)
        s = jnp.concatenate([x[:, N:], x[:, :N]], axis=1)
        sign, logabs = lp(params, s)
        return logabs.astype(jnp.complex128) + jnp.where(sign < 0, 1j * jnp.pi, 0.0)

    return apply_fn
