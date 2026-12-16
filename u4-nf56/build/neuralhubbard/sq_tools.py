r"""NeuralHubbard Pfaffian backflow on an L x L QMBL square lattice: export and symmetry-sector screen.

Runs in the NeuralHubbard env (quantax 0.4). Subcommands:

    dump    --params run/params.eqx --out state.npz [--symm c4v:B1:+1 | flipxy:+1]
            writes the pure-JAX parameter file read by neuralhubbard/pf_state.py, with the projection
            group (perms, chars) taken from quantax, and checks pf_state against quantax on --spins.
    sectors --params run/params.eqx --spins run/spins.npy
            weight <psi|P_R|psi>/<psi|psi> of the unprojected state in every 1D sector of C4v x spin flip,
            estimated on |psi|^2 samples.
"""
import argparse
import functools
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("cmd", choices=("dump", "sectors"))
p.add_argument("--L", type=int, default=8)
p.add_argument("--nup", type=int, default=28)
p.add_argument("--params", required=True)
p.add_argument("--spins", help=".npy chains (quantax order, +-1)")
p.add_argument("--symm", default="none")
p.add_argument("--out")
p.add_argument("--ncheck", type=int, default=32)
p.add_argument("--nsamples", type=int, default=4096)
p.add_argument("--kernel", action="store_true")
args = p.parse_args()

NH = os.environ.get("NEURALHUBBARD", os.path.expanduser("~/repos/NeuralHubbard"))
sys.path.insert(0, os.path.join(NH, "code"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import quantax as qtx  # noqa: E402
from quantax.symmetry import C4v, Flip, SpinInverse  # noqa: E402
from quantax.symmetry.symmetry import _permutation_sign  # noqa: E402

from backflow import models as M  # noqa: E402
M.NBLOCKS = int(os.environ.get("NH_NBLOCKS", M.NBLOCKS))  # smaller trunks (cheaper verifier scoring)
import pf_state  # noqa: E402

if not args.kernel:
    import fermix.api

    fermix.api._use_kernels = fermix.api._lu_kernels = lambda a: False

log = functools.partial(print, flush=True)
L, N = args.L, args.L ** 2
qtx.sites.Grid((L, L), particle_type=qtx.PARTICLE_TYPE.spinful_fermion, Nparticles=(args.nup, args.nup))


def build():
    net = M.ResConv(nblocks=M.NBLOCKS, channels=M.CHANNELS, kernel_size=M.KERNEL_SIZE, use_rmsnorm=True,
                    use_final_bias=True, final_activation=M._identity, trans_symm=M.Identity(), dtype=jnp.float32)
    return M.PfaffianBackflow(net, M.CHANNELS, use_kernel=args.kernel)


def make_symm(spec):
    if spec == "none":
        return None
    kind, *rest = spec.split(":")
    if kind == "flipxy":
        return Flip(axis=0) @ Flip(axis=1) @ SpinInverse(int(rest[0]))
    if kind == "c4v":
        return C4v(repr=rest[0]) @ SpinInverse(int(rest[1]))
    raise ValueError(spec)


def jax_params(model, symm):
    net = model.net
    emb, blocks = net.layers[0], [l for l in net.layers if hasattr(l, "conv1")]
    out = {"PE": np.asarray(emb.PE), "W": np.asarray(model.W), "theta": np.asarray(model.theta)}
    for i, b in enumerate(blocks):
        out[f"b{i}_w1"], out[f"b{i}_b1"] = np.asarray(b.conv1.weight), np.asarray(b.conv1.bias)
        out[f"b{i}_w2"] = np.asarray(b.conv2.weight)
        out[f"b{i}_b2"] = np.asarray(b.conv2.bias) if b.conv2.bias is not None else np.zeros((M.CHANNELS, 1, 1))
    if symm is not None:
        assert symm.Z2_inversion == 0
        out["perms"] = np.asarray(symm._perm).astype(np.int32)
        out["chars"] = np.asarray(symm._character).real.astype(np.float64)
    return out


def load_spins(n):
    s = np.load(args.spins).astype(np.int8)
    return s[:n]


model = build()
state0 = qtx.state.Variational(model, args.params)
model = state0.model
jax.config.update("jax_enable_x64", True)
lp = pf_state.make_logpsi(L, L, args.nup, args.nup)

if args.cmd == "dump":
    symm = make_symm(args.symm)
    prm = jax_params(model, symm)
    np.savez(args.out, **prm)
    log(f"wrote {args.out}: {sum(v.size for k, v in prm.items() if k not in ('perms', 'chars'))} params, "
        f"{len(prm.get('chars', []))} group elements")
    if args.spins:
        st = qtx.state.Variational(model, symm=symm, max_parallel=(64, 64))
        s = jnp.asarray(load_spins(args.ncheck))
        psi = st(s)
        sg, la = jax.jit(lp)({k: jnp.asarray(v) for k, v in prm.items()}, (s > 0).astype(jnp.int32))
        ref_la, ref_sg = np.asarray(psi.logabs, np.float64), np.asarray(psi.sign)
        dla = np.asarray(la) - ref_la
        log(f"pf_state vs quantax on {len(s)} configs: log|psi| diff spread {np.ptp(dla):.2e} "
            f"(const offset {np.median(dla):.4f}); sign ratio {np.unique(np.sign(ref_sg) * np.asarray(sg))}")
else:
    s = jnp.asarray(load_spins(args.nsamples))
    occ = (s > 0).astype(jnp.int32)
    G0 = C4v(repr="A1") @ SpinInverse(1)
    perms = np.asarray(G0._perm)
    prm = {k: jnp.asarray(v) for k, v in jax_params(model, None).items()}
    f = jax.jit(lp)
    sg0, la0 = f(prm, occ)
    sgs, las = [], []
    for g in range(len(perms)):
        a, b = f(prm, occ[:, perms[g]])
        sgs.append(np.asarray(a))
        las.append(np.asarray(b))
    sgs, las = np.stack(sgs, 1), np.stack(las, 1)                       # (B, G)
    fsign = np.asarray(jax.vmap(lambda x: _permutation_sign(x, G0._perm, G0._perm_sign))(s))  # (B, G)
    ratio = sgs * fsign * np.asarray(sg0)[:, None] * np.exp(las - np.asarray(la0)[:, None])
    log(f"{len(s)} samples, |G|={len(perms)}; median |psi(gs)/psi(s)| per g: "
        + " ".join(f"{np.median(np.abs(ratio[:, g])):.3f}" for g in range(len(perms))))
    tot = 0.0
    for R in ("A1", "A2", "B1", "B2"):
        for z in (1, -1):
            S = C4v(repr=R) @ SpinInverse(z)
            assert np.array_equal(np.asarray(S._perm), perms)
            ch = np.asarray(S._character).real
            w = (ratio * ch[None]).sum(1) / len(perms)
            tot += w.mean()
            log(f"sector {R} spin{z:+d}: weight {w.mean():.4f} +- {w.std() / np.sqrt(len(w)):.4f}")
    log(f"sum of 1D sector weights {tot:.4f} (rest: E irrep)")
