r"""Run Caltech NeuralHubbard backflow ansatzes (arXiv:2610.30321) on a QMBL rectangle.

Builds the Pfaffian or BCS backflow of github.com/ChenAo-Phys/NeuralHubbard on an LX x LY
periodic lattice (default the QMBL instance rectangular-6x48_288_P_126_8: U=8, 126+126),
optionally warm-starts it from a released 16x16 state (CNN trunk copied as is, pairing
weights W remapped by minimum-image displacement), measures the VMC energy and trains with
their AdamSR recipe. Needs the NeuralHubbard env (Python 3.12, JAX 0.11, quantax 0.4) and
NEURALHUBBARD=/path/to/NeuralHubbard.

    python neuralhubbard/run_rect.py --ansatz pfaffian --init tp0_L16_pfaffian \
        --nsamples 512 --steps 200 --outdir runs/pf6x48
"""

import argparse
import functools
import json
import os
import sys
import time

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--LX", type=int, default=6)
p.add_argument("--LY", type=int, default=48)
p.add_argument("--nup", type=int, default=126)
p.add_argument("--U", type=float, default=8.0)
p.add_argument("--tp", type=float, default=0.0, help="t' (next-nearest hopping)")
p.add_argument("--ansatz", choices=("pfaffian", "bcs"), default="pfaffian")
p.add_argument("--init", help="released 16x16 state name to warm-start from, or .eqx")
p.add_argument("--nsamples", type=int, default=512)
p.add_argument("--steps", type=int, default=100)
p.add_argument("--symm", nargs="?", const="flipxy:1", default=None,
               help="projection: flipxy:Z (Flip(x) Flip(y) SpinInverse(Z), the paper's) or c4v:IRREP:Z")
p.add_argument("--solver", choices=("f64", "lowmem"), default="lowmem",
               help="min-norm SR solver: f64 = quantax minnorm_shift_eig (A cast to float64, OOMs at "
                    "2048 samples x 1.2M params on 80 GB); lowmem = same solution, float64 accumulated over parameter chunks")
p.add_argument("--step-offset", type=int, default=0, help="global step of the first step (step-cap schedule)")
p.add_argument("--chunk", type=int, default=64, help="forward/Jacobian chunk")
p.add_argument("--thermal", type=int, default=20, help="thermalisation sweeps of N")
p.add_argument("--sweep", type=int, default=3, help="proposals per step in units of N")
p.add_argument("--c0", type=float, default=1.0)
p.add_argument("--kernel", action="store_true", help="Pallas kernels (Ampere+ only)")
p.add_argument("--init-spins", help=".npy chains to start from")
p.add_argument("--init-truncate", help="same-lattice 16-block .eqx: copy its embedding, first NH_NBLOCKS blocks, W, theta")
p.add_argument("--max-minutes", type=float, default=1e9, help="stop training after this")
p.add_argument("--outdir", default="runs/rect")
p.add_argument("--save-every", type=int, default=100, help="checkpoint every this many steps (>= 1)")
args = p.parse_args()
if args.save_every < 1:
    p.error("--save-every must be >= 1")

NH = os.environ.get("NEURALHUBBARD", os.path.expanduser("~/repos/ext/NeuralHubbard"))
sys.path.insert(0, os.path.join(NH, "code"))

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import quantax as qtx
from quantax.symmetry import C4v, Flip, SpinInverse

from backflow import models as M
M.NBLOCKS = int(os.environ.get("NH_NBLOCKS", M.NBLOCKS))  # smaller trunks (cheaper verifier scoring)

if not args.kernel:  # fermix Pallas/Triton kernels need compute capability >= 8 (no T4)
    import fermix.api

    fermix.api._use_kernels = fermix.api._lu_kernels = lambda a: False

LX, LY, N = args.LX, args.LY, args.LX * args.LY
if args.kernel and N % 4:
    raise SystemExit(f"--kernel needs LX*LY divisible by 4 (pf_kernel tiles), got {N}")
log = functools.partial(print, flush=True)
qtx.set_random_seed(42)
qtx.sites.Grid(
    (LX, LY), particle_type=qtx.PARTICLE_TYPE.spinful_fermion, Nparticles=(args.nup, args.nup)
)
if args.tp:
    H = qtx.operator.Hubbard(U=args.U, t=[1.0, args.tp], n_neighbor=[1, 2])
else:
    H = qtx.operator.Hubbard(U=args.U)


def build():
    """M.build_backflow without its L x L check."""
    if args.ansatz == "pfaffian":
        net = M.ResConv(
            nblocks=M.NBLOCKS, channels=M.CHANNELS, kernel_size=M.KERNEL_SIZE,
            use_rmsnorm=True, use_final_bias=True, final_activation=M._identity,
            trans_symm=M.Identity(), dtype=jnp.float32,
        )
        return M.PfaffianBackflow(net, M.CHANNELS, use_kernel=args.kernel)
    return M.BCSBackflow(M.NBLOCKS, M.CHANNELS, M.KERNEL_SIZE, d=64, use_kernel=args.kernel)


def remap_W(W16, L=16):
    """(..., L*L, d) displacement-indexed weights -> (..., LX*LY, d) by minimum image."""
    out = np.zeros(W16.shape[:-2] + (N, W16.shape[-1]), np.float32)
    for dx in range(LX):
        for dy in range(LY):
            mx = dx if dx <= LX // 2 else dx - LX
            my = dy if dy <= LY // 2 else dy - LY
            if -L // 2 < mx <= L // 2 and -L // 2 < my <= L // 2:
                out[..., dx * LY + dy, :] = W16[..., (mx % L) * L + (my % L), :]
    return out


model = build()
def load_same_lattice(path):
    try:
        return qtx.state.Variational(model, path).model
    except Exception:
        return None


if args.init and args.init.endswith(".eqx") and (same := load_same_lattice(args.init)) is not None:
    model = same
    log(f"resumed from {args.init}")
elif args.init:
    path = args.init if args.init.endswith(".eqx") else os.path.join(NH, "weights", args.init + ".eqx")
    like = eqx.tree_at(
        lambda m: (m.W, m.pad),
        model,
        (jnp.zeros(model.W.shape[:-2] + (256, model.W.shape[-1]), jnp.float32),
         jnp.zeros((0,), jnp.float32)),
    )
    # the 16x16 pad length differs; find it by trying sizes that round to 4096
    n_other = sum(x.size for x in jax.tree.leaves(eqx.filter(like, eqx.is_inexact_array)))
    like = eqx.tree_at(lambda m: m.pad, like, jnp.zeros(((-n_other) % 4096,), jnp.float32))
    src = eqx.tree_deserialise_leaves(path, like)
    model = eqx.tree_at(lambda m: m.W, src, jnp.asarray(remap_W(np.asarray(src.W))))
    model = eqx.tree_at(lambda m: m.pad, model, jnp.zeros_like(build().pad))
    log(f"warm start from {path}")


if args.init_truncate:
    k = M.NBLOCKS
    net16 = M.ResConv(nblocks=16, channels=M.CHANNELS, kernel_size=M.KERNEL_SIZE, use_rmsnorm=True,
                      use_final_bias=True, final_activation=M._identity, trans_symm=M.Identity(), dtype=jnp.float32)
    big = qtx.state.Variational(M.PfaffianBackflow(net16, M.CHANNELS, use_kernel=args.kernel), args.init_truncate).model
    src, lay = big.net.layers, model.net.layers
    sel = os.environ.get("NH_TRUNC", "spread")
    idx = {"first": range(k), "last": range(16 - k, 16),
           "spread": [round(i * 15 / max(k - 1, 1)) for i in range(k)]}[sel]
    model = eqx.tree_at(lambda m: m.net.layers, model, (src[0], lay[1], *[src[2 + i] for i in idx], *lay[2 + k:]))
    # features carry 1/sqrt(nblocks + 1); f is bilinear in them, so rescale W to keep its size
    ws = (k + 1) / 17.0 if os.environ.get("NH_TRUNC_W", "1") == "1" else 1.0
    model = eqx.tree_at(lambda m: (m.W, m.theta), model, (big.W * ws, big.theta))
    log(f"truncated {args.init_truncate} to {k} blocks")


def make_symm(spec):
    if not spec:
        return None
    kind, *rest = spec.split(":")
    if kind == "flipxy":
        return Flip(axis=0) @ Flip(axis=1) @ SpinInverse(int(rest[0]))
    if kind == "c4v":
        return C4v(repr=rest[0]) @ SpinInverse(int(rest[1]))
    raise ValueError(spec)


symm = make_symm(args.symm)
state = qtx.state.Variational(model, symm=symm, max_parallel=(args.chunk, args.chunk))
log(f"{args.ansatz} {LX}x{LY} U={args.U} t'={args.tp} n=({args.nup},{args.nup}): {state.nparams} params")

spins = None
if args.init_spins:
    spins = np.resize(np.load(args.init_spins).astype(np.int8), (args.nsamples, 2 * N))
    if not ((spins[:, :N] > 0).sum(1) == args.nup).all() or not ((spins[:, N:] > 0).sum(1) == args.nup).all():
        raise ValueError(f"{args.init_spins}: chains are not at ({args.nup}, {args.nup}) particles")
    spins = jnp.asarray(spins)
nn = (1, 2) if args.tp else 1
samplers = [S(state, args.nsamples // 2, thermal_steps=0, n_neighbor=nn)
            for S in (qtx.sampler.ParticleHop, qtx.sampler.SiteExchange)]
t = time.perf_counter()
sampler = qtx.sampler.MixSampler(samplers, thermal_steps=args.thermal * N,
                                 sweep_steps=args.sweep * N, initial_spins=spins)
log(f"thermalised in {time.perf_counter() - t:.1f} s")


def minnorm_lowmem(ashift, chunk=12288):
    """quantax minnorm_shift_eig (x = D^-1 A'^T (A' A'^T + ashift)^-1 b, A' = A D^-1) without a float64 or
    preconditioned copy of the whole Jacobian: A' A'^T and A'^T y are accumulated in float64 over parameter chunks."""
    def solution(A, b, diag_preconditioner=None):
        with jax.enable_x64(True):          # quantax runs with x64 off; float64 needs it at trace time
            return _solution(A, b, diag_preconditioner)

    @jax.jit
    def _solution(A, b, diag_preconditioner):
        n, m = A.shape
        c = max(k for k in range(1, min(chunk, m) + 1) if m % k == 0)   # largest divisor of m <= chunk
        d = jnp.ones((m,), A.dtype) if diag_preconditioner is None else diag_preconditioner

        def block(k):
            Ak = jax.lax.dynamic_slice_in_dim(A, k * c, c, axis=1).astype(jnp.float64)
            return Ak / jax.lax.dynamic_slice_in_dim(d, k * c, c).astype(jnp.float64)

        T = jax.lax.fori_loop(0, m // c, lambda k, T: T + block(k) @ block(k).T, jnp.zeros((n, n), jnp.float64))
        T = T + ashift * jnp.identity(n, T.dtype)
        y = jnp.linalg.solve(T.astype(jnp.promote_types(T.dtype, b.dtype)), b.astype(jnp.promote_types(T.dtype, b.dtype)))

        def put(k, x):
            xk = (block(k).T @ y) / jax.lax.dynamic_slice_in_dim(d, k * c, c).astype(jnp.float64)
            return jax.lax.dynamic_update_slice_in_dim(x, xk.astype(x.dtype), k * c, 0)

        x = jax.lax.fori_loop(0, m // c, put, jnp.zeros((m,), jnp.promote_types(jnp.float64, y.dtype)))
        return x.astype(jnp.promote_types(A.dtype, b.dtype))

    return solution


solver = minnorm_lowmem(1e-3) if args.solver == "lowmem" else qtx.optimizer.minnorm_shift_eig(ashift=1e-3)
opt = qtx.optimizer.AdamSR(state, H, solver=solver, clip=5.0)

os.makedirs(args.outdir, exist_ok=True)
hist = []


def save(samples):
    json.dump(dict(args=vars(args), nparams=state.nparams, hist=hist),
              open(os.path.join(args.outdir, "hist.json"), "w"), indent=1)
    state.save(os.path.join(args.outdir, "params.eqx"))
    np.save(os.path.join(args.outdir, "spins.npy"), np.asarray(samples.spins))


t_start = time.perf_counter()
for i in range(args.steps):
    if time.perf_counter() - t_start > 60 * args.max_minutes:
        log(f"stopping at step {i}: --max-minutes reached")
        save(samples)
        break
    t0 = time.perf_counter()
    samples = sampler.sweep()
    t1 = time.perf_counter()
    step = opt.get_step(samples)
    norm = jnp.linalg.norm(step)
    cap = args.c0 / (1 + max(i + args.step_offset - 1000, 0) / 4000)
    if jnp.isfinite(norm):
        state.update(step * jnp.minimum(1.0, cap / norm))
    E, VarE = float(opt.energy) / N, float(opt.VarE) / N
    t2 = time.perf_counter()
    hist.append(dict(step=i, E=E, VarE_per_site=VarE, norm=float(norm),
                     t_sample=t1 - t0, t_step=t2 - t0))
    log(f"step {i}: E/N {E:.5f} VarE/N {VarE:.4f} |step| {float(norm):.3f} "
        f"sample {t1 - t0:.1f}s total {t2 - t0:.1f}s wall {(time.perf_counter() - t_start) / 60:.1f}min")
    if i % args.save_every == 0 or i == args.steps - 1:
        save(samples)
