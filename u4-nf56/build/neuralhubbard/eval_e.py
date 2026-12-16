r"""Plain VMC energy of a (projected) NeuralHubbard Pfaffian on an L x L torus.

<E_loc> over |psi|^2 samples (quantax MixSampler, projected via --symm); error from per-chain means.

    python neuralhubbard/eval_e.py --nup 28 --kernel --symm c4v:B1:1 --params run/params.eqx --spins run/spins.npy \
        --chains 1024 --nmeas 64 --outdir runs/eval
"""
import argparse
import json
import os
import sys
import time

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--LX", type=int, default=8)
p.add_argument("--LY", type=int, default=8)
p.add_argument("--nup", type=int, default=25)
p.add_argument("--U", type=float, default=4.0)
p.add_argument("--params", required=True)
p.add_argument("--spins", help=".npy chains to start from")
p.add_argument("--symm", default=None, help="c4v:IRREP:Z (quantax labels)")
p.add_argument("--chains", type=int, default=1024)
p.add_argument("--nmeas", type=int, default=4, help="measurement sweeps")
p.add_argument("--thermal", type=int, default=10, help="thermalisation sweeps of N")
p.add_argument("--sweep", type=int, default=2, help="proposals between measurements in units of N")
p.add_argument("--chunk", type=int, default=512, help="quantax forward chunk")
p.add_argument("--kernel", action="store_true")
p.add_argument("--max-minutes", type=float, default=1e9)
p.add_argument("--outdir", default="runs/eval")
args = p.parse_args()

NH = os.environ.get("NEURALHUBBARD", os.path.expanduser("~/repos/ext/NeuralHubbard"))
sys.path.insert(0, os.path.join(NH, "code"))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import quantax as qtx  # noqa: E402
from quantax.sampler import Samples  # noqa: E402
from quantax.symmetry import C4v, SpinInverse  # noqa: E402
from backflow import models as M  # noqa: E402

if not args.kernel:
    import fermix.api
    fermix.api._use_kernels = fermix.api._lu_kernels = lambda a: False

log = lambda *a: print(*a, flush=True)  # noqa: E731
M.NBLOCKS = int(os.environ.get("NH_NBLOCKS", M.NBLOCKS))  # checkpoints trained with smaller trunks
LX, LY, N = args.LX, args.LY, args.LX * args.LY
qtx.set_random_seed(7)
qtx.sites.Grid((LX, LY), particle_type=qtx.PARTICLE_TYPE.spinful_fermion, Nparticles=(args.nup, args.nup))
H = qtx.operator.Hubbard(U=args.U)
net = M.ResConv(nblocks=M.NBLOCKS, channels=M.CHANNELS, kernel_size=M.KERNEL_SIZE, use_rmsnorm=True,
                use_final_bias=True, final_activation=M._identity, trans_symm=M.Identity(), dtype=jnp.float32)
model = qtx.state.Variational(M.PfaffianBackflow(net, M.CHANNELS, use_kernel=args.kernel), args.params).model
symm = None
if args.symm:
    _, irrep, z = args.symm.split(":")
    symm = C4v(repr=irrep) @ SpinInverse(int(z))
state = qtx.state.Variational(model, symm=symm, max_parallel=(args.chunk, args.chunk))

spins = None
if args.spins:
    spins = np.resize(np.load(args.spins).astype(np.int8), (args.chains, 2 * N))
    if not ((spins[:, :N] > 0).sum(1) == args.nup).all() or not ((spins[:, N:] > 0).sum(1) == args.nup).all():
        raise ValueError(f"{args.spins}: chains are not at ({args.nup}, {args.nup}) particles")
    spins = jnp.asarray(spins)
samplers = [S(state, args.chains // 2, thermal_steps=0) for S in (qtx.sampler.ParticleHop, qtx.sampler.SiteExchange)]
t = time.perf_counter()
sampler = qtx.sampler.MixSampler(samplers, thermal_steps=args.thermal * N, sweep_steps=args.sweep * N,
                                 initial_spins=spins)
log(f"symm={args.symm} chains={args.chains}: thermalised in {time.perf_counter() - t:.1f} s")

es, rs = [], []
t0 = time.perf_counter()


def estimate(e, r):
    """<E> under |psi|^2 with quantax's reweighting factors r (samples.r, filled by Oloc), error from per-chain means."""
    E = (r * e).sum() / r.sum()
    c = (r * e).sum(0) / r.sum(0)
    return E, c.std() / np.sqrt(c.size), (r * (e - E) ** 2).sum() / r.sum()


for m in range(args.nmeas):
    if time.perf_counter() - t0 > 60 * args.max_minutes:
        break
    s = sampler.sweep()
    es.append(np.asarray(H.Oloc(state, s)).real)
    rs.append(np.ones_like(es[-1]) if s.r is None else np.asarray(s.r).real)
    E, dE, _ = estimate(np.stack(es), np.stack(rs))
    log(f"sweep {m}: E/N {E / N:.6f} +- {dE / N:.6f} ({(time.perf_counter() - t0) / 60:.1f} min)")
e, r = np.stack(es), np.stack(rs)
E, dE, V = estimate(e, r)
res = dict(args=vars(args), n=int(e.size), sweeps=len(es), E_per_site=float(E / N), E_err=float(dE / N),
           VarE_per_site=float(V / N), E_unweighted_per_site=float(e.mean() / N), r_std=float(r.std()),
           wall_s=time.perf_counter() - t0)
os.makedirs(args.outdir, exist_ok=True)
json.dump(res, open(os.path.join(args.outdir, "eval.json"), "w"), indent=1)
np.save(os.path.join(args.outdir, "eloc.npy"), e)
np.save(os.path.join(args.outdir, "r.npy"), r)
log(json.dumps(res))
