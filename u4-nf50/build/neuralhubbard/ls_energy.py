r"""Energy of the one-Lanczos-step state psi_LS = (1 + alpha H) psi for a NeuralHubbard Pfaffian on an L x L torus.

Samples |psi|^2 (quantax MixSampler, optionally a projected state via --symm) and records per sample
  e(x) = E_loc(x),   g(x) = (H H psi)(x) / psi(x) = H_xx e(x) + sum_x' H_xx' psi(x')/psi(x) e(x'),
every e(x') from quantax Oloc on the connected configurations.  Exact reweighting then gives
  E(alpha) = sum (1 + alpha e)(e + alpha g) / sum (1 + alpha e)^2,
minimised over alpha; error bars by bootstrap over chains.  Writes ls.npz and ls.json to --outdir.

    python neuralhubbard/ls_energy.py --LX 8 --LY 8 --nup 25 --U 4 --kernel \
        --params run/params.eqx --spins run/spins.npy --chains 1024 --nmeas 8 --outdir runs/ls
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
p.add_argument("--cb", type=int, default=16, help="samples per child-Oloc batch")
p.add_argument("--chunk", type=int, default=512, help="quantax forward chunk")
p.add_argument("--kernel", action="store_true")
p.add_argument("--max-minutes", type=float, default=1e9)
p.add_argument("--dedup", action="store_true", help="evaluate psi once per distinct config in x + N1 + N2")
p.add_argument("--eval-block", type=int, default=4096, help="padded block size of the dedup psi calls")
p.add_argument("--outdir", default="runs/ls")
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
M.NBLOCKS = int(os.environ.get("NH_NBLOCKS", M.NBLOCKS))  # smaller trunks (cheaper verifier scoring)

if not args.kernel:
    import fermix.api
    fermix.api._use_kernels = fermix.api._lu_kernels = lambda a: False

log = lambda *a: print(*a, flush=True)  # noqa: E731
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


def ratio(num, den):
    return np.asarray(jnp.asarray(num / den)).real


def eg(x):
    """e(x), g(x) for a batch x (B, 2N)."""
    sx = Samples(x)
    e = H.Oloc(state, sx)
    psi_x = sx.psi
    (_, sc, hc), = H.apply_off_diag(x)
    hc = np.asarray(hc)
    b, k = np.nonzero(~(np.isnan(hc) | np.isclose(hc, 0)))
    sy = Samples(jnp.asarray(np.asarray(sc)[b, k]))
    ey = np.asarray(H.Oloc(state, sy)).real
    r = ratio(sy.psi, psi_x[b])
    hy = r * ey                                   # (H psi)(y) / psi(x)
    node = ~np.isfinite(hy)                       # psi(y) = 0 (e.g. a projected node): sum H_yy' psi(y') directly
    if node.any():
        yn = jnp.asarray(np.asarray(sc)[b[node], k[node]])
        (_, sc2, hc2), = H.apply_off_diag(yn)
        hc2 = np.asarray(hc2)
        b2, k2 = np.nonzero(~(np.isnan(hc2) | np.isclose(hc2, 0)))
        r2 = ratio(state(jnp.asarray(np.asarray(sc2)[b2, k2])), psi_x[b[node][b2]])
        hn = np.zeros(int(node.sum()))
        np.add.at(hn, b2, hc2[b2, k2].real * r2)
        hy[node] = hn
    g = np.asarray(H.apply_diag(x)).real * np.asarray(e).real
    np.add.at(g, b, hc[b, k].real * hy)
    return np.asarray(e).real, g, len(b)


def _psi(c):
    """psi of rows c (n, 2N) in fixed-size padded blocks (one compiled shape)."""
    B = args.eval_block
    out = np.empty(len(c), np.complex128)
    for i in range(0, len(c), B):
        part = c[i:i + B]
        m = len(part)
        if m < B:
            part = np.concatenate([part, np.repeat(part[:1], B - m, 0)])
        out[i:i + m] = np.asarray(state(jnp.asarray(part)))[:m]
    return out


def _conn(x):
    (_, sc, hc), = H.apply_off_diag(jnp.asarray(x))
    sc, hc = np.asarray(sc), np.asarray(hc).real
    b, k = np.nonzero(~(np.isnan(hc) | np.isclose(hc, 0)))
    return b, sc[b, k], hc[b, k]


def eg_dedup(x):
    """e(x), g(x) as eg(), but psi is evaluated once per distinct configuration in {x} + N1(x) + N2(x), and
    (H psi)(y) is summed without dividing by psi(y), so nodes of psi need no special case."""
    x = np.asarray(x)
    n = len(x)
    b, Y, hxy = _conn(x)
    b2, Z, hyz = _conn(Y)
    allc = np.concatenate([x, Y, Z])
    key = np.packbits(allc > 0, axis=1)
    _, first, inv = np.unique(key.view(f"V{key.shape[1]}").ravel(), return_index=True, return_inverse=True)
    psi = _psi(allc[first])[inv.ravel()]
    px, py, pz = psi[:n], psi[n:n + len(Y)], psi[n + len(Y):]
    dx, dy = np.asarray(H.apply_diag(jnp.asarray(x))).real, np.asarray(H.apply_diag(jnp.asarray(Y))).real
    hpy = dy * py
    np.add.at(hpy, b2, hyz * pz)                  # (H psi)(y)
    e = dx.astype(np.complex128)
    np.add.at(e, b, hxy * py / px[b])
    g = dx * e
    np.add.at(g, b, hxy * hpy / px[b])
    return e.real, g.real, len(b), len(first)


def estimate(e, g, a):
    w = 1 + a * e
    return (w * (e + a * g)).sum(-1) / (w * w).sum(-1)


def best_alpha(e, g):
    """Lowest root of the 2x2 Lanczos problem in span{psi, H psi}: returns alpha (psi_LS = psi + alpha H psi), E."""
    h1, h2, hg, h3 = e.mean(), (e * e).mean(), g.mean(), (e * g).mean()
    S = np.array([[1, h1], [h1, h2]])
    Hm = np.array([[h1, (h2 + hg) / 2], [(h2 + hg) / 2, h3]])
    w, v = np.linalg.eig(np.linalg.solve(S, Hm))
    i = np.argmin(w.real)
    a = v[1, i].real / v[0, i].real
    return a, estimate(e, g, a)


os.makedirs(args.outdir, exist_ok=True)
E_all, G_all, C_all = [], [], []
t0 = time.perf_counter()
nconn = nev = 0
for m in range(args.nmeas):
    if time.perf_counter() - t0 > 60 * args.max_minutes:
        log(f"stopping at sweep {m}: --max-minutes")
        break
    ts = time.perf_counter()
    x = sampler.sweep().spins
    tsw = time.perf_counter() - ts
    es, gs = [], []
    for i in range(0, x.shape[0], args.cb):
        if args.dedup:
            e, g, nc, nu = eg_dedup(x[i:i + args.cb])
            nev += nu
        else:
            e, g, nc = eg(x[i:i + args.cb])
        es.append(e); gs.append(g); nconn += nc
    E_all.append(np.concatenate(es)); G_all.append(np.concatenate(gs)); C_all.append(np.arange(x.shape[0]))
    dt = time.perf_counter() - ts
    e, g = np.concatenate(E_all), np.concatenate(G_all)
    a, Ea = best_alpha(e, g)
    log(f"sweep {m}: n={len(e)} <g>/<e^2> {g.mean() / (e * e).mean():.5f} E0/N {e.mean() / N:.5f} E_LS/N {Ea / N:.5f} (alpha {a:.4f}) "
        f"sample {tsw:.1f}s eloc {dt - tsw:.1f}s ({nconn / len(e):.0f} conn/sample, "
        f"{len(e) * (1 + nconn / len(e)) ** 2 / (time.perf_counter() - t0):.0f} psi evals/s approx" + (f", {nev / len(e):.0f} unique/sample" if args.dedup else "") + ")")
    np.savez(os.path.join(args.outdir, "ls.npz"), e=np.stack(E_all), g=np.stack(G_all))

e, g = np.stack(E_all), np.stack(G_all)          # (nmeas, chains)
a, Ea = best_alpha(e.ravel(), g.ravel())
rng = np.random.default_rng(0)
boot0, bootls = [], []
for _ in range(400):
    c = rng.integers(0, e.shape[1], e.shape[1])
    eb, gb = e[:, c].ravel(), g[:, c].ravel()
    boot0.append(eb.mean()); bootls.append(estimate(eb, gb, a))
res = dict(args=vars(args), n=int(e.size), alpha=float(a), conn_per_sample=nconn / e.size,
           E0_per_site=float(e.mean() / N), E0_err=float(np.std(boot0) / N),
           ELS_per_site=float(Ea / N), ELS_err=float(np.std(bootls) / N),
           VarE0_per_site=float(e.var() / N), wall_s=time.perf_counter() - t0)
json.dump(res, open(os.path.join(args.outdir, "ls.json"), "w"), indent=1)
log(json.dumps(res))
