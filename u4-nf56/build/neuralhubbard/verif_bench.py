"""f64 throughput of the verifier-side Pfaffian log psi (pf_state, unprojected base) on an L x L torus, to time an LS verifier run.

    python neuralhubbard/verif_bench.py --params run/params.eqx --nup 25 --outdir out
"""
import argparse, json, os, pathlib, subprocess, sys, time
p = argparse.ArgumentParser()
p.add_argument("--params", required=True)
p.add_argument("--nup", type=int, default=25)
p.add_argument("--L", type=int, default=8)
p.add_argument("--outdir", default=".")
a = p.parse_args()
here = pathlib.Path(__file__).resolve().parent
os.makedirs(a.outdir, exist_ok=True)
npz = os.path.join(a.outdir, "bench_state.npz")
subprocess.run([sys.executable, str(here / "sq_tools.py"), "dump", "--L", str(a.L), "--nup", str(a.nup),
                "--params", a.params, "--out", npz], check=True)
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
sys.path.insert(0, str(here))
import pf_state
prm = pf_state.load_params(npz)
N = a.L * a.L
rng = np.random.default_rng(0)
res = {}
for dt, impl in ((jnp.float64, "matmul"), (jnp.float64, "conv"), (jnp.float32, "matmul")):
    lp = pf_state.make_logpsi(a.L, a.L, a.nup, a.nup, dtype=dt, conv_impl=impl)
    f = jax.jit(lambda q, x: lp(q, jnp.concatenate([x[:, N:], x[:, :N]], 1).astype(jnp.int32))[1])
    for B in (1024, 4096):
        x = np.zeros((B, 2 * N), np.int8)
        for i in range(B):
            x[i, rng.choice(N, a.nup, replace=False)] = 1; x[i, N + rng.choice(N, a.nup, replace=False)] = 1
        x = jnp.asarray(x)
        f(prm, x).block_until_ready()
        t = time.perf_counter()
        for _ in range(3):
            f(prm, x).block_until_ready()
        r = 3 * B / (time.perf_counter() - t)
        res[f"{jnp.dtype(dt).name}_{impl}_B{B}"] = r
        print(f"{jnp.dtype(dt).name} {impl} B={B}: {r:.0f} log psi/s", flush=True)
json.dump(res, open(os.path.join(a.outdir, "bench.json"), "w"), indent=1)
