"""Throughput of neuralhubbard/pf_state.py (projected log psi per second) on the verifier stack.

    python neuralhubbard/bench_pf_state.py state.npz [batch ...]
"""
import json
import pathlib
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pf_state  # noqa: E402

here = pathlib.Path(__file__).resolve().parents[1]
inst = json.loads((here / "instances/Hubbard/square_64_P_28_8_t12_-0.2.json").read_text())
p = pf_state.load_params(sys.argv[1])
batches = [int(b) for b in sys.argv[2:]] or [256, 1024, 4096]
rng = np.random.default_rng(0)
print(jax.devices(), "group elements", len(p.get("chars", [1])), flush=True)


def configs(B):
    x = np.zeros((B, 128), np.int8)
    for i in range(B):
        x[i, rng.choice(64, 28, replace=False)] = 1
        x[i, 64 + rng.choice(64, 28, replace=False)] = 1
    return x


for dt, impl in ((jnp.float64, "conv"), (jnp.float64, "matmul"), (jnp.float32, "matmul")):
    lp = pf_state.make_logpsi(8, 8, 28, 28, dtype=dt, conv_impl=impl)
    f = jax.jit(lambda prm, x: lp(prm, jnp.concatenate([x[:, 64:], x[:, :64]], 1).astype(jnp.int32))[1])
    for B in batches:
        x = jnp.asarray(configs(B))
        f(p, x).block_until_ready()
        t = time.perf_counter()
        n = 3
        for _ in range(n):
            out = f(p, x).block_until_ready()
        dtm = (time.perf_counter() - t) / n
        print(f"{jnp.dtype(dt).name} {impl} B={B}: {B / dtm:.0f} log psi/s ({dtm:.3f} s)", flush=True)
