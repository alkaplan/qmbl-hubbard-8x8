"""Verifier-path timing of the LS Pfaffian host state (ls_host.py) on the real NetKet sampler / estimator; no official run.
Run from a bundle dir holding the verifier (op_verify.py, qrec_verify/), ls_host.py, pf_state.py, ls_state.npz (pf_state npz + alpha, nup, U) and inst.json."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.getcwd())
PARENT = os.environ.get("LSV_PARENT", "gpu")        # cpu: the scorer (sampler, estimator) on cpu, the host child on cuda
STATE = os.environ.get("LSV_STATE", "ls_state.npz")
SKIP = os.environ.get("LSV_SKIP_BENCH") == "1"     # skip the in-process throughput benches (1, 2)
if PARENT == "cpu":
    os.environ.update(JAX_PLATFORMS="cpu", LS_CHILD_JAX_PLATFORMS="cuda")
    SKIP = True
import jax
jax.config.update("jax_enable_x64", True)
import netket as nk
import op_verify
from qrec_verify import external as X, score as SC, hamiltonians as HM
import ls_host

R = {}
def log(*a):
    print(*a, flush=True)

inst = op_verify.load_instance("inst.json")
system = HM.build(inst)
P = dict(np.load(STATE)); alpha = float(P.pop("alpha")); P.pop("nup"); P.pop("U")
rng = np.random.default_rng(0)
def rand_conf(n):
    x = np.zeros((n, 128), np.int8)
    for i in range(n):
        x[i, rng.choice(64, 25, replace=False)] = 1
        x[i, 64 + rng.choice(64, 25, replace=False)] = 1
    return x

R.update(parent=PARENT, state=STATE)
if SKIP:
    conv, pf, ch = os.environ.get("PF_CONV", "matmul" if "perms" in P else "cl"), os.environ.get("PF_PFAFF", "shrink"), int(os.environ.get("PF_CHUNK", 8192))
# 1. base log psi throughput, f64 variants
if not SKIP:
    variants = [("cl", "shrink", c) for c in (1024, 2048, 4096, 8192)]
    Xb = rand_conf(16384)
    best = None
    for conv, pf, ch in variants:
        try:
            h = ls_host.LSHost(P, 8, 25, 4.0, alpha, chunk=ch, conv=conv, pfaff=pf)
            t = time.perf_counter(); h.base(Xb[:ch]); tc = time.perf_counter() - t
            t = time.perf_counter(); s, l = h.base(Xb); dt = time.perf_counter() - t
            rate = len(Xb) / dt
            R[f"base_{conv}_{pf}_{ch}"] = rate
            log(f"base f64 conv={conv} pfaff={pf} chunk={ch}: {rate:.0f} log psi/s (compile {tc:.0f}s)")
            if best is None or rate > best[0]:
                best = (rate, conv, pf, ch, h)
        except Exception as e:
            log(f"variant {conv} {pf} {ch} failed: {e!r}")
    rate, conv, pf, ch, h = best
    # breakdown at B=8192: CNN features vs pairing + Pfaffian
    import jax.numpy as jnp
    lpb = ls_host.make_base(8, 25, "cl", "shrink")
    pj = {k: jnp.asarray(v) for k, v in P.items()}
    xq = jnp.asarray(np.concatenate([Xb[:8192, 64:], Xb[:8192, :64]], 1).astype(np.int32))
    ff = jax.jit(lpb.features); fp = jax.jit(lambda p, y, s: jax.vmap(lambda yi, si: lpb.pairing(p, yi, si))(y, s))
    y = ff(pj, xq).block_until_ready(); fp(pj, y, xq)[1].block_until_ready()
    t = time.perf_counter(); [ff(pj, xq).block_until_ready() for _ in range(3)]; R["t_features_8192"] = (time.perf_counter() - t) / 3
    t = time.perf_counter(); [fp(pj, y, xq)[1].block_until_ready() for _ in range(3)]; R["t_pairing_pf_8192"] = (time.perf_counter() - t) / 3
    log("breakdown", R["t_features_8192"], R["t_pairing_pf_8192"])
    s2, l2 = h.base(Xb[::-1].copy())
    R["batch_independent"] = bool(np.array_equal(l2[::-1], h.base(Xb)[1]))
    log("best", conv, pf, ch, "bitwise batch-order independent:", R["batch_independent"])

    # 2. host-call patterns: a proposal batch (64 configs) and one E_loc call (padded connections of 16 samples)
    x64 = rand_conf(64)
    h(x64); t = time.perf_counter()
    for _ in range(5):
        h(x64)
    R["t_proposal_call"] = (time.perf_counter() - t) / 5
    xs = rand_conf(16)
    xp, mels = system.hamiltonian.get_conn_padded(xs)
    xp = np.asarray(xp).reshape(-1, 128).astype(np.int8)
    R["max_conn"] = int(np.asarray(mels).shape[-1])
    st0 = dict(h.stats); t = time.perf_counter(); h(xp); R["t_eloc_call_16"] = time.perf_counter() - t
    R["evals_per_sample_eloc"] = (h.stats["evals"] - st0["evals"]) / 16
    log(json.dumps(R, indent=1))

# 3. the real verifier path: isolated host child, verifier sampler, NetKet estimator
os.environ.update(PF_CONV=conv, PF_PFAFF=pf, PF_CHUNK=str(ch))
ls = X.load_state("python:ls_host.py:build", STATE, inst)
sampler = SC.fermion_sampler(system)
vs = nk.vqs.MCState(sampler, model=ls.model, variables=ls.variables, sampler_seed=1,
                    n_samples=sampler.n_chains * int(os.environ.get("LSV_BLOCK", 4)), n_discard_per_chain=0)
t = time.perf_counter(); vs.sample(chain_length=1); R["t_first_sweep"] = time.perf_counter() - t
NSW = int(os.environ.get("LSV_SWEEPS", 3))
t = time.perf_counter(); vs.sample(chain_length=NSW); R["t_sweep"] = (time.perf_counter() - t) / NSW
log("sweep", R["t_sweep"])
t = time.perf_counter(); samples = vs.sample(chain_length=int(os.environ.get("LSV_BLOCK", 4))); R["t_block_sample"] = time.perf_counter() - t
t = time.perf_counter(); le = vs.local_estimators(system.hamiltonian)
e = np.asarray(getattr(le, "data", le)).reshape(-1); R["t_block_eloc"] = time.perf_counter() - t
flat = np.asarray(samples).reshape(-1, 128)
c = SC.kernel_check(system, ls.model, vs.variables, None, flat[:8], ek=e[:8])
R["eloc_check_pass"], R["eloc_check_maxdiff"] = bool(c["pass"]), float(c["max_abs_diff"])
R["block_E_per_site_unburnt"] = float(np.real(e).mean() / 64)
blocks = 131072 // (sampler.n_chains * 32)
sweeps = 256 + 131072 // sampler.n_chains
R["proj_hours_sampling"] = sweeps * R["t_sweep"] / 3600
R["proj_hours_eloc"] = 131072 / len(e) * R["t_block_eloc"] / 3600
R["proj_hours"] = R["proj_hours_sampling"] + R["proj_hours_eloc"]
log(json.dumps(R, indent=1))
os.makedirs("out", exist_ok=True)
R["chunk"] = ch
json.dump(R, open(f"out/vpath_{os.path.basename(STATE)[:-4]}_{PARENT}_c{ch}.json", "w"), indent=1)
ls.host.close() if ls.host else None
