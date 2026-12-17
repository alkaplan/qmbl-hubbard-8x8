# NeuralHubbard Pfaffian backflow + one Lanczos step, for QMBL Hubbard/square_64_P_25_4

A variational state for the periodic 8x8 Hubbard model at U = 4, t = 1, t' = 0, with 25 + 25 electrons (QMBL Open
Problems instance `Hubbard/square_64_P_25_4`), and the code to rebuild and score it.

**State.** The Pfaffian backflow ansatz of Chen, Chi, Gray, Du, Chan
([arXiv:2610.30321](https://arxiv.org/abs/2610.30321), code and weights
[ChenAo-Phys/NeuralHubbard](https://github.com/ChenAo-Phys/NeuralHubbard)): a 3x3 circular ResConv trunk with
64 channels gives per-site features `y`, and `psi(n) = pf[F(n)]` with `F_ij = p_ij sum_a W_{i-j,a} y_{i,a} y_{j,a}`
(translation-equivariant). Here the trunk has **4 blocks** (303,104 parameters), and one Lanczos step is applied
exactly: `psi_LS(n) = psi(n) (1 + alpha E_loc(n))` with `alpha = 0.0158593`, i.e. `psi_LS = (1 + alpha H) psi`.
No symmetry projection. `ls_fast.py` evaluates `psi_LS` as one pure-JAX float64 function (the one-hop
neighbours of each configuration are formed, deduplicated and evaluated on the GPU with `pf_fast.py`; the network
itself is `pf_state.py`).

**Training** (quantax 0.4 / fermix kernels, AdamSR with min-norm SR, one H100; logs in `build/logs/`):
1. Warm start of the 16-block network from NeuralHubbard's released 16x16 U=8 state `tp0_L16_pfaffian` (W remapped
   by displacement), unprojected, 2048 samples per step, c0 0.3: 600 steps (`pf_warm2`; `pf_warm` is an aborted
   first try at chunk 64), -1.1297/site; then 75 steps at 4096 samples, c0 0.1 (`pf_c01`), flat.
2. A sector screen at step 450 put 0.996 of the weight in A1 spin-odd, and an A1-projected fine-tune gained only
   0.0002/site, so the state is left unprojected.
3. Shortened trunk: blocks 0, 5, 10, 15 of the 16-block state, W scaled by 5/17 (the features carry
   1/sqrt(nblocks + 1)), then 1150 unprojected SR steps at 2048 samples, c0 0.3 (`pf_b4`, 1.2 s/step):
   `run_rect.py --init-truncate` with `NH_NBLOCKS=4`. The 4-block trunk is what makes `psi_LS` fit the verifier's
   4 h cap (on the same code an 8-block trunk projects to 5.7 h; the 16-block one took about 16 h on an earlier host path).
4. `alpha` is the energy-minimising Lanczos coefficient of the 16-block state (`ls_energy.py`), reused unchanged.
   Export: `sq_tools.py dump` of `build/params.eqx` plus `alpha`, `U`, `nup` gives `state.npz`. A clean
   deduplicated LS evaluation (float32 quantax, 47,104 samples) gave E0 -1.12947(7)/site and E_LS -1.13087(7)/site
   (`build/logs/lsd_b4_ls.json`).

**Verifier results** (QMBL verifier `op_verify.py score`, v1.13, commit
[d512739](https://github.com/quantum-many-body-leaderboard/verifier/tree/d5127395347b61d7900e420af5a0549d2fcf1c82),
131072 samples each, one H100 80GB per seed, state_hash `2befe0c159cdf938` on both):

| measurement | E/site | E total | status |
|---|---|---|---|
| seed 1, first sampler (64 chains) | -1.13073625(2.20e-5) | -72.36712(141) | qualified, warn (tails) |
| seed 2, `--second` (128 chains) | -1.13073820(2.26e-5) | -72.36725(145) | qualified, warn (tails) |
| `combine` | **-1.13073720(1.58e-5)** | **-72.36718(101)** | verified, claim_ready, new_record |

The best variational energy on QMBL is VAFQMC -1.13048(8)/site. The combined value is 0.000257/site (0.0165 total)
lower: 3.15 sigma including the reference's error, 16.3 sigma on our error alone. The seeds agree to 0.06 sigma. The
projected FN-GFMC row (-1.12840) lies above this energy, so the second measurement uses `--second`, as the entry
rule requires.

**Not a clean pass: both seeds warn on `tails`** (Hill tail index of the local energy 3.00 on seed 1 and 2.81 on
seed 2; the gate passes above 3 and otherwise warns, and it never fails a score). Both are well above 2, so the
variance is finite, but a heavy tail makes each seed's sigma less reliable than with a light tail. Every other gate
passes on both, including thermalisation on the second sampler, and both qualify.

This is a local run of the official verifier and **awaits QMBL's own re-measurement**; it is not an accepted result.

## Files

- `ls_fast.py`, `pf_fast.py`, `pf_state.py`, `state.npz`, `inst.json`: the scored state and instance,
  byte-identical to the bundle the official runs measured (`state.npz` is the bundle's `ls_b4.npz`;
  `results/bundle_MANIFEST.txt` has the hashes and the command).
- `qmbl_state.py`: the entry point for QMBL's re-measurement (`jax:u4-nf50/qmbl_state.py:build`). It sets the
  scored `PF_CHUNK=2048` (and the defaults `PF_SMALL=64`, `PF_DEDUP=1`, plus `XLA_PYTHON_CLIENT_PREALLOCATE=false`
  for the state's child), because QMBL's jail starts the state with an empty environment and `ls_fast.py`'s
  default is `PF_CHUNK=1024`; then it imports `ls_fast.build`. Log psi is unchanged. For a jax state the verifier's
  state_hash covers the parameters only, so a run through `qmbl_state.py` reports the same `2befe0c159cdf938`.
- `requirements-state.txt`: nothing beyond the verifier's requirements (numpy and jax only).
- `results/`: both score cards, `combine` output, run logs, `logpsi_check.json` (via `qmbl_state.py`, inside
  `maintainer/jail.sh`) and `logpsi_check_scored_entry.json` (via `ls_fast.py`), the 48 reference configurations,
  the bundle manifests, the state manifest.
- `build/`: the trained 4-block quantax checkpoint (`params.eqx`), the training and evaluation code
  (`build/neuralhubbard/`, from alkaplan/qmbl-hubbard @ 8a64480), and the training and evaluation logs.

## Reproduce

```
git clone https://github.com/quantum-many-body-leaderboard/verifier && pip install -r verifier/requirements.txt "jax[cuda12]==0.8.3"
python verifier/op_verify.py logpsi-check --instance-file u4-nf50/inst.json --state jax:u4-nf50/qmbl_state.py:build \
    --params u4-nf50/state.npz --configs u4-nf50/results/logpsi_ref_configs.npz
python verifier/op_verify.py score --instance-file u4-nf50/inst.json --state jax:u4-nf50/qmbl_state.py:build \
    --params u4-nf50/state.npz --chunk-size 512 --seed S --max-hours 4 --out score_S.json      # add --second for the second
python verifier/op_verify.py combine --instance-file u4-nf50/inst.json score_A.json score_B.json --out entry.json
```

Each measurement took 2.8 h on an H100 80GB (first sampler 2.82 h, `--second` 2.76 h), under the 4 h cap.
`--chunk-size 512` matters: a capped timing run at 128 projected to 3.6 h; the verifier's default was not timed.

`logpsi-check` passed: max |d log|psi|| 2.1e-11, max |d phase| 0 over 48 random configurations, against a reference
from code the scored path does not use (`ls_host.py`: a python host with its own neighbour enumeration and
`pf_state`'s own Pfaffian), run on an NVIDIA T4.

## Compute

About 14 H100-hours for this state (training 1.3, LS evaluations, symmetry tests and verifier-path timing 6.7 of
which most went to the 16- and 8-block variants, the two official measurements 5.6), roughly $72 on Modal, not
counting a share of a separate session's work on the pure-JAX verifier path (`ls_fast.py`, `pf_fast.py`).

The code was written, and the state trained and measured, by Devin (Cognition AI). Alex Kaplan set the goal.
