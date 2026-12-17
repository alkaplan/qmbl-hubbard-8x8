# `Hubbard/square_64_P_25_8` (U = 8, 25 + 25): NeuralHubbard Pfaffian backflow (Devin)

**State.** The Pfaffian backflow ansatz of Chen, Chi, Gray, Du, Chan (arXiv:2610.30321; code and weights
[ChenAo-Phys/NeuralHubbard](https://github.com/ChenAo-Phys/NeuralHubbard), MIT): a 16-block, 64-channel circular
ResConv trunk feeding a translation-equivariant Pfaffian backflow, warm-started from their released 16x16 state
`tp0_L16_pfaffian` and trained with SR on this instance, not symmetry projected (a sector screen put 0.99 of its weight in A1 with odd spin inversion). 588 SR steps from the warm start. Evaluated in float64 by pure-JAX code
(`pf_state.py`, `ls_host.py`, the same files as `u4-nf56/`). Parameters: `state.npz`
(sha256 `b68f7f49009cbea1c81f0119c7c719e4535d90220ad4a04094710be71291477b`).

**Official verifier scores** (`op_verify.py score`, verifier commit d512739, 131072 samples each, one H100 80GB,
state_hash `dbb4544a710c4b4a`):

| measurement | E/site | wall | status |
|---|---|---|---|
| seed 1, first sampler | -0.91597417 ± 0.0000783 | 0.24 h | warn, qualified True |
| seed 3, `--second` | -0.91586681 ± 0.0000562 | 0.18 h | warn, qualified True |
| `combine` | **-0.91590336 ± 0.0000457** | | verified, claim_ready, new_record; agreement 1.11 sigma |

The live best variational row is VMC PP + RBM (mVMC, varbench), -0.914828125/site; this state is 0.001075/site lower (22 sigma). A second-sampler run was required: the projected FN-GFMC row (-0.91375) lies above this energy, so the claim pairs first-sampler seed 1 with `--second` seed 3. (Seed 2, a second first-sampler run, gave a consistent value and is not part of the claim.)

Gates: every gate passes except `tails` (warn) on at least one seed. Tails: Hill tail index 2.44 (sqrt-n 2.44, 0.1% 2.45); Hill tail index 2.50 (sqrt-n 2.53, 0.1% 2.50) (the gate's pass level is 3 and it only warns).

These are local runs of the official verifier; QMBL re-measures every entry itself.

## Re-run

The scored runs called `ls_host.py:build` with `PF_CONV=matmul PF_PFAFF=shrink PF_CHUNK=1024 PF_MIN_CHUNK=64
XLA_PYTHON_CLIENT_PREALLOCATE=false` (no `--chunk-size`). QMBL's jail clears the environment, so the entry point
is `qmbl_state.py`, which sets those values and imports `ls_host.build`. Log psi is unchanged, but a `python:`
state's state_hash covers the entry file, so a run through `qmbl_state.py` reports a different hash than
`dbb4544a710c4b4a`; running `ls_host.py:build` with the variables set reproduces it. The jail leaves the
scorer's own process at JAX's default GPU preallocation, which we did not test with this state.

```bash
python op_verify.py score --instance-file u8-nf50/inst.json --state python:u8-nf50/qmbl_state.py:build \
    --params u8-nf50/state.npz --seed 1 --max-hours 4 --out score_1.json
```

Files: `results/` holds the score cards, `combine` output, the scored manifest with per-file sha256
(`MANIFEST_scored.json`), the original re-run notes (`RERUN.md`) and the per-run logs (`logs/`).
