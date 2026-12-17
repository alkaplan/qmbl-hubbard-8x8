# `Hubbard/square_64_P_22_4` (U = 4, 22 + 22): NeuralHubbard Pfaffian backflow, C4v B1 projected (Devin)

**State.** The Pfaffian backflow ansatz of Chen, Chi, Gray, Du, Chan (arXiv:2610.30321; code and weights
[ChenAo-Phys/NeuralHubbard](https://github.com/ChenAo-Phys/NeuralHubbard), MIT): a 16-block, 64-channel circular
ResConv trunk feeding a translation-equivariant Pfaffian backflow, warm-started from their released 16x16 state
`tp0_L16_pfaffian` and trained with SR on this instance, projected onto the B1 irrep of C4v with even spin inversion (16 images), chosen from a sector screen of the trained unprojected state (B1 with even spin inversion 0.92). Unprojected SR warm start of 600 steps, then step 125 of the B1-projected SR continuation. Evaluated in float64 by pure-JAX code
(`pf_state.py`, `ls_host.py`, the same files as `u4-nf56/`). Parameters: `state.npz`
(sha256 `65774c95ca18b41f2c03d381366f2ee4c579a026266ae5cef3efdae30c1cf0b8`).

**Official verifier scores** (`op_verify.py score`, verifier commit d512739, 131072 samples each, one H100 80GB,
state_hash `490bf2dbea3219c1`):

| measurement | E/site | wall | status |
|---|---|---|---|
| seed 1, first sampler | -1.18511972 ± 0.0000239 | 1.69 h | warn, qualified True |
| seed 2, first sampler | -1.18515852 ± 0.0000289 | 1.73 h | warn, qualified True |
| `combine` | **-1.18513552 ± 0.0000184** | | verified, claim_ready, new_record; agreement 1.03 sigma |

The live best variational row is VMC tensor BF (Liang, PRB 113, 155121), -1.1846/site; this state is 0.000536/site lower (29 sigma of our error alone). A second-sampler run was not required: the only projected row (CP-AFQMC -1.1858) lies below this energy.

Gates: every gate passes except `tails` (warn) on at least one seed. Tails: Hill tail index 2.35 (sqrt-n 2.35, 0.1% 2.48); Hill tail index 2.57 (sqrt-n 2.57, 0.1% 2.68) (the gate's pass level is 3 and it only warns).

These are local runs of the official verifier; QMBL re-measures every entry itself.

## Re-run

The scored runs called `ls_host.py:build` with `PF_CONV=matmul PF_PFAFF=shrink PF_CHUNK=1024 PF_MIN_CHUNK=64
XLA_PYTHON_CLIENT_PREALLOCATE=false` (no `--chunk-size`). QMBL's jail clears the environment, so the entry point
is `qmbl_state.py`, which sets those values and imports `ls_host.build`. Log psi is unchanged, but a `python:`
state's state_hash covers the entry file, so a run through `qmbl_state.py` reports a different hash than
`490bf2dbea3219c1`; running `ls_host.py:build` with the variables set reproduces it. The jail leaves the
scorer's own process at JAX's default GPU preallocation, which we did not test with this state.

```bash
python op_verify.py score --instance-file u4-nf44/inst.json --state python:u4-nf44/qmbl_state.py:build \
    --params u4-nf44/state.npz --seed 1 --max-hours 4 --out score_1.json
```

Files: `results/` holds the score cards, `combine` output, the scored manifest with per-file sha256
(`MANIFEST_scored.json`), the original re-run notes (`RERUN.md`) and the per-run logs (`logs/`).
