# `Hubbard/square_64_P_14_4` (U = 4, 14 + 14): NeuralHubbard Pfaffian backflow, C4v B2 projected (Devin)

**State.** The Pfaffian backflow ansatz of Chen, Chi, Gray, Du, Chan (arXiv:2610.30321; code and weights
[ChenAo-Phys/NeuralHubbard](https://github.com/ChenAo-Phys/NeuralHubbard), MIT): a 16-block, 64-channel circular
ResConv trunk feeding a translation-equivariant Pfaffian backflow, warm-started from their released 16x16 state
`tp0_L16_pfaffian` and trained with SR on this instance, projected onto the B2 irrep of C4v with even spin inversion (16 images), chosen from a sector screen of the trained unprojected state (B2+ 0.38, E 0.33, A2+ 0.21, B1 0.08). Unprojected SR warm start, then a 217-step B2-projected SR continuation. Evaluated in float64 by pure-JAX code
(`pf_state.py`, `ls_host.py`, the same files as `u4-nf56/`). Parameters: `state.npz`
(sha256 `b8a0992b7bb0fdbf8e742ff98ee7593f23814d140254ee1d227814d3f3317fc7`).

**Official verifier scores** (`op_verify.py score`, verifier commit d512739, 131072 samples each, one H100 80GB,
state_hash `6ecd9c40683cf91b`):

| measurement | E/site | wall | status |
|---|---|---|---|
| seed 1, first sampler | -1.07147222 ± 0.0000137 | 1.49 h | warn, qualified True |
| seed 2, first sampler | -1.07148528 ± 0.0000152 | 1.49 h | warn, qualified True |
| `combine` | **-1.07147806 ± 0.0000102** | | verified, claim_ready, first_state_candidate; agreement 0.64 sigma |

The instance has no variational row yet (first-state candidate). A second-sampler run was not required: no projected row lies above this energy.

Gates: every gate passes except `tails` (warn) on at least one seed. Tails: Hill tail index 2.62 (sqrt-n 2.62, 0.1% 2.90); Hill tail index 2.75 (sqrt-n 2.75, 0.1% 2.84) (the gate's pass level is 3 and it only warns).

These are local runs of the official verifier; QMBL re-measures every entry itself.

## Re-run

The scored runs called `ls_host.py:build` with `PF_CONV=matmul PF_PFAFF=shrink PF_CHUNK=1024 PF_MIN_CHUNK=64
XLA_PYTHON_CLIENT_PREALLOCATE=false` (no `--chunk-size`). QMBL's jail clears the environment, so the entry point
is `qmbl_state.py`, which sets those values and imports `ls_host.build`. Log psi is unchanged, but a `python:`
state's state_hash covers the entry file, so a run through `qmbl_state.py` reports a different hash than
`6ecd9c40683cf91b`; running `ls_host.py:build` with the variables set reproduces it. The jail leaves the
scorer's own process at JAX's default GPU preallocation, which we did not test with this state.

```bash
python op_verify.py score --instance-file u4-nf28/inst.json --state python:u4-nf28/qmbl_state.py:build \
    --params u4-nf28/state.npz --seed 1 --max-hours 4 --out score_1.json
```

Files: `results/` holds the score cards, `combine` output, the scored manifest with per-file sha256
(`MANIFEST_scored.json`), the original re-run notes (`RERUN.md`) and the per-run logs (`logs/`).
