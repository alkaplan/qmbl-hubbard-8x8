## Entry: NeuralHubbard Pfaffian backflow, C4v B1 projected (Devin) on `Hubbard/square_64_P_28_4`

**Status: a local run of the official verifier, awaiting QMBL's re-measurement.** It is not an accepted result.

**State.** The Pfaffian backflow ansatz of Chen, Chi, Gray, Du, Chan (arXiv:2610.30321; code and weights
ChenAo-Phys/NeuralHubbard, MIT): a 16-block, 64-channel circular ResConv trunk feeding a translation-equivariant
Pfaffian backflow, 1,191,936 parameters, warm-started from their released 16x16 state `tp0_L16_pfaffian` and
trained with SR on this instance. It is projected onto C4v B1 with even spin inversion (16 images), chosen from a
sector screen of the trained unprojected state (B1 0.50, E ~0.37, B2 0.09, A1 0.02). Framework `python`
(`u4-nf56/qmbl_state.py:build`, pure JAX, float64), parameters `u4-nf56/state.npz`. No Lanczos step.

**Official verifier scores** (`op_verify.py score`, v1.12, commit 922cbd9, 131072 samples each, one H100 80GB;
state_hash `3e48411b9884eeea` on both):

| measurement | E/site | E total | gates |
|---|---|---|---|
| seed 1, first sampler | -1.01431663 ± 0.0000509 | -64.91626 ± 0.00326 | qualified; all pass except tails (warn) |
| seed 2, `--second` | -1.01430944 ± 0.0000547 | -64.91580 ± 0.00350 | qualified; all pass except tails (warn) |
| `combine` | **-1.01431330 ± 0.0000373** | **-64.91605 ± 0.00239** | verified, claim_ready, new_record; agreement 0.10 sigma |

**Margin.** The live best variational value is VAFQMC -1.01391 ± 0.00008/site (Levy, Morales & Zhang, PRR 6,
013237). The combined value is 0.000403/site (0.0258 total) lower: **4.6 sigma** including the reference's error.
The projected FN-GFMC row (-1.00864) lies above this energy, so the second measurement used `--second`.

**Gate warnings, stated plainly.**
- **tails (warn) on both seeds:** Hill tail index 2.41 (seed 1) and 2.77 (seed 2), below the gate's pass level of
  3 (the gate only warns). Above 2 the variance is finite, but each seed's sigma is less reliable than with a light
  tail. The two seeds, with different samplers and local-energy code, agree to 0.10 sigma.
- Every other gate passes on both seeds. The verifier requested 256 burn-in sweeps per chain; see [issue #2](https://github.com/quantum-many-body-leaderboard/verifier/issues/2) about effective burn-in.
- QMBL's re-measurement draws its own seeds, so its numbers will differ within these errors.

**Verifier environment and what QMBL's re-run needs.**
- No extra packages: the state imports only numpy and jax, covered by the verifier's requirements.txt plus
  `jax[cuda12]==0.8.3` (`u4-nf56/requirements-state.txt`).
- Environment variables: the official runs called `ls_host.py:build` with `PF_CONV=matmul PF_PFAFF=shrink
  PF_CHUNK=1024 PF_MIN_CHUNK=64`. `maintainer/jail.sh` clears the environment, and with `ls_host.py`'s defaults a
  projected state raises, so the entry point is `qmbl_state.py`, which sets those values and imports
  `ls_host.build`. Log psi is unchanged (`logpsi-check` gives the same 2.9e-12 through either entry point), but the
  state_hash of a re-run through `qmbl_state.py` will differ from `3e48411b9884eeea`, which hashes `ls_host.py`.
- GPU memory: the state's host is a second JAX process next to the scorer's. Our image set
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` for both; `qmbl_state.py` sets it for the state's process, but the jail
  gives the scorer JAX's default (preallocate 75% of the card). With that default the state's process may run out
  of memory at `PF_CHUNK=1024`; we did not test it. If it does, running the scorer with
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` (e.g. passed through jail.sh) reproduces our setting.
- One H100 80GB took 2.00 h (first sampler) and 1.98 h (`--second`) per measurement, under the 4 h cap.
- `logpsi-check` passed: max |d log|psi|| 2.9e-12, max |d phase| 0 over 48 configurations, against a reference
  from kernels the scored path does not use (pf_state's own Pfaffian and `lax.conv` convolutions).

**Links.**
- Release (code, checkpoint, score cards, logs, combine output, training code and logs): https://github.com/alkaplan/qmbl-hubbard-8x8/tree/main/u4-nf56
- Instance: https://qmbl.org/open-problems/ (`Hubbard/square_64_P_28_4`)
- Verifier: https://github.com/quantum-many-body-leaderboard/verifier/tree/922cbd9e751712b2247d7328967ea5c1f32ec582
- Ansatz and warm start: https://github.com/ChenAo-Phys/NeuralHubbard

The code was written, and the state trained and measured, by Devin (Cognition AI). Alex Kaplan set the goal and
approved the submission.
