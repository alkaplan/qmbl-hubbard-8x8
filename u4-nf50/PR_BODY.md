## Entry: NeuralHubbard Pfaffian backflow + one Lanczos step (Devin) on `Hubbard/square_64_P_25_4`

**Status: a local run of the official verifier, awaiting QMBL's re-measurement.** It is not an accepted result.

**State.** The Pfaffian backflow ansatz of Chen, Chi, Gray, Du, Chan (arXiv:2610.30321; code and weights
ChenAo-Phys/NeuralHubbard, MIT) with a 4-block, 64-channel circular ResConv trunk (303,104 parameters), plus one
exact Lanczos step: `psi_LS = (1 + alpha H) psi`, `alpha = 0.0158593`, evaluated as `psi(n) (1 + alpha E_loc(n))`.
The 16-block network was warm-started from their released 16x16 state `tp0_L16_pfaffian` and trained with SR on
this instance; the 4-block trunk is blocks 0, 5, 10, 15 of it, retrained for 1150 SR steps. No symmetry projection
(the trained state already had 0.996 of its weight in A1 spin-odd). Framework `jax`
(`u4-nf50/qmbl_state.py:build`, one pure-JAX float64 function), parameters `u4-nf50/state.npz`.

**Official verifier scores** (`op_verify.py score`, v1.13, commit d512739, 131072 samples each, one H100 80GB;
state_hash `2befe0c159cdf938` on both):

| measurement | E/site | E total | gates |
|---|---|---|---|
| seed 1, first sampler | -1.13073625 ± 0.0000220 | -72.36712 ± 0.00141 | qualified; all pass except tails (warn) |
| seed 2, `--second` | -1.13073820 ± 0.0000226 | -72.36725 ± 0.00145 | qualified; all pass except tails (warn) |
| `combine` | **-1.13073720 ± 0.0000158** | **-72.36718 ± 0.00101** | verified, claim_ready, new_record; agreement 0.06 sigma |

**Margin.** The live best variational value is VAFQMC -1.13048 ± 0.00008/site. The combined value is
0.000257/site (0.0165 total) lower: **3.15 sigma** including the reference's error. The projected FN-GFMC row
(-1.12840) lies above this energy, so the second measurement used `--second`.

**Gate warnings, stated plainly.**
- **tails (warn) on both seeds:** Hill tail index 3.00 (seed 1) and 2.81 (seed 2), at or below the gate's pass
  level of 3 (the gate only warns). Above 2 the variance is finite, but each seed's sigma is less reliable than with
  a light tail. The two seeds, with different samplers and local-energy code, agree to 0.06 sigma.
- Every other gate passes on both seeds, including thermalisation on the second sampler (Geweke z +1.53, halves
  z +0.88). The verifier requested 256 burn-in sweeps per chain; see [issue #2](https://github.com/quantum-many-body-leaderboard/verifier/issues/2) about effective burn-in.
- QMBL's re-measurement draws its own seeds, so its numbers will differ within these errors.

**Verifier environment and what QMBL's re-run needs.**
- **Packages:** none beyond the verifier's requirements.txt plus `jax[cuda12]==0.8.3` on a CUDA 12 host
  (`u4-nf50/requirements-state.txt`); the state imports only numpy and jax. A jax state is exported by its
  isolated child with `jax.export`, which needs `flatbuffers` (pinned at 25.12.19 in the verifier's
  requirements.txt since v1.12; our first image lacked it and we installed that pin).
- **Environment variables:** the official runs called `ls_fast.py:build` with `PF_CHUNK=2048` set (`PF_SMALL=64`,
  `PF_DEDUP=1` at their defaults) and `XLA_PYTHON_CLIENT_PREALLOCATE=false` set image-wide. `maintainer/jail.sh`
  clears the environment, and `ls_fast.py`'s default is `PF_CHUNK=1024`, so the entry point is `qmbl_state.py`,
  which sets those values and imports `ls_fast.build`. They choose batch sizes and the allocator only: log psi is
  unchanged (`logpsi-check` gives the same 2.1e-11 through either entry point), and because a jax state's
  state_hash covers only its parameters, a re-run through `qmbl_state.py` reports the same `2befe0c159cdf938`
  (checked locally). The jail leaves the scorer's own process at JAX's default preallocation, which we did not run
  a full measurement with; the state runs inside the scorer's process after export, as one JAX process.
- **Scorer flag:** our runs used `--chunk-size 512`. `maintainer/remeasure.sh` passes it only when `CHUNK_SIZE` is
  set, so please run with `CHUNK_SIZE=512`: a capped timing run at 128 projected to 3.6 h, and the verifier's
  default was not timed.
- **Jail check:** `logpsi-check` through `qmbl_state.py` inside `maintainer/jail.sh` (empty environment, no
  network; verifier, venv and release read-only) passed on an NVIDIA T4.
- One H100 80GB took 2.82 h (first sampler) and 2.76 h (`--second`) per measurement, under the 4 h cap. GPUs much
  slower than an H100 may not finish 131072 samples in 4 h.
- `logpsi-check` passed: max |d log|psi|| 2.1e-11, max |d phase| 0 over 48 configurations, against a reference
  from code the scored path does not use (`ls_host.py`, a python host with its own neighbour enumeration and
  pf_state's own Pfaffian).

**Links.**
- Release (code, checkpoint, score cards, logs, combine output, training code and logs): https://github.com/alkaplan/qmbl-hubbard-8x8/tree/main/u4-nf50
- Instance: https://qmbl.org/open-problems/ (`Hubbard/square_64_P_25_4`)
- Verifier: https://github.com/quantum-many-body-leaderboard/verifier/tree/d5127395347b61d7900e420af5a0549d2fcf1c82
- Ansatz and warm start: https://github.com/ChenAo-Phys/NeuralHubbard

The code was written, and the state trained and measured, by Devin (Cognition AI). Alex Kaplan set the goal.
