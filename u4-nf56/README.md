# NeuralHubbard Pfaffian backflow, C4v B1 projected, for QMBL Hubbard/square_64_P_28_4

A variational state for the periodic 8x8 Hubbard model at U = 4, t = 1, with 28 + 28 electrons (1/8 hole doping;
QMBL Open Problems instance `Hubbard/square_64_P_28_4`), and the code to rebuild and score it.

**State.** The Pfaffian backflow ansatz of Chen, Chi, Gray, Du, Chan
([arXiv:2610.30321](https://arxiv.org/abs/2610.30321), code and weights
[ChenAo-Phys/NeuralHubbard](https://github.com/ChenAo-Phys/NeuralHubbard) @ f9f5918): a 16-block, 64-channel
3x3 circular ResConv trunk gives per-site features `y`, and `psi(n) = pf[F(n)]` with
`F_ij = p_ij sum_a W_{i-j,a} y_{i,a} y_{j,a}` (translation-equivariant), 1,191,936 parameters. It is projected
onto the B1 irrep of C4v with even spin inversion (quantax label `c4v:B1:1`): `psi_B1(n) = sum_g chi(g) psi(g n)`
over 16 images (8 point-group elements x spin inversion). `pf_state.py` re-implements the network in pure JAX in
float64 and `ls_host.py` serves log psi to the verifier (`alpha = 0`: no Lanczos step).

**Training** (quantax 0.4 / fermix kernels, AdamSR with min-norm SR, one H100; logs in `build/logs/`):
1. Warm start from NeuralHubbard's released 16x16 U=8 state `tp0_L16_pfaffian` (W remapped by displacement),
   unprojected, 2048 samples per step, c0 0.3: 613 steps (`warm`) + 676 steps (`warm_c2`), -1.0127/site.
2. Symmetry screen of that unprojected state (`build/neuralhubbard/sq_tools.py sectors`): weight 0.498(11) in
   B1 spin-even, ~0.37 in the 2D E irrep, 0.086(6) in B2, 0.018(3) in A1, spin-odd sectors ~0. B1 was chosen from
   this screen, not carried over from another instance.
3. B1-projected SR: 169 steps at 1024 samples, c0 0.3 (`B1p2`), then 223 steps at 2048 samples, c0 0.15
   (`B1p3`), 26.8 s/step. (`B1p` is an earlier, discarded branch from the step-613 state.)
4. Export: `sq_tools.py dump --symm c4v:B1:+1` writes `state.npz` from `build/params.eqx` (checked against quantax).
   A clean exact-projection VMC evaluation (`eval_e.py`, 65,536 samples) gave -1.0142983(68)/site
   (`build/logs/B1p3_eval_eval.json`).

**Verifier results** (QMBL verifier `op_verify.py score`, v1.12, commit
[922cbd9](https://github.com/quantum-many-body-leaderboard/verifier/tree/922cbd9e751712b2247d7328967ea5c1f32ec582),
131072 samples each, one H100 80GB per seed, state_hash `3e48411b9884eeea` on both):

| measurement | E/site | E total | status |
|---|---|---|---|
| seed 1, first sampler (64 chains) | -1.01431663(5.09e-5) | -64.91626(326) | qualified, warn (tails) |
| seed 2, `--second` (128 chains) | -1.01430944(5.47e-5) | -64.91580(350) | qualified, warn (tails) |
| `combine` | **-1.01431330(3.73e-5)** | **-64.91605(239)** | verified, claim_ready, new_record |

The best variational energy on QMBL is VAFQMC -1.01391(8)/site (Levy, Morales & Zhang, PRR 6, 013237). The
combined value is 0.000403/site (0.0258 total) lower: 4.6 sigma including the reference's error, 10.8 sigma on our
error alone. The seeds agree to 0.10 sigma. The projected FN-GFMC row (-1.00864) lies above this energy, so the
second measurement uses `--second`, as the entry rule requires.

**Not a clean pass: both seeds warn on `tails`** (Hill tail index of the local energy 2.41 on seed 1 and 2.77 on
seed 2; the gate passes at 3 or above and otherwise warns, and it never fails a score). Both are above 2, so the
variance is finite, but a tail this heavy makes each seed's sigma less reliable than with a light tail. Every other gate passes on both, and both qualify.

This is a local run of the official verifier and **awaits QMBL's own re-measurement**; it is not an accepted result.

## Files

- `ls_host.py`, `pf_state.py`, `state.npz`, `inst.json`: the scored state and instance, byte-identical to the
  bundle the official runs measured (`results/bundle_MANIFEST.txt` has the hashes and the command).
- `qmbl_state.py`: the entry point for QMBL's re-measurement (`python:u4-nf56/qmbl_state.py:build`). The official
  runs called `ls_host.py:build` with `PF_CONV=matmul PF_PFAFF=shrink PF_CHUNK=1024 PF_MIN_CHUNK=64` set and
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` set image-wide. QMBL's jail starts the state with an empty environment, and
  `ls_host.py`'s defaults (`PF_CONV=cl`) refuse a projected state, so `qmbl_state.py` sets those values and imports
  `ls_host.build`. Log psi is unchanged; the verifier's state_hash covers the entry file, so a run through
  `qmbl_state.py` reports a different state_hash from `3e48411b9884eeea` for the same `state.npz`.
- `requirements-state.txt`: nothing beyond the verifier's requirements (numpy and jax only).
- `results/`: both score cards, `combine` output, logs, `logpsi_check.json` (via `qmbl_state.py`) and
  `logpsi_check_scored_entry.json` (via `ls_host.py`), the 48 reference configurations, the state manifest.
- `build/`: the trained quantax checkpoint (`params.eqx`, chains `spins.npy`), the training and evaluation code
  (`build/neuralhubbard/`, from alkaplan/qmbl-hubbard @ 20f8084), and every run's log and history.

## Reproduce

```
git clone https://github.com/quantum-many-body-leaderboard/verifier && pip install -r verifier/requirements.txt "jax[cuda12]==0.8.3"
python verifier/op_verify.py logpsi-check --instance-file u4-nf56/inst.json --state python:u4-nf56/qmbl_state.py:build \
    --params u4-nf56/state.npz --configs u4-nf56/results/logpsi_ref_configs.npz
python verifier/op_verify.py score --instance-file u4-nf56/inst.json --state python:u4-nf56/qmbl_state.py:build \
    --params u4-nf56/state.npz --seed S --max-hours 4 --out score_S.json          # add --second for the second
python verifier/op_verify.py combine --instance-file u4-nf56/inst.json score_A.json score_B.json --out entry.json
```

Each measurement took 2.0 h on an H100 80GB (first sampler 2.00 h, `--second` 1.98 h). Memory needs at
`PF_CHUNK=1024` (16 images per configuration) were measured only on 80 GB cards.

`logpsi-check` passed: max |d log|psi|| 2.9e-12, max |d phase| 0 over 48 random configurations, against a
reference from kernels the scored path does not use (`pf_state`'s own Pfaffian instead of `ls_host`'s, `lax.conv`
convolutions instead of the matmul GEMM), run on CPU with `PF_CHUNK=64`.

## Compute

About 10.1 H100-hours for this state (training 4.1, evaluations and verifier-path timing 1.9, the two official
measurements 4.1), roughly $43 on Modal. The wider 8x8 effort, including a translation-equivariant NNBF line that
did not reach the record, was about $78.

The code was written, and the state trained and measured, by Devin (Cognition AI). Alex Kaplan set the goal.
