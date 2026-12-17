# Hubbard/square_64_P_22_4

State: NeuralHubbard Pfaffian backflow, c4v:B1:+1 projected (16 images), B1 continuation step 125 of qmbl-neuralhubbard /sq64u4n44_pf_b1 (params.eqx sha256 b308abe7d0e4e87b60df423bac5579f9c7fe0d05568268cca291d592d29a5ffb), dumped by sq_tools.py dump

- Verifier: quantum-many-body-leaderboard verifier @ d5127395347b61d7900e420af5a0549d2fcf1c82 (op_verify.py + qrec_verify/), Python 3.13, jax[cuda12]==0.8.3, netket 3.22.4, flatbuffers==25.12.19, one H100 80GB (Modal).
- Code: `entry/ls_host.py` and `entry/pf_state.py` are alkaplan/qmbl-hubbard @ 20f8084 `neuralhubbard/` (branch devin/1797421491-pf-eval, PR #51, not on main). `entry/state.npz` was dumped by `neuralhubbard/sq_tools.py dump`.
- Environment of the scored runs: PF_CONV=matmul PF_PFAFF=shrink PF_CHUNK=1024 PF_MIN_CHUNK=64 XLA_PYTHON_CLIENT_PREALLOCATE=false (the last set on the Modal image). No PF_SMALL and no --chunk-size were set.
- Second sampler: not used: the only projected row (CP-AFQMC -1.1858) lies below the state, so below_estimates is empty

## Scored commands (run inside the bundle dir: entry files + inst.json + op_verify.py + qrec_verify/)
```
PF_CONV=matmul PF_PFAFF=shrink PF_CHUNK=1024 PF_MIN_CHUNK=64 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -u op_verify.py score --instance-file inst.json --state python:ls_host.py:build --params state.npz --seed 1 --max-hours 4 --out out/score_1.json
PF_CONV=matmul PF_PFAFF=shrink PF_CHUNK=1024 PF_MIN_CHUNK=64 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -u op_verify.py score --instance-file inst.json --state python:ls_host.py:build --params state.npz --seed 2 --max-hours 4 --out out/score_2.json
python op_verify.py combine --instance-file inst.json out/score_1.json out/score_2.json --out combine_square_64_P_22_4.json
```

## QMBL entry (jail, empty env)
`--state python:entry/qmbl_state.py:build --params entry/state.npz`. The wrapper only sets the env above. Because
state_hash for a python: state covers the entry file's bytes, a rerun via the wrapper reports a different state_hash
than results/*.json; running `python:entry/ls_host.py:build` with the env set reproduces the scored hash exactly.
Optional speed-up for a --second rerun (128 chains): PF_SMALL=128 (env only; log psi unchanged).

Files: results/ (score JSONs + combine), logs/<modal tag>/ (stdout, stderr, per-run sha256 and manifest), MANIFEST_scored.json, SHA256SUMS.
