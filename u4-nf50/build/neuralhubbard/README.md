# Caltech NeuralHubbard ansatzes on the QMBL 6x48 strip (preliminary)

Checks [arXiv:2610.30321](https://arxiv.org/abs/2610.30321) (Chen, Chi, Gray, Du, Chan, "Extreme competition
between stripes and superconductivity in the hole-doped Hubbard model") and its release
[ChenAo-Phys/NeuralHubbard](https://github.com/ChenAo-Phys/NeuralHubbard) against our 6x48 U=8 Nf=126 states, and runs
their Pfaffian backflow on `Hubbard/rectangular-6x48_288_P_126_8`. All numbers are internal and preliminary;
nothing was submitted to QMBL.

## What the release contains (checked against the repo, not the ChatGPT summary)
- 19 trained states (`.eqx` + equilibrated chains `_spins.npz`): BCS backflow, Pfaffian backflow, NN-fPEPS,
  NN-GPEPS, on 16x16 / 32x32 / 12x12 / 16x4 periodic lattices, U=8, 1/8 doping, t'=0 and t'=-0.2.
- Quoted energies all match `weights/README.md` (per site): BCS 16x16 -0.75878(2) (1.21M params), Pfaffian
  16x16 -0.758130(6), NN-fPEPS 16x16 -0.75851(2) (4.47M), NN-fPEPS 32x32 -0.75677(1), t'=-0.2 Pfaffian 16x16
  -0.74533(1). The best released state is NN-GPEPS 16x16 at -0.760115(11) (10.1M params, the Chi-Chen-Chan
  arXiv:2611.26604 ansatz). The QMBL `square_256_P_112_8` page already lists all of these.
- Stack: Python 3.12, JAX 0.11, quantax 0.4.0 (PyPI, Python >= 3.11; installs from their pinned
  requirements), fermix 0.1.0 (Pallas/Triton det/Pfaffian kernels), AdamSR with min-norm SR, 1024 GPUs for
  the large runs. Their kernels need compute capability >= 8.0, so they do not run on a T4.
- Ansatz: 16-block, 64-channel 3x3 circular ResConv (RMSNorm) -> per-site features y; Pfaffian backflow
  `pf[f(n)]` with `f_ij = p_ij sum_a W_{i-j,a} y_i,a y_j,a` (translation-equivariant, p_ij = exp(-lambda|i-j|));
  point group and spin flip by projection only.
- Other links in the ChatGPT answer: [NeuralQXLab/Hubbard_NQS](https://github.com/NeuralQXLab/Hubbard_NQS) is Sharma et
  al. arXiv:2510.11710 (ViT Jastrow-backflow and HFDS in NetKet, small square lattices); the "Nature Communications"
  attribution was not confirmed. arXiv:2612.03996 (differentiable variational projector QMC) is real (16x16 at
  1/8 doping, 32x32 at t'=-0.2); its code was not found and it was not ported.

## Reproduction of a released state (T4)
`tp0_L16_pfaffian`, released chains, einsum path (no kernels): **-0.75724(85)/site from 64 configs** vs
-0.758130(6) in the paper (1.0 sigma). Their loader works on our T4 once fermix is forced to its jax.numpy
fallback (`fermix.api._use_kernels = lambda a: False`).

## Their architecture on 6x48 Nf=126 (`run_rect.py`)
No released state loads on 6x48: `states.build_backflow` requires an L x L lattice and the pairing weights W are
indexed by 16x16 displacements. `run_rect.py` builds the same Pfaffian (or BCS) backflow on any LX x LY periodic
grid (1,212,416 params on 6x48) and can warm-start it from a released 16x16 state: the CNN is copied as is (it is
size-agnostic), W is remapped by minimum-image displacement (zero beyond the 16x16 range). It then trains with
their recipe (AdamSR, min-norm SR, ashift 1e-3, 5-sigma clip, ParticleHop + SiteExchange sampler, 3N proposals
per step).

RESULTS_PLACEHOLDER

## Comparison with our 6x48 state
| | Ours (stripe det + Jastrow + backflow) | Caltech Pfaffian backflow on 6x48 |
| --- | --- | --- |
| Params | ~225k | 1.21M |
| Inductive bias | explicit stripe orbitals + pairing, period-16 Jastrow classes | translation-equivariant CNN, no stripe prior |
| Best VMC E/site (6x48 Nf=126) | -0.749065(33) internal, -0.748680(36) official | see above (short run) |
| H100 s/step | NNBF variant (PR #35): 69 s at 4096 samples | see above |

The 16x16 energies (-0.758 to -0.760) are not comparable to 6x48 values; the 1/8-doped 6x48 strip is a
different finite-size geometry with a different stripe commensuration.

## Run
```bash
uv venv -p 3.12 nhenv && . nhenv/bin/activate && uv pip install -r NeuralHubbard/requirements.txt
NEURALHUBBARD=/path/to/NeuralHubbard python neuralhubbard/run_rect.py --ansatz pfaffian \
    --init tp0_L16_pfaffian --nsamples 64 --steps 3          # T4 smoke test (einsum path)
NEURALHUBBARD=/path/to/NeuralHubbard modal run neuralhubbard/modal_nh.py --tag pf6x48 \
    --args "--ansatz pfaffian --init tp0_L16_pfaffian --kernel --nsamples 1024 --steps 2000 --max-minutes 110"
```
