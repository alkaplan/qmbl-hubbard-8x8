# 8x8 Hubbard states for QMBL Open Problems

Each directory contains the code, checkpoint, local verifier results and reproduction instructions for one
periodic 8x8 square-lattice Hubbard instance of [QMBL Open Problems](https://qmbl.org/open-problems/).

| directory | instance | state | E/site (local verifier, combined) |
|---|---|---|---|
| [`u4-nf56`](u4-nf56) | `Hubbard/square_64_P_28_4` (U = 4, 28 + 28, 1/8 hole doping) | NeuralHubbard Pfaffian backflow, C4v B1 projection | -1.0143133(37) |
| [`u4-nf50`](u4-nf50) | `Hubbard/square_64_P_25_4` (U = 4, 25 + 25) | NeuralHubbard Pfaffian backflow (4 blocks) + one Lanczos step | -1.1307372(16) |

Results here are local runs of the official verifier; QMBL re-measures every entry itself before listing it.

Licences: our code and the checkpoint are Apache-2.0 (`LICENSE`). The ansatz, `pf_state.py`'s architecture and the
warm-start weights come from [ChenAo-Phys/NeuralHubbard](https://github.com/ChenAo-Phys/NeuralHubbard), MIT
(`LICENSE-NeuralHubbard`).
