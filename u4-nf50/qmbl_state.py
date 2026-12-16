"""QMBL entry point for this state: jax:u4-nf50/qmbl_state.py:build with --params u4-nf50/state.npz.

The scored runs called ls_fast.py:build directly with PF_CHUNK=2048 set (PF_SMALL and PF_DEDUP at their defaults)
and XLA_PYTHON_CLIENT_PREALLOCATE=false set image-wide. QMBL's jail starts the state with an empty environment, so
this file sets the scored values before ls_fast builds the function. They choose batch sizes and JAX's allocator
only; log psi is the same function of the same state.npz.
"""
import os
import sys

for k, v in {"PF_CHUNK": "2048", "PF_SMALL": "64", "PF_DEDUP": "1", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}.items():
    os.environ.setdefault(k, v)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ls_fast import build  # noqa: E402,F401
