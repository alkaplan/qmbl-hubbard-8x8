"""QMBL entry point for this state: python:u4-nf56/qmbl_state.py:build with --params u4-nf56/state.npz.

The scored runs called ls_host.py:build directly, in a container with these environment variables set.
QMBL's jail starts the state with an empty environment, and ls_host's defaults (PF_CONV=cl) refuse a
projected state, so this file sets the scored values before ls_host is imported (PF_MIN_CHUNK is read at
import). They choose kernels, batch sizes and JAX's allocator only; log psi is the same function of the
same state.npz.
"""
import os
import sys

for k, v in {"PF_CONV": "matmul", "PF_PFAFF": "shrink", "PF_CHUNK": "1024", "PF_MIN_CHUNK": "64",
             "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}.items():
    os.environ.setdefault(k, v)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ls_host import build  # noqa: E402,F401
