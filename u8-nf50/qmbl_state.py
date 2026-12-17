"""QMBL entry point: python:u8-nf50/qmbl_state.py:build with --params u8-nf50/state.npz.

The scored runs called ls_host.py:build directly (--state python:ls_host.py:build), in a container with the
environment below. QMBL's jail starts the state with an empty environment, and ls_host's defaults (PF_CONV=cl)
refuse a projected state, so this file sets the scored values before ls_host is imported (PF_MIN_CHUNK is read at
import). They choose kernels, batch sizes and JAX's allocator only; log psi is the same function of the same
state.npz. Note: for a python: state the verifier's state_hash covers the entry file's bytes, so a rerun through
this wrapper reports a different state_hash from the scored runs (which hashed ls_host.py + state.npz).
"""
import os
import sys

for k, v in {"PF_CONV": "matmul", "PF_PFAFF": "shrink", "PF_CHUNK": "1024", "PF_MIN_CHUNK": "64",
             "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}.items():
    os.environ.setdefault(k, v)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ls_host import build  # noqa: E402,F401
