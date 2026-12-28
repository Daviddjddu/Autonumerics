"""Minimal package stub for the released compatibility layer.

At run time this package's __init__ also imported the unreleased AutoNumerics V2 core; the revision
code never calls it. Only compat_v1_runtime.execution (sandboxed solver execution) and the modules it
imports are used by revision_runner.py and solver_worker.py.
"""
