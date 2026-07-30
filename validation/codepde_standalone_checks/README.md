# Standalone CodePDE Numerical Checks

This directory contains five early, hand-written numerical checks:

1. advection,
2. viscous Burgers,
3. reaction-diffusion,
4. one-dimensional compressible Navier-Stokes,
5. Darcy flow.

The scripts consume the adjacent `.npy` files and compare fixed numerical
methods against extracted CodePDE/PDEBench trajectories. They are retained as
problem-reconstruction and sanity-check artifacts. They are not generated
AutoNumerics candidates and are not the authoritative source for the reported
AutoNumerics results.

Run a check from this directory, for example:

```bash
python 1.py
```

