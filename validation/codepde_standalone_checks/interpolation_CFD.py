"""
ns1d_fourier_from_saved_npy.py

Click-run script for YOUR saved CFD data.

Input:
    u_batch0_time0_CFD.npy
    shape = (1024, 3)
    channels:
        0 → density
        1 → velocity Vx
        2 → pressure

Output:
    Fourier expressions for density, velocity, pressure
    saved to: ns1d_fourier_expressions.json
"""

import numpy as np
import json

# ======================
# USER SETTINGS
# ======================
NPY_PATH = "u_batch0_time0_CFD.npy"   # <-- your file
K = 2                                  # Fourier truncation modes
L = 2.0                                # domain length for [-1,1]
VAR = "x"
OUT_JSON = "ns1d_fourier_expressions.json"


# ======================
# Fourier fit
# ======================
def fit_fourier(u, K, L):
    N = u.size
    U = np.fft.rfft(u)

    a0 = np.real(U[0]) / N
    a = 2 * np.real(U[1:K+1]) / N
    b = -2 * np.imag(U[1:K+1]) / N

    terms = [f"{a0:.10g}"]

    for k in range(1, K+1):
        if abs(a[k-1]) > 0:
            terms.append(f"({a[k-1]:.10g})*np.cos(2*np.pi*{k}*{VAR}/{L})")
        if abs(b[k-1]) > 0:
            terms.append(f"({b[k-1]:.10g})*np.sin(2*np.pi*{k}*{VAR}/{L})")

    return " + ".join(terms)


# ======================
# Main
# ======================
def main():
    print("Loading:", NPY_PATH)

    u0 = np.load(NPY_PATH)   # (1024, 3)

    if u0.ndim != 2 or u0.shape[1] != 3:
        raise ValueError("Expected shape (N, 3)")

    density  = u0[:, 0]
    velocity = u0[:, 1]
    pressure = u0[:, 2]

    print("Grid size N =", density.size)
    print("Domain = [-1,1] periodic")

    expr_density  = fit_fourier(density,  K, L)
    expr_velocity = fit_fourier(velocity, K, L)
    expr_pressure = fit_fourier(pressure, K, L)

    # save
    payload = {
        "domain": {"x": [-1, 1]},
        "boundary_conditions": {"type": "periodic"},
        "K": K,
        "expressions": {
            "density": expr_density,
            "velocity": expr_velocity,
            "pressure": expr_pressure,
        }
    }

    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    print("\nSaved →", OUT_JSON)

    print("\n=== Fourier expressions ===")
    print("\n[density(x)]\n", expr_density)
    print("\n[velocity(x)]\n", expr_velocity)
    print("\n[pressure(x)]\n", expr_pressure)


if __name__ == "__main__":
    main()
