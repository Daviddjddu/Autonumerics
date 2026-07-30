"""
darcy_nu_explicit_expression.py

Click-run script:
- Load nu (a(x)) from u_batch0_time0_Darcy.npy  (shape: [N, N])
- Build a truncated explicit 2D Fourier expression on [0,1)x[0,1)
- Save expression to TXT and JSON

NOTE:
This produces a periodic Fourier representation (explicit formula).
"""

import json
import numpy as np

# ======================
# USER SETTINGS (edit here)
# ======================
IN_NPY = "u_batch0_time0_Darcy.npy"   # your saved nu (shape N,N)
KX = 1                                # max |kx| kept (kx>=0 in this construction)
KY = 1                                # max |ky| kept (ky can be negative)
DIGITS = 4                           # coefficient formatting
DROP_TOL = 0.0                        # drop tiny coefficients (e.g., 1e-10)

VARX = "x"
VARY = "y"
Lx = 1.0
Ly = 1.0

OUT_TXT = "nu_expression.txt"
OUT_JSON = "nu_expression.json"


def ky_signed(j, Ny):
    """Map FFT index j=0..Ny-1 to signed integer frequency."""
    return j if j <= Ny // 2 else j - Ny


def fit_fourier_expression_2d(u, Kx=8, Ky=8, Lx=1.0, Ly=1.0,
                             varx="x", vary="y", digits=10, drop_tol=0.0):
    """
    Build a truncated real 2D Fourier expression for a real-valued field u(y,x)
    on a uniform grid over [0,Lx)x[0,Ly), periodic.

    u: (Ny, Nx)
    returns: expression string
    """
    u = np.asarray(u, dtype=float)
    if u.ndim != 2:
        raise ValueError(f"Expected 2D array (Ny,Nx), got {u.shape}")
    Ny, Nx = u.shape
    if Kx >= Nx // 2:
        raise ValueError(f"Kx must be < Nx/2. Got Kx={Kx}, Nx={Nx}")
    if Ky >= Ny // 2:
        raise ValueError(f"Ky must be < Ny/2. Got Ky={Ky}, Ny={Ny}")

    # Complex spectrum (un-normalized)
    U = np.fft.rfft2(u)  # shape (Ny, Nx//2+1)

    fmt = f"{{:.{digits}g}}"

    # Constant term
    a00 = float(np.real(U[0, 0]) / (Nx * Ny))
    terms = [fmt.format(a00)]

    # Loop over ky (signed) and kx (>=0 from rfft2)
    for j in range(Ny):
        ky = ky_signed(j, Ny)
        if abs(ky) > Ky:
            continue

        for kx in range(0, Kx + 1):
            if kx == 0 and ky == 0:
                continue

            # Convert complex exp coefficient to real cos/sin coefficients
            # U[j,kx] corresponds to exp( i*2π(kx*x/Lx + ky*y/Ly) )
            C = U[j, kx] / (Nx * Ny)
            A = 2.0 * float(np.real(C))   # cos coefficient
            B = -2.0 * float(np.imag(C))  # sin coefficient

            if abs(A) <= drop_tol and abs(B) <= drop_tol:
                continue

            phase = f"2*np.pi*({kx}*{varx}/{fmt.format(Lx)} + ({ky})*{vary}/{fmt.format(Ly)})"

            if abs(A) > drop_tol:
                terms.append(f"({fmt.format(A)})*np.cos({phase})")
            if abs(B) > drop_tol:
                terms.append(f"({fmt.format(B)})*np.sin({phase})")

    expr = " + ".join(terms)
    return expr


def main():
    print("Loading:", IN_NPY)
    nu = np.load(IN_NPY)

    if nu.ndim != 2 or nu.shape[0] != nu.shape[1]:
        raise ValueError(f"Expected nu to be square (N,N). Got {nu.shape}")

    Ny, Nx = nu.shape
    print(f"Loaded nu shape: {nu.shape} (Ny,Nx)")
    print(f"Building explicit 2D Fourier expression with Kx={KX}, Ky={KY} on [0,1)x[0,1)")

    expr = fit_fourier_expression_2d(
        nu,
        Kx=KX, Ky=KY,
        Lx=Lx, Ly=Ly,
        varx=VARX, vary=VARY,
        digits=DIGITS,
        drop_tol=DROP_TOL
    )

    print("\n===== nu(x,y) explicit expression =====\n")
    print(expr)

    # Save TXT
    with open(OUT_TXT, "w") as f:
        f.write(expr + "\n")
    print("\nSaved expression to:", OUT_TXT)

    # Save JSON
    payload = {
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "basis": "2D_truncated_fourier",
        "Kx": int(KX),
        "Ky": int(KY),
        "Lx": float(Lx),
        "Ly": float(Ly),
        "space_variables": [VARX, VARY],
        "expression": expr
    }
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print("Saved expression JSON to:", OUT_JSON)


if __name__ == "__main__":
    main()
