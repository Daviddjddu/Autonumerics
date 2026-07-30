import numpy as np

def fit_fourier_expression(u0, L=1.0, K=64, var="x", digits=10, drop_tol=0.0):
    """
    Build a truncated real Fourier-series expression for periodic u0 on [0, L).
    Assumes u0 sampled on uniform periodic grid x_n = n*L/N (endpoint=False).
    """
    u0 = np.asarray(u0, dtype=float)
    if u0.ndim != 1:
        raise ValueError(f"Expected u0 to be 1D (N,), got shape {u0.shape}")
    N = u0.size
    if K >= N // 2:
        raise ValueError(f"K must be < N/2. Got K={K}, N={N}.")

    U = np.fft.rfft(u0)  # complex spectrum length N//2+1
    a0 = float(np.real(U[0]) / N)
    a = 2.0 * np.real(U[1:K+1]) / N
    b = -2.0 * np.imag(U[1:K+1]) / N

    fmt = f"{{:.{digits}g}}"
    terms = [fmt.format(a0)]
    for k in range(1, K + 1):
        ak = float(a[k-1])
        bk = float(b[k-1])
        if abs(ak) > drop_tol:
            terms.append(f"({fmt.format(ak)})*np.cos(2*np.pi*{k}*{var}/{fmt.format(L)})")
        if abs(bk) > drop_tol:
            terms.append(f"({fmt.format(bk)})*np.sin(2*np.pi*{k}*{var}/{fmt.format(L)})")

    expr = " + ".join(terms)
    coeffs = {"L": L, "a0": a0, "a": a, "b": b}
    return expr, coeffs

def eval_fourier(x, coeffs):
    x = np.asarray(x, dtype=float)
    L = coeffs["L"]
    a0 = coeffs["a0"]
    a = np.asarray(coeffs["a"])
    b = np.asarray(coeffs["b"])
    K = a.size

    u = np.full_like(x, a0, dtype=float)
    for k in range(1, K + 1):
        w = 2.0 * np.pi * k * x / L
        u += a[k-1] * np.cos(w) + b[k-1] * np.sin(w)
    return u

if __name__ == "__main__":
    path = "u_batch0_time0_Darcy.npy"
    u0 = np.load(path)

    print("Loaded u0 shape:", u0.shape)
    if u0.ndim != 1 or u0.size != 128:
        raise ValueError("Expected the .npy to contain a 1D array of length 128.")

    # Fit Fourier expression (choose K smaller for shorter expression)
    expr, coeffs = fit_fourier_expression(
        u0,
        L=1.0,
        K=8,        # try 32, 64, 128 depending on how complex u0 is
        var="x",
        digits=10,
        drop_tol=0.0 # you can set e.g. 1e-12 to prune tiny coefficients
    )

    print("\n===== u0(x) expression =====")
    print(expr)

    # Quick sanity check: relative L2 fit error on the original grid
    N = u0.size
    x = np.arange(N) / N  # endpoint=False grid on [0,1)
    u_fit = eval_fourier(x, coeffs)
    rel_l2 = np.linalg.norm(u_fit - u0) / (np.linalg.norm(u0) + 1e-12)
    print("\nRelative L2 fit error on original grid:", rel_l2)

    # Optional: save expression for your pipeline
    with open("u0_expression.txt", "w") as f:
        f.write(expr + "\n")
    print("\nSaved expression to u0_expression.txt")
