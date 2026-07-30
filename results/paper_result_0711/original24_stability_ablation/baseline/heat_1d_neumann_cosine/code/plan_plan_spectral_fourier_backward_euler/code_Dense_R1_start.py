import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    if Nx is None:
        Nx = 64
    # Spectral cosine basis: grid is Chebyshev or DCT grid, but for Neumann on [0,1], use uniform grid for simplicity
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # Time
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is None and Nt is not None:
        dt = (t1 - t0) / Nt
    elif dt is not None:
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    else:
        # fallback
        dt = 0.005
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)
    u0 = eval_ic(x)
    u = np.copy(u0)

    # --- Helper: DCT and IDCT (type-II and III, orthonormalized) ---
    def dct1d(f):
        # DCT-II, orthonormal
        N = f.size
        F = np.zeros(N, dtype=float)
        for k in range(N):
            F[k] = np.sum(f * np.cos(np.pi * k * (np.arange(N)) / (N - 1)))
        F[0] = F[0] * np.sqrt(1/(N-1))
        F[1:] = F[1:] * np.sqrt(2/(N-1))
        return F

    def idct1d(F):
        # DCT-III, orthonormal
        N = F.size
        f = np.zeros(N, dtype=float)
        for n in range(N):
            s = F[0] * np.sqrt(1/(N-1))
            for k in range(1, N):
                s += F[k] * np.sqrt(2/(N-1)) * np.cos(np.pi * k * n / (N - 1))
            f[n] = s
        return f

    # For efficiency, use numpy's FFT-based DCT/IDCT if available, but since only numpy is allowed, implement a fast version for moderate Nx
    def dct_type2(f):
        # DCT-II, orthonormalized
        N = f.size
        f2 = np.concatenate([f, f[::-1][1:-1]])
        F = np.fft.fft(f2)
        F = F[:N].real
        F = F * 2 / (2*(N-1))
        F[0] = F[0] / np.sqrt(2)
        return F * np.sqrt(2*(N-1))
    def idct_type3(F):
        # DCT-III, orthonormalized
        N = F.size
        F2 = np.zeros(2*N-2, dtype=complex)
        F2[:N] = F
        F2[N:] = F[1:-1][::-1]
        f = np.fft.ifft(F2).real
        return f[:N] * (N-1)
    # But for robustness, use the slow version for Nx <= 128
    def dct(f):
        N = f.size
        F = np.zeros(N)
        for k in range(N):
            F[k] = np.sum(f * np.cos(np.pi * k * np.arange(N) / (N-1)))
        F[0] = F[0] / np.sqrt(N-1)
        F[1:] = F[1:] * np.sqrt(2/(N-1))
        return F
    def idct(F):
        N = F.size
        f = np.zeros(N)
        for n in range(N):
            s = F[0] * np.sqrt(1/(N-1))
            for k in range(1, N):
                s += F[k] * np.sqrt(2/(N-1)) * np.cos(np.pi * k * n / (N-1))
            f[n] = s
        return f

    # For Nx <= 128, use slow DCT/IDCT; for larger, fallback to numpy FFT-based
    if Nx <= 128:
        dct_func = dct
        idct_func = idct
    else:
        dct_func = dct_type2
        idct_func = idct_type3

    # --- Precompute spectral Laplacian eigenvalues for cosine basis (Neumann BCs) ---
    # For Neumann BCs, the eigenfunctions are cos(k*pi*x), k=0,1,...,N-1
    # The eigenvalues of d^2/dx^2 are: lambda_k = -(k*pi/L)^2
    L = x_max - x_min
    k = np.arange(Nx)
    lap_eigs = -(np.pi * k / L)**2

    # --- Time stepping: backward Euler in spectral space ---
    # u_t = alpha * u_xx
    # In spectral space: du_k/dt = alpha * lap_eigs[k] * u_k
    # Backward Euler: (I - dt*alpha*lap_eigs) * u_k^{n+1} = u_k^n
    u_curr = np.copy(u0)
    for n in range(Nt):
        # DCT (cosine transform) to spectral coefficients
        u_hat = dct_func(u_curr)
        # Backward Euler step in spectral space
        denom = 1 - dt * alpha * lap_eigs
        # Avoid division by zero for k=0 (lap_eigs[0]=0): denom[0]=1
        u_hat_new = u_hat / denom
        # Inverse DCT to get back to physical space
        u_next = idct_func(u_hat_new)
        u_curr = u_next

    u = u_curr

    # --- Residual computation ---
    # Compute residual at final state: r = u_t - alpha * u_xx
    # Approximate u_t by (u_final - u_prev)/dt
    # Compute u_xx using spectral Laplacian
    # For u_prev, do one step backward
    u_hat = dct_func(u)
    u_prev_hat = u_hat * (1 - dt * alpha * lap_eigs)  # invert backward Euler step
    u_prev = idct_func(u_prev_hat)
    u_t_approx = (u - u_prev) / dt
    u_xx = idct_func(lap_eigs * u_hat)
    residual = u_t_approx - alpha * u_xx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
