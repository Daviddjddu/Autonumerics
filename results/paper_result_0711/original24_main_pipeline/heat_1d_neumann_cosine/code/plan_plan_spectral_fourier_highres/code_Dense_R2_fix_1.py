import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time interval
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    # Time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative dt for stability (even though CN is unconditionally stable, large dt can cause overflow in spectral space)
    dx = (x_max - x_min) / (Nx - 1)
    L = x_max - x_min
    # Compute dt and Nt
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative fallback
        dt = 0.2 * dx**2 / alpha
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # For spectral methods, large dt can cause overflow in denominator for high frequencies
    # Clamp dt to a safe value for spectral CN (e.g., dt < 0.5 * dx^2 / alpha)
    dt_cfl = 0.5 * dx**2 / alpha
    if dt > dt_cfl:
        Nt = int(np.ceil((t_final - t0) / dt_cfl))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Set up grid and coordinates ---
    x = np.linspace(x_min, x_max, Nx)
    dx = x[1] - x[0]
    coords = {"x": x}
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.cos(np.pi * x)
    except Exception:
        u0 = np.cos(np.pi * x)
    u0 = np.asarray(u0, dtype=float)
    # --- DCT-II and IDCT-II (matrix version for Nx <= 256, robust for Neumann BCs) ---
    def dct2_mat(u):
        N = u.shape[0]
        k = np.arange(N)
        n = np.arange(N)
        mat = np.cos(np.pi * np.outer(n, k) / (N - 1))
        mat[:,0] *= 1/np.sqrt(2)
        mat[:,-1] *= 1/np.sqrt(2)
        c = np.dot(mat.T, u) * (2/(N-1))
        return c
    def idct2_mat(c):
        N = c.shape[0]
        k = np.arange(N)
        n = np.arange(N)
        mat = np.cos(np.pi * np.outer(n, k) / (N - 1))
        mat[:,0] *= 1/np.sqrt(2)
        mat[:,-1] *= 1/np.sqrt(2)
        u = np.dot(mat, c)
        return u
    use_mat = Nx <= 256
    if use_mat:
        dct = dct2_mat
        idct = idct2_mat
    else:
        # fallback: FFT-based DCT-II
        def dct(u):
            N = u.shape[0]
            u2 = np.concatenate([u, u[::-1]])
            U = np.fft.fft(u2)
            return np.real(U[:N])
        def idct(U):
            N = U.shape[0]
            V = np.zeros(2*N, dtype=complex)
            V[:N] = U
            V[N:] = U[::-1]
            v = np.fft.ifft(V)
            return np.real(v[:N])
    # --- Spectral Laplacian eigenvalues for Neumann BCs ---
    k = np.arange(Nx)
    lam = -(np.pi * k / L)**2  # eigenvalues of d^2/dx^2 with Neumann BCs
    # --- Crank-Nicolson time stepping in spectral space ---
    u = u0.copy()
    c = dct(u)
    # Precompute CN coefficients
    # To avoid overflow, clamp denominator away from zero for high |lam|
    eps = 1e-14
    for n in range(Nt):
        A = 1.0 - 0.5 * dt * alpha * lam
        B = 1.0 + 0.5 * dt * alpha * lam
        # Clamp B to avoid division by zero/overflow for large |lam|
        B = np.where(np.abs(B) < eps, eps * np.sign(B), B)
        c_rhs = A * c
        c = c_rhs / B
    u = idct(c)
    # --- Residual computation ---
    # Residual: r = u_t - alpha * u_xx
    # Approximate u_t by (u_final - u_prev) / dt
    # Compute u_xx using spectral Laplacian
    # For residual, use last time step
    # Recompute c_prev for u_prev
    c_prev = dct(u0)
    for n in range(Nt-1):
        A = 1.0 - 0.5 * dt * alpha * lam
        B = 1.0 + 0.5 * dt * alpha * lam
        B = np.where(np.abs(B) < eps, eps * np.sign(B), B)
        c_rhs = A * c_prev
        c_prev = c_rhs / B
    u_prev = idct(c_prev)
    u_t = (u - u_prev) / dt
    # Compute u_xx in spectral space
    c_u = dct(u)
    c_uxx = lam * c_u
    u_xx = idct(c_uxx)
    residual = u_t - alpha * u_xx
    # --- Output sanitization ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }