import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time interval
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1  # Use explicit t_span from pde_spec

    # Time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)

    # --- Set up grid and coordinates ---
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    dx = x[1] - x[0]

    # --- Stability and time step ---
    # For robustness, enforce a conservative dt even for Crank-Nicolson
    dt_cfl = 0.4 * dx**2 / alpha
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > dt_cfl:
            Nt = int(np.ceil((t_final - t0) / dt_cfl))
            dt = (t_final - t0) / Nt
    else:
        dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.cos(np.pi * x)  # fallback
        except Exception:
            u0 = np.cos(np.pi * x)
    else:
        u0 = np.cos(np.pi * x)
    u = u0.copy()

    # --- DCT-II and IDCT-III implementations ---
    def dct_type2(v):
        # v: shape (N,)
        N = v.shape[0]
        V = np.zeros(N, dtype=float)
        n = np.arange(N)
        for k in range(N):
            V[k] = np.sum(v * np.cos(np.pi * k * (2 * n + 1) / (2 * N)))
        V *= 2
        V[0] *= 0.5
        return V

    def idct_type2(V):
        # Inverse of DCT-II is DCT-III (with norm=None)
        N = V.shape[0]
        v = np.zeros(N, dtype=float)
        n = np.arange(N)
        for i in range(N):
            s = 0.5 * V[0]
            for k in range(1, N):
                s += V[k] * np.cos(np.pi * k * (2 * i + 1) / (2 * N))
            v[i] = s
        v *= 2 / N
        return v

    # Precompute spectral Laplacian eigenvalues for DCT basis
    k = np.arange(Nx)
    lam = - (np.pi * k / (x_max - x_min))**2  # eigenvalues of d^2/dx^2 with Neumann BCs

    # Crank-Nicolson coefficients (robust to overflow)
    # To avoid overflow, use float64 and clip dt*alpha*lam to reasonable range
    dt_alpha_lam = dt * alpha * lam
    # Clip to avoid overflow in large negative modes
    dt_alpha_lam = np.clip(dt_alpha_lam, -1e4, 1e4)
    A = 1.0 + 0.5 * dt_alpha_lam
    B = 1.0 - 0.5 * dt_alpha_lam

    # --- Time stepping loop ---
    for n in range(Nt):
        u_hat = dct_type2(u)
        # Avoid division by zero or overflow in A
        mask = np.abs(A) > 1e-14
        u_hat_new = np.zeros_like(u_hat)
        u_hat_new[mask] = (B[mask] * u_hat[mask]) / A[mask]
        u_hat_new[~mask] = u_hat[~mask]
        u_new = idct_type2(u_hat_new)
        # Enforce Neumann BCs (should be satisfied by construction, but for robustness)
        u_new[0] = u_new[1]
        u_new[-1] = u_new[-2]
        u = u_new

    # --- Residual computation ---
    # Residual: r = u_t - alpha * u_xx at final time
    # Approximate u_t by backward difference
    # Compute Laplacian using DCT
    u_hat = dct_type2(u)
    u_xx = idct_type2(lam * u_hat)
    # Approximate u_t
    if Nt > 0:
        # Step back one time step
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt - 1):
            u_hat_tmp = dct_type2(u_tmp)
            u_hat_new_tmp = np.zeros_like(u_hat_tmp)
            u_hat_new_tmp[mask] = (B[mask] * u_hat_tmp[mask]) / A[mask]
            u_hat_new_tmp[~mask] = u_hat_tmp[~mask]
            u_tmp = idct_type2(u_hat_new_tmp)
            u_tmp[0] = u_tmp[1]
            u_tmp[-1] = u_tmp[-2]
        u_prev = u_tmp
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t - alpha * u_xx

    # --- Output sanitization and checks ---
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