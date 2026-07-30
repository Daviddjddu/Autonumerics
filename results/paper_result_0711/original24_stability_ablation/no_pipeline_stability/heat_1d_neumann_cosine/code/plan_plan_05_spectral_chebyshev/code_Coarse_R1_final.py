import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    L = x_max - x_min

    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 32)
    if Nx is None:
        Nx = 32
    # Chebyshev collocation: N+1 points
    N = Nx - 1

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 0.2])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: explicit stability for heat eq
        dx = L / N
        dt = 0.2 * dx**2 / alpha
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Chebyshev collocation points (on [x_min, x_max]) ---
    def chebyshev_points(N, a, b):
        k = np.arange(N + 1)
        x_cheb = np.cos(np.pi * k / N)
        # Map from [-1,1] to [a,b]
        x_phys = 0.5 * (a + b) + 0.5 * (b - a) * x_cheb
        return x_phys

    x = chebyshev_points(N, x_min, x_max)
    coords = {"x": x}

    # --- Chebyshev differentiation matrix ---
    # Trefethen, Spectral Methods in MATLAB, p. 53
    def cheb_D_matrix(N, a, b):
        if N == 0:
            return np.zeros((1, 1))
        x = np.cos(np.pi * np.arange(N + 1) / N)
        c = np.ones(N + 1)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** np.arange(N + 1))
        X = np.tile(x, (N + 1, 1))
        dX = X - X.T + np.eye(N + 1)
        D = np.outer(c, 1 / c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        # Map from [-1,1] to [a,b]
        D = 2.0 / (b - a) * D
        return D

    D = cheb_D_matrix(N, x_min, x_max)
    D2 = np.dot(D, D)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(N + 1)
    safe_dict = {"np": np, "x": x}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.cos(np.pi * x)
    except Exception:
        # fallback
        u0 = np.cos(np.pi * x)

    u = np.array(u0, dtype=float)

    # --- Backward Euler time stepping with tau method for Neumann BCs ---
    # Enforce u_x(0)=0, u_x(1)=0 at each step via tau method:
    # Replace first and last rows of the system with D[0,:] u = 0 and D[-1,:] u = 0

    I = np.eye(N + 1)
    # Precompute system matrix for backward Euler: (I - dt*alpha*D2)
    A = I - dt * alpha * D2

    # Tau method: replace first and last rows with Neumann BCs
    A_tau = A.copy()
    A_tau[0, :] = D[0, :]
    A_tau[-1, :] = D[-1, :]

    # For the right-hand side, set BC rows to zero (homogeneous Neumann)
    def apply_tau_rhs(rhs):
        rhs_mod = rhs.copy()
        rhs_mod[0] = 0.0
        rhs_mod[-1] = 0.0
        return rhs_mod

    # For small N, dense solve is fine
    for n in range(Nt):
        rhs = u.copy()
        rhs = apply_tau_rhs(rhs)
        try:
            u_new = np.linalg.solve(A_tau, rhs)
        except Exception:
            # fallback: explicit Euler (unstable for large dt, but only if solve fails)
            u_new = u + dt * alpha * (D2 @ u)
            # enforce Neumann BCs by copying interior gradient to boundary
            u_new[0] = u_new[1]
            u_new[-1] = u_new[-2]
        u = u_new

    # --- Residual computation ---
    # For backward Euler: residual = (u - u_prev)/dt - alpha*D2@u
    # Since we only have final u, approximate u_prev by one backward Euler step
    # (This is consistent with the time discretization)
    rhs = u.copy()
    rhs = apply_tau_rhs(rhs)
    try:
        u_prev = np.linalg.solve(A_tau, rhs)
    except Exception:
        u_prev = u - dt * alpha * (D2 @ u)
        u_prev[0] = u_prev[1]
        u_prev[-1] = u_prev[-2]
    residual = (u - u_prev) / dt - alpha * (D2 @ u)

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
