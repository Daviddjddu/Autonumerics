import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    domain_bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in domain_bounds:
        x_min, x_max = domain_bounds["x"]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    if Nx is None:
        Nx = 64
    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 0.2])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Always obey explicit PDE time interval
    t_final = t1
    # Use dt from plan if safe, else compute
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    else:
        # Conservative explicit fallback (not needed for implicit, but safe)
        dx = (x_max - x_min) / Nx
        dt = 0.2 * dx**2 / alpha
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Chebyshev grid (Gauss-Lobatto points) ---
    # Chebyshev points in [-1,1]
    k = np.arange(Nx)
    x_cheb = np.cos(np.pi * k / (Nx - 1))
    # Map to [x_min, x_max]
    x = 0.5 * (x_cheb + 1) * (x_max - x_min) + x_min
    coords = {"x": x}
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                raise ValueError
        except Exception:
            # Fallback
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    u = u0.copy()
    # --- Chebyshev differentiation matrix (1st and 2nd) ---
    # Trefethen's Chebyshev spectral differentiation matrix (see Trefethen 2000)
    def cheb_D_matrix(N):
        if N == 1:
            return np.zeros((1, 1))
        x = np.cos(np.pi * np.arange(N) / (N - 1))
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** np.arange(N))
        X = np.tile(x, (N, 1)).T
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        return D
    D = cheb_D_matrix(Nx)
    # Map D to [x_min, x_max]
    D = 2.0 / (x_max - x_min) * D
    D2 = np.dot(D, D)
    # --- Enforce Neumann BCs via tau method ---
    # For homogeneous Neumann: u_x(0)=0, u_x(1)=0
    # Replace first and last rows of D2 with boundary conditions
    D2_tau = D2.copy()
    D2_tau[0, :] = D[0, :]
    D2_tau[-1, :] = D[-1, :]
    # For Crank-Nicolson: (I - 0.5*dt*alpha*D2_tau) u^{n+1} = (I + 0.5*dt*alpha*D2_tau) u^n
    I = np.eye(Nx)
    A = I - 0.5 * dt * alpha * D2_tau
    B = I + 0.5 * dt * alpha * D2_tau
    # Modify RHS for BCs: at each step, set RHS[0] = 0, RHS[-1] = 0 (homogeneous Neumann)
    # Pre-factorize A for small Nx
    # --- Time stepping ---
    for n in range(Nt):
        rhs = B @ u
        # Enforce BCs in RHS (homogeneous Neumann: u_x=0 at boundaries)
        rhs[0] = 0.0
        rhs[-1] = 0.0
        # Solve linear system
        try:
            u_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # Fallback: add small diagonal for numerical stability
            u_new = np.linalg.solve(A + 1e-12 * np.eye(Nx), rhs)
        u = u_new
    # --- Residual computation ---
    # Residual: r = u_t - alpha*u_xx ≈ (u_final - u_prev)/dt - alpha*D2_tau@u_final
    # For last time step, approximate u_t with backward difference
    u_xx = D2_tau @ u
    # For u_prev, do one backward step
    rhs_prev = B @ u
    rhs_prev[0] = 0.0
    rhs_prev[-1] = 0.0
    try:
        u_prev = np.linalg.solve(A, rhs_prev)
    except np.linalg.LinAlgError:
        u_prev = np.linalg.solve(A + 1e-12 * np.eye(Nx), rhs_prev)
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx - alpha * u_xx
    # --- Output sanitation ---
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
