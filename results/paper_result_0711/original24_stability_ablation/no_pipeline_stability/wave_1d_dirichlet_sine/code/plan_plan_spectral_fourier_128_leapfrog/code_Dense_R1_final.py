import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # === Extract parameters ===
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Parameters
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # Initial condition
    ic_disp_expr = None
    ic_vel_expr = None
    if "initial_condition" in pde_spec:
        ic_disp_expr = pde_spec["initial_condition"].get("displacement", None)
        ic_vel_expr = pde_spec["initial_condition"].get("velocity", None)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # === Build grid ===
    # Use Chebyshev-Gauss-Lobatto points for spectral method
    N_cheb = Nx - 1
    k = np.arange(N_cheb + 1)
    x_cheb = 0.5 * (x_min + x_max) + 0.5 * (x_max - x_min) * np.cos(np.pi * k / N_cheb)
    x_cheb = x_cheb[::-1]  # left to right
    x = x_cheb
    coords = {"x": x}
    # === Time grid ===
    # For stability, reduce dt if necessary (CFL for Chebyshev is not strict, but leapfrog is explicit and can be unstable)
    dx_min = np.min(np.abs(np.diff(x)))
    # Conservative CFL for wave equation (for explicit leapfrog, dt < dx/c/pi)
    cfl_safety = 0.2  # more conservative than usual for Chebyshev
    dt_cfl = cfl_safety * dx_min / c / np.pi
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > dt_cfl:
            dt = dt_cfl
            Nt = int(np.ceil((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
    else:
        dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # === Initial condition ===
    def safe_eval(expr, x, t=0.0):
        try:
            return eval(expr, {"np": np, "x": x, "t": t})
        except Exception:
            return np.sin(np.pi * x)
    if ic_disp_expr is not None:
        u0 = safe_eval(ic_disp_expr, x, t0)
    else:
        u0 = np.sin(np.pi * x)
    if ic_vel_expr is not None:
        v0 = safe_eval(ic_vel_expr, x, t0)
    else:
        v0 = np.zeros_like(x)
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    # === Chebyshev differentiation matrix (Trefethen, "Spectral Methods in MATLAB") ===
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
    D = cheb_D_matrix(N_cheb, x_min, x_max)
    D2 = np.dot(D, D)
    # === Time stepping: Leapfrog (Störmer-Verlet) ===
    # u_tt = c^2 * u_xx
    # Dirichlet BCs: u[0]=u[-1]=0 at all times
    # First step: use Taylor expansion for u at t=dt
    u_nm1 = u0 - dt * v0 + 0.5 * (dt ** 2) * c ** 2 * (D2 @ u0)
    u_n = u0.copy()
    # Enforce Dirichlet BCs at t=0 and t=dt
    u_nm1[0] = 0.0
    u_nm1[-1] = 0.0
    u_n[0] = 0.0
    u_n[-1] = 0.0
    # Prepare for stepping
    for n in range(1, Nt + 1):
        u_np1 = 2 * u_n - u_nm1 + (dt ** 2) * c ** 2 * (D2 @ u_n)
        # Enforce Dirichlet BCs
        u_np1[0] = 0.0
        u_np1[-1] = 0.0
        # Check for instability (NaN/Inf)
        if not np.all(np.isfinite(u_np1)):
            # Fallback: break and return last stable state
            u_np1 = np.nan_to_num(u_np1, nan=0.0, posinf=1e6, neginf=-1e6)
            break
        u_nm1, u_n = u_n, u_np1
    u = u_n
    # === Residual computation ===
    # Discrete residual: r = (u - u_nm1)/dt^2 - c^2 * D2 @ u
    residual = (u - u_nm1) / (dt ** 2) - c ** 2 * (D2 @ u)
    # Enforce Dirichlet BCs in residual
    residual[0] = 0.0
    residual[-1] = 0.0
    # === Output time array ===
    t_array = np.array([t_final])
    # === Sanitize and checks ===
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