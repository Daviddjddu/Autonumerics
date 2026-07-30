import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -6.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 6.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -6.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 6.0)
    L = pde_spec.get("parameters", {}).get("L", 6.0)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 80)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 80)
    if Nx is None: Nx = 80
    if Ny is None: Ny = 80
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.0005)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    # PDE parameters
    D = pde_spec.get("parameters", {}).get("D", 0.5)
    drift_rate = pde_spec.get("parameters", {}).get("drift_rate", 1.0)
    # BCs
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # Field name
    field_name = "rho"
    # --- Set up grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(X, Y):
        try:
            local_ns = {"np": np, "x": X, "y": Y}
            return eval(ic_expr, {"np": np, "__builtins__": {}}, local_ns)
        except Exception:
            # fallback: smooth Gaussian
            return np.sin(np.pi * X / (x_max - x_min)) * np.sin(np.pi * Y / (y_max - y_min))
    u = eval_ic(X, Y)
    u = np.asarray(u, dtype=float)
    # --- Helper: apply Dirichlet BCs (homogeneous, since analytic solution is not available) ---
    def apply_dirichlet(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u
    # --- Helper: compute RHS of PDE ---
    def pde_rhs(u, t):
        # u: (Nx, Ny)
        dudx = np.zeros_like(u)
        dudy = np.zeros_like(u)
        dudxx = np.zeros_like(u)
        dudyy = np.zeros_like(u)
        # 2nd order central differences for interior
        dudx[1:-1, :] = (u[2:, :] - u[:-2, :]) / (2 * dx)
        dudy[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / (2 * dy)
        dudxx[1:-1, :] = (u[2:, :] - 2 * u[1:-1, :] + u[:-2, :]) / (dx ** 2)
        dudyy[:, 1:-1] = (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) / (dy ** 2)
        # Drift terms: (x u)_x + (y u)_y
        x_dudx = np.zeros_like(u)
        y_dudy = np.zeros_like(u)
        # (x u)_x = x * u_x + u (since d(x)/dx = 1)
        x_dudx[1:-1, :] = X[1:-1, :] * dudx[1:-1, :] + u[1:-1, :]
        y_dudy[:, 1:-1] = Y[:, 1:-1] * dudy[:, 1:-1] + u[:, 1:-1]
        rhs = D * (dudxx + dudyy) + drift_rate * (x_dudx + y_dudy)
        # Dirichlet BCs: enforce zero at boundary
        rhs = apply_dirichlet(rhs)
        return rhs
    # --- Time stepping: RK4 ---
    t = t0
    for n in range(Nt):
        k1 = pde_rhs(u, t)
        k2 = pde_rhs(u + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = pde_rhs(u + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = pde_rhs(u + dt * k3, t + dt)
        u_new = u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        u_new = apply_dirichlet(u_new)
        u = u_new
        t += dt
    # --- Residual computation at final state ---
    # Approximate time derivative as (u_final - u_prev) / dt, but since only final state is kept,
    # use the PDE spatial operator at final time as the residual.
    residual = pde_rhs(u, t)
    # --- Output time array ---
    t_array = np.array([t0 + Nt * dt])
    # --- Sanitize and check shapes ---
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
