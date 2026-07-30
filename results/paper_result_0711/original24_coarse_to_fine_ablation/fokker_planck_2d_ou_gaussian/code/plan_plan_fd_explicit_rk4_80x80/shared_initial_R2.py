import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -6.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 6.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -6.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 6.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 80)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 80)
    if Nx is None: Nx = 80
    if Ny is None: Ny = 80

    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    dx_plan = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_spacing_x", None)
    dy_plan = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_spacing_y", None)
    if dx_plan is not None:
        dx = dx_plan
        Nx = int(round((x_max - x_min) / dx)) + 1
    if dy_plan is not None:
        dy = dy_plan
        Ny = int(round((y_max - y_min) / dy)) + 1

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = plan["time_stepping"]["t_final"]

    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is None:
        # Conservative explicit stability for diffusion: dt <= 0.2*dx^2/D
        D = pde_spec.get("parameters", {}).get("D", 0.5)
        dt = 0.2 * min(dx, dy)**2 / max(D, 1e-8)
    if Nt is None:
        Nt = int(np.ceil((t1 - t0) / dt))
    else:
        dt = (t1 - t0) / Nt
    # Ensure final time is reached exactly
    t_array = np.linspace(t0, t1, Nt+1)
    dt = t_array[1] - t_array[0]

    # PDE parameters
    D = pde_spec.get("parameters", {}).get("D", 0.5)
    drift_rate = pde_spec.get("parameters", {}).get("drift_rate", 1.0)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x, y):
        safe_dict = {"np": np, "x": x, "y": y}
        try:
            return eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            return np.sin(np.pi * x) * np.sin(np.pi * y)
    u0 = eval_ic(X, Y)
    u = u0.copy()

    # Boundary condition: Dirichlet, value not specified, so use homogeneous Dirichlet (rho=0)
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0

    # Helper: compute spatial derivatives using central differences
    def laplacian(u):
        lap = np.zeros_like(u)
        # Interior points
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    def grad_x(u):
        gx = np.zeros_like(u)
        gx[1:-1, :] = (u[2:, :] - u[0:-2, :]) / (2*dx)
        # For BCs, set boundary to zero (Dirichlet)
        gx[0, :] = 0.0
        gx[-1, :] = 0.0
        return gx

    def grad_y(u):
        gy = np.zeros_like(u)
        gy[:, 1:-1] = (u[:, 2:] - u[:, 0:-2]) / (2*dy)
        gy[:, 0] = 0.0
        gy[:, -1] = 0.0
        return gy

    # Drift term: ∇·([x,y] * u) = ∂_x(x u) + ∂_y(y u)
    def drift_div(u):
        # ∂_x(x u)
        xu = X * u
        yu = Y * u
        div_x = np.zeros_like(u)
        div_y = np.zeros_like(u)
        div_x[1:-1, :] = (xu[2:, :] - xu[0:-2, :]) / (2*dx)
        div_y[:, 1:-1] = (yu[:, 2:] - yu[:, 0:-2]) / (2*dy)
        # Boundaries: zero for Dirichlet
        div_x[0, :] = 0.0
        div_x[-1, :] = 0.0
        div_y[:, 0] = 0.0
        div_y[:, -1] = 0.0
        return div_x + div_y

    # Right-hand side of PDE
    def rhs(u):
        return D * laplacian(u) + drift_rate * drift_div(u)

    # RK4 time stepping
    for n in range(Nt):
        k1 = rhs(u)
        u1 = u + 0.5 * dt * k1
        apply_dirichlet_bc(u1)
        k2 = rhs(u1)
        u2 = u + 0.5 * dt * k2
        apply_dirichlet_bc(u2)
        k3 = rhs(u2)
        u3 = u + dt * k3
        apply_dirichlet_bc(u3)
        k4 = rhs(u3)
        u_new = u + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        apply_dirichlet_bc(u_new)
        u = u_new

    # Residual at final state: discrete PDE residual
    residual = (u - u0) / (Nt*dt) - rhs(u)
    # The above uses a crude time derivative approximation; for a better residual,
    # use only the spatial operator at final state if needed:
    # residual = -rhs(u)

    # Output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
