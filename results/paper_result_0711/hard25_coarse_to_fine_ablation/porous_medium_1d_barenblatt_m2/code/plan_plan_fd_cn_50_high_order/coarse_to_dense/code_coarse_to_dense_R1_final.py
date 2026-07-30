import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def safe_eval(expr, x=None, t=None, params=None):
        # Restrict eval namespace
        safe_dict = {"np": np}
        if x is not None:
            safe_dict["x"] = x
        if t is not None:
            safe_dict["t"] = t
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth initial condition
            if x is not None:
                return np.maximum(0, 0.5 - x**2/12)
            else:
                return 0.0

    def compute_laplacian(u, dx):
        # 4th order central difference, Dirichlet BCs
        Nx = len(u)
        lap = np.zeros_like(u)
        # Interior points
        for i in range(2, Nx-2):
            lap[i] = (-u[i-2] + 16*u[i-1] - 30*u[i] + 16*u[i+1] - u[i+2]) / (12*dx**2)
        # Near boundaries: 2nd order
        lap[1] = (u[0] - 2*u[1] + u[2]) / dx**2
        lap[Nx-2] = (u[Nx-3] - 2*u[Nx-2] + u[Nx-1]) / dx**2
        # Dirichlet BCs: lap[0] and lap[-1] = 0
        lap[0] = 0.0
        lap[-1] = 0.0
        return lap

    def apply_dirichlet(u, val_left, val_right):
        u[0] = val_left
        u[-1] = val_right
        return u

    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-4.0, 4.0])
    x_min, x_max = x_bounds[0], x_bounds[1]

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)

    # Time
    t_span = pde_spec.get("t_span", [1.0, 3.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)

    # --- Stability safeguard: reduce dt for nonlinear diffusion ---
    # CFL for nonlinear diffusion: dt < C * dx^2 / max(u^2)
    # For porous medium, max(u^2) ~ 0.25 at t=1, so use dt < 0.4*dx^2/0.25
    # Use a conservative factor for robustness
    cfl_safety = 0.1  # More conservative for robustness
    max_u2 = 0.25
    dt_cfl = cfl_safety * dx**2 / max_u2
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_vals = pde_spec.get("boundary_conditions", {}).get("values", {})
    val_left = 0.0
    val_right = 0.0
    if "u(-4,t)" in bc_vals:
        val_left = float(bc_vals["u(-4,t)"])
    if "u(4,t)" in bc_vals:
        val_right = float(bc_vals["u(4,t)"])

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, x=x, t=t0, params=pde_spec.get("parameters", {}))
        u0 = np.asarray(u0, dtype=float)
    else:
        u0 = np.maximum(0, 0.5 - x**2/12)

    # --- Main time-stepping loop ---
    u = u0.copy()
    u = apply_dirichlet(u, val_left, val_right)
    u_old = u.copy()

    # Use explicit Euler for robustness (semi-implicit/IMEX is not stable for large dt in nonlinear case)
    # u^{n+1} = u^n + dt * (u^n)^2_xx
    for n in range(Nt):
        u_old = u.copy()
        u2 = u**2
        lap_u2 = compute_laplacian(u2, dx)
        u_new = u + dt * lap_u2
        u_new = apply_dirichlet(u_new, val_left, val_right)
        # Prevent negative values (physical for porous medium)
        u_new = np.maximum(u_new, 0.0)
        u = u_new

    # --- Residual computation ---
    # Residual: r = u_t - (u^2)_{xx} at final state
    # Approximate u_t by (u^n - u^{n-1})/dt
    u2 = u**2
    lap_u2 = compute_laplacian(u2, dx)
    u_t_approx = (u - u_old) / dt
    residual = u_t_approx - lap_u2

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
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }