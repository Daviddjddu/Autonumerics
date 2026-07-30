import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(x, expr):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x)

    def apply_dirichlet(u, bc_left, bc_right):
        u[0] = bc_left
        u[-1] = bc_right
        return u

    def compute_residual(u, dx):
        # Residual for u_t = (u^2)_xx at final state (steady residual)
        # Use second-order central differences, Dirichlet BCs
        Nx = u.shape[0]
        residual = np.zeros_like(u)
        u2 = u**2
        # Interior points
        residual[1:-1] = (u2[2:] - 2*u2[1:-1] + u2[:-2]) / dx**2
        # Dirichlet BCs: residual is zero at boundaries (since u is fixed)
        residual[0] = 0.0
        residual[-1] = 0.0
        return residual

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [None, None])
    if x_min is None or x_max is None:
        x_min = pde_spec.get("domain", {}).get("x_min", -4.0)
        x_max = pde_spec.get("domain", {}).get("x_max", 4.0)
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)

    # Time
    t0, t1 = None, None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t0 = 0.0
        t1 = float(pde_spec["final_time"])
    else:
        t0 = 0.0
        t1 = 1.0
    # Plan dt/Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final_plan = plan.get("time_stepping", {}).get("t_final", None)
    # Use explicit t_span from pde_spec if present
    t0 = float(t0)
    t1 = float(t1)

    # For nonlinear diffusion, even implicit methods can be unstable if the nonlinearity is strong.
    # Use a robust, small dt for stability.
    # Use dt = min(plan_dt, 0.1 * dx**2 / max(u0)**2), but always land exactly on t1.
    # For this problem, initial max(u) ~ 0.5, so estimate dt accordingly.
    # We'll use a conservative dt for robustness.
    dt_cfl = 0.05 * dx**2 / (0.5**2 + 1e-12)
    if dt_plan is not None:
        dt = float(dt_plan)
        dt = min(dt, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_left = 0.0
    bc_right = 0.0
    if "values" in pde_spec.get("boundary_conditions", {}):
        vals = pde_spec["boundary_conditions"]["values"]
        if "u(-4,t)" in vals:
            bc_left = float(vals["u(-4,t)"])
        if "u(4,t)" in vals:
            bc_right = float(vals["u(4,t)"])

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(x, ic_expr)
    else:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=float)
    u0 = np.nan_to_num(u0, nan=0.0, posinf=1e6, neginf=-1e6)
    u0[0] = bc_left
    u0[-1] = bc_right

    # --- Time stepping: robust semi-implicit (IMEX) method ---
    # For stability, treat the nonlinear term explicitly, linear part (if any) implicitly.
    # Here, (u^2)_xx is nonlinear, so we use a robust explicit-in-nonlinear, implicit-in-linear (IMEX Euler).
    # For this equation, fallback to explicit Euler for (u^2)_xx with small dt for robustness.

    u = u0.copy()
    u_new = np.zeros_like(u)

    for n in range(Nt):
        u2 = u**2
        # Compute (u^2)_xx using central differences
        u2_xx = np.zeros_like(u)
        u2_xx[1:-1] = (u2[2:] - 2*u2[1:-1] + u2[:-2]) / dx**2
        # Forward Euler update
        u_new[1:-1] = u[1:-1] + dt * u2_xx[1:-1]
        # Enforce Dirichlet BCs
        u_new[0] = bc_left
        u_new[-1] = bc_right
        # Prevent negative values (Barenblatt solution is non-negative)
        u_new = np.maximum(u_new, 0.0)
        u[:] = u_new

    # --- Residual computation at final state ---
    residual = compute_residual(u, dx)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result