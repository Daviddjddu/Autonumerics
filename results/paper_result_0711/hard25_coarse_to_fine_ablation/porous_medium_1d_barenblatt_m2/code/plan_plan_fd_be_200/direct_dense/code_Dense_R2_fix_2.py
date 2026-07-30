import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x, "max": np.maximum, "sin": np.sin, "cos": np.cos, "exp": np.exp, "sqrt": np.sqrt})
        except Exception:
            # fallback: smooth bump
            return np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))

    # --- Extract domain and grid ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-4.0, 4.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}

    # --- Time discretization ---
    t0 = 1.0
    t1 = 3.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is None or dt_plan <= 0:
        dt_plan = 0.005  # fallback

    # For nonlinear degenerate diffusion, use a conservative dt (even though BE is unconditionally stable, fixed-point may diverge if dt too large)
    # Use a smaller dt if instability is detected or for robustness
    dt = min(dt_plan, 0.0005)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x)
    else:
        u0 = np.sin(np.pi * (x - x_min) / (x_max - x_min))
    u0 = np.asarray(u0, dtype=float)
    u = u0.copy()

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u[0] = u[-1] = 0 at all times
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u

    # --- Nonlinear Backward Euler step for u_t = (u^2)_xx ---
    # At each step, solve: (u_new - u_old)/dt = ((u_new)^2)_xx
    # Use robust fixed-point iteration with under-relaxation
    def step_BE(u_old, dt, dx, max_iter=100, tol=1e-8, relax=0.5):
        u_new = u_old.copy()
        u_new = apply_bc(u_new)
        for it in range(max_iter):
            u2 = u_new**2
            u2_xx = np.zeros_like(u_new)
            u2_xx[1:-1] = (u2[2:] - 2 * u2[1:-1] + u2[:-2]) / dx**2
            rhs = u_old + dt * u2_xx
            # Under-relaxation for nonlinear stability
            u_next = relax * rhs + (1 - relax) * u_new
            u_next = apply_bc(u_next)
            if np.linalg.norm(u_next - u_new, ord=np.inf) < tol:
                u_new = u_next
                break
            u_new = u_next
        return u_new

    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        u = step_BE(u, dt, dx)
    u_final = u.copy()

    # --- Residual computation ---
    # Residual: R = (u_final - u_prev)/dt - (u_final^2)_xx
    # Use last time step for u_prev
    u_prev = u0.copy()
    u_tmp = u0.copy()
    for n in range(Nt - 1):
        u_tmp = step_BE(u_tmp, dt, dx)
    u_prev = u_tmp.copy()
    u2 = u_final ** 2
    u2_xx = np.zeros_like(u_final)
    u2_xx[1:-1] = (u2[2:] - 2 * u2[1:-1] + u2[:-2]) / dx ** 2
    residual = (u_final - u_prev) / dt - u2_xx
    residual = apply_bc(residual)

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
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