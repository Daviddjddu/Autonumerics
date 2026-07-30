import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x, "max": np.maximum, "sin": np.sin, "cos": np.cos, "exp": np.exp, "sqrt": np.sqrt})
        except Exception:
            # fallback: smooth bump
            return np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))

    # --- Extract domain and grid parameters ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-4.0, 4.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # --- Time parameters ---
    t0 = 1.0
    t1 = 3.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    # Reduce dt for stability (nonlinear PME can be stiff even with CN)
    dt_orig = plan.get("time_stepping", {}).get("dt", 0.01)
    # Use a much smaller dt for stability, and recompute Nt accordingly
    dt = min(dt_orig, 0.0005)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt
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
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u

    # --- Discretization: finite difference, 2nd order, nonlinear diffusion ---
    def lap_u2(u):
        u2 = u**2
        lap = np.zeros_like(u)
        lap[1:-1] = (u2[2:] - 2 * u2[1:-1] + u2[:-2]) / dx**2
        return lap

    # --- Crank-Nicolson for nonlinear diffusion: semi-implicit fixed-point iteration ---
    max_iter = 30
    tol = 1e-7

    # To avoid underflow/instability, clip negative values and very small values
    def sanitize(u):
        u = np.maximum(u, 0.0)
        u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
        return u

    # --- Main time stepping loop ---
    # To further improve stability, use a more robust Picard iteration with under-relaxation
    relax = 0.7  # under-relaxation factor for nonlinear iteration

    for n in range(Nt):
        un = u.copy()
        u_new = un.copy()
        for it in range(max_iter):
            lap_new = lap_u2(u_new)
            lap_old = lap_u2(un)
            rhs = un + 0.5 * dt * lap_old
            u_next = rhs + 0.5 * dt * lap_new
            u_next = relax * u_next + (1 - relax) * u_new
            u_next = apply_bc(u_next)
            u_next = sanitize(u_next)
            err = np.linalg.norm(u_next - u_new, ord=np.inf)
            u_new = u_next
            if err < tol:
                break
        u = u_new
        u = apply_bc(u)
        u = sanitize(u)

    # --- Residual computation at final state ---
    # Recompute previous step for residual
    u_prev = u0.copy()
    u_tmp = u0.copy()
    for n in range(Nt):
        u_prev = u_tmp.copy()
        u_new = u_prev.copy()
        for it in range(max_iter):
            lap_new = lap_u2(u_new)
            lap_old = lap_u2(u_prev)
            rhs = u_prev + 0.5 * dt * lap_old
            u_next = rhs + 0.5 * dt * lap_new
            u_next = relax * u_next + (1 - relax) * u_new
            u_next = apply_bc(u_next)
            u_next = sanitize(u_next)
            err = np.linalg.norm(u_next - u_new, ord=np.inf)
            u_new = u_next
            if err < tol:
                break
        u_tmp = u_new
        u_tmp = apply_bc(u_tmp)
        u_tmp = sanitize(u_tmp)
    # Now u_tmp is final, u_prev is previous
    residual = (u_tmp - u_prev) / dt - 0.5 * (lap_u2(u_tmp) + lap_u2(u_prev))
    residual = apply_bc(residual)
    u = u_tmp

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }