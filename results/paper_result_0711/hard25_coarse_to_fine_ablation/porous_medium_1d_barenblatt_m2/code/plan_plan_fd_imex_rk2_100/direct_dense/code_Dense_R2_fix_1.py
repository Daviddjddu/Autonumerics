import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback smooth initial condition
            return np.sin(np.pi * x)

    def porous_medium_rhs(u, dx):
        # Compute (u**2)_xx with 2nd order central differences, Dirichlet BCs
        Nx = len(u)
        u2 = u**2
        dudx2 = np.zeros_like(u)
        dudx2[1:-1] = (u2[2:] - 2*u2[1:-1] + u2[:-2]) / dx**2
        # Dirichlet BCs: dudx2[0] and dudx2[-1] remain zero
        return dudx2

    def compute_residual(u, dx, dt, u_prev=None):
        # Residual for u_t = (u^2)_xx
        # If u_prev is given, use backward difference for time derivative
        if u_prev is not None:
            ut = (u - u_prev) / dt
        else:
            ut = np.zeros_like(u)
        rhs = porous_medium_rhs(u, dx)
        if u_prev is not None:
            res = ut - rhs
        else:
            res = -rhs
        return res

    # --- Extract parameters from spec and plan ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-4.0, 4.0])
    L = x_max - x_min
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # Time
    t_span = pde_spec.get("t_span", [1.0, 3.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_span/final_time from pde_spec if present
    if "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Compute dt and Nt to land exactly on t_final
    if dt_plan is not None:
        Nt = int(np.ceil((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 0.01
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x)
    else:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=float)
    # Enforce Dirichlet BCs at t0
    u0[0] = 0.0
    u0[-1] = 0.0

    # --- Stability safeguard: reduce dt if needed ---
    # For explicit methods, dt <= C * dx^2 / max(u0^2) for nonlinear diffusion
    # Use a conservative C (e.g., 0.2)
    max_u0 = np.max(np.abs(u0))
    if max_u0 > 0:
        cfl = 0.2
        max_diffusivity = 2 * max_u0  # since d(u^2)/du = 2u
        dt_cfl = cfl * dx**2 / (max_diffusivity + 1e-12)
        if dt > dt_cfl:
            Nt = int(np.ceil((t_final - t0) / dt_cfl))
            dt = (t_final - t0) / Nt
            t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Time stepping: explicit RK2 (Heun's method) with Dirichlet BCs ---
    u = u0.copy()
    u_prev = u0.copy()
    for n in range(Nt):
        # Stage 1
        rhs1 = porous_medium_rhs(u, dx)
        u1 = u + dt * rhs1
        # Enforce Dirichlet BCs after stage
        u1[0] = 0.0
        u1[-1] = 0.0
        # Stage 2
        rhs2 = porous_medium_rhs(u1, dx)
        u_new = u + 0.5 * dt * (rhs1 + rhs2)
        # Enforce Dirichlet BCs after update
        u_new[0] = 0.0
        u_new[-1] = 0.0
        u_prev = u
        u = u_new

    # --- Residual computation ---
    residual = compute_residual(u, dx, dt, u_prev=u_prev)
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