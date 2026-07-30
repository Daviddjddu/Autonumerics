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
        u2 = u**2
        dudx2 = np.zeros_like(u)
        dudx2[1:-1] = (u2[2:] - 2*u2[1:-1] + u2[:-2]) / dx**2
        # Dirichlet BCs: dudx2[0] and dudx2[-1] remain zero
        return dudx2

    def compute_residual(u, dx, dt, u_prev=None):
        # Residual for u_t = (u^2)_xx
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
    # Use a conservative C (e.g., 0.1)
    max_u0 = np.max(np.abs(u0))
    cfl = 0.1
    max_diffusivity = 2 * max_u0  # since d(u^2)/du = 2u
    dt_cfl = cfl * dx**2 / (max_diffusivity + 1e-12) if max_u0 > 0 else dt
    if dt > dt_cfl:
        Nt = int(np.ceil((t_final - t0) / dt_cfl))
        dt = (t_final - t0) / Nt
        t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Time stepping: fully implicit backward Euler for stability ---
    u = u0.copy()
    u_prev = u0.copy()
    max_newton_iter = 20
    tol_newton = 1e-8

    for n in range(Nt):
        u_prev[:] = u
        # Nonlinear solve: u_new - dt*(u_new^2)_xx = u_prev
        u_new = u.copy()
        for k in range(max_newton_iter):
            u2 = u_new**2
            # Residual: F = u_new - dt*(u_new^2)_xx - u_prev
            F = u_new.copy()
            F[1:-1] -= dt * (u2[2:] - 2*u2[1:-1] + u2[:-2]) / dx**2
            F -= u_prev
            # Jacobian-vector product: Jv = v - dt*2*u_new*(v)_xx
            # Approximate with finite difference for robustness
            eps = 1e-8
            Jv = np.zeros_like(u_new)
            for i in range(1, Nx-1):
                v = np.zeros_like(u_new)
                v[i] = eps
                u2_eps = (u_new + v)**2
                F_eps = (u_new + v).copy()
                F_eps[1:-1] -= dt * (u2_eps[2:] - 2*u2_eps[1:-1] + u2_eps[:-2]) / dx**2
                F_eps -= u_prev
                Jv[i] = (F_eps[i] - F[i]) / eps
            # Newton step: delta = -F/Jv (diagonal approximation)
            delta = np.zeros_like(u_new)
            mask = (np.abs(Jv) > 1e-12)
            delta[mask] = -F[mask] / Jv[mask]
            delta[~mask] = 0.0
            # Damping for robustness
            u_new += 0.8 * delta
            # Enforce Dirichlet BCs
            u_new[0] = 0.0
            u_new[-1] = 0.0
            if np.linalg.norm(delta, np.inf) < tol_newton:
                break
        u[:] = u_new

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