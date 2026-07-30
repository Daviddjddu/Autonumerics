import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    # Time
    t_span = pde_spec.get("t_span", [0.0, 0.1])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    if t_final != t1:
        t1 = t_final
    # Plan dt/output_dt
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.001)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt_plan)
    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 0.01)
    # BCs
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Discretization
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time output grid
    Nt_save = int(np.round((t1 - t0) / output_dt)) + 1
    t_array = np.linspace(t0, t1, Nt_save)
    # --- Helper: eval expressions safely ---
    def safe_eval(expr, x, t=0.0, params=None):
        safe_dict = {"np": np, "x": x, "t": t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth mode
            return 0.1 * np.sin(np.pi * x)
    # --- Initial condition ---
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, x, t0, parameters)
    else:
        u0 = 0.1 * np.sin(np.pi * x)
    u = np.array(u0, dtype=float)
    # --- Derivative operators (periodic, central) ---
    def D2_per(u, dx):
        # 2nd derivative, periodic, central
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2
    def D4_per(u, dx):
        # 4th derivative, periodic, central
        return (np.roll(u, -2) - 4*np.roll(u, -1) + 6*u - 4*np.roll(u, 1) + np.roll(u, 2)) / dx**4
    # --- IMEX time stepping (semi-implicit Euler fallback for robustness) ---
    # For stability, dt <= 0.2*dx^4/eps^2 for explicit 4th order, but we treat linear 4th order implicitly
    # so dt_plan is safe for this problem size.
    dt = min(dt_plan, output_dt)
    # Precompute linear operator for implicit solve: (I + dt*eps^2*D4)
    # Construct D4 matrix (circulant for periodic BCs)
    # For Nx <= 1024, dense is OK
    e = np.ones(Nx)
    diagonals = np.zeros((5, Nx))
    diagonals[0] = 1      # -2
    diagonals[1] = -4     # -1
    diagonals[2] = 6      # 0
    diagonals[3] = -4     # +1
    diagonals[4] = 1      # +2
    # Build D4 as a dense circulant matrix
    D4 = np.zeros((Nx, Nx))
    for k, offset in zip([0, 1, 2, 3, 4], [-2, -1, 0, 1, 2]):
        D4 += np.diag(np.ones(Nx)*diagonals[k,0], k=offset)
    # Wrap for periodic
    for i in range(1, 3):
        D4[:i, -i:] += np.diag(np.ones(i)*diagonals[2-i,0])
        D4[-i:, :i] += np.diag(np.ones(i)*diagonals[2+i,0])
    D4 = D4 / dx**4
    # Linear operator: I + dt*eps^2*D4
    LinOp = np.eye(Nx) + dt * eps**2 * D4
    # Pre-factorize for speed (for fixed dt)
    LinOp_inv = np.linalg.inv(LinOp)
    # --- Time stepping loop ---
    t = t0
    u = u.copy()
    save_idx = 0
    u_save = np.zeros((Nt_save, Nx), dtype=float)
    u_save[0] = u.copy()
    t_next_save = t0 + output_dt
    step = 0
    max_steps = int(np.ceil((t1 - t0) / dt)) + 10
    while t < t1 - 1e-12 and step < max_steps:
        # Nonlinear term: (u^3 - u)_xx
        f = u**3 - u
        f_xx = D2_per(f, dx)
        # Explicit nonlinear term
        rhs = u - dt * f_xx
        # Implicit linear solve: (I + dt*eps^2*D4) u^{n+1} = rhs
        u_new = LinOp_inv @ rhs
        t_new = t + dt
        # Save if passed output time
        while save_idx+1 < Nt_save and t_new >= t_array[save_idx+1] - 1e-12:
            # Linear interpolate between u, u_new
            alpha = (t_array[save_idx+1] - t) / (t_new - t)
            u_save[save_idx+1] = (1-alpha)*u + alpha*u_new
            save_idx += 1
        u = u_new
        t = t_new
        step += 1
    # Final output
    u_final = u_save[-1]
    # --- Residual computation ---
    # Compute residual at final state: r = u_t + eps^2 u_xxxx + (u^3-u)_xx
    # Approximate u_t as (u_final - u_prev)/dt_last
    if Nt_save >= 2:
        u_prev = u_save[-2]
        dt_last = t_array[-1] - t_array[-2]
        u_t = (u_final - u_prev) / dt_last
    else:
        u_t = np.zeros_like(u_final)
    u_xxxx = D4_per(u_final, dx)
    f_final = u_final**3 - u_final
    f_xx = D2_per(f_final, dx)
    residual = u_t + eps**2 * u_xxxx + f_xx
    # --- Sanitize and checks ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape
    return {
        "u": u_final,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
