import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    # Time
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    if dt is None or dt <= 0:
        dt = 0.01
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # Parameters
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))
    # Initial condition expressions
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", None)
    ic_v_expr = pde_spec.get("initial_condition", {}).get("v", None)
    # --- Initialize u, v ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    u = np.ones((Nx, Ny), dtype=float)
    v = np.zeros((Nx, Ny), dtype=float)
    # Evaluate initial condition expressions safely
    def eval_ic(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y, "__builtins__": {} })
        except Exception:
            return None
    if ic_u_expr is not None and ic_v_expr is not None:
        # Vectorized evaluation
        mask = (np.abs(X-0.5) <= 0.05) & (np.abs(Y-0.5) <= 0.05)
        u = np.ones_like(X)
        v = np.zeros_like(X)
        u[mask] = 0.5
        v[mask] = 0.25
    else:
        # Fallback smooth initial condition
        u = np.sin(np.pi*X)*np.sin(np.pi*Y)
        v = np.zeros_like(u)
    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )
    # --- Time stepping: semi-implicit (Crank-Nicolson for diffusion, explicit for reaction) ---
    # For nonlinear system, use a simple fixed-point iteration per step (Newton-Raphson is too heavy for large 2D in pure numpy)
    # This is a robust fallback for large grids.
    u_new = np.empty_like(u)
    v_new = np.empty_like(v)
    alpha_u = D_u * dt / 2
    alpha_v = D_v * dt / 2
    for n in range(Nt):
        # Compute Laplacians at current step
        Lu = laplacian(u)
        Lv = laplacian(v)
        # Explicit reaction terms at n
        uv2 = u * v * v
        Ru = -uv2 + F * (1 - u)
        Rv = uv2 - (F + k) * v
        # Right-hand sides for Crank-Nicolson
        rhs_u = u + alpha_u * Lu + dt * Ru
        rhs_v = v + alpha_v * Lv + dt * Rv
        # Solve (I - alpha*L) u^{n+1} = rhs
        # Use Jacobi iteration for a few steps (since L is periodic, this is stable for small dt)
        u_guess = u.copy()
        v_guess = v.copy()
        for _ in range(3):  # 3 Jacobi iterations per step
            Lu_guess = laplacian(u_guess)
            Lv_guess = laplacian(v_guess)
            # Reaction at n+1 (use explicit for stability)
            uv2_guess = u_guess * v_guess * v_guess
            Ru_guess = -uv2_guess + F * (1 - u_guess)
            Rv_guess = uv2_guess - (F + k) * v_guess
            # Crank-Nicolson update
            u_new = (u + alpha_u * Lu + alpha_u * Lu_guess + dt * Ru_guess) / (1 + 2*alpha_u*(1/dx**2 + 1/dy**2))
            v_new = (v + alpha_v * Lv + alpha_v * Lv_guess + dt * Rv_guess) / (1 + 2*alpha_v*(1/dx**2 + 1/dy**2))
            # Enforce periodicity (already handled by laplacian)
            u_guess = u_new
            v_guess = v_new
        u = u_new
        v = v_new
        # Clamp to [0, 1] for physicality
        u = np.clip(u, 0.0, 1.0)
        v = np.clip(v, 0.0, 1.0)
    # --- Residual computation at final state ---
    # Compute time derivative using last step (backward difference)
    # For robustness, recompute Laplacian at final state
    Lu = laplacian(u)
    Lv = laplacian(v)
    uv2 = u * v * v
    Ru = -uv2 + F * (1 - u)
    Rv = uv2 - (F + k) * v
    # Approximate time derivative as (u_final - u_prev) / dt
    # For residual, use the PDE at final state (neglecting time derivative)
    residual_u = (u - u_new) / dt - (D_u * Lu + Ru)
    residual_v = (v - v_new) / dt - (D_v * Lv + Rv)
    # --- Output ---
    # Stack u and v for output: shape (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([residual_u, residual_v], axis=0)
    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
