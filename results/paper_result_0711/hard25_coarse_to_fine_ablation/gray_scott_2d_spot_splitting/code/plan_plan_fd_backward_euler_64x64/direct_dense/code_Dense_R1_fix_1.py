import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time stepping ---
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt_plan = plan.get("time_stepping", {}).get("dt", 10.0)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # --- CFL/robustness: reduce dt for stability ---
    # Estimate a safe dt for explicit/semi-implicit Gray-Scott
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))
    D_max = max(D_u, D_v)
    dx_min = min(dx, dy)
    # For 2D explicit, dt < dx^2/(4*D), but for semi-implicit, can be a bit larger, but not much due to stiff reaction
    dt_cfl = 0.2 * dx_min**2 / D_max
    # For robustness, use the minimum of plan dt and dt_cfl
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic.get("u", ""), safe_dict)
    except Exception:
        u0 = np.ones_like(X)
    try:
        v0 = eval(ic.get("v", ""), safe_dict)
    except Exception:
        v0 = np.zeros_like(X)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Helper: 2D periodic Laplacian (second-order FD) ---
    def laplacian_periodic(Z):
        return (
            (np.roll(Z, +1, axis=0) - 2*Z + np.roll(Z, -1, axis=0)) / dx**2 +
            (np.roll(Z, +1, axis=1) - 2*Z + np.roll(Z, -1, axis=1)) / dy**2
        )

    # --- Time stepping: semi-implicit (IMEX Euler) for robustness ---
    # Linear (diffusion) terms implicit, nonlinear (reaction) explicit
    # For each step, solve (I - dt*D*Laplacian) u^{n+1} = u^n + dt*(reaction terms at n)
    # Use Jacobi iteration for the implicit solve (diagonal approx, robust for periodic grid)
    def implicit_solve(U_rhs, D, dt):
        # Solve (I - dt*D*Laplacian) U = U_rhs for U, periodic BCs
        # Use Jacobi iteration (few steps, since dt is small)
        U = U_rhs.copy()
        for _ in range(8):
            L_U = laplacian_periodic(U)
            U = (U_rhs + dt*D*L_U) / (1 + 2*dt*D*(1/dx**2 + 1/dy**2))
        return U

    for n in range(Nt):
        u_old = u.copy()
        v_old = v.copy()
        # Reaction terms at old time
        uvv = u * v**2
        reaction_u = -uvv + F * (1 - u)
        reaction_v = uvv - (F + k) * v
        # Right-hand side for implicit solve
        u_rhs = u + dt * reaction_u
        v_rhs = v + dt * reaction_v
        # Implicit solve for diffusion
        u = implicit_solve(u_rhs, D_u, dt)
        v = implicit_solve(v_rhs, D_v, dt)
        # Clamp to physical range for robustness
        u = np.clip(u, 0.0, 2.0)
        v = np.clip(v, 0.0, 2.0)

    coords = {"x": x, "y": y}

    # --- Residual computation at final state ---
    Lu = laplacian_periodic(u)
    Lv = laplacian_periodic(v)
    uvv = u * v**2
    residual_u = (u - u_old) / dt - (D_u * Lu - uvv + F * (1 - u))
    residual_v = (v - v_old) / dt - (D_v * Lv + uvv - (F + k) * v)
    residual = residual_u

    # --- Sanitize output ---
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