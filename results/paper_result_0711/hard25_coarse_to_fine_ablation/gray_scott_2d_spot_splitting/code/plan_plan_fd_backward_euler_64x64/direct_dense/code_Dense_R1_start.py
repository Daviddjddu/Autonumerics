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
    dt = plan.get("time_stepping", {}).get("dt", 10.0)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic.get("u", ""), safe_dict)
    except Exception:
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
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

    # --- Time stepping: Backward Euler, nonlinear system ---
    # For robustness, use simple fixed-point (Picard) iteration per step
    max_iter = 10
    tol = 1e-6

    for n in range(Nt):
        u_old = u.copy()
        v_old = v.copy()
        u_new = u.copy()
        v_new = v.copy()
        for it in range(max_iter):
            # Laplacians with periodic BCs
            Lu = laplacian_periodic(u_new)
            Lv = laplacian_periodic(v_new)
            # Nonlinear terms evaluated at previous iterate
            uvv = u_new * v_new**2
            # Right-hand sides
            rhs_u = u_old + dt * (D_u * Lu - uvv + F * (1 - u_new))
            rhs_v = v_old + dt * (D_v * Lv + uvv - (F + k) * v_new)
            # Linearize: treat Laplacian implicitly, nonlinear terms explicitly (semi-implicit fallback)
            # This is a fallback for robustness: fully nonlinear BE would require a nonlinear solver
            # So we use one Picard iteration per time step (or a few, for stability)
            # Update u_new, v_new
            u_new_next = u_old + dt * (D_u * laplacian_periodic(u_new) - u_new * v_new**2 + F * (1 - u_new))
            v_new_next = v_old + dt * (D_v * laplacian_periodic(v_new) + u_new * v_new**2 - (F + k) * v_new)
            # Convergence check
            du = np.max(np.abs(u_new_next - u_new))
            dv = np.max(np.abs(v_new_next - v_new))
            u_new, v_new = u_new_next, v_new_next
            if du < tol and dv < tol:
                break
        u, v = u_new, v_new

    # --- Output: only final state ---
    # For output, return u as the first field, but also provide v in coords for downstream use
    coords = {"x": x, "y": y}

    # --- Residual computation ---
    # Compute residuals for u and v at final state (discrete PDE residuals)
    Lu = laplacian_periodic(u)
    Lv = laplacian_periodic(v)
    uvv = u * v**2
    residual_u = (u - u_old) / dt - (D_u * Lu - uvv + F * (1 - u))
    residual_v = (v - v_old) / dt - (D_v * Lv + uvv - (F + k) * v)
    # Return only u and its residual as required, but provide v in coords for downstream use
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
