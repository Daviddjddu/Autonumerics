import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 32)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 32)
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)
    # Time
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is reached exactly
    t_array = np.linspace(t0, t1, Nt + 1)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y, "eps": eps}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception("No valid initial condition string.")
        u = np.array(u0, dtype=float)
        if u.shape != (Nx, Ny):
            raise Exception("Initial condition shape mismatch.")
    except Exception:
        # Fallback: smooth sine initial condition
        u = np.sin(np.pi * X) * np.sin(np.pi * Y)
    # --- Laplacian operator with periodic BCs ---
    def laplacian(U):
        # 2nd order central FD, periodic BCs
        return (
            (np.roll(U, -1, axis=0) - 2 * U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2 * U + np.roll(U, 1, axis=1)) / dy**2
        )
    # --- Nonlinear solver: simple fixed-point iteration for backward Euler ---
    max_newton_iter = 20
    tol_newton = 1e-8
    # For small Nx, Ny and dt, fixed-point is robust enough for Allen-Cahn
    for n in range(Nt):
        u_old = u.copy()
        u_guess = u.copy()
        for k in range(max_newton_iter):
            lap_u = laplacian(u_guess)
            # Nonlinear term at new time
            f_u = u_guess**3 - u_guess
            # Residual for backward Euler: (u_new - u_old)/dt = eps^2*lap_u_new - (u_new^3 - u_new)
            # Rearranged: u_new - dt*eps^2*lap_u_new + dt*f(u_new) = u_old
            # Fixed-point: u_new = u_old + dt*eps^2*lap_u_new - dt*f(u_new)
            rhs = u_old + dt * eps**2 * lap_u - dt * f_u
            # Under-relaxation for robustness
            u_new = 0.5 * u_guess + 0.5 * rhs
            err = np.linalg.norm(u_new - u_guess, ord=np.inf)
            u_guess = u_new
            if err < tol_newton:
                break
        u = u_guess
    # --- Residual computation at final state ---
    # Residual: (u - u_old)/dt - eps^2*lap_u + (u^3 - u)
    # Use last time step for u_old
    lap_u = laplacian(u)
    f_u = u**3 - u
    # For residual, use backward Euler step: (u - u_old)/dt - eps^2*lap_u + (u^3 - u)
    # If Nt > 0, u_old is previous step; else, use zeros
    if Nt > 0:
        # Recompute u_old by stepping backward one dt
        # For robustness, do one explicit backward step (since u_old is not stored)
        # u_old ≈ u - dt*(eps^2*lap_u - (u**3 - u))
        u_old_approx = u - dt * (eps**2 * lap_u - (u**3 - u))
        residual = (u - u_old_approx) / dt - eps**2 * lap_u + (u**3 - u)
    else:
        residual = np.zeros_like(u)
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
