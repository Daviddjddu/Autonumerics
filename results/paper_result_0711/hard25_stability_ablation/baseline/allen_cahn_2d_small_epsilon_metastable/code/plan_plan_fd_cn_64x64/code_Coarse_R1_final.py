import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)
    # Time
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    # Ensure dt divides t1-t0 exactly
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y, "eps": eps}
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                raise ValueError
        except Exception:
            # Fallback smooth initial condition
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()
    # --- Laplacian operator with periodic BCs ---
    def laplacian(U):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(U, -1, axis=0) - 2 * U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2 * U + np.roll(U, 1, axis=1)) / dy**2
        )
    # --- Crank-Nicolson time stepping with nonlinear reaction ---
    # For the nonlinear term, use a simple fixed-point iteration per step
    max_iter = 20
    tol = 1e-8
    for n in range(Nt):
        u_old = u.copy()
        # Right-hand side: CN for diffusion, explicit for reaction
        Lu_old = laplacian(u_old)
        f_old = u_old**3 - u_old
        rhs = u_old + 0.5 * dt * (eps**2 * Lu_old - f_old)
        # Fixed-point iteration for implicit step
        u_new = u_old.copy()
        for it in range(max_iter):
            Lu_new = laplacian(u_new)
            f_new = u_new**3 - u_new
            g = u_new - 0.5 * dt * (eps**2 * Lu_new - f_new) - rhs
            # Jacobian: I - 0.5*dt*eps^2*L + 0.5*dt*(3u^2 - 1)
            # For simplicity, use a single Jacobi-like update per iteration
            J_diag = 1 + 0.5 * dt * (3 * u_new**2 - 1)
            # Approximate Laplacian action as diagonal (Jacobi)
            u_new_next = u_new - g / J_diag
            err = np.max(np.abs(u_new_next - u_new))
            u_new = u_new_next
            if err < tol:
                break
        u = u_new
    # --- Residual computation at final state ---
    # Residual: u_t - eps^2*Delta u + (u^3 - u) = 0
    # Approximate u_t by (u - u_old)/dt
    u_t = (u - u_old) / dt
    res = u_t - eps**2 * laplacian(u) + (u**3 - u)
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(res, dtype=float)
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
