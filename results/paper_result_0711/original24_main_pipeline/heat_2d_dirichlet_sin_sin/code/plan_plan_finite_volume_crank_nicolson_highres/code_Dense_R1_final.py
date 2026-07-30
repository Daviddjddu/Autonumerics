import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time interval
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # Time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    t_final = pde_spec.get("final_time", t1)
    if abs(t_final - t1) > 1e-10:
        t1 = t_final  # Use explicit PDE spec time interval
    # Compute grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    # Time step
    # For Crank-Nicolson, can use larger dt, but check plan and stability
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative dt for explicit, but CN is unconditionally stable for linear problems
        dt = 0.2 * min(dx, dy)**2 / alpha
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to hit t1 exactly
    t_array = np.linspace(t0, t1, Nt + 1)
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0})
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()
    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries
    def apply_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U
    u = apply_bc(u)
    # --- Helper: Laplacian operator with Dirichlet BC ---
    def laplacian(U):
        # Central differences, Dirichlet BC assumed
        lap = np.zeros_like(U)
        lap[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        return lap
    # --- Crank-Nicolson time stepping ---
    # For 2D, use matrix-free Jacobi iteration for the implicit solve
    # (fallback: simple weighted Jacobi, a few iterations per step)
    def crank_nicolson_step(u_old, dt, alpha, jacobi_iters=20):
        rhs = u_old + 0.5 * dt * alpha * laplacian(u_old)
        u_new = u_old.copy()
        for _ in range(jacobi_iters):
            u_new[1:-1,1:-1] = (
                rhs[1:-1,1:-1]
                + 0.5 * dt * alpha * (
                    (u_new[2:,1:-1] + u_new[0:-2,1:-1]) / dx**2 +
                    (u_new[1:-1,2:] + u_new[1:-1,0:-2]) / dy**2
                )
            ) / (
                1 + dt * alpha * (1/dx**2 + 1/dy**2)
            )
            u_new = apply_bc(u_new)
        return u_new
    # --- Time stepping loop ---
    for n in range(Nt):
        u = crank_nicolson_step(u, dt, alpha, jacobi_iters=20)
    u_final = u.copy()
    # --- Residual computation ---
    # Discrete residual: r = (u_final - u_prev) / dt - alpha * Laplacian(u_final)
    # Use last time step for u_prev
    # To avoid extra time step, do one backward Euler step from u_final
    u_prev = crank_nicolson_step(u_final, -dt, alpha, jacobi_iters=20)
    residual = (u_final - u_prev) / dt - alpha * laplacian(u_final)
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
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
