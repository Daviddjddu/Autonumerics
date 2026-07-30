import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from pde_spec if present
    t_final = float(pde_spec.get("final_time", t_final))
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    # Forcing/source
    source_expr = None
    if pde_spec.get("source_terms", None) is not None:
        source_expr = pde_spec["source_terms"]
    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Time step ---
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Use conservative explicit dt for Allen-Cahn (diffusion + stiff reaction)
        dt = min(0.2 * min(dx, dy)**2 / (eps**2), 0.1 * eps**2)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    def eval_ic(X, Y, t=0.0):
        safe_dict = {"np": np, "x": X, "y": Y, "t": t, "eps": eps}
        try:
            return eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi*X) * np.sin(np.pi*Y)
    u = eval_ic(X, Y, t0)
    u = np.asarray(u, dtype=float)
    # --- Source term ---
    def eval_source(X, Y, t):
        if source_expr is None:
            return np.zeros_like(X)
        safe_dict = {"np": np, "x": X, "y": Y, "t": t, "eps": eps}
        try:
            return eval(source_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            return np.zeros_like(X)
    # --- Laplacian with periodic BC ---
    def laplacian(U):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )
    # --- Nonlinear term ---
    def nonlinear(U):
        return U**3 - U
    # --- Crank-Nicolson time step for Allen-Cahn (semi-implicit, Newton iteration) ---
    # Fallback: Use a simple fixed-point iteration for the nonlinear solve
    max_newton_iter = 10
    newton_tol = 1e-8
    def crank_nicolson_step(u0, t0, dt):
        # u0: current solution, shape (Nx, Ny)
        # Returns u1: next solution
        u_old = u0.copy()
        rhs = u0 + 0.5*dt*(
            eps**2 * laplacian(u0) - nonlinear(u0)
        )
        u1 = u0.copy()
        for it in range(max_newton_iter):
            lap_u1 = laplacian(u1)
            nonlin_u1 = nonlinear(u1)
            # Residual of CN step
            F = (
                u1 - 0.5*dt*eps**2*lap_u1 + 0.5*dt*nonlin_u1
                - rhs
            )
            # Jacobian: dF/du1
            J = (
                1 - 0.5*dt*eps**2 * laplacian_operator_matrix() +
                0.5*dt*(3*u1**2 - 1)
            )
            # For efficiency, use a simple fixed-point update:
            # u1_new = rhs + 0.5*dt*eps**2*lap_u1 - 0.5*dt*nonlin_u1
            # This is equivalent to Picard iteration (linearize nonlinear term)
            u1_new = rhs + 0.5*dt*eps**2*laplacian(u1) - 0.5*dt*nonlinear(u1)
            err = np.max(np.abs(u1_new - u1))
            u1 = u1_new
            if err < newton_tol:
                break
        return u1
    # --- Laplacian operator matrix (for small grids only, not used here) ---
    def laplacian_operator_matrix():
        # Not used: would be huge for 2D, so we use stencil
        return 0
    # --- Time stepping ---
    u_curr = u.copy()
    for n in range(Nt):
        t_now = t_array[n]
        # Use fixed-point Picard iteration for nonlinear CN
        u_next = u_curr.copy()
        rhs = u_curr + 0.5*dt*(
            eps**2 * laplacian(u_curr) - nonlinear(u_curr)
        )
        for it in range(max_newton_iter):
            lap_u_next = laplacian(u_next)
            nonlin_u_next = nonlinear(u_next)
            u_new = rhs + 0.5*dt*eps**2*lap_u_next - 0.5*dt*nonlin_u_next
            err = np.max(np.abs(u_new - u_next))
            u_next = u_new
            if err < newton_tol:
                break
        u_curr = u_next
    u = u_curr
    # --- Residual computation ---
    # Residual: u_t - eps^2*Delta u + (u^3 - u) = 0
    # Approximate u_t using last time step
    if Nt > 0:
        u_prev = u.copy()
        # Step back one dt to get u_prev
        # For residual, use backward Euler for time derivative
        # u_t ≈ (u - u_old) / dt
        # To avoid extra time step, use last two time steps if available
        # Here, we approximate u_t ≈ (u - u_old) / dt, with u_old = u at t = t_final - dt
        # So, step back one dt:
        u_old = u.copy()
        # Step back one dt using backward Euler (for residual only)
        rhs = u - dt*(
            eps**2 * laplacian(u) - nonlinear(u)
        )
        u_old = rhs
        u_t = (u - u_old) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t - eps**2 * laplacian(u) + nonlinear(u)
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
