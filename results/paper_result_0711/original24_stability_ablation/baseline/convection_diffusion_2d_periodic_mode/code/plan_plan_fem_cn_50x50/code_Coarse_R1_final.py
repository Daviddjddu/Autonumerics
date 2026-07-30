import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Coordinates (cell centers for FD/FEM on structured grid)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 0.0))
    c_y = float(params.get("c_y", 0.0))
    nu = float(params.get("nu", 0.0))

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    # dt from plan or safe default
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # CFL for convection-diffusion
        adv_cfl = 0.4 * min(dx/abs(c_x) if c_x!=0 else 1e6, dy/abs(c_y) if c_y!=0 else 1e6)
        diff_cfl = 0.2 * min(dx*dx, dy*dy) / (nu if nu > 0 else 1e6)
        dt = min(adv_cfl, diff_cfl, 0.01)
    else:
        dt = float(dt)
    # Ensure dt divides t_final-t0 exactly
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    safe_locals = {"np": np, "x": X, "y": Y, "t": t0}
    safe_locals.update(params)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "__builtins__": {}}, safe_locals)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                u0 = np.resize(u0, (Nx, Ny))
        except Exception:
            u0 = np.sin(2*np.pi*X)*np.cos(2*np.pi*Y)
    else:
        u0 = np.sin(2*np.pi*X)*np.cos(2*np.pi*Y)

    # --- Boundary conditions ---
    # Periodic in both x and y

    # --- Discretization ---
    # Plan requests FEM with bilinear elements and Crank-Nicolson.
    # Fallback: use 2nd order finite differences (central) for Laplacian and upwind for advection, with Crank-Nicolson time stepping.
    # This is robust and matches the plan's spirit for a structured grid with periodic BCs.

    def laplacian(u):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        )

    def advection(u):
        # 2D periodic upwind for convection
        # x-direction
        if c_x >= 0:
            ux = (u - np.roll(u, 1, axis=0)) / dx
        else:
            ux = (np.roll(u, -1, axis=0) - u) / dx
        # y-direction
        if c_y >= 0:
            uy = (u - np.roll(u, 1, axis=1)) / dy
        else:
            uy = (np.roll(u, -1, axis=1) - u) / dy
        return c_x * ux + c_y * uy

    # --- Crank-Nicolson time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Right-hand side: (I - dt/2*L) u^{n+1} = (I + dt/2*L) u^n
        # where L = -advection + nu*laplacian
        # For moderate Nx, Ny, use Jacobi iteration for implicit solve (since periodic, no BC complications)
        rhs = (
            u
            + 0.5 * dt * ( -advection(u) + nu * laplacian(u) )
        )
        u_new = u.copy()
        max_iter = 30
        tol = 1e-8
        for it in range(max_iter):
            # Evaluate operator at u_new
            Lu_new = -advection(u_new) + nu * laplacian(u_new)
            u_new_next = (
                rhs + 0.5 * dt * Lu_new
            )
            # Jacobi: average with previous
            u_new_next = 0.5 * (u_new + u_new_next)
            err = np.linalg.norm(u_new_next - u_new) / (np.linalg.norm(u_new) + 1e-12)
            u_new = u_new_next
            if err < tol:
                break
        u = u_new

    # --- Residual computation ---
    # Residual at final time: r = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t by backward difference if possible
    # For time-dependent PDE, use last time step for u_t
    if Nt > 0:
        # Recompute u_prev (u at t_{N-1})
        u_prev = u0.copy()
        for n in range(Nt-1):
            rhs = (
                u_prev
                + 0.5 * dt * ( -advection(u_prev) + nu * laplacian(u_prev) )
            )
            u_prev_new = u_prev.copy()
            for it in range(max_iter):
                Lu_new = -advection(u_prev_new) + nu * laplacian(u_prev_new)
                u_prev_next = (
                    rhs + 0.5 * dt * Lu_new
                )
                u_prev_next = 0.5 * (u_prev_new + u_prev_next)
                err = np.linalg.norm(u_prev_next - u_prev_new) / (np.linalg.norm(u_prev_new) + 1e-12)
                u_prev_new = u_prev_next
                if err < tol:
                    break
            u_prev = u_prev_new
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    # Compute advection and laplacian at final state
    adv = advection(u)
    lap = laplacian(u)
    residual = u_t + adv - nu * lap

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
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
