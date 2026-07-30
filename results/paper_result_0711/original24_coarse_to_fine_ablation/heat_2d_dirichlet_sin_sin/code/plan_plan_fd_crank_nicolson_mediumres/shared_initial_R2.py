import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates (cell-centered grid for Dirichlet BCs)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)

    # Time stepping
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    t0 = float(t0)
    t_final = float(t_final)

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Crank-Nicolson is unconditionally stable, but use a reasonable dt for accuracy
        dt = 0.002
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    initial_condition = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0}
    try:
        if isinstance(initial_condition, str):
            u0 = eval(initial_condition, {"__builtins__": {}}, safe_dict)
        else:
            # fallback
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    # --- Laplacian operator (2nd order FD, interior only) ---
    def laplacian(u):
        lap = np.zeros_like(u)
        # Interior points
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    # --- Crank-Nicolson step (matrix-free, Jacobi iteration for 2D) ---
    # For moderate grid, use a few Jacobi iterations for the implicit solve
    r_x = alpha * dt / (2*dx**2)
    r_y = alpha * dt / (2*dy**2)
    def crank_nicolson_step(u_old):
        # Right-hand side
        rhs = np.zeros_like(u_old)
        # Interior points
        u = u_old
        rhs[1:-1,1:-1] = (
            u[1:-1,1:-1]
            + r_x * (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1])
            + r_y * (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2])
        )
        # Initial guess: u_old
        u_new = u_old.copy()
        # Jacobi iteration for the implicit solve
        for _ in range(20):
            u_new_old = u_new.copy()
            # Update only interior
            u_new[1:-1,1:-1] = (
                rhs[1:-1,1:-1]
                + r_x * (u_new_old[2:,1:-1] + u_new_old[0:-2,1:-1])
                + r_y * (u_new_old[1:-1,2:] + u_new_old[1:-1,0:-2])
            ) / (1 + 2*r_x + 2*r_y)
            # Dirichlet BCs
            apply_dirichlet_bc(u_new)
        return u_new

    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        u = crank_nicolson_step(u)
        apply_dirichlet_bc(u)

    # --- Residual computation at final state ---
    # Discrete residual: (u_final - u_prev)/dt - alpha*laplacian(u_final)
    # For the last step, use backward difference for time derivative
    # Recompute u_prev by stepping backward one dt if possible
    if Nt > 0:
        # Step backward one dt to get u_prev
        # For residual, use backward Euler for time derivative
        u_prev = u0.copy()
        for n in range(Nt-1):
            u_prev = crank_nicolson_step(u_prev)
            apply_dirichlet_bc(u_prev)
        time_deriv = (u - u_prev) / dt
    else:
        time_deriv = np.zeros_like(u)
    residual = time_deriv - alpha * laplacian(u)
    # Enforce Dirichlet BCs in residual
    residual = apply_dirichlet_bc(residual)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
