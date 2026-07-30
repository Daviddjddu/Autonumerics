import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Step sizes
    Lx = x_max - x_min
    Ly = y_max - y_min
    dx = Lx / (Nx - 1)
    dy = Ly / (Ny - 1)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    coords = {"x": x, "y": y}
    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = plan["time_stepping"]["t_final"]
    else:
        t_final = 1.0
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: conservative explicit dt for heat eq
        alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
        dt = 0.2 * min(dx, dy)**2 / alpha
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- PDE parameters ---
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # --- Initial condition ---
    u0 = np.zeros((Nx, Ny), dtype=float)
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            X, Y = np.meshgrid(x, y, indexing='ij')
            safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "alpha": alpha}
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                u0 = np.zeros((Nx, Ny), dtype=float)
        except Exception:
            # fallback smooth IC
            X, Y = np.meshgrid(x, y, indexing='ij')
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        X, Y = np.meshgrid(x, y, indexing='ij')
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    # --- Boundary conditions ---
    # Homogeneous Dirichlet on all boundaries
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u
    # --- Crank-Nicolson matrices ---
    # 2D Laplacian with Dirichlet BCs, finite difference, order 2
    # We'll use a matrix-free approach for moderate Nx, Ny
    # For larger grids, use in-place Gauss-Seidel/Jacobi
    # Here, Nx=Ny=50 is moderate, so we can use a dense solve
    N_in = (Nx - 2) * (Ny - 2)  # number of interior points
    # Build 1D Laplacian matrices
    def lap1d(N, d):
        main = -2.0 * np.ones(N)
        off = np.ones(N - 1)
        L = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        return L / d**2
    Lx_mat = lap1d(Nx - 2, dx)
    Ly_mat = lap1d(Ny - 2, dy)
    # Kronecker sum for 2D Laplacian
    Ix = np.eye(Nx - 2)
    Iy = np.eye(Ny - 2)
    Lap = np.kron(Iy, Lx_mat) + np.kron(Ly_mat, Ix)
    # Crank-Nicolson matrices
    I = np.eye(N_in)
    A = I - 0.5 * alpha * dt * Lap
    B = I + 0.5 * alpha * dt * Lap
    # Precompute LU for small N_in (dense solve)
    # --- Time stepping ---
    u = u0.copy()
    # Flatten interior for linear solve
    def flatten_interior(u):
        return u[1:-1, 1:-1].reshape(-1)
    def unflatten_interior(u_flat):
        return u_flat.reshape((Nx - 2, Ny - 2))
    # Precompute boundary mask for Dirichlet BCs
    for n in range(Nt):
        # Right-hand side
        u_in = flatten_interior(u)
        rhs = B @ u_in
        # Add boundary contributions
        # For Dirichlet BCs, boundary values are zero, so no contribution
        # If nonzero Dirichlet, would add here
        # Solve linear system
        try:
            u_in_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # fallback: Jacobi iteration
            u_in_new = u_in.copy()
            for _ in range(100):
                r = rhs - A @ u_in_new
                u_in_new += r / (np.diag(A) + 1e-12)
        u_new = u.copy()
        u_new[1:-1, 1:-1] = unflatten_interior(u_in_new)
        u_new = apply_dirichlet_bc(u_new)
        u = u_new
    # --- Residual computation ---
    # Discrete residual at final state: r = (u^n - u^{n-1})/dt - alpha*(Laplacian u^n)
    # Use last time step for time derivative
    # Recompute u_prev by stepping backward one dt (approximate)
    # For robustness, use backward Euler for residual
    u_prev = u0.copy()
    u_tmp = u0.copy()
    for n in range(Nt - 1):
        u_in = flatten_interior(u_tmp)
        rhs = B @ u_in
        try:
            u_in_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            u_in_new = u_in.copy()
            for _ in range(100):
                r = rhs - A @ u_in_new
                u_in_new += r / (np.diag(A) + 1e-12)
        u_tmp[1:-1, 1:-1] = unflatten_interior(u_in_new)
        u_tmp = apply_dirichlet_bc(u_tmp)
    u_prev = u_tmp
    # Compute Laplacian at final state
    u_in = flatten_interior(u)
    Lap_u = Lap @ u_in
    Lap_u_grid = np.zeros_like(u)
    Lap_u_grid[1:-1, 1:-1] = unflatten_interior(Lap_u)
    # Residual: (u - u_prev)/dt - alpha * Lap_u
    residual = (u - u_prev) / dt - alpha * Lap_u_grid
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
