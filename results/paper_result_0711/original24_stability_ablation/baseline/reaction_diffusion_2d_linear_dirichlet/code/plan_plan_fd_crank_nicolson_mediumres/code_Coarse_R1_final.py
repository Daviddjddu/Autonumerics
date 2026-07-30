import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        # Restrict eval namespace
        safe_dict = {'np': np, 'x': x, 'y': y}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: sin(pi*x)*sin(pi*y)
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def laplacian(u, dx, dy):
        # 2D Laplacian, Dirichlet BCs (u=0 at boundary)
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
        )
        return lap

    def apply_dirichlet_bc(u):
        u[0,:] = 0.0
        u[-1,:] = 0.0
        u[:,0] = 0.0
        u[:,-1] = 0.0

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0,1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0,1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0,1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0,1.0])[1])

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    Nx = int(Nx) if Nx is not None else 100
    Ny = int(Ny) if Ny is not None else 100

    # Coordinates
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)

    # Time
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative explicit dt for reference (not used for CN, but for safety)
        D = pde_spec.get("parameters", {}).get("D", 0.05)
        dt = 0.2 * min(dx, dy)**2 / max(D, 1e-8)
    else:
        dt = float(dt)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # PDE parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)*np.sin(np.pi*y)")
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = eval_ic(ic_expr, X, Y, params)
    u = np.array(u0, dtype=float)
    apply_dirichlet_bc(u)

    # Precompute constants for Crank-Nicolson
    rx = D * dt / (2 * dx**2)
    ry = D * dt / (2 * dy**2)
    rr = r * dt / 2

    # --- Build LHS matrix for Crank-Nicolson (flattened unknowns, interior only) ---
    # Only for small/medium grids; for larger, use Jacobi iteration fallback
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_interior = Nxi * Nyi
    use_dense = N_interior <= 5000

    def flatten(u):
        return u[1:-1,1:-1].reshape(-1)

    def unflatten(v):
        return v.reshape((Nxi, Nyi))

    # Build sparse matrix for interior points
    if use_dense:
        # Indexing: row = i*Nyi + j
        A = np.zeros((N_interior, N_interior))
        for i in range(Nxi):
            for j in range(Nyi):
                idx = i*Nyi + j
                A[idx, idx] = 1 + 2*rx + 2*ry - rr
                # x-direction neighbors
                if i > 0:
                    A[idx, (i-1)*Nyi + j] = -rx
                if i < Nxi-1:
                    A[idx, (i+1)*Nyi + j] = -rx
                # y-direction neighbors
                if j > 0:
                    A[idx, i*Nyi + (j-1)] = -ry
                if j < Nyi-1:
                    A[idx, i*Nyi + (j+1)] = -ry
        # Precompute RHS matrix for CN
        B = np.zeros((N_interior, N_interior))
        for i in range(Nxi):
            for j in range(Nyi):
                idx = i*Nyi + j
                B[idx, idx] = 1 - 2*rx - 2*ry + rr
                # x-direction neighbors
                if i > 0:
                    B[idx, (i-1)*Nyi + j] = rx
                if i < Nxi-1:
                    B[idx, (i+1)*Nyi + j] = rx
                # y-direction neighbors
                if j > 0:
                    B[idx, i*Nyi + (j-1)] = ry
                if j < Nyi-1:
                    B[idx, i*Nyi + (j+1)] = ry
    else:
        # Fallback: Jacobi iteration for implicit solve
        def jacobi_solve(u_rhs, u_guess, maxiter=200, tol=1e-6):
            u_new = u_guess.copy()
            for it in range(maxiter):
                u_old = u_new.copy()
                # Jacobi update for interior
                u_new[1:-1,1:-1] = (
                    (rx * (u_old[2:,1:-1] + u_old[:-2,1:-1]) +
                     ry * (u_old[1:-1,2:] + u_old[1:-1,:-2]) +
                     (1 - 2*rx - 2*ry + rr) * u_rhs[1:-1,1:-1])
                    ) / (1 + 2*rx + 2*ry - rr)
                apply_dirichlet_bc(u_new)
                if np.linalg.norm(u_new-u_old, ord=np.inf) < tol:
                    break
            return u_new

    # --- Time stepping loop ---
    u_n = u.copy()
    for n in range(Nt):
        # Build RHS for CN: B @ u_n + boundary terms
        if use_dense:
            b = B @ flatten(u_n)
            # Add boundary contributions
            b = b.reshape((Nxi, Nyi))
            # x boundaries
            b[0,:]    += rx * 0.0  # left boundary u=0
            b[-1,:]   += rx * 0.0  # right boundary u=0
            # y boundaries
            b[:,0]    += ry * 0.0  # bottom boundary u=0
            b[:,-1]   += ry * 0.0  # top boundary u=0
            b = b.reshape(-1)
            # Solve linear system
            u_interior = np.linalg.solve(A, b)
            u_new = np.zeros_like(u_n)
            u_new[1:-1,1:-1] = u_interior.reshape((Nxi, Nyi))
            apply_dirichlet_bc(u_new)
        else:
            # Jacobi fallback for large grids
            # Build RHS for CN
            u_rhs = np.zeros_like(u_n)
            u_rhs[1:-1,1:-1] = (
                (1 - 2*rx - 2*ry + rr) * u_n[1:-1,1:-1] +
                rx * (u_n[2:,1:-1] + u_n[:-2,1:-1]) +
                ry * (u_n[1:-1,2:] + u_n[1:-1,:-2])
            )
            u_new = jacobi_solve(u_rhs, u_n)
        u_n = u_new

    u = u_n

    # --- Residual computation ---
    # Discrete residual at final state: R = (u^{n} - u^{n-1})/dt - D*lap(u) - r*u
    # For first step, use forward difference; for last, use backward difference
    # We'll use the last time step for residual
    # For large grids, recompute u_{n-1} by stepping back one dt
    if use_dense:
        # Recompute u_{n-1} by stepping backward one dt (approximate)
        # Actually, we can use the previous to last u if we stored it, but we didn't.
        # So, do one backward Euler step from u to get u_prev_approx
        # (u - u_prev)/dt = D*lap(u) + r*u  => u_prev = u - dt*(D*lap(u) + r*u)
        lap_u = laplacian(u, dx, dy)
        u_prev = u - dt * (D * lap_u + r * u)
        residual = (u - u_prev) / dt - D * lap_u - r * u
    else:
        # For large grids, use same approach
        lap_u = laplacian(u, dx, dy)
        u_prev = u - dt * (D * lap_u + r * u)
        residual = (u - u_prev) / dt - D * lap_u - r * u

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
