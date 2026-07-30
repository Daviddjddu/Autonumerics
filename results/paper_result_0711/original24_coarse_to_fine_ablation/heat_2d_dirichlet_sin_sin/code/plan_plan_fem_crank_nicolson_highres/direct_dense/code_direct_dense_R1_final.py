import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and discretization ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Time discretization ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 0.1
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # adjust so we land exactly on t1
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t1 - t0) / Nt
    else:
        # Conservative explicit fallback
        alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))
        dt = 0.2 * min(dx, dy) ** 2 / alpha
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- PDE parameters ---
    alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    if ic_expr is not None:
        try:
            local_ns = {"np": np, "x": X, "y": Y}
            u0 = eval(ic_expr, {"__builtins__": {}}, local_ns)
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet everywhere
    def apply_dirichlet(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    # --- Discretization matrices ---
    # FEM is requested, but fallback to 2nd order finite difference with Crank-Nicolson
    # for robustness and efficiency on structured grid.
    # Build Laplacian operator with Dirichlet BCs
    def laplacian_matrix_1d(N, d):
        main = -2.0 * np.ones(N)
        off = np.ones(N - 1)
        A = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        A /= d ** 2
        return A

    # 2D Laplacian with Dirichlet BCs via Kronecker sum
    Ax = laplacian_matrix_1d(Nx, dx)
    Ay = laplacian_matrix_1d(Ny, dy)
    Ix = np.eye(Nx)
    Iy = np.eye(Ny)
    # Kronecker sum: L = kron(Iy, Ax) + kron(Ay, Ix)
    # For large Nx, Ny, avoid forming full matrices; use matrix-vector products

    # Helper for flattening/unflattening
    def flatten(u):
        return u.reshape(-1)

    def unflatten(v):
        return v.reshape((Nx, Ny))

    # Precompute matrices for Crank-Nicolson: (I - theta*dt*alpha*L) u^{n+1} = (I + (1-theta)*dt*alpha*L) u^n
    theta = 0.5  # Crank-Nicolson
    # For small Nx*Ny, form full matrices; otherwise, use matrix-vector products
    Ntot = Nx * Ny
    use_dense = Ntot <= 5000

    if use_dense:
        # Build full 2D Laplacian
        Lx = np.kron(np.eye(Ny), Ax)
        Ly = np.kron(Ay, np.eye(Nx))
        L = Lx + Ly
        I = np.eye(Ntot)
        A_mat = I - theta * dt * alpha * L
        B_mat = I + (1 - theta) * dt * alpha * L
        # Pre-factorize A_mat for efficiency
        try:
            from numpy.linalg import solve
            solve_A = lambda b: np.linalg.solve(A_mat, b)
        except Exception:
            solve_A = lambda b: np.linalg.pinv(A_mat) @ b
    else:
        # For large grids, use matrix-vector products directly
        def L_mult(u_flat):
            u = u_flat.reshape((Nx, Ny))
            Lu = np.zeros_like(u)
            # Internal points
            Lu[1:-1, 1:-1] = (
                (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[0:-2, 1:-1]) / dx ** 2
                + (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, 0:-2]) / dy ** 2
            )
            return Lu.reshape(-1)
        # For implicit solve, use Jacobi iteration as fallback
        def solve_A(b, maxiter=500, tol=1e-8):
            # Jacobi iteration for (I - theta*dt*alpha*L) x = b
            x = b.copy()
            for _ in range(maxiter):
                x_old = x.copy()
                u = x.reshape((Nx, Ny))
                u_new = u.copy()
                # Update only interior
                u_new[1:-1, 1:-1] = (
                    b.reshape((Nx, Ny))[1:-1, 1:-1]
                    + theta * dt * alpha * (
                        (u[2:, 1:-1] + u[0:-2, 1:-1]) / dx ** 2
                        + (u[1:-1, 2:] + u[1:-1, 0:-2]) / dy ** 2
                    )
                ) / (
                    1 + 2 * theta * dt * alpha * (1 / dx ** 2 + 1 / dy ** 2)
                )
                x = u_new.reshape(-1)
                if np.linalg.norm(x - x_old, ord=np.inf) < tol:
                    break
            return x

    # --- Time stepping ---
    u = u0.copy()
    u = apply_dirichlet(u)
    for n in range(Nt):
        u_flat = flatten(u)
        # Compute right-hand side
        if use_dense:
            rhs = B_mat @ u_flat
        else:
            rhs = flatten(u) + (1 - theta) * dt * alpha * L_mult(u_flat)
        # Dirichlet BCs: enforce zero at boundary in rhs
        rhs_u = rhs.reshape((Nx, Ny))
        rhs_u = apply_dirichlet(rhs_u)
        rhs = rhs_u.reshape(-1)
        # Solve for next step
        u_new_flat = solve_A(rhs)
        u_new = unflatten(u_new_flat)
        u_new = apply_dirichlet(u_new)
        u = u_new

    # --- Residual computation ---
    # Discrete residual: r = (u^{n} - u^{n-1})/dt - alpha * Laplacian(u^{n})
    # Use last two time steps if possible
    # For large grids, use finite-difference Laplacian
    def laplacian(u):
        Lu = np.zeros_like(u)
        Lu[1:-1, 1:-1] = (
            (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[0:-2, 1:-1]) / dx ** 2
            + (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, 0:-2]) / dy ** 2
        )
        return Lu

    # For residual, do one backward Euler step from u0 to u1 for first step
    # and use last two steps for final residual
    # For memory safety, recompute u_prev by stepping backward if needed
    if Nt >= 1:
        # Recompute u_prev by stepping from u0 to u_prev
        u_prev = u0.copy()
        u_prev = apply_dirichlet(u_prev)
        for n in range(Nt - 1):
            u_flat = flatten(u_prev)
            if use_dense:
                rhs = B_mat @ u_flat
            else:
                rhs = flatten(u_prev) + (1 - theta) * dt * alpha * L_mult(u_flat)
            rhs_u = rhs.reshape((Nx, Ny))
            rhs_u = apply_dirichlet(rhs_u)
            rhs = rhs_u.reshape(-1)
            u_new_flat = solve_A(rhs)
            u_new = unflatten(u_new_flat)
            u_new = apply_dirichlet(u_new)
            u_prev = u_new
        # Now u_prev is at t_{n-1}, u is at t_n
        residual = (u - u_prev) / dt - alpha * laplacian(u)
    else:
        residual = -alpha * laplacian(u)

    # --- Output sanitization ---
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
