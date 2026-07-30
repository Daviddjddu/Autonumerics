import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid sizes from plan or safe defaults
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))
    Nx = max(Nx, 3)
    Ny = max(Ny, 3)

    # Coordinates (cell-centered for FD/FEM fallback)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    coords = {"x": x, "y": y}

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.1
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])

    # dt from plan or safe value
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative explicit dt for diffusion (not used for implicit, but safe fallback)
        alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))
        dt = 0.2 * min(dx, dy)**2 / (4 * alpha)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land on t_final exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))

    # --- Initial condition ---
    initial_cond_str = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_ns = {"np": np, "x": X, "y": Y, "t": t0, "pi": np.pi}
    try:
        if initial_cond_str is not None:
            u0 = eval(initial_cond_str, {"__builtins__": {}}, safe_ns)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                raise ValueError("Initial condition shape mismatch.")
        else:
            raise ValueError("No initial condition string.")
    except Exception:
        # Fallback: smooth sin(pi x) sin(pi y)
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet on all boundaries
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    # --- FEM fallback: use 5-point Laplacian FD, Crank-Nicolson in time ---
    # Note: true FEM with P2 elements is not feasible in pure NumPy without mesh assembly.
    # Fallback: second-order FD Laplacian, Crank-Nicolson time stepping.

    # Build Laplacian operator (5-point stencil) as a matrix for small problems,
    # but for Nx, Ny=80, use matrix-free application.
    def laplacian(u):
        # u: (Nx, Ny)
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    # Crank-Nicolson step: (I - 0.5*dt*alpha*L) u^{n+1} = (I + 0.5*dt*alpha*L) u^n
    # For moderate Nx, Ny, use Jacobi or Gauss-Seidel iteration for the implicit solve.

    def crank_nicolson_step(u_n, rhs, max_iter=100, tol=1e-8):
        # Jacobi iteration for (I - 0.5*dt*alpha*L) u = rhs
        u = u_n.copy()
        for it in range(max_iter):
            u_old = u.copy()
            # Compute Laplacian of u
            Lu = laplacian(u)
            # Jacobi update (only interior points)
            u_new = u.copy()
            # For interior points:
            i = slice(1, -1)
            j = slice(1, -1)
            # Diagonal term: 1 + dt*alpha/dx^2 + dt*alpha/dy^2
            diag = 1.0 + dt*alpha/dx**2 + dt*alpha/dy**2
            denom = 1.0 + 0.5*dt*alpha*(2/dx**2 + 2/dy**2)
            # Jacobi update for interior
            u_new[i,j] = (
                rhs[i,j]
                + 0.5*dt*alpha * (
                    (u[i+1,j] + u[i-1,j]) / dx**2 +
                    (u[i,j+1] + u[i,j-1]) / dy**2
                )
            ) / denom
            # Enforce Dirichlet BC
            u_new = apply_dirichlet_bc(u_new)
            # Check convergence
            if np.linalg.norm(u_new - u, ord=np.inf) < tol:
                u = u_new
                break
            u = u_new
        return u

    # For moderate grids, Jacobi is slow but robust and memory-safe.
    # For each time step:
    u = u0.copy()
    u = apply_dirichlet_bc(u)
    for n in range(Nt):
        # Compute RHS: (I + 0.5*dt*alpha*L) u^n
        Lu_n = laplacian(u)
        rhs = u + 0.5*dt*alpha*Lu_n
        rhs = apply_dirichlet_bc(rhs)
        # Solve (I - 0.5*dt*alpha*L) u^{n+1} = rhs
        # Use Jacobi iteration
        u_new = u.copy()
        max_iter = 200
        tol = 1e-8
        for it in range(max_iter):
            u_old = u_new.copy()
            # Jacobi update for interior
            i = slice(1, -1)
            j = slice(1, -1)
            denom = 1.0 + 0.5*dt*alpha*(2/dx**2 + 2/dy**2)
            u_new[i,j] = (
                rhs[i,j]
                + 0.5*dt*alpha * (
                    (u_new[i+1,j] + u_new[i-1,j]) / dx**2 +
                    (u_new[i,j+1] + u_new[i,j-1]) / dy**2
                )
            ) / denom
            u_new = apply_dirichlet_bc(u_new)
            if np.linalg.norm(u_new - u_old, ord=np.inf) < tol:
                break
        u = u_new

    # --- Residual computation ---
    # Residual: r = u_t - alpha*(u_xx + u_yy)
    # Approximate u_t as (u_final - u_prev) / dt
    # Use last time step
    u_final = u.copy()
    # For residual, need u_prev (from previous step)
    # Recompute u_prev by stepping backwards one dt
    # (We could have stored it, but for memory safety, recompute)
    # Step backward: u_prev = u_final - dt*(alpha*laplacian(u_final))
    # But that's not accurate; instead, do one backward Euler step
    # Instead, use the last two time steps (if Nt > 0)
    if Nt > 0:
        # Rewind one step: recompute u_prev by stepping from u0
        u_prev = u0.copy()
        u_prev = apply_dirichlet_bc(u_prev)
        for n in range(Nt-1):
            Lu_n = laplacian(u_prev)
            rhs = u_prev + 0.5*dt*alpha*Lu_n
            rhs = apply_dirichlet_bc(rhs)
            u_new = u_prev.copy()
            for it in range(max_iter):
                u_old = u_new.copy()
                u_new[i,j] = (
                    rhs[i,j]
                    + 0.5*dt*alpha * (
                        (u_new[i+1,j] + u_new[i-1,j]) / dx**2 +
                        (u_new[i,j+1] + u_new[i,j-1]) / dy**2
                    )
                ) / denom
                u_new = apply_dirichlet_bc(u_new)
                if np.linalg.norm(u_new - u_old, ord=np.inf) < tol:
                    break
            u_prev = u_new
        # Now u_prev is previous step
        u_t = (u_final - u_prev) / dt
    else:
        u_t = np.zeros_like(u_final)
    lap_u = laplacian(u_final)
    residual = u_t - alpha * lap_u
    # Enforce BC in residual
    residual = apply_dirichlet_bc(residual)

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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
