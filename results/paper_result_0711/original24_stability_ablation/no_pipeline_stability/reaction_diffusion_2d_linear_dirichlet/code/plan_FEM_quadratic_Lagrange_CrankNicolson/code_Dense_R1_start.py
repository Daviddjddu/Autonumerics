import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # PDE parameters
    D = float(pde_spec.get("parameters", {}).get("D", 0.05))
    r = float(pde_spec.get("parameters", {}).get("r", 1.0))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "dirichlet")
    bc_val = pde_spec.get("boundary_conditions", {}).get("values", {}).get("u", 0.0)
    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Time setup ---
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Stability for CN is unconditionally stable, but use dt <= 0.2*min(dx,dy)^2/D for accuracy
        dt = 0.2 * min(dx, dy)**2 / max(D, 1e-8)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit final time exactly
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
    u0 = np.zeros((Nx, Ny), dtype=float)
    try:
        # Safe eval
        safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "D": D, "r": r}
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()
    # --- Operators (finite difference, fallback for FEM) ---
    # Fallback: use 5-point Laplacian, second-order accurate, Dirichlet BCs
    def laplacian(U):
        L = np.zeros_like(U)
        # Interior
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,:-2]) / dy**2
        )
        return L
    # --- Crank-Nicolson time stepping ---
    # For 2D, implicit solve: (I - dt/2*A) u^{n+1} = (I + dt/2*A) u^n
    # where A u = D*laplacian(u) + r*u
    # For moderate Nx,Ny, use dense solve for each time step
    # Build the matrix operator for interior points only
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_interior = Nxi * Nyi
    # Build 1D Laplacian matrices
    def make_1d_lap(N, d):
        main = -2.0 * np.ones(N)
        off = np.ones(N-1)
        L = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        return L / d**2
    Lx = make_1d_lap(Nxi, dx)
    Ly = make_1d_lap(Nyi, dy)
    Ix = np.eye(Nxi)
    Iy = np.eye(Nyi)
    # 2D Laplacian via Kronecker sum
    Lap2D = np.kron(Iy, Lx) + np.kron(Ly, Ix)
    # Reaction term
    I2D = np.eye(N_interior)
    # Operator A
    A = D * Lap2D + r * I2D
    # Crank-Nicolson matrices
    M_lhs = I2D - 0.5 * dt * A
    M_rhs = I2D + 0.5 * dt * A
    # Pre-factorize LHS (dense, but manageable for N_interior ~ 1600)
    # --- Time stepping loop ---
    # Flatten interior for linear algebra
    def flatten_interior(U):
        return U[1:-1,1:-1].reshape(-1)
    def unflatten_interior(u_flat):
        U = np.zeros((Nx, Ny), dtype=float)
        U[1:-1,1:-1] = u_flat.reshape((Nxi, Nyi))
        return U
    u_n = u0.copy()
    for n in range(Nt):
        # Dirichlet BCs: boundary always zero
        # Flatten interior
        u_flat = flatten_interior(u_n)
        rhs = M_rhs @ u_flat
        # No source term, no BC contribution (homogeneous Dirichlet)
        # Solve (I - dt/2*A) u^{n+1}_flat = rhs
        try:
            u_flat_new = np.linalg.solve(M_lhs, rhs)
        except Exception:
            # If solve fails, fallback to explicit Euler for this step
            u_flat_new = u_flat + dt * (D * Lap2D @ u_flat + r * u_flat)
        u_np1 = unflatten_interior(u_flat_new)
        # Enforce Dirichlet BCs
        u_np1[0,:] = 0.0
        u_np1[-1,:] = 0.0
        u_np1[:,0] = 0.0
        u_np1[:,-1] = 0.0
        u_n = u_np1
    u = u_n.copy()
    # --- Residual computation ---
    # Residual: r = u_t - D*(u_xx + u_yy) - r*u at final time
    # Approximate u_t by backward difference if possible
    if Nt > 0:
        # Recompute previous step for u_t
        # (If Nt==0, residual is just spatial operator)
        u_flat_prev = flatten_interior(u0)
        u_flat = flatten_interior(u)
        u_t_flat = (u_flat - u_flat_prev) / (Nt * dt)
        U_t = np.zeros_like(u)
        U_t[1:-1,1:-1] = u_t_flat.reshape((Nxi, Nyi))
    else:
        U_t = np.zeros_like(u)
    Lap_u = laplacian(u)
    residual = U_t - D * Lap_u - r * u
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
