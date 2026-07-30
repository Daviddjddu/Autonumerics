import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev collocation points and differentiation matrix ---
    def cheb(N, a, b):
        if N == 1:
            x = np.array([0.])
            D = np.array([[0.]])
            return x, D
        k = np.arange(N)
        x = np.cos(np.pi * k / (N - 1))
        x_mapped = 0.5 * (b - a) * x + 0.5 * (b + a)
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x, (N, 1)).T
        dX = X - X.T + np.eye(N)
        D = (np.outer(c, 1 / c)) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        # Scale for [a,b]
        D = 2.0 / (b - a) * D
        return x_mapped, D

    # --- Extract parameters ---
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.5))
    drift_rate = float(params.get("drift_rate", 1.0))
    L = float(params.get("L", 6.0))
    domain = pde_spec.get("domain", {})
    x_min = float(domain.get("x_min", -L))
    x_max = float(domain.get("x_max", L))
    y_min = float(domain.get("y_min", -L))
    y_max = float(domain.get("y_max", L))

    # --- Grid sizes ---
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 64))
    Ny = int(spatial_disc.get("Ny", 64))

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    t_final = float(time_stepping.get("t_final", t1))
    # Use explicit t_span if present
    t_final = float(t1)
    dt = float(dt_plan) if dt_plan is not None else 0.005
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Chebyshev grids and differentiation matrices ---
    x, Dx = cheb(Nx, x_min, x_max)
    y, Dy = cheb(Ny, y_min, y_max)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
        else:
            raise Exception
    except Exception:
        u0 = np.sin(np.pi * X / (x_max - x_min)) * np.sin(np.pi * Y / (y_max - y_min))

    u = u0.copy()

    # --- Boundary condition (Dirichlet, time-dependent) ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_val_expr = None
    if isinstance(bc.get("values", {}), dict):
        for k, v in bc["values"].items():
            if "rho" in k:
                bc_val_expr = v
                break

    def eval_bc(Xb, Yb, t):
        # The boundary condition uses sigma2_t = 1 + 2*D*t
        sigma2_t = 1 + 2 * D * t
        safe_dict = {"np": np, "x": Xb, "y": Yb, "t": t, "sigma2_t": sigma2_t}
        try:
            if bc_val_expr is not None:
                val = eval(bc_val_expr, safe_dict)
            else:
                raise Exception
        except Exception:
            val = np.zeros_like(Xb)
        return val

    # --- Precompute differentiation matrices for 2D operators ---
    Ix = np.eye(Nx)
    Iy = np.eye(Ny)
    Dx2 = Dx @ Dx
    Dy2 = Dy @ Dy

    # For Kronecker products
    def kron2(A, B):
        return np.kron(A, B)

    # --- Flattening/unflattening ---
    def flatten(U):
        return U.reshape(Nx * Ny)

    def unflatten(uvec):
        return uvec.reshape((Nx, Ny))

    # --- Build the linear operator for backward Euler ---
    # The PDE: u_t = D*(u_xx + u_yy) + drift_rate * ((x u)_x + (y u)_y)
    # (x u)_x = u + x u_x, (y u)_y = u + y u_y
    # So: u_t = D*(u_xx + u_yy) + drift_rate*(2u + x u_x + y u_y)
    #      = D*(u_xx + u_yy) + drift_rate*2u + drift_rate*x u_x + drift_rate*y u_y

    # Construct multiplication matrices for x and y
    Xmat = np.diag(x)
    Ymat = np.diag(y)

    # 1D derivative matrices
    Dx1 = Dx
    Dy1 = Dy

    # 2D operators via Kronecker products
    # Laplacian
    L_lap = kron2(Dx2, Iy) + kron2(Ix, Dy2)
    # x * d/dx
    L_xdux = kron2(Xmat @ Dx1, Iy)
    # y * d/dy
    L_yduy = kron2(Ix, Ymat @ Dy1)
    # Identity
    I2 = np.eye(Nx * Ny)

    # Drift_rate * 2u term
    L_2u = 2 * I2

    # Full operator
    L = D * L_lap + drift_rate * (L_2u + L_xdux + L_yduy)

    # --- Time stepping: Backward Euler ---
    # (I - dt*L) u^{n+1} = u^n + dt*bc_rhs
    # For Dirichlet BC, enforce boundary values at each step

    # Identify boundary indices
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    interior_mask = ~boundary_mask
    interior_idx = np.where(interior_mask.ravel())[0]
    boundary_idx = np.where(boundary_mask.ravel())[0]

    # Precompute boundary index arrays for each side
    sides = {
        'left': (0, slice(None)),
        'right': (-1, slice(None)),
        'bottom': (slice(None), 0),
        'top': (slice(None), -1)
    }

    # For small 2D grids (Nx*Ny <= 4096), we can use dense linear algebra
    # Otherwise, fallback to explicit Euler (not needed here)
    A = I2 - dt * L

    # For Dirichlet BC, enforce boundary values by modifying A and rhs at each step
    # At boundary points, set row to zero except diagonal, set diagonal to 1

    # Precompute A_mod for boundary enforcement
    A_mod = A.copy()
    for idx in boundary_idx:
        A_mod[idx, :] = 0.0
        A_mod[idx, idx] = 1.0

    # --- Time stepping loop ---
    u_vec = flatten(u)
    for n in range(Nt):
        t_now = t_array[n + 1]
        # Compute boundary values at t_now
        u_bc = np.zeros((Nx, Ny))
        # Left and right
        u_bc[0, :] = eval_bc(X[0, :], Y[0, :], t_now)
        u_bc[-1, :] = eval_bc(X[-1, :], Y[-1, :], t_now)
        # Bottom and top
        u_bc[:, 0] = eval_bc(X[:, 0], Y[:, 0], t_now)
        u_bc[:, -1] = eval_bc(X[:, -1], Y[:, -1], t_now)
        u_bc_vec = flatten(u_bc)
        # Right-hand side
        rhs = u_vec.copy()
        # Enforce Dirichlet BC in rhs
        rhs[boundary_idx] = u_bc_vec[boundary_idx]
        # Solve linear system
        try:
            u_vec_new = np.linalg.solve(A_mod, rhs)
        except Exception:
            # Fallback: explicit Euler for this step (should not happen for Nx=64)
            u_vec_new = u_vec + dt * (L @ u_vec)
            u_vec_new[boundary_idx] = u_bc_vec[boundary_idx]
        u_vec = u_vec_new

    u = unflatten(u_vec)

    # --- Residual computation ---
    # Compute residual at final state: r = (u^{n+1} - u^n)/dt - L u^{n+1}
    # For residual, use backward difference for time derivative
    # Recompute u_prev (u at previous step)
    # For robustness, do one step backward Euler from final state
    u_prev_vec = flatten(u)
    t_prev = t_array[-2]
    # Compute boundary values at t_prev
    u_bc_prev = np.zeros((Nx, Ny))
    u_bc_prev[0, :] = eval_bc(X[0, :], Y[0, :], t_prev)
    u_bc_prev[-1, :] = eval_bc(X[-1, :], Y[-1, :], t_prev)
    u_bc_prev[:, 0] = eval_bc(X[:, 0], Y[:, 0], t_prev)
    u_bc_prev[:, -1] = eval_bc(X[:, -1], Y[:, -1], t_prev)
    u_bc_prev_vec = flatten(u_bc_prev)
    rhs_prev = u_prev_vec.copy()
    rhs_prev[boundary_idx] = u_bc_prev_vec[boundary_idx]
    try:
        u_prev_vec = np.linalg.solve(A_mod, rhs_prev)
    except Exception:
        u_prev_vec = u_prev_vec + dt * (L @ u_prev_vec)
        u_prev_vec[boundary_idx] = u_bc_prev_vec[boundary_idx]
    # Residual: (u - u_prev)/dt - L u
    u_vec_final = flatten(u)
    res_vec = (u_vec_final - u_prev_vec) / dt - (L @ u_vec_final)
    residual = unflatten(res_vec)
    # Enforce zero residual at boundary (since Dirichlet BC is imposed)
    residual[boundary_mask] = 0.0

    # --- Output coordinates ---
    coords = {"x": x, "y": y}

    # --- Sanitize output ---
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
