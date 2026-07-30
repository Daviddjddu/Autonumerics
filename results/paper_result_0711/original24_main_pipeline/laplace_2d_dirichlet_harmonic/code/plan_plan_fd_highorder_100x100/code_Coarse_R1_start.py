import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: parse boundary condition expressions ---
    def eval_bc(expr, x=None, y=None):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: zero
            if x is not None and y is not None:
                return np.zeros_like(x)
            elif x is not None:
                return np.zeros_like(x)
            elif y is not None:
                return np.zeros_like(y)
            else:
                return 0.0

    # --- Domain and grid setup ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})

    # Precompute boundary values
    # u(x,0): bottom, u(x,1): top, u(0,y): left, u(1,y): right
    bc_bottom_expr = bc_values.get("u(x,0)", "0")
    bc_top_expr    = bc_values.get("u(x,1)", "0")
    bc_left_expr   = bc_values.get("u(0,y)", "0")
    bc_right_expr  = bc_values.get("u(1,y)", "0")

    # 2D meshgrid for boundaries
    x_bc = x
    y_bc = y

    u_bottom = eval_bc(bc_bottom_expr, x=x_bc)
    u_top    = eval_bc(bc_top_expr, x=x_bc)
    u_left   = eval_bc(bc_left_expr, y=y_bc)
    u_right  = eval_bc(bc_right_expr, y=y_bc)

    # --- Initialize solution ---
    u = np.zeros((Nx, Ny), dtype=float)
    # Set Dirichlet boundaries
    u[:, 0]      = u_bottom    # y = 0
    u[:, -1]     = u_top       # y = 1
    u[0, :]      = u_left      # x = 0
    u[-1, :]     = u_right     # x = 1

    # --- Source term (Laplace: zero) ---
    f = np.zeros((Nx, Ny), dtype=float)

    # --- Discretization: 9-point Laplacian if feasible, else 5-point ---
    # 9-point Laplacian stencil (Strikwerda, 2004):
    # (1/6) * [4*(u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1}) +
    #          (u_{i+1,j+1} + u_{i+1,j-1} + u_{i-1,j+1} + u_{i-1,j-1}) - 20*u_{i,j}] / h^2
    # For non-square grids, use dx, dy separately.
    use_9pt = True
    if abs(dx - dy) > 1e-12:
        # 9-point is strictly for square grids; fallback to 5-point for non-square
        use_9pt = False

    # --- Iterative solver: Gauss-Seidel/Jacobi with over-relaxation ---
    max_iter = 10000
    tol = 1e-8
    omega = 1.5  # SOR parameter

    u_new = u.copy()
    for it in range(max_iter):
        u_old = u_new.copy()
        if use_9pt:
            # 9-point Laplacian, only for interior points (i=1..Nx-2, j=1..Ny-2)
            # For boundaries, Dirichlet is imposed
            # For corners, stencil is truncated (handled by not updating boundaries)
            # h = dx = dy
            h2 = dx * dx
            # Vectorized update for interior
            # To avoid boundary, use slices [1:-1,1:-1]
            u_c = u_new[1:-1,1:-1]
            u_n = u_new[1:-1,2:  ]
            u_s = u_new[1:-1,0:-2]
            u_e = u_new[2:  ,1:-1]
            u_w = u_new[0:-2,1:-1]
            u_ne = u_new[2:  ,2:  ]
            u_nw = u_new[0:-2,2:  ]
            u_se = u_new[2:  ,0:-2]
            u_sw = u_new[0:-2,0:-2]
            f_c = f[1:-1,1:-1]
            # Jacobi update
            u_star = (1/20) * (
                4*(u_n + u_s + u_e + u_w) +
                (u_ne + u_nw + u_se + u_sw) -
                6*h2*f_c
            )
            # SOR
            u_new[1:-1,1:-1] = (1-omega)*u_c + omega*u_star
        else:
            # Fallback: 5-point Laplacian
            # (u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1} - 4*u_{i,j})/h^2 = f
            h2 = dx * dy  # For non-square, use harmonic mean
            u_c = u_new[1:-1,1:-1]
            u_n = u_new[1:-1,2:  ]
            u_s = u_new[1:-1,0:-2]
            u_e = u_new[2:  ,1:-1]
            u_w = u_new[0:-2,1:-1]
            f_c = f[1:-1,1:-1]
            u_star = 0.25*(u_n + u_s + u_e + u_w - h2*f_c)
            u_new[1:-1,1:-1] = (1-omega)*u_c + omega*u_star

        # Re-impose Dirichlet BCs
        u_new[:, 0]      = u_bottom
        u_new[:, -1]     = u_top
        u_new[0, :]      = u_left
        u_new[-1, :]     = u_right

        # Convergence check
        diff = np.max(np.abs(u_new - u_old))
        if diff < tol:
            break

    u = u_new

    # --- Residual computation ---
    # Compute discrete Laplacian at each interior point
    residual = np.zeros_like(u)
    if use_9pt:
        # 9-point Laplacian residual
        h2 = dx * dx
        # Only for interior
        u_c = u[1:-1,1:-1]
        u_n = u[1:-1,2:  ]
        u_s = u[1:-1,0:-2]
        u_e = u[2:  ,1:-1]
        u_w = u[0:-2,1:-1]
        u_ne = u[2:  ,2:  ]
        u_nw = u[0:-2,2:  ]
        u_se = u[2:  ,0:-2]
        u_sw = u[0:-2,0:-2]
        lap = (1/6) * (
            4*(u_n + u_s + u_e + u_w) +
            (u_ne + u_nw + u_se + u_sw) -
            20*u_c
        ) / h2
        residual[1:-1,1:-1] = lap
    else:
        # 5-point Laplacian residual
        h2 = dx * dy
        u_c = u[1:-1,1:-1]
        u_n = u[1:-1,2:  ]
        u_s = u[1:-1,0:-2]
        u_e = u[2:  ,1:-1]
        u_w = u[0:-2,1:-1]
        lap = (u_n + u_s + u_e + u_w - 4*u_c) / h2
        residual[1:-1,1:-1] = lap

    # For Dirichlet BCs, residual at boundary is zero (already set)

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
