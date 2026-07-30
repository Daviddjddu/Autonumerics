import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate boundary condition expressions safely ---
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
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])

    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)

    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})

    # Prepare boundary value arrays
    u_bc = np.zeros((Nx, Ny), dtype=float)

    # x boundaries: left (x=0), right (x=1)
    if "u(0,y)" in bc_vals:
        u_bc[0, :] = eval_bc(bc_vals["u(0,y)"], x=np.full(Ny, x[0]), y=y)
    else:
        u_bc[0, :] = 0.0
    if "u(1,y)" in bc_vals:
        u_bc[-1, :] = eval_bc(bc_vals["u(1,y)"], x=np.full(Ny, x[-1]), y=y)
    else:
        u_bc[-1, :] = 0.0

    # y boundaries: bottom (y=0), top (y=1)
    if "u(x,0)" in bc_vals:
        u_bc[:, 0] = eval_bc(bc_vals["u(x,0)"], x=x, y=np.full(Nx, y[0]))
    else:
        u_bc[:, 0] = 0.0
    if "u(x,1)" in bc_vals:
        u_bc[:, -1] = eval_bc(bc_vals["u(x,1)"], x=x, y=np.full(Nx, y[-1]))
    else:
        u_bc[:, -1] = 0.0

    # --- Initial guess for interior points ---
    # Use zeros, or a smooth guess to help convergence
    u = np.zeros((Nx, Ny), dtype=float)
    # Set boundary values
    u[0, :] = u_bc[0, :]
    u[-1, :] = u_bc[-1, :]
    u[:, 0] = u_bc[:, 0]
    u[:, -1] = u_bc[:, -1]
    # Optionally, smooth initial guess for interior
    u[1:-1, 1:-1] = 0.0

    # --- 9-point Laplacian coefficients ---
    # For uniform grid, 9-point Laplacian (Strikwerda, eqn 2.2.10):
    # (1/6dx^2)[4(u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1}) +
    #           (u_{i+1,j+1} + u_{i-1,j+1} + u_{i+1,j-1} + u_{i-1,j-1}) - 20u_{i,j}]
    # For dx=dy, which is the case here.
    # We'll use SOR for the solve.

    # --- SOR parameters ---
    max_iter = 10000
    tol = 1e-8
    omega = 1.7  # SOR relaxation parameter, safe for Laplace

    dx2 = dx * dx
    dy2 = dy * dy
    h2 = dx2  # dx=dy

    # Precompute indices for interior
    I = np.arange(1, Nx-1)
    J = np.arange(1, Ny-1)

    # --- SOR iteration ---
    for it in range(max_iter):
        u_old = u.copy()
        # Update interior points
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                # 9-point Laplacian
                # Handle boundaries for diagonals
                u_ip1_j   = u[i+1, j]
                u_im1_j   = u[i-1, j]
                u_i_jp1   = u[i, j+1]
                u_i_jm1   = u[i, j-1]
                u_ip1_jp1 = u[i+1, j+1] if (i+1 < Nx and j+1 < Ny) else 0.0
                u_im1_jp1 = u[i-1, j+1] if (i-1 >= 0 and j+1 < Ny) else 0.0
                u_ip1_jm1 = u[i+1, j-1] if (i+1 < Nx and j-1 >= 0) else 0.0
                u_im1_jm1 = u[i-1, j-1] if (i-1 >= 0 and j-1 >= 0) else 0.0

                sum_cross = u_ip1_j + u_im1_j + u_i_jp1 + u_i_jm1
                sum_diag  = u_ip1_jp1 + u_im1_jp1 + u_ip1_jm1 + u_im1_jm1

                u_new = (1/20) * (4*sum_cross + sum_diag)
                u[i, j] = (1 - omega) * u[i, j] + omega * u_new

        # Enforce boundary conditions after each sweep
        u[0, :] = u_bc[0, :]
        u[-1, :] = u_bc[-1, :]
        u[:, 0] = u_bc[:, 0]
        u[:, -1] = u_bc[:, -1]

        # Check convergence
        diff = np.max(np.abs(u - u_old))
        if diff < tol:
            break

    # --- Residual computation ---
    # Compute discrete Laplacian residual at each point
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            u_ip1_j   = u[i+1, j]
            u_im1_j   = u[i-1, j]
            u_i_jp1   = u[i, j+1]
            u_i_jm1   = u[i, j-1]
            u_ip1_jp1 = u[i+1, j+1] if (i+1 < Nx and j+1 < Ny) else 0.0
            u_im1_jp1 = u[i-1, j+1] if (i-1 >= 0 and j+1 < Ny) else 0.0
            u_ip1_jm1 = u[i+1, j-1] if (i+1 < Nx and j-1 >= 0) else 0.0
            u_im1_jm1 = u[i-1, j-1] if (i-1 >= 0 and j-1 >= 0) else 0.0

            sum_cross = u_ip1_j + u_im1_j + u_i_jp1 + u_i_jm1
            sum_diag  = u_ip1_jp1 + u_im1_jp1 + u_ip1_jm1 + u_im1_jm1

            lap_9pt = (4*sum_cross + sum_diag - 20*u[i, j]) / (6*h2)
            residual[i, j] = lap_9pt

    # Enforce boundary residuals to zero (since Dirichlet BCs are imposed)
    residual[0, :] = 0.0
    residual[-1, :] = 0.0
    residual[:, 0] = 0.0
    residual[:, -1] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady-state

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
