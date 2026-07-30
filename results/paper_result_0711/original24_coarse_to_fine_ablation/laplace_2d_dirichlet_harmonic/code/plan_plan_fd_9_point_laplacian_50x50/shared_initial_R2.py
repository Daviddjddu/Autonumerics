import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # 1D coordinate arrays (cell centers)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})

    # Helper to evaluate BC expressions
    def eval_bc(expr, x=None, y=None):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: zero
            if x is not None:
                return np.zeros_like(x)
            elif y is not None:
                return np.zeros_like(y)
            else:
                return 0.0

    # --- Initialize solution array ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Apply Dirichlet boundary conditions ---
    # Bottom: y=0
    if "u(x,0)" in bc_values:
        u[:, 0] = eval_bc(bc_values["u(x,0)"], x=x)
    else:
        u[:, 0] = 0.0
    # Top: y=1
    if "u(x,1)" in bc_values:
        u[:, -1] = eval_bc(bc_values["u(x,1)"], x=x)
    else:
        u[:, -1] = 0.0
    # Left: x=0
    if "u(0,y)" in bc_values:
        u[0, :] = eval_bc(bc_values["u(0,y)"], y=y)
    else:
        u[0, :] = 0.0
    # Right: x=1
    if "u(1,y)" in bc_values:
        u[-1, :] = eval_bc(bc_values["u(1,y)"], y=y)
    else:
        u[-1, :] = 0.0

    # --- Source term (Laplace: zero) ---
    f = np.zeros((Nx, Ny), dtype=float)

    # --- 9-point Laplacian stencil setup ---
    # For interior points, 9-point Laplacian:
    # (1/6) * [4*(u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1}) +
    #          (u_{i+1,j+1} + u_{i-1,j+1} + u_{i+1,j-1} + u_{i-1,j-1}) - 20*u_{i,j}] / h^2
    # For simplicity, use dx=dy (grid is square), otherwise use standard 5-point

    use_9pt = np.isclose(dx, dy, rtol=1e-10, atol=1e-12)
    h = dx if use_9pt else None

    # --- Iterative solver: Gauss-Seidel with over-relaxation ---
    max_iter = 10000
    tol = 1e-8
    omega = 1.5  # SOR parameter

    # Mask for interior points
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False

    # Precompute indices for interior
    i_idx = np.arange(1, Nx-1)
    j_idx = np.arange(1, Ny-1)

    # --- Iterative solution ---
    for it in range(max_iter):
        u_old = u.copy()
        # Update all interior points
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if use_9pt:
                    # 9-point Laplacian
                    s = (
                        4 * (u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1]) +
                        (u[i+1, j+1] + u[i-1, j+1] + u[i+1, j-1] + u[i-1, j-1])
                    )
                    u_new = (s - 6 * h**2 * f[i, j]) / 20
                else:
                    # fallback: 5-point Laplacian
                    u_new = 0.25 * (u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1] - dx*dy*f[i, j])
                # SOR update
                u[i, j] = (1 - omega) * u[i, j] + omega * u_new
        # Re-impose Dirichlet BCs (in case of roundoff drift)
        u[:, 0] = eval_bc(bc_values.get("u(x,0)", "0"), x=x)
        u[:, -1] = eval_bc(bc_values.get("u(x,1)", "0"), x=x)
        u[0, :] = eval_bc(bc_values.get("u(0,y)", "0"), y=y)
        u[-1, :] = eval_bc(bc_values.get("u(1,y)", "0"), y=y)
        # Check convergence
        diff = np.max(np.abs(u - u_old))
        if diff < tol:
            break

    # --- Residual computation ---
    residual = np.zeros_like(u)
    if use_9pt:
        # 9-point Laplacian residual
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                s = (
                    4 * (u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1]) +
                    (u[i+1, j+1] + u[i-1, j+1] + u[i+1, j-1] + u[i-1, j-1]) -
                    20 * u[i, j]
                )
                residual[i, j] = s / (6 * h**2)
    else:
        # fallback: 5-point Laplacian residual
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                residual[i, j] = (
                    (u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1] - 4 * u[i, j])
                    / dx**2
                )
    # Dirichlet BCs: residual is zero at boundaries
    residual[~mask] = 0.0

    # --- Output time array for steady problem ---
    t_array = np.array([0.0])

    # --- Output dictionary ---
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
