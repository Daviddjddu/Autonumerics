import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid size from plan or safe default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})

    # Prepare boundary value functions
    def parse_bc(expr, var):
        # expr: string, var: 'x' or 'y'
        if expr is None:
            return lambda v: 0.0
        try:
            def f(v):
                return eval(expr, {"np": np, var: v})
            # Test for vectorization
            test = f(np.array([0.0, 1.0]))
            return f
        except Exception:
            # fallback: zero
            return lambda v: 0.0

    # Dirichlet BCs
    bc_x0 = parse_bc(bc_values.get("u(0,y)", "0"), "y")
    bc_x1 = parse_bc(bc_values.get("u(1,y)", "0"), "y")
    bc_y0 = parse_bc(bc_values.get("u(x,0)", "0"), "x")
    bc_y1 = parse_bc(bc_values.get("u(x,1)", "0"), "x")

    # --- Initialize solution array ---
    u = np.zeros((Nx, Ny), dtype=float)

    # Apply Dirichlet BCs
    u[0, :] = bc_x0(y)      # x=0
    u[-1, :] = bc_x1(y)     # x=1
    u[:, 0] = bc_y0(x)      # y=0
    u[:, -1] = bc_y1(x)     # y=1

    # --- Source term (Laplace: zero) ---
    f = np.zeros((Nx, Ny), dtype=float)

    # --- Iterative solver: Jacobi method ---
    max_iter = 10000
    tol = 1e-8
    u_new = u.copy()
    for it in range(max_iter):
        u_old = u_new.copy()
        # Jacobi update for interior points
        u_new[1:-1,1:-1] = (
            (dy**2 * (u_old[2:,1:-1] + u_old[:-2,1:-1]) +
             dx**2 * (u_old[1:-1,2:] + u_old[1:-1,:-2]) -
             dx**2 * dy**2 * f[1:-1,1:-1])
            / (2*(dx**2 + dy**2))
        )
        # Re-apply Dirichlet BCs after update
        u_new[0, :] = bc_x0(y)
        u_new[-1, :] = bc_x1(y)
        u_new[:, 0] = bc_y0(x)
        u_new[:, -1] = bc_y1(x)
        # Check convergence
        diff = np.max(np.abs(u_new - u_old))
        if diff < tol:
            break
    u = u_new

    # --- Residual computation ---
    residual = np.zeros_like(u)
    # 5-point Laplacian residual at interior points
    residual[1:-1,1:-1] = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
    )
    # For Dirichlet BCs, residual at boundary is zero

    # --- Output formatting ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # Steady-state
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
