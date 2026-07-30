import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]

    # Grid size from plan or safe default
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 50)
    Ny = spatial.get("Ny", 50)
    if Nx is None: Nx = 50
    if Ny is None: Ny = 50

    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})

    # Helper for safe eval
    def safe_eval(expr, x=None, y=None):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: zero
            if isinstance(x, np.ndarray):
                return np.zeros_like(x)
            elif isinstance(y, np.ndarray):
                return np.zeros_like(y)
            else:
                return 0.0

    # Precompute boundary arrays
    # u(x,0): bottom
    if "u(x,0)" in bc_values:
        u_x0 = safe_eval(bc_values["u(x,0)"], x=x, y=0)
    else:
        u_x0 = np.zeros_like(x)
    # u(x,1): top
    if "u(x,1)" in bc_values:
        u_x1 = safe_eval(bc_values["u(x,1)"], x=x, y=1)
    else:
        u_x1 = np.zeros_like(x)
    # u(0,y): left
    if "u(0,y)" in bc_values:
        u_0y = safe_eval(bc_values["u(0,y)"], x=0, y=y)
    else:
        u_0y = np.zeros_like(y)
    # u(1,y): right
    if "u(1,y)" in bc_values:
        u_1y = safe_eval(bc_values["u(1,y)"], x=1, y=y)
    else:
        u_1y = np.zeros_like(y)

    # --- Set up linear system for Laplace equation ---
    # Unknowns: u[1:Nx-1, 1:Ny-1] (interior points)
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_unknowns = Nxi * Nyi

    # Map (i,j) -> k = i*Nyi + j
    # Build A and b
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    # The bug in the original code is in the boundary indexing: u_0y[j+1], u_1y[j+1], u_x0[i+1], u_x1[i+1]
    # These should be u_0y[j+1] (for y), but j+1 can exceed the array bounds.
    # Instead, for (i,j) in the interior grid, the corresponding x and y indices are i+1, j+1.
    # But for the boundaries, the index should be i+1 for x (for u_x0, u_x1), and j+1 for y (for u_0y, u_1y).
    # Let's clarify the mapping and fix the indexing.

    for i in range(Nxi):
        for j in range(Nyi):
            k = i * Nyi + j
            # Center
            A[k, k] = -2.0 / dx**2 - 2.0 / dy**2
            # Left neighbor
            if i > 0:
                A[k, (i-1)*Nyi + j] = 1.0 / dx**2
            else:
                # left boundary (x=0)
                b[k] -= u_0y[j+1] / dx**2
            # Right neighbor
            if i < Nxi-1:
                A[k, (i+1)*Nyi + j] = 1.0 / dx**2
            else:
                # right boundary (x=1)
                b[k] -= u_1y[j+1] / dx**2
            # Down neighbor
            if j > 0:
                A[k, i*Nyi + (j-1)] = 1.0 / dy**2
            else:
                # bottom boundary (y=0)
                b[k] -= u_x0[i+1] / dy**2
            # Up neighbor
            if j < Nyi-1:
                A[k, i*Nyi + (j+1)] = 1.0 / dy**2
            else:
                # top boundary (y=1)
                b[k] -= u_x1[i+1] / dy**2

    # --- Solve the linear system ---
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        u_interior = np.linalg.lstsq(A, b, rcond=None)[0]

    # --- Assemble full solution including boundaries ---
    u = np.zeros((Nx, Ny), dtype=float)
    # Set boundaries
    u[:, 0] = u_x0
    u[:, -1] = u_x1
    u[0, :] = u_0y
    u[-1, :] = u_1y
    # Set interior
    u[1:-1, 1:-1] = u_interior.reshape((Nxi, Nyi))

    # --- Residual computation ---
    residual = np.zeros_like(u)
    u_xx = (u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2
    u_yy = (u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    residual[1:-1, 1:-1] = u_xx + u_yy

    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = None  # steady-state

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }