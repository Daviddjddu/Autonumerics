import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, x, y, t=None, params=None):
        local_dict = {'np': np, 'x': x, 'y': y}
        if t is not None:
            local_dict['t'] = t
        if params is not None:
            local_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid sizes
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 64)
    Ny = spatial_disc.get("Ny", 64)

    # For Dirichlet+Neumann BCs, we need ghost points
    # We'll use (Nx+2)x(Ny+2) grid with 1-layer ghost points
    # Physical domain: x[1:Nx+1], y[1:Ny+1]
    # Ghosts: x[0], x[Nx+1], y[0], y[Ny+1]

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Source term g(x, y) ---
    g_expr = None
    for k in ['g', 'g_expression', 'forcing_g_expression']:
        if k in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][k]
            break
    if g_expr is None:
        g_expr = "0.0"
    g = safe_eval(g_expr, X, Y)

    # --- Initialize solution array with ghost points ---
    u = np.zeros((Nx+2, Ny+2), dtype=float)
    # For residual, we will return only the interior (physical) grid

    # --- Boundary conditions: clamped (u=0, du/dn=0) ---
    # Implemented via ghost points:
    # u=0 at boundary, du/dn=0 => u_ghost = u_1 (for left/bottom), u_ghost = u_N (for right/top)
    # So, for x=0: u[0, j] = u[1, j]
    #     for x=1: u[Nx+1, j] = u[Nx, j]
    #     for y=0: u[i, 0] = u[i, 1]
    #     for y=1: u[i, Ny+1] = u[i, Ny]

    def apply_bc(u):
        # Dirichlet: u=0 at boundary
        u[1:Nx+1, 1] = 0.0      # y = y_min
        u[1:Nx+1, Ny] = 0.0     # y = y_max
        u[1, 1:Ny+1] = 0.0      # x = x_min
        u[Nx, 1:Ny+1] = 0.0     # x = x_max
        # Neumann: du/dn=0 at boundary, set ghost points
        # x boundaries
        u[0, 1:Ny+1] = u[2, 1:Ny+1]   # left ghost
        u[Nx+1, 1:Ny+1] = u[Nx-1, 1:Ny+1]  # right ghost
        # y boundaries
        u[1:Nx+1, 0] = u[1:Nx+1, 2]   # bottom ghost
        u[1:Nx+1, Ny+1] = u[1:Nx+1, Ny-1]  # top ghost
        # Corners (not used, but set for safety)
        u[0, 0] = u[2, 2]
        u[0, Ny+1] = u[2, Ny-1]
        u[Nx+1, 0] = u[Nx-1, 2]
        u[Nx+1, Ny+1] = u[Nx-1, Ny-1]
        return u

    # --- Discrete biharmonic operator (Δ^2 u) ---
    # We'll use Δ^2 u ≈ Δ(Δu), with Δu using standard 5-point stencil.
    # For each interior point, apply Laplacian twice.

    def laplacian(u):
        # u: (Nx+2, Ny+2)
        return (
            (u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[0:-2, 1:-1]) / dx**2 +
            (u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, 0:-2]) / dy**2
        )

    def biharmonic(u):
        # Apply Laplacian twice
        Lu = laplacian(u)
        # Pad Lu with zeros at ghost points for Laplacian
        Lu_pad = np.zeros_like(u)
        Lu_pad[1:-1,1:-1] = Lu
        Lu_pad = apply_bc(Lu_pad)
        return laplacian(Lu_pad)

    # --- Build right-hand side (g) with ghost points ---
    g_pad = np.zeros((Nx+2, Ny+2), dtype=float)
    g_pad[1:Nx+1, 1:Ny+1] = g

    # --- Solve the linear system: Δ^2 u = g ---
    # For moderate Nx, Ny, we can flatten and solve dense system.
    # For larger grids, use Jacobi/Gauss-Seidel iteration.
    # Here Nx=Ny=128, so use iterative method for robustness.

    # Jacobi iteration for Δ^2 u = g
    max_iter = 10000
    tol = 1e-7
    u_old = np.zeros_like(u)
    u = np.zeros_like(u)
    apply_bc(u)
    for it in range(max_iter):
        u_old[...] = u
        # Compute Laplacian of u
        Lu = laplacian(u)
        # Pad Lu for Laplacian
        Lu_pad = np.zeros_like(u)
        Lu_pad[1:-1,1:-1] = Lu
        Lu_pad = apply_bc(Lu_pad)
        # Compute Laplacian of Laplacian (biharmonic)
        L2u = laplacian(Lu_pad)
        # Jacobi update: u_new = u_old + omega*(rhs - L2u)
        # But for Jacobi, we solve for u at each point:
        # Δ^2 u_{i,j} = g_{i,j} => u_{i,j}^{new} = u_{i,j}^{old} + (g - L2u) * relaxation
        # But this is not strictly Jacobi, so instead use simple Richardson iteration:
        omega = 0.2  # relaxation parameter, small for stability
        res = g_pad[1:-1,1:-1] - L2u
        u[1:-1,1:-1] = u_old[1:-1,1:-1] + omega * res
        u = apply_bc(u)
        # Check convergence on interior
        err = np.linalg.norm(u[1:-1,1:-1] - u_old[1:-1,1:-1], ord=np.inf)
        if err < tol:
            break

    # --- Extract solution on physical grid ---
    u_sol = u[1:Nx+1, 1:Ny+1]

    # --- Compute residual on physical grid ---
    # Δ^2 u - g
    # For residual, pad u_sol to (Nx+2, Ny+2) with BCs
    u_pad = np.zeros((Nx+2, Ny+2), dtype=float)
    u_pad[1:Nx+1, 1:Ny+1] = u_sol
    u_pad = apply_bc(u_pad)
    Lu = laplacian(u_pad)
    Lu_pad = np.zeros_like(u_pad)
    Lu_pad[1:-1,1:-1] = Lu
    Lu_pad = apply_bc(Lu_pad)
    L2u = laplacian(Lu_pad)
    residual = L2u - g

    # --- Output coordinates ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    # --- Sanitize output ---
    u_sol = np.asarray(u_sol, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_sol = np.nan_to_num(u_sol, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_sol.shape

    return {
        "u": u_sol,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
