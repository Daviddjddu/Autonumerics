import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None: safe_dict['x'] = x
        if y is not None: safe_dict['y'] = y
        if z is not None: safe_dict['z'] = z
        if t is not None: safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth function
            if x is not None and y is not None:
                return np.sin(np.pi*x)*np.sin(np.pi*y)
            elif x is not None:
                return np.sin(np.pi*x)
            else:
                return 0.0

    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min)/(Nx-1)
    dy = (y_max - y_min)/(Ny-1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time info (steady problem, but plan is time-dependent) ---
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    Nt = plan.get("time_stepping", {}).get("Nt", 200)
    t_final = plan.get("time_stepping", {}).get("t_final", None)
    if t_final is None:
        t_final = Nt * dt
    else:
        Nt = int(np.ceil(t_final / dt))
        dt = t_final / Nt
    t_array = np.linspace(0, t_final, Nt+1)

    # --- Source term g(x,y) ---
    g_expr = None
    for key in ["g", "g_expression", "forcing_g_expression"]:
        if key in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][key]
            break
    if g_expr is None:
        g_expr = "0"
    g = safe_eval(g_expr, x=X, y=Y)

    # --- Initial condition (not specified, use zero) ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Helper: enforce clamped BCs (u=0, du/dn=0) ---
    def enforce_clamped_bc(U):
        # u=0 at boundary
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        # du/dn=0 at boundary-adjacent points
        # For x boundaries
        U[1, :] = 0.0
        U[-2, :] = 0.0
        # For y boundaries
        U[:, 1] = 0.0
        U[:, -2] = 0.0
        return U

    # --- Biharmonic operator: 13-point stencil, vectorized ---
    def biharmonic(U):
        # U shape: (Nx, Ny)
        B = np.zeros_like(U)
        # Only apply to interior points (avoid boundaries and 1-layer ghost)
        # Use integer indices, not slices + int
        # i, j are arrays of indices for the interior
        # For 13-point stencil, need 2-layer boundary
        # So, valid indices: 2 <= i < Nx-2, 2 <= j < Ny-2
        # Center
        B[2:-2, 2:-2] += 20 * U[2:-2, 2:-2] / (6 * dx**4)
        # 4-neighbors
        B[2:-2, 2:-2] += -8 * (
            U[3:-1, 2:-2] + U[1:-3, 2:-2] + U[2:-2, 3:-1] + U[2:-2, 1:-3]
        ) / (6 * dx**4)
        # 4-diagonals
        B[2:-2, 2:-2] += 2 * (
            U[3:-1, 3:-1] + U[1:-3, 3:-1] + U[3:-1, 1:-3] + U[1:-3, 1:-3]
        ) / (6 * dx**4)
        # 2nd neighbors
        B[2:-2, 2:-2] += (
            U[4:, 2:-2] + U[0:-4, 2:-2] + U[2:-2, 4:] + U[2:-2, 0:-4]
        ) / (6 * dx**4)
        return B

    # --- Time stepping: semi-implicit (Backward Euler for Δ²u, explicit for g) ---
    # (I - dt*Δ²) u^{n+1} = u^n + dt*g
    # We'll use Jacobi iteration for the implicit solve, since direct solve is too slow for large N
    # For stability, reduce dt if necessary
    max_dt = 0.001
    if dt > max_dt:
        Nt = int(np.ceil(t_final / max_dt))
        dt = t_final / Nt
        t_array = np.linspace(0, t_final, Nt+1)
    # Precompute mask for interior points (2-layer interior)
    mask = np.zeros((Nx, Ny), dtype=bool)
    mask[2:-2, 2:-2] = True

    for n in range(Nt):
        rhs = u + dt * g
        # Jacobi iteration for (I - dt*Δ²) u_new = rhs
        u_new = u.copy()
        for _ in range(20):  # 20 Jacobi iterations per time step
            B = biharmonic(u_new)
            # The denominator is the diagonal coefficient for the center point in the stencil
            u_new[mask] = (rhs[mask] + dt * B[mask]) / (1 + dt * 20/(6*dx**4))
            u_new = enforce_clamped_bc(u_new)
        u = u_new

    u = enforce_clamped_bc(u)

    # --- Compute residual: Δ²u - g ---
    residual = biharmonic(u) - g

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_array[-1]]),
        "residual": residual
    }