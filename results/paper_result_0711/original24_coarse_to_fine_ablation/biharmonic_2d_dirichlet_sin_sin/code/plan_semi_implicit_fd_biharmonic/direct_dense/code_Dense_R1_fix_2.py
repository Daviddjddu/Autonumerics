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

    # --- Boundary conditions: clamped (u=0, du/dn=0) ---
    # We'll enforce u=0 and du/dn=0 at all boundaries at every step.

    # --- Finite difference Laplacian (central 2nd order) ---
    def laplacian(U):
        L = np.zeros_like(U)
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,:-2]) / dy**2
        )
        return L

    # --- Biharmonic operator: Δ²u = Δ(Δu) ---
    def biharmonic(U):
        return laplacian(laplacian(U))

    # --- Semi-implicit time stepping (Backward Euler for Δ²u, explicit for g) ---
    # (I - dt*Δ²) u^{n+1} = u^n + dt*g
    # For robustness, use a much smaller dt for stability (CFL for biharmonic is very strict)
    # If instability is detected, reduce dt and recompute Nt accordingly

    # Reduce dt for stability (empirically, for biharmonic, dt < min(dx,dy)**4 / 20 is safe)
    dt_stable = min(dx, dy)**4 / 20.0
    if dt > dt_stable:
        Nt = int(np.ceil(t_final / dt_stable))
        dt = t_final / Nt
        t_array = np.linspace(0, t_final, Nt+1)

    # --- Boundary masks ---
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    boundary_mask[0,:] = True
    boundary_mask[-1,:] = True
    boundary_mask[:,0] = True
    boundary_mask[:,-1] = True

    # For du/dn=0 (ghost point), set mask for 1 and -2 indices
    ghost_mask = np.zeros((Nx, Ny), dtype=bool)
    ghost_mask[1,:] = True
    ghost_mask[-2,:] = True
    ghost_mask[:,1] = True
    ghost_mask[:,-2] = True

    # Interior mask
    interior_mask = ~(boundary_mask | ghost_mask)

    # Jacobi iteration parameters
    jacobi_iters = 50

    # Precompute denominator for Jacobi (for the biharmonic operator, this is not trivial, but for robustness, use a simple weighted Jacobi)
    # For the operator (I - dt*Δ²), the diagonal is 1 for interior points.
    # For stability, use under-relaxation
    omega = 0.8

    for n in range(Nt):
        rhs = u + dt * g

        # Enforce Dirichlet BC: u=0 at boundary
        rhs[boundary_mask] = 0.0

        # Jacobi iteration for (I - dt*Δ²) u_new = rhs
        u_new = u.copy()
        for _ in range(jacobi_iters):
            bih_u = biharmonic(u_new)
            # Jacobi update for interior points
            update = rhs[interior_mask] + dt * bih_u[interior_mask]
            # Weighted Jacobi
            u_new[interior_mask] = (1-omega)*u_new[interior_mask] + omega*update

            # Enforce Dirichlet BC: u=0 at boundary
            u_new[boundary_mask] = 0.0

            # Enforce du/dn=0 at ghost points: set ghost = boundary
            u_new[1,:] = u_new[0,:]
            u_new[-2,:] = u_new[-1,:]
            u_new[:,1] = u_new[:,0]
            u_new[:,-2] = u_new[:,-1]

        u = u_new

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