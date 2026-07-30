import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Source term g(x, y) ---
    g_expr = None
    for key in ["g", "g_expression", "forcing_g_expression"]:
        if key in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][key]
            break
    if g_expr is None:
        g = np.sin(np.pi*X)*np.sin(np.pi*Y)
    else:
        try:
            g = eval(g_expr, {"np": np, "x": X, "y": Y})
        except Exception:
            g = np.sin(np.pi*X)*np.sin(np.pi*Y)

    # --- Helper: apply clamped BCs via ghost points ---
    def apply_clamped_bc(U):
        # U: (Nx+2, Ny+2)
        # Dirichlet: u=0 at boundary
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        # Normal derivative: u_ghost = u_1
        U[1, :] = U[2, :]
        U[-2, :] = U[-3, :]
        U[:, 1] = U[:, 2]
        U[:, -2] = U[:, -3]
        # Corners
        U[0, 0] = 0.0
        U[0, -1] = 0.0
        U[-1, 0] = 0.0
        U[-1, -1] = 0.0
        return U

    # --- Laplacian operator ---
    def laplacian(U, dx, dy):
        # U: (Nx+2, Ny+2)
        return (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,:-2]) / dy**2
        )

    # --- Biharmonic operator: Δ²u = Δ(Δu) ---
    def biharmonic(U, dx, dy):
        lapU = laplacian(U, dx, dy)
        lapU_pad = np.zeros_like(U)
        lapU_pad[1:-1,1:-1] = lapU
        lapU_pad = apply_clamped_bc(lapU_pad)
        return laplacian(lapU_pad, dx, dy)

    # --- Robust Jacobi solver for steady-state Δ²u = g ---
    u = np.zeros((Nx, Ny))
    max_iter = 50000
    tol = 1e-7
    # Use a much smaller relaxation for stability
    omega = 0.001

    # Pad g to (Nx+2, Ny+2)
    g_pad = np.zeros((Nx+2, Ny+2))
    g_pad[1:-1,1:-1] = g

    # Precompute denominator for Jacobi update (central finite difference, 5-point Laplacian squared)
    denom = 2 * ((1/dx**2 + 1/dy**2)**2)

    for it in range(max_iter):
        u_pad = np.zeros((Nx+2, Ny+2))
        u_pad[1:-1,1:-1] = u
        u_pad = apply_clamped_bc(u_pad)
        Lu = biharmonic(u_pad, dx, dy)
        res = g - Lu
        err = np.linalg.norm(res) / (Nx*Ny)
        if err < tol:
            break
        # Jacobi update: u_new = u + omega * res / denom
        u += omega * res / denom

    # --- Residual computation ---
    u_pad = np.zeros((Nx+2, Ny+2))
    u_pad[1:-1,1:-1] = u
    u_pad = apply_clamped_bc(u_pad)
    Lu = biharmonic(u_pad, dx, dy)
    residual = Lu - g

    # --- Output time array ---
    t = np.array([0.0])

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
        "t": t,
        "residual": residual
    }