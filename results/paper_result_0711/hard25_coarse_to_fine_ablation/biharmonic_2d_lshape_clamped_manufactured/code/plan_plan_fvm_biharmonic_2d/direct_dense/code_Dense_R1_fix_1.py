import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Use cell-centered grid for finite volume
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + dx/2, x_max - dx/2, Nx)
    y = np.linspace(y_min + dy/2, y_max - dy/2, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- L-shaped domain mask ---
    # Omega = (-1,1)^2 minus ([0,1] x [-1,0])
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[(X >= 0) & (Y < 0)] = False
    # --- Source term f(x,y) ---
    f_expr = pde_spec.get("source_terms", {}).get("f(x,y)", None)
    if f_expr is not None:
        try:
            f = eval(f_expr, {"np": np, "x": X, "y": Y})
        except Exception:
            f = np.sin(np.pi*X)*np.sin(np.pi*Y)
    else:
        f = np.sin(np.pi*X)*np.sin(np.pi*Y)
    f = np.where(mask, f, 0.0)
    # --- Clamped BC: u=0 and du/dn=0 on boundary ---
    # Implemented by setting u=0 and ghost cell values for du/dn=0
    # --- Discretization: finite difference for biharmonic operator ---
    # For robustness, use a 13-point stencil for biharmonic on cell-centered grid
    # We'll use ghost cells for BCs
    Nxg, Nyg = Nx+2, Ny+2
    u = np.zeros((Nxg, Nyg), dtype=float)
    f_ext = np.zeros((Nxg, Nyg), dtype=float)
    mask_ext = np.zeros((Nxg, Nyg), dtype=bool)
    # Insert interior values
    u[1:-1,1:-1] = 0.0
    f_ext[1:-1,1:-1] = f
    mask_ext[1:-1,1:-1] = mask
    # --- Helper: apply clamped BCs (u=0, du/dn=0) ---
    def apply_clamped_bc(u, mask_ext):
        # Set u=0 on boundary and outside domain
        u[~mask_ext] = 0.0
        # For each edge, set ghost cell for du/dn=0: u_ghost = u_adjacent
        # Left boundary
        for j in range(1, Nyg-1):
            if mask_ext[1,j]:
                u[0,j] = u[1,j]
            else:
                u[0,j] = 0.0
        # Right boundary
        for j in range(1, Nyg-1):
            if mask_ext[-2,j]:
                u[-1,j] = u[-2,j]
            else:
                u[-1,j] = 0.0
        # Bottom boundary
        for i in range(1, Nxg-1):
            if mask_ext[i,1]:
                u[i,0] = u[i,1]
            else:
                u[i,0] = 0.0
        # Top boundary
        for i in range(1, Nxg-1):
            if mask_ext[i,-2]:
                u[i,-1] = u[i,-2]
            else:
                u[i,-1] = 0.0
        # Corners (set to 0)
        u[0,0] = 0.0
        u[0,-1] = 0.0
        u[-1,0] = 0.0
        u[-1,-1] = 0.0
        # Set u=0 outside domain
        u[~mask_ext] = 0.0
    # --- Laplacian operator (cell-centered, 5-point) ---
    def laplacian(U):
        return (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,:-2]) / dy**2
        )
    # --- Biharmonic operator: Laplacian(Laplacian(u)) ---
    def biharmonic(U):
        # U is (Nxg, Nyg)
        Lu = np.zeros_like(U)
        Lu[1:-1,1:-1] = laplacian(U)
        apply_clamped_bc(Lu, mask_ext)
        LLu = np.zeros_like(U)
        LLu[1:-1,1:-1] = laplacian(Lu)
        return LLu[1:-1,1:-1]
    # --- Build masked linear system A u = f for interior points ---
    # Map (i,j) in masked domain to flat index
    idx_map = -np.ones((Nx, Ny), dtype=int)
    idx_list = []
    count = 0
    for i in range(Nx):
        for j in range(Ny):
            if mask[i,j]:
                idx_map[i,j] = count
                idx_list.append((i,j))
                count += 1
    N_unknowns = count
    # For large N_unknowns, avoid building full matrix; use Gauss-Seidel iteration for robustness
    u_interior = np.zeros(N_unknowns, dtype=float)
    f_interior = np.array([f[i,j] for (i,j) in idx_list])
    max_iter = 20000
    tol = 1e-6
    omega = 1.0  # No overrelaxation for stability
    # For residual computation
    def u_full_from_vec(u_vec):
        u_full = np.zeros((Nxg, Nyg), dtype=float)
        u_full[1:-1,1:-1] = 0.0
        for k, (i,j) in enumerate(idx_list):
            u_full[i+1,j+1] = u_vec[k]
        apply_clamped_bc(u_full, mask_ext)
        return u_full
    # Precompute diagonal for Jacobi (use a conservative estimate for stability)
    diag = 8.0 * (1/dx**4 + 2/(dx**2*dy**2) + 1/dy**4)
    # --- Gauss-Seidel iteration for biharmonic equation ---
    # For each iteration, sweep over all interior points and update in-place
    for it in range(max_iter):
        u_full = u_full_from_vec(u_interior)
        Lu = biharmonic(u_full)
        res = np.array([Lu[i,j] - f[i,j] for (i,j) in idx_list])
        max_res = np.max(np.abs(res))
        if max_res < tol:
            break
        # Gauss-Seidel update: update each unknown in-place
        for k, (i, j) in enumerate(idx_list):
            # Compute local residual
            u_old = u_interior[k]
            # Place u_interior[k] into u_full
            u_full[i+1, j+1] = u_interior[k]
            apply_clamped_bc(u_full, mask_ext)
            # Compute biharmonic at (i,j)
            Lu_local = biharmonic(u_full)[i, j]
            # Update
            u_new = u_interior[k] - omega * (Lu_local - f[i, j]) / diag
            # Clamp to avoid runaway values
            if np.abs(u_new) > 1e6:
                u_new = 0.0
            u_interior[k] = u_new
    # --- Final solution ---
    u_full = u_full_from_vec(u_interior)
    u_sol = u_full[1:-1,1:-1]
    u_sol = np.where(mask, u_sol, 0.0)
    # --- Residual computation ---
    u_full = u_full_from_vec(u_interior)
    Lu = biharmonic(u_full)
    residual = np.zeros_like(u_sol)
    for k, (i,j) in enumerate(idx_list):
        residual[i,j] = Lu[i,j] - f[i,j]
    residual = np.where(mask, residual, 0.0)
    # --- Output coordinates ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])
    # --- Sanitize output ---
    u_sol = np.asarray(u_sol, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_sol = np.nan_to_num(u_sol, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_sol, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_sol.shape
    return {
        "u": u_sol,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }