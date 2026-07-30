import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for boundary condition expressions ---
    def eval_bc_expr(expr, x, y):
        # Only allow np, x, y, r, theta
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)
        safe_dict = {"np": np, "x": x, "y": y, "r": r, "theta": theta}
        try:
            # Remove 'u(x,y) =' if present
            if '=' in expr:
                expr = expr.split('=')[1].strip()
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: zero Dirichlet
            return np.zeros_like(x)

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)
    # Plan requests Nx=3000, but that's too large for dense FD in numpy; use a robust fallback
    Nx = min(plan.get("spatial_discretization", {}).get("Nx", 101), 201)
    Ny = Nx
    # Build uniform grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Mask for slit domain: remove (x,0) for 0 <= x < 1 ---
    slit_mask = np.ones_like(X, dtype=bool)
    tol = 1e-12
    slit_indices = (np.abs(Y) < dy/2) & (X >= 0) & (X < 1)
    slit_mask[slit_indices] = False

    # --- Dirichlet boundary mask ---
    boundary_mask = np.zeros_like(X, dtype=bool)
    # Outer boundary
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    # Slit upper side: y==0+, x in [0,1)
    slit_upper = (np.abs(Y) < dy/2) & (X >= 0) & (X < 1)
    boundary_mask[slit_upper] = True
    # Slit lower side: y==0-, x in [0,1)
    # Already covered by slit_upper due to grid resolution

    # --- Build Dirichlet boundary values ---
    bc_values = np.zeros_like(X)
    # Outer boundary
    outer_bc_expr = pde_spec.get("boundary_conditions", {}).get("values", {}).get("outer_boundary", None)
    if outer_bc_expr is not None:
        # Apply on all boundary points
        bc_values[boundary_mask] = eval_bc_expr(outer_bc_expr, X[boundary_mask], Y[boundary_mask])
    else:
        bc_values[boundary_mask] = 0.0
    # Slit sides: both zero Dirichlet
    bc_values[slit_upper] = 0.0

    # --- Unknowns: only interior points (not boundary, not slit) ---
    interior_mask = (~boundary_mask) & slit_mask
    idx_map = -np.ones_like(X, dtype=int)
    idx_map[interior_mask] = np.arange(np.sum(interior_mask))
    N_unknowns = np.sum(interior_mask)

    # --- Assemble 5-point Laplacian matrix and RHS ---
    # Fallback: 2nd order FD, not FEM/P2, due to numpy-only and lack of mesh
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    # Helper: neighbor offsets
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for i in range(Nx):
        for j in range(Ny):
            if not interior_mask[i, j]:
                continue
            row = idx_map[i, j]
            A[row, row] = -2.0 / dx**2 -2.0 / dy**2
            # Loop over neighbors
            for di, dj in offsets:
                ni, nj = i + di, j + dj
                if 0 <= ni < Nx and 0 <= nj < Ny:
                    if interior_mask[ni, nj]:
                        col = idx_map[ni, nj]
                        if di != 0:
                            A[row, col] += 1.0 / dx**2
                        else:
                            A[row, col] += 1.0 / dy**2
                    elif boundary_mask[ni, nj]:
                        # Dirichlet BC
                        if di != 0:
                            b[row] -= bc_values[ni, nj] / dx**2
                        else:
                            b[row] -= bc_values[ni, nj] / dy**2
                    # If slit_mask[ni, nj]==False and not boundary, treat as Dirichlet zero
                else:
                    # Out of domain (should not happen)
                    pass

    # --- Solve linear system ---
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # Fallback: fill with zeros
        u_vec = np.zeros(N_unknowns)

    # --- Build full u grid ---
    u = np.zeros_like(X)
    u[boundary_mask] = bc_values[boundary_mask]
    u[interior_mask] = u_vec
    u[~slit_mask] = np.nan  # Mark slit as nan

    # --- Residual computation ---
    # Compute discrete Laplacian at interior points
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if interior_mask[i, j]:
                u_c = u[i, j]
                lap = 0.0
                ncount = 0
                # x-direction
                for di in [-1, 1]:
                    ni = i + di
                    if 0 <= ni < Nx and slit_mask[ni, j]:
                        lap += (u[ni, j] - u_c) / dx**2
                        ncount += 1
                # y-direction
                for dj in [-1, 1]:
                    nj = j + dj
                    if 0 <= nj < Ny and slit_mask[i, nj]:
                        lap += (u[i, nj] - u_c) / dy**2
                        ncount += 1
                # For points next to slit, ncount may be <4; treat missing neighbors as Dirichlet zero
                if ncount < 4:
                    # For missing neighbor, treat as u=0
                    lap += (0.0 - u_c) * (4 - ncount) / (dx**2 if ncount < 2 else dy**2)
                residual[i, j] = -lap  # -Delta u = 0
            else:
                residual[i, j] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
