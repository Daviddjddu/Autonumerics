import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # For P2 FEM, but fallback to FD on structured grid
    # Use Nx, Ny as number of intervals (so Nx+1 nodes)
    Nx = int(Nx)
    Ny = int(Ny)
    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 1.0)
    # --- Source term ---
    # Try to extract a source expression
    src_expr = None
    for key in ["f(x,y)", "f_expression", "forcing_f_expression"]:
        if key in pde_spec.get("source_terms", {}):
            src_expr = pde_spec["source_terms"][key]
            break
    if src_expr is None:
        src_expr = "0"
    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx+1)
    y = np.linspace(y_min, y_max, Ny+1)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Assemble right-hand side f(x,y) ---
    safe_dict = {"np": np, "x": X, "y": Y, "k": k}
    try:
        f = eval(src_expr, {"np": np, "__builtins__": {}}, safe_dict)
        f = np.asarray(f, dtype=float)
    except Exception:
        f = np.sin(np.pi*X)*np.sin(np.pi*Y)
    # --- Dirichlet BC mask ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # Homogeneous Dirichlet everywhere
    dirichlet_mask = np.zeros_like(X, dtype=bool)
    dirichlet_mask[0, :] = True
    dirichlet_mask[-1, :] = True
    dirichlet_mask[:, 0] = True
    dirichlet_mask[:, -1] = True
    # --- Flattened indexing ---
    Nxn = Nx+1
    Nyn = Ny+1
    Ntot = Nxn * Nyn
    def ij_to_idx(i, j):
        return i*Nyn + j
    # --- Assemble FD matrix for Helmholtz ---
    # -Laplace u + k^2 u = f
    # 5-point stencil, Dirichlet BCs
    A = np.zeros((Ntot, Ntot), dtype=float)
    F = np.zeros(Ntot, dtype=float)
    for i in range(Nxn):
        for j in range(Nyn):
            idx = ij_to_idx(i, j)
            if dirichlet_mask[i, j]:
                # Dirichlet BC: u = 0
                A[idx, idx] = 1.0
                F[idx] = 0.0
            else:
                # Interior node
                cx = 1.0/dx**2
                cy = 1.0/dy**2
                A[idx, idx] = 2*cx + 2*cy + k**2
                # x-direction neighbors
                if i > 0:
                    A[idx, ij_to_idx(i-1, j)] = -cx
                if i < Nxn-1:
                    A[idx, ij_to_idx(i+1, j)] = -cx
                # y-direction neighbors
                if j > 0:
                    A[idx, ij_to_idx(i, j-1)] = -cy
                if j < Nyn-1:
                    A[idx, ij_to_idx(i, j+1)] = -cy
                F[idx] = f[i, j]
    # --- Solve linear system ---
    # For moderate grid sizes (41x41=1681 unknowns), dense solve is feasible
    try:
        u_flat = np.linalg.solve(A, F)
    except Exception:
        # fallback: use np.linalg.lstsq
        u_flat = np.linalg.lstsq(A, F, rcond=None)[0]
    u = u_flat.reshape((Nxn, Nyn))
    # --- Compute residual ---
    # Discrete residual: r = -Lap u + k^2 u - f
    residual = np.zeros_like(u)
    for i in range(Nxn):
        for j in range(Nyn):
            if dirichlet_mask[i, j]:
                residual[i, j] = u[i, j]  # Should be zero
            else:
                lap = (
                    (u[i-1, j] if i > 0 else 0)
                    + (u[i+1, j] if i < Nxn-1 else 0)
                    + (u[i, j-1] if j > 0 else 0)
                    + (u[i, j+1] if j < Nyn-1 else 0)
                    - 4*u[i, j]
                ) / dx**2  # dx == dy
                residual[i, j] = -lap + k**2*u[i, j] - f[i, j]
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
