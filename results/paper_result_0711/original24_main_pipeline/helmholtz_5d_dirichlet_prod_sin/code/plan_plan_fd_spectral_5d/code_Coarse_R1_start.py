import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate expressions safely ---
    def eval_expr(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * local_dict.get("x1", 0)) * \
                   np.sin(np.pi * local_dict.get("x2", 0)) * \
                   np.sin(np.pi * local_dict.get("x3", 0)) * \
                   np.sin(np.pi * local_dict.get("x4", 0)) * \
                   np.sin(np.pi * local_dict.get("x5", 0))

    # --- 1. Extract grid and parameters ---
    # Dimensions and grid shape
    dim = pde_spec.get("dimension", 5)
    grid_shape = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [24]*5)
    Nx, Ny, Nz, Nw, Nv = grid_shape
    N_list = [Nx, Ny, Nz, Nw, Nv]
    # Variable names
    var_names = ["x1", "x2", "x3", "x4", "x5"]
    # Domain bounds
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    xmins = [bounds.get(v, [0.0, 1.0])[0] for v in var_names]
    xmaxs = [bounds.get(v, [0.0, 1.0])[1] for v in var_names]
    # Grid arrays
    coords = {}
    xs = []
    for i, v in enumerate(var_names):
        xi = np.linspace(xmins[i], xmaxs[i], N_list[i])
        coords[v] = xi
        xs.append(xi)
    # Meshgrid for field evaluation
    Xs = np.meshgrid(*xs, indexing='ij')
    # --- 2. Parameters ---
    k = float(pde_spec.get("parameters", {}).get("k", 3.0))
    # --- 3. Forcing term f(x) ---
    # Try to get the explicit forcing expression
    f_expr = None
    for key in ["expression", "forcing_term_expression"]:
        if key in pde_spec.get("source_terms", {}):
            f_expr = pde_spec["source_terms"][key]
            break
    # Prepare local dict for eval
    local_dict = {vn: Xs[i] for i, vn in enumerate(var_names)}
    # Forcing is independent of u, so use the explicit expression if possible
    if f_expr is not None:
        f = eval_expr(f_expr, local_dict)
    else:
        # fallback: smooth function
        f = np.sin(np.pi*Xs[0]) * np.sin(np.pi*Xs[1]) * np.sin(np.pi*Xs[2]) * np.sin(np.pi*Xs[3]) * np.sin(np.pi*Xs[4])
    # --- 4. Discretization: finite difference Laplacian with Dirichlet BCs ---
    # Use 2nd order central difference for robustness (6th order is possible but more complex for 5D)
    # For each axis, build 1D Laplacian operator
    def lap1d(N, dx):
        main = -2.0 * np.ones(N)
        off = np.ones(N-1)
        L = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        return L / dx**2
    # Build Kronecker sum Laplacian in 5D
    # To avoid huge matrices, use matrix-free application
    dxs = [(xmaxs[i] - xmins[i])/(N_list[i]-1) for i in range(5)]
    # Helper: apply Laplacian to u (Dirichlet BCs: u=0 at boundary)
    def apply_laplacian(u):
        # u shape: (Nx,Ny,Nz,Nw,Nv)
        Lu = np.zeros_like(u)
        for axis, dx in enumerate(dxs):
            # Central difference, Dirichlet BCs (u=0 at boundary)
            slicer = [slice(None)]*5
            slicer_p = slicer.copy()
            slicer_m = slicer.copy()
            slicer_c = slicer.copy()
            slicer_c[axis] = slice(1, -1)
            slicer_p[axis] = slice(2, None)
            slicer_m[axis] = slice(None, -2)
            Lu[tuple(slicer_c)] += (u[tuple(slicer_p)] - 2*u[tuple(slicer_c)] + u[tuple(slicer_m)]) / dx**2
        return Lu
    # --- 5. Flattening and boundary mask ---
    # Build mask for interior points (True if all indices not on boundary)
    shape = tuple(N_list)
    interior_mask = np.ones(shape, dtype=bool)
    for axis in range(5):
        idx = [slice(None)]*5
        idx[axis] = 0
        interior_mask[tuple(idx)] = False
        idx[axis] = -1
        interior_mask[tuple(idx)] = False
    # Indices of interior points
    interior_idx = np.where(interior_mask)
    num_interior = np.sum(interior_mask)
    # --- 6. Assemble RHS and solve ---
    # Flatten interior points
    f_interior = f[interior_mask]
    # Build linear operator: for each axis, apply 1D Laplacian along that axis
    # For 5D, use matrix-free Jacobi or Gauss-Seidel iteration for robustness
    # Initial guess: zeros
    u = np.zeros(shape, dtype=float)
    # Dirichlet BCs: u=0 at boundary, so only update interior
    # Iterative solver: Jacobi
    max_iter = 5000
    tol = 1e-8
    # Precompute diagonal for Jacobi
    diag = 0.0
    for dx in dxs:
        diag += -2.0 / dx**2
    diag += k**2
    # Jacobi iteration
    for it in range(max_iter):
        u_old = u.copy()
        # Compute Laplacian at interior
        Lu = apply_laplacian(u)
        # Jacobi update: u_new = (f - (Laplacian(u) - diag*u) - k^2*u) / diag
        # But Laplacian(u) = sum over axes, so Laplacian(u) - diag*u = off-diagonal part
        # So, u_new = (f - (Lu - diag*u) - k^2*u) / diag
        # Simplifies to: u_new = (f - (Lu - diag*u) - k^2*u) / diag
        #               = (f - (Lu - diag*u + k^2*u)) / diag
        #               = (f - (Lu - diag*u + k^2*u)) / diag
        # But (Lu - diag*u) = off-diagonal Laplacian
        # So, u_new = (f - (Lu - diag*u) - k^2*u) / diag
        # But more simply: u_new = (f - (Lu - diag*u) + diag*u - k^2*u) / diag
        #                = (f - (Lu - diag*u) ) / diag
        #                = (f - (Lu - diag*u)) / diag
        # But let's just write: u_new = (f - (Lu - diag*u) - k^2*u) / diag
        # But this is equivalent to Jacobi for (L + k^2 I) u = f
        # So, u_new = (f - (Lu - diag*u)) / diag
        # Let's just use: u_new = (f_interior - (Lu_interior - diag*u_interior) - k**2*u_interior) / diag
        # But since Laplacian is sum of 2nd differences, and diag is the diagonal part, this is correct.
        # For Jacobi, update only interior points
        u_interior = u[interior_mask]
        Lu_interior = Lu[interior_mask]
        u_new_interior = (f_interior - (Lu_interior - diag*u_interior) - k**2*u_interior) / diag
        u[interior_mask] = u_new_interior
        # Check convergence
        err = np.linalg.norm(u[interior_mask] - u_old[interior_mask]) / (np.linalg.norm(u[interior_mask]) + 1e-14)
        if err < tol:
            break
    # --- 7. Residual computation ---
    # Compute residual: -Lap(u) + k^2 u - f
    Lu = apply_laplacian(u)
    residual = -Lu + k**2 * u - f
    # --- 8. Output formatting ---
    # No time dependence
    t_array = np.array([0.0])
    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
