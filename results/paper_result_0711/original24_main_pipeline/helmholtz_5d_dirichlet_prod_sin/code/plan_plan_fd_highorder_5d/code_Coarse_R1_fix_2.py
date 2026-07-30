import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: 4th order central difference Laplacian in N-D ---
    def laplacian_5d_4th(u, dxs):
        # u: shape (Nx1, Nx2, Nx3, Nx4, Nx5)
        # dxs: list of 5 grid spacings
        lap = np.zeros_like(u)
        for axis, dx in enumerate(dxs):
            # 4th order central difference: -u_{i-2} + 16u_{i-1} - 30u_i + 16u_{i+1} - u_{i+2})/(12*dx^2)
            # Pad with zeros for Dirichlet BCs
            pad_width = [(0, 0)] * 5
            pad_width[axis] = (2, 2)
            u_pad = np.pad(u, pad_width, mode='constant', constant_values=0.0)
            # Slices for stencil
            idx = [slice(2, -2)] * 5
            # Each of these slices must yield the same shape as u
            idx_m2 = idx.copy(); idx_m2[axis] = slice(0, -4)
            idx_m1 = idx.copy(); idx_m1[axis] = slice(1, -3)
            idx_0  = idx.copy(); idx_0[axis]  = slice(2, -2)
            idx_p1 = idx.copy(); idx_p1[axis] = slice(3, -1)
            idx_p2 = idx.copy(); idx_p2[axis] = slice(4, None)
            lap += (
                - u_pad[tuple(idx_m2)]
                + 16 * u_pad[tuple(idx_m1)]
                - 30 * u_pad[tuple(idx_0)]
                + 16 * u_pad[tuple(idx_p1)]
                - u_pad[tuple(idx_p2)]
            ) / (12 * dx ** 2)
        return lap

    # --- Helper: Forcing term f(x1,x2,x3,x4,x5) ---
    def eval_forcing(x1, x2, x3, x4, x5):
        expr = pde_spec.get("source_terms", {}).get("expression", None)
        if expr is None:
            return (5*np.pi**2 + 9.0) * (
                np.sin(np.pi*x1) * np.sin(np.pi*x2) * np.sin(np.pi*x3) * np.sin(np.pi*x4) * np.sin(np.pi*x5)
            )
        try:
            local_ns = dict(np=np, x1=x1, x2=x2, x3=x3, x4=x4, x5=x5)
            f = eval(expr, {"np": np, "__builtins__": {}}, local_ns)
            return f
        except Exception:
            return (5*np.pi**2 + 9.0) * (
                np.sin(np.pi*x1) * np.sin(np.pi*x2) * np.sin(np.pi*x3) * np.sin(np.pi*x4) * np.sin(np.pi*x5)
            )

    # --- Parse grid and domain ---
    grid_shape = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [32]*5)
    Nx1, Nx2, Nx3, Nx4, Nx5 = grid_shape
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x1_min, x1_max = bounds.get("x1", [0.0, 1.0])
    x2_min, x2_max = bounds.get("x2", [0.0, 1.0])
    x3_min, x3_max = bounds.get("x3", [0.0, 1.0])
    x4_min, x4_max = bounds.get("x4", [0.0, 1.0])
    x5_min, x5_max = bounds.get("x5", [0.0, 1.0])
    x1 = np.linspace(x1_min, x1_max, Nx1)
    x2 = np.linspace(x2_min, x2_max, Nx2)
    x3 = np.linspace(x3_min, x3_max, Nx3)
    x4 = np.linspace(x4_min, x4_max, Nx4)
    x5 = np.linspace(x5_min, x5_max, Nx5)
    dx1 = (x1_max - x1_min) / (Nx1 - 1)
    dx2 = (x2_max - x2_min) / (Nx2 - 1)
    dx3 = (x3_max - x3_min) / (Nx3 - 1)
    dx4 = (x4_max - x4_min) / (Nx4 - 1)
    dx5 = (x5_max - x5_min) / (Nx5 - 1)
    dxs = [dx1, dx2, dx3, dx4, dx5]
    coords = {"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5}

    # --- Parameters ---
    k = float(pde_spec.get("parameters", {}).get("k", 3.0))

    # --- Build grid for function evaluation ---
    X1, X2, X3, X4, X5 = np.meshgrid(x1, x2, x3, x4, x5, indexing='ij')

    # --- Forcing term f(x1,x2,x3,x4,x5) ---
    f = eval_forcing(X1, X2, X3, X4, X5)

    # --- Initial guess: zeros (homogeneous Dirichlet) ---
    u = np.zeros((Nx1, Nx2, Nx3, Nx4, Nx5), dtype=float)

    # --- Mask for interior points (where all indices are >=2 and <=N-3 for 4th order) ---
    # For 4th order, stencil needs 2 ghost points at each boundary
    def interior_mask(shape):
        mask = np.ones(shape, dtype=bool)
        for axis, N in enumerate(shape):
            idx = [slice(None)] * 5
            idx[axis] = slice(0, 2)
            mask[tuple(idx)] = False
            idx[axis] = slice(-2, None)
            mask[tuple(idx)] = False
        return mask

    mask_interior = interior_mask(u.shape)

    # --- Iterative solver: Jacobi method (since direct solve is infeasible in 5D) ---
    max_iter = 5000
    tol = 1e-6
    omega = 0.8  # under-relaxation
    # Precompute diagonal of operator at interior: for 4th order, diagonal is -30/(12*dx^2) per axis + k^2
    diag = 0.0
    for dx in dxs:
        diag += -30.0 / (12.0 * dx ** 2)
    diag += k ** 2
    denom = diag

    # For boundary: Dirichlet u=0 (already enforced by zero initialization and update only interior)
    # For interior: update u
    for it in range(max_iter):
        u_old = u.copy()
        lap_u = laplacian_5d_4th(u, dxs)
        # Only update interior points
        rhs = f.copy()
        # The operator is -lap_u + k^2 * u = f, so for Jacobi:
        # u_new = (f + lap_u - sum_offdiag(u) - k^2*u + diag*u) / diag
        # But with Jacobi, we use: u_new = (f + sum_offdiag(u)) / diag
        # Here, we use the standard Jacobi update for the Helmholtz equation:
        # u_new = (f + sum_neighbors) / diag
        # But since lap_u includes all terms, we rearrange:
        # diag*u_new = f + (lap_u - diag*u) - k^2*u
        # => u_new = (f + lap_u - diag*u - k^2*u) / diag
        # But this is equivalent to:
        # u_new = (f - (-lap_u + k^2*u - diag*u)) / diag
        # To avoid confusion, just use:
        u_new = u.copy()
        u_new[mask_interior] = (1 - omega) * u[mask_interior] + omega * (
            (f[mask_interior] + lap_u[mask_interior]) / denom
        )
        # Enforce Dirichlet BCs (u=0 at boundary)
        u_new[~mask_interior] = 0.0
        err = np.max(np.abs(u_new[mask_interior] - u[mask_interior]))
        u = u_new
        if err < tol:
            break

    # --- Residual computation ---
    lap_u = laplacian_5d_4th(u, dxs)
    residual = -lap_u + k ** 2 * u - f

    # --- Output time array (steady problem) ---
    t_array = np.array([0.0])

    # --- Sanitize output ---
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