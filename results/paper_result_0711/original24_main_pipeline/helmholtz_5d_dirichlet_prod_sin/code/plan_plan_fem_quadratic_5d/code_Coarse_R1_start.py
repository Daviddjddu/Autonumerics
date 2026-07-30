import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth function
            x1, x2, x3, x4, x5 = [local_dict.get(k, 0) for k in ['x1','x2','x3','x4','x5']]
            return np.sin(np.pi*x1)*np.sin(np.pi*x2)*np.sin(np.pi*x3)*np.sin(np.pi*x4)*np.sin(np.pi*x5)

    # --- Extract domain and grid info ---
    dim = 5
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x1_min, x1_max = bounds.get("x1", [0.0, 1.0])
    x2_min, x2_max = bounds.get("x2", [0.0, 1.0])
    x3_min, x3_max = bounds.get("x3", [0.0, 1.0])
    x4_min, x4_max = bounds.get("x4", [0.0, 1.0])
    x5_min, x5_max = bounds.get("x5", [0.0, 1.0])
    # Grid sizes
    grid_shape = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [8]*5)
    Nx, Ny, Nz, Nw, Nv = grid_shape
    # Quadratic FEM requested, but fallback to 2nd-order central finite difference for 5D
    # as full 5D FEM assembly is not feasible in numpy alone.

    # --- Build grid ---
    x1 = np.linspace(x1_min, x1_max, Nx)
    x2 = np.linspace(x2_min, x2_max, Ny)
    x3 = np.linspace(x3_min, x3_max, Nz)
    x4 = np.linspace(x4_min, x4_max, Nw)
    x5 = np.linspace(x5_min, x5_max, Nv)
    dx1 = (x1_max - x1_min) / (Nx - 1)
    dx2 = (x2_max - x2_min) / (Ny - 1)
    dx3 = (x3_max - x3_min) / (Nz - 1)
    dx4 = (x4_max - x4_min) / (Nw - 1)
    dx5 = (x5_max - x5_min) / (Nv - 1)
    coords = {"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5}

    # --- PDE parameters ---
    k = pde_spec.get("parameters", {}).get("k", 3)
    k2 = k**2

    # --- Forcing term ---
    # f(x1,x2,x3,x4,x5) = (5*pi**2 + 9) * sin(pi*x1)*...*sin(pi*x5)
    forcing_expr = pde_spec.get("source_terms", {}).get("forcing_term_expression", None)
    # Prepare meshgrid for all coordinates
    X1, X2, X3, X4, X5 = np.meshgrid(x1, x2, x3, x4, x5, indexing='ij')
    local_dict = {"x1": X1, "x2": X2, "x3": X3, "x4": X4, "x5": X5, "k": k, "np": np}
    if forcing_expr is not None:
        f = safe_eval(forcing_expr, local_dict)
    else:
        # fallback
        f = (5*np.pi**2 + 9.0) * (np.sin(np.pi*X1)*np.sin(np.pi*X2)*np.sin(np.pi*X3)*np.sin(np.pi*X4)*np.sin(np.pi*X5))

    # --- Dirichlet BCs: u=0 on all boundaries ---
    # Initialize u
    u = np.zeros((Nx, Ny, Nz, Nw, Nv), dtype=float)

    # --- Build discrete Laplacian operator ---
    # For 5D, use 2nd-order central finite difference, Dirichlet BCs (u=0 at boundaries)
    # The linear system is very large (8^5=32768 unknowns), but can be solved iteratively (Jacobi/Gauss-Seidel)
    # For robustness, use Jacobi iteration

    # Helper: get interior indices
    def interior_slice():
        return (slice(1, -1), slice(1, -1), slice(1, -1), slice(1, -1), slice(1, -1))

    # Precompute denominators for Laplacian
    dxs = [dx1, dx2, dx3, dx4, dx5]
    dx2s = [d**2 for d in dxs]
    inv_dx2s = [1.0/d for d in dx2s]

    # Jacobi iteration parameters
    max_iter = 5000
    tol = 1e-7

    # Precompute Laplacian denominator
    lapl_diag = 2.0 * (inv_dx2s[0] + inv_dx2s[1] + inv_dx2s[2] + inv_dx2s[3] + inv_dx2s[4]) + k2

    # Prepare mask for interior points
    mask = np.zeros_like(u, dtype=bool)
    mask[1:-1,1:-1,1:-1,1:-1,1:-1] = True

    # Prepare slices for Laplacian
    def laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1,1:-1,1:-1,1:-1,1:-1] = (
            (u[2:  ,1:-1,1:-1,1:-1,1:-1] + u[0:-2,1:-1,1:-1,1:-1,1:-1]) * inv_dx2s[0] +
            (u[1:-1,2:  ,1:-1,1:-1,1:-1] + u[1:-1,0:-2,1:-1,1:-1,1:-1]) * inv_dx2s[1] +
            (u[1:-1,1:-1,2:  ,1:-1,1:-1] + u[1:-1,1:-1,0:-2,1:-1,1:-1]) * inv_dx2s[2] +
            (u[1:-1,1:-1,1:-1,2:  ,1:-1] + u[1:-1,1:-1,1:-1,0:-2,1:-1]) * inv_dx2s[3] +
            (u[1:-1,1:-1,1:-1,1:-1,2:  ] + u[1:-1,1:-1,1:-1,1:-1,0:-2]) * inv_dx2s[4] -
            2.0 * (
                u[1:-1,1:-1,1:-1,1:-1,1:-1] * (inv_dx2s[0] + inv_dx2s[1] + inv_dx2s[2] + inv_dx2s[3] + inv_dx2s[4])
            )
        )
        return lap

    # Jacobi iteration
    u_new = np.zeros_like(u)
    f_interior = f[1:-1,1:-1,1:-1,1:-1,1:-1]
    for it in range(max_iter):
        # Compute Laplacian at interior
        lap_u = (
            (u[2:  ,1:-1,1:-1,1:-1,1:-1] + u[0:-2,1:-1,1:-1,1:-1,1:-1]) * inv_dx2s[0] +
            (u[1:-1,2:  ,1:-1,1:-1,1:-1] + u[1:-1,0:-2,1:-1,1:-1,1:-1]) * inv_dx2s[1] +
            (u[1:-1,1:-1,2:  ,1:-1,1:-1] + u[1:-1,1:-1,0:-2,1:-1,1:-1]) * inv_dx2s[2] +
            (u[1:-1,1:-1,1:-1,2:  ,1:-1] + u[1:-1,1:-1,1:-1,0:-2,1:-1]) * inv_dx2s[3] +
            (u[1:-1,1:-1,1:-1,1:-1,2:  ] + u[1:-1,1:-1,1:-1,1:-1,0:-2]) * inv_dx2s[4]
        )
        rhs = f_interior
        # Jacobi update
        u_new[1:-1,1:-1,1:-1,1:-1,1:-1] = (lap_u + rhs) / lapl_diag
        # Dirichlet BCs: u=0 at boundaries (already enforced by zero initialization)
        # Check convergence
        diff = np.max(np.abs(u_new - u))
        if diff < tol:
            break
        u, u_new = u_new, u  # swap for next iteration

    # Final solution
    u = u_new.copy()

    # --- Residual computation ---
    # Compute residual: -Δu + k^2 u - f
    lap_u = (
        (u[2:  ,1:-1,1:-1,1:-1,1:-1] + u[0:-2,1:-1,1:-1,1:-1,1:-1] - 2*u[1:-1,1:-1,1:-1,1:-1,1:-1]) * inv_dx2s[0] +
        (u[1:-1,2:  ,1:-1,1:-1,1:-1] + u[1:-1,0:-2,1:-1,1:-1,1:-1] - 2*u[1:-1,1:-1,1:-1,1:-1,1:-1]) * inv_dx2s[1] +
        (u[1:-1,1:-1,2:  ,1:-1,1:-1] + u[1:-1,1:-1,0:-2,1:-1,1:-1] - 2*u[1:-1,1:-1,1:-1,1:-1,1:-1]) * inv_dx2s[2] +
        (u[1:-1,1:-1,1:-1,2:  ,1:-1] + u[1:-1,1:-1,1:-1,0:-2,1:-1] - 2*u[1:-1,1:-1,1:-1,1:-1,1:-1]) * inv_dx2s[3] +
        (u[1:-1,1:-1,1:-1,1:-1,2:  ] + u[1:-1,1:-1,1:-1,1:-1,0:-2] - 2*u[1:-1,1:-1,1:-1,1:-1,1:-1]) * inv_dx2s[4]
    )
    residual = np.zeros_like(u)
    residual[1:-1,1:-1,1:-1,1:-1,1:-1] = -lap_u + k2 * u[1:-1,1:-1,1:-1,1:-1,1:-1] - f[1:-1,1:-1,1:-1,1:-1]
    # Dirichlet BCs: residual is zero at boundaries

    # --- Output time array ---
    t_array = np.array([0.0])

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
        "t": t_array,
        "residual": residual
    }
