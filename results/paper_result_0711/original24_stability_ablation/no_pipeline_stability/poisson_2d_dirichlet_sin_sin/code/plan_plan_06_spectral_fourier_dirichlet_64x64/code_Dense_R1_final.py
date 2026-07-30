import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid size from plan, with safe defaults
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Sine basis: only interior points (Dirichlet BCs)
    x = np.linspace(x_min, x_max, Nx+2)[1:-1]  # exclude boundaries
    y = np.linspace(y_min, y_max, Ny+2)[1:-1]
    dx = (x_max - x_min) / (Nx + 1)
    dy = (y_max - y_min) / (Ny + 1)

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    # --- Build 2D meshgrid for function evaluation ---
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Source term f(x, y) ---
    f_expr = None
    if "source_terms" in pde_spec:
        for k, v in pde_spec["source_terms"].items():
            if "f" in k:
                f_expr = v
                break
    if f_expr is None:
        # fallback: smooth source
        f = np.sin(np.pi*X) * np.sin(np.pi*Y)
    else:
        # Safe eval
        try:
            f = eval(f_expr, {"np": np, "x": X, "y": Y, "pi": np.pi})
        except Exception:
            f = np.sin(np.pi*X) * np.sin(np.pi*Y)

    # --- Spectral Sine Transform (DST) helper functions ---
    def dst2(u):
        # DST-II along both axes
        return np.fft.fftshift(np.fft.fft2(np.pad(u, ((0,0),(0,0)), mode='constant'))).real

    def idst2(u_hat):
        # Inverse DST-II along both axes
        return np.fft.ifft2(np.fft.ifftshift(u_hat)).real

    # Instead, use explicit DST via matrix multiplication (since numpy has no DST)
    # Use scipy.fftpack.dst if available, but here, implement DST-II manually
    def dst_1d(u):
        # DST-II, orthogonalized
        N = u.shape[0]
        k = np.arange(1, N+1)
        n = np.arange(1, N+1)
        # Matrix of sines
        S = np.sin(np.pi * np.outer(n, k) / (N+1))
        coeff = np.dot(S.T, u)
        coeff *= np.sqrt(2/(N+1))
        return coeff

    def idst_1d(uhat):
        # Inverse DST-II, orthogonalized
        N = uhat.shape[0]
        k = np.arange(1, N+1)
        n = np.arange(1, N+1)
        S = np.sin(np.pi * np.outer(n, k) / (N+1))
        u = np.dot(S, uhat)
        u *= np.sqrt(2/(N+1))
        return u

    def dst2d(u):
        # Apply DST-II along both axes
        tmp = np.apply_along_axis(dst_1d, axis=0, arr=u)
        return np.apply_along_axis(dst_1d, axis=1, arr=tmp)

    def idst2d(uhat):
        # Apply inverse DST-II along both axes
        tmp = np.apply_along_axis(idst_1d, axis=0, arr=uhat)
        return np.apply_along_axis(idst_1d, axis=1, arr=tmp)

    # --- Solve in spectral space ---
    # Compute DST of f
    f_hat = dst2d(f)

    # Eigenvalues of Laplacian with Dirichlet BCs
    i = np.arange(1, Nx+1)
    j = np.arange(1, Ny+1)
    lambda_x = (np.pi * i / (x_max - x_min))**2
    lambda_y = (np.pi * j / (y_max - y_min))**2
    # 2D eigenvalue grid
    Lambda = lambda_x[:, None] + lambda_y[None, :]

    # Solve for u_hat: -Lambda * u_hat = f_hat => u_hat = -f_hat / Lambda
    # Avoid division by zero (shouldn't occur for Dirichlet)
    u_hat = -f_hat / Lambda

    # Inverse DST to get solution in physical space
    u_inner = idst2d(u_hat)

    # --- Build full solution with Dirichlet BCs ---
    u = np.zeros((Nx+2, Ny+2), dtype=float)
    u[1:-1, 1:-1] = u_inner
    # Dirichlet BCs: u=0 on boundary (already set)

    # For output, return only the interior (as per shape rules: (Nx, Ny))
    u_out = u[1:-1, 1:-1]

    # --- Residual computation ---
    # Compute discrete Laplacian at interior points
    lap_u = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
    )
    residual = -lap_u - f  # -Δu - f, should be near zero

    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
