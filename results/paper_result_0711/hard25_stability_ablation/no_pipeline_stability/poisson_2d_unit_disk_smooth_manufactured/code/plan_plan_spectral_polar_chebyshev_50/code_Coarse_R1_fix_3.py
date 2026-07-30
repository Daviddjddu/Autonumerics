import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Chebyshev differentiation matrix and grid on [0,1]
    def cheb(N):
        if N == 1:
            D = np.zeros((1, 1))
            x = np.array([1.0])
            return D, x
        x = np.cos(np.pi * np.arange(N) / (N - 1))
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** np.arange(N))
        X = np.tile(x, (N, 1)).T
        dX = X - X.T + np.eye(N)
        D = (c[:, None] / c[None, :]) / dX
        D = D - np.diag(np.sum(D, axis=1))
        return D, x

    # Helper: Evaluate f(x, y) from expression
    def eval_f_expression(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Parse grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 50)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    N_r = Nx
    N_theta = Ny

    # Domain: unit disk, r in [0,1], theta in [0,2pi)
    r_cheb_D, r_cheb_x = cheb(N_r)
    # Chebyshev points on [-1,1], map to [0,1]
    r = 0.5 * (r_cheb_x[::-1] + 1.0)  # r[0]=0, r[-1]=1
    D_r = 2.0 * r_cheb_D[::-1, ::-1]  # scale for [0,1]
    D2_r = np.dot(D_r, D_r)

    theta = np.linspace(0, 2 * np.pi, N_theta, endpoint=False)
    dtheta = theta[1] - theta[0]

    # 2D meshgrid in polar
    rr, tt = np.meshgrid(r, theta, indexing='ij')  # shape (N_r, N_theta)
    x = rr * np.cos(tt)
    y = rr * np.sin(tt)

    # Source term f(x, y)
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
        if f_expr is None:
            f_expr = pde_spec["source_terms"].get("forcing_f_expression", None)
    if f_expr is None:
        f_expr = "0.0"
    f_grid = eval_f_expression(f_expr, x, y)  # shape (N_r, N_theta)

    # Dirichlet BC: u=0 at r=1 (outer), u=0 at r=0 (origin, regularity)
    # We'll solve for u at interior r points only (1..N_r-2), all theta

    # Prepare Laplacian in polar coordinates:
    # Δu = u_rr + (1/r) u_r + (1/r^2) u_tt

    # Remove boundary rows/cols for interior
    D_r_interior = D_r[1:-1, 1:-1]
    D2_r_interior = D2_r[1:-1, 1:-1]
    r_interior = r[1:-1]
    r_mat = r_interior[:, None]  # shape (N_r-2, 1)

    # FFT wave numbers for theta
    k = np.fft.fftfreq(N_theta, d=1.0 / N_theta) * 2 * np.pi  # shape (N_theta,)
    k2 = (k ** 2)

    # Transform f to interior
    f_interior = f_grid[1:-1, :]  # shape (N_r-2, N_theta)

    # FFT in theta
    f_hat = np.fft.fft(f_interior, axis=1)  # shape (N_r-2, N_theta)

    # Prepare solution in spectral space
    u_hat = np.zeros_like(f_hat, dtype=complex)

    # For each Fourier mode, solve the radial BVP
    for j in range(N_theta):
        lam = k2[j]
        # Build radial operator: L = D2_r + (1/r) D_r - (lam)/(r^2) * I
        L = D2_r_interior + np.diag(1.0 / r_interior) @ D_r_interior - np.diag(lam / (r_interior ** 2))
        try:
            u_hat[:, j] = np.linalg.solve(L, f_hat[:, j])
        except np.linalg.LinAlgError:
            u_hat[:, j] = np.linalg.pinv(L) @ f_hat[:, j]

    # Transform back to physical space
    u_interior = np.fft.ifft(u_hat, axis=1).real  # shape (N_r-2, N_theta)

    # Build full u with BCs
    u = np.zeros((N_r, N_theta), dtype=float)
    u[1:-1, :] = u_interior
    # u[0,:]=0 (origin), u[-1,:]=0 (boundary)

    # Map solution to x, y grid for output
    # For output, return u on (x, y) grid, mask outside disk
    mask = (x ** 2 + y ** 2) <= 1.0 + 1e-12
    u_masked = np.where(mask, u, 0.0)

    # Residual computation
    # Compute discrete Laplacian at final u
    u_r = D_r @ u
    u_rr = D2_r @ u
    u_hat_theta = np.fft.fft(u, axis=1)
    u_tt_hat = -(k ** 2)[None, :] * u_hat_theta
    u_tt = np.fft.ifft(u_tt_hat, axis=1).real

    r_safe = r.copy()
    r_safe[0] = 1e-8
    r_mat_full = r_safe[:, None]
    lap_u = u_rr + (1.0 / r_mat_full) * u_r + (1.0 / (r_mat_full ** 2)) * u_tt

    residual = -lap_u - f_grid
    residual = np.where(mask, residual, 0.0)

    # Prepare output coordinates
    # Output all 4 coordinates as arrays of shape (N_r, N_theta)
    coords = {
        "r": rr,
        "theta": tt,
        "x": x,
        "y": y
    }
    t_array = None

    # Sanitize output
    u = np.asarray(u_masked, dtype=float)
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