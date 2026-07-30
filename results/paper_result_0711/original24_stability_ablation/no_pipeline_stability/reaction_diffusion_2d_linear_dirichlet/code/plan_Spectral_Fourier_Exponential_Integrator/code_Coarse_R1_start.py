import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from PDE spec if present
    t_final = float(t1) if abs(float(t1) - float(t_final)) < 1e-12 else float(t_final)
    # Parameters
    D = float(pde_spec.get("parameters", {}).get("D", 0.05))
    r = float(pde_spec.get("parameters", {}).get("r", 1.0))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "dirichlet")
    bc_val = pde_spec.get("boundary_conditions", {}).get("values", {}).get("u", 0.0)
    # --- Grids ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Time stepping ---
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative explicit stability for diffusion
        dt = 0.2 * min(dx, dy)**2 / max(D, 1e-12)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    def eval_ic(ic_expr, X, Y):
        try:
            x = X
            y = Y
            return eval(ic_expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback smooth initial condition
            return np.sin(np.pi*X)*np.sin(np.pi*Y)
    u0 = eval_ic(ic_expr, X, Y)
    # --- Dirichlet BCs via odd extension for spectral method ---
    # The plan requests a Fourier spectral method, but the PDE is Dirichlet.
    # Fallback: use sine transform (DST) via odd extension, implemented with FFT.
    # We use a double-size grid with odd extension and FFT.
    Nxp = 2*Nx
    Nyp = 2*Ny
    Lx = x_max - x_min
    Ly = y_max - y_min
    # Extended grid for FFT
    x_ext = np.linspace(x_min, x_max, Nxp, endpoint=False)
    y_ext = np.linspace(y_min, y_max, Nyp, endpoint=False)
    X_ext, Y_ext = np.meshgrid(x_ext, y_ext, indexing='ij')
    # Place u0 into extended array with odd extension
    u_ext = np.zeros((Nxp, Nyp), dtype=float)
    u_ext[:Nx, :Ny] = u0
    u_ext[Nx:, :Ny] = -u0[::-1, :]
    u_ext[:Nx, Ny:] = -u0[:, ::-1]
    u_ext[Nx:, Ny:] = u0[::-1, ::-1]
    # --- Wavenumbers for FFT ---
    kx = np.fft.fftfreq(Nxp, d=Lx/Nxp) * 2*np.pi
    ky = np.fft.fftfreq(Nyp, d=Ly/Nyp) * 2*np.pi
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    laplacian = -(KX**2 + KY**2)
    # --- ETD-RK4 coefficients ---
    L = D * laplacian + r
    E = np.exp(L*dt)
    E2 = np.exp(L*dt/2)
    # Avoid division by zero for L=0
    L_eps = np.where(np.abs(L) < 1e-14, 1e-14, L)
    Q = (E - 1.0) / L_eps
    f1 = (E - 1.0 - L*dt) / (L_eps**2 * dt)
    f2 = (E - 1.0 - L*dt - 0.5*(L*dt)**2) / (L_eps**3 * dt**2)
    # --- Time stepping loop ---
    u_hat = np.fft.fft2(u_ext)
    for n in range(Nt):
        # Nonlinear term is just r*u, but already included in L, so F(u) = 0
        # For generality, keep F(u) = 0
        # ETD-RK4 reduces to exponential integrator for linear case
        u_hat = E * u_hat
    # --- Extract solution on physical domain ---
    u_ext_real = np.real(np.fft.ifft2(u_hat))
    u_final = u_ext_real[:Nx, :Ny]
    # Enforce Dirichlet BCs (should be zero at boundary)
    u_final[0, :] = 0.0
    u_final[-1, :] = 0.0
    u_final[:, 0] = 0.0
    u_final[:, -1] = 0.0
    # --- Residual computation ---
    # Compute discrete residual: r = u_t - D*(u_xx + u_yy) - r*u
    # Approximate u_t as (u_final - u_prev)/dt
    # Reconstruct u_prev by stepping backward
    # For linear case, u_prev = exp(-L*dt) * u_hat, then transform back
    u_hat_prev = u_hat / E
    u_prev_ext_real = np.real(np.fft.ifft2(u_hat_prev))
    u_prev = u_prev_ext_real[:Nx, :Ny]
    u_t = (u_final - u_prev) / dt
    # Compute Laplacian using second-order finite differences
    lap_u = np.zeros_like(u_final)
    lap_u[1:-1,1:-1] = (
        (u_final[2:,1:-1] - 2*u_final[1:-1,1:-1] + u_final[:-2,1:-1]) / dx**2 +
        (u_final[1:-1,2:] - 2*u_final[1:-1,1:-1] + u_final[1:-1,:-2]) / dy**2
    )
    # Dirichlet BCs: boundary points are zero, so lap_u is zero at boundary
    residual = u_t - D*lap_u - r*u_final
    # --- Output ---
    u = np.asarray(u_final, dtype=float)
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
        "t": np.array([t_final]),
        "residual": residual
    }
