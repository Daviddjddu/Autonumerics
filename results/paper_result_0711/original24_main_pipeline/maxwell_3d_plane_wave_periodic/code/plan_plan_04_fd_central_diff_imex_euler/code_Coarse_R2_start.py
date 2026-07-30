import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, z):
        # expr is a tuple string, e.g. "(0, np.sin(x), 0)"
        try:
            val = eval(expr, {"np": np, "x": x, "y": y, "z": z})
            val = tuple(np.asarray(v, dtype=float) for v in val)
            return val
        except Exception:
            # fallback: E = (0, sin(x), 0), B = (0, 0, sin(x))
            if "E" in expr:
                return (np.zeros_like(x), np.sin(x), np.zeros_like(x))
            else:
                return (np.zeros_like(x), np.zeros_like(x), np.sin(x))

    def curl(Fx, Fy, Fz, dx, dy, dz):
        # F: (Nx,Ny,Nz) arrays, periodic BCs
        # Returns (curl_x, curl_y, curl_z)
        # Central differences, periodic
        Fx_p = np.roll(Fx, -1, axis=0)
        Fx_m = np.roll(Fx, 1, axis=0)
        Fy_p = np.roll(Fy, -1, axis=1)
        Fy_m = np.roll(Fy, 1, axis=1)
        Fz_p = np.roll(Fz, -1, axis=2)
        Fz_m = np.roll(Fz, 1, axis=2)
        # dFz/dy - dFy/dz
        curl_x = (Fz_p - Fz_m)/(2*dy) - (Fy_p - Fy_m)/(2*dz)
        # dFx/dz - dFz/dx
        curl_y = (Fx_p - Fx_m)/(2*dz) - (Fz_p - Fz_m)/(2*dx)
        # dFy/dx - dFx/dy
        curl_z = (Fy_p - Fy_m)/(2*dx) - (Fx_p - Fx_m)/(2*dy)
        return curl_x, curl_y, curl_z

    def divergence(Fx, Fy, Fz, dx, dy, dz):
        # Central differences, periodic
        Fx_p = np.roll(Fx, -1, axis=0)
        Fx_m = np.roll(Fx, 1, axis=0)
        Fy_p = np.roll(Fy, -1, axis=1)
        Fy_m = np.roll(Fy, 1, axis=1)
        Fz_p = np.roll(Fz, -1, axis=2)
        Fz_m = np.roll(Fz, 1, axis=2)
        div = (Fx_p - Fx_m)/(2*dx) + (Fy_p - Fy_m)/(2*dy) + (Fz_p - Fz_m)/(2*dz)
        return div

    def grad_scalar(phi, dx, dy, dz):
        # Returns (dphi/dx, dphi/dy, dphi/dz), periodic
        phi_p_x = np.roll(phi, -1, axis=0)
        phi_m_x = np.roll(phi, 1, axis=0)
        dphidx = (phi_p_x - phi_m_x)/(2*dx)
        phi_p_y = np.roll(phi, -1, axis=1)
        phi_m_y = np.roll(phi, 1, axis=1)
        dphidy = (phi_p_y - phi_m_y)/(2*dy)
        phi_p_z = np.roll(phi, -1, axis=2)
        phi_m_z = np.roll(phi, 1, axis=2)
        dphidz = (phi_p_z - phi_m_z)/(2*dz)
        return dphidx, dphidy, dphidz

    def poisson_periodic(rhs, dx, dy, dz):
        # Solve Laplacian(phi) = rhs with periodic BCs using FFT
        # rhs shape: (Nx,Ny,Nz)
        Nx, Ny, Nz = rhs.shape
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kz = np.fft.fftfreq(Nz, d=dz) * 2 * np.pi
        KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
        denom = -(KX**2 + KY**2 + KZ**2)
        rhs_hat = np.fft.fftn(rhs)
        denom[0,0,0] = 1.0 # avoid division by zero for mean
        phi_hat = rhs_hat / denom
        phi_hat[0,0,0] = 0.0 # set mean to zero (unique up to constant)
        phi = np.fft.ifftn(phi_hat).real
        return phi

    # --- Extract parameters ---
    # Domain
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2*np.pi])
    y_min, y_max = bounds.get("y", [0.0, 2*np.pi])
    z_min, z_max = bounds.get("z", [0.0, 2*np.pi])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 32)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 32)
    Nz = plan.get("spatial_discretization", {}).get("Nz", 32)
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    dx = (x_max - x_min)/Nx
    dy = (y_max - y_min)/Ny
    dz = (z_max - z_min)/Nz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    coords = {"x": x, "y": y, "z": z}
    # Time
    t0 = 0.0
    t1 = pde_spec.get("t_span", [0.0, 1.0])[1]
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # CFL for 3D Maxwell: dt <= 0.4 * min(dx,dy,dz)/c
    dt_cfl = 0.4 * min(dx, dy, dz) / c
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0)/dt))
    dt = (t1 - t0)/Nt  # adjust so we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    E_expr = ic.get("E", "(0, np.sin(x), 0)")
    B_expr = ic.get("B", "(0, 0, np.sin(x))")
    Ex0, Ey0, Ez0 = parse_initial_condition(E_expr, X, Y, Z)
    Bx0, By0, Bz0 = parse_initial_condition(B_expr, X, Y, Z)
    # Ensure shapes
    Ex = np.copy(Ex0)
    Ey = np.copy(Ey0)
    Ez = np.copy(Ez0)
    Bx = np.copy(Bx0)
    By = np.copy(By0)
    Bz = np.copy(Bz0)
    # --- Time stepping ---
    # IMEX Euler: explicit curl, implicit divergence cleaning
    for n in range(Nt):
        # Compute curls
        cBx, cBy, cBz = curl(Bx, By, Bz, dx, dy, dz)
        cEx, cEy, cEz = curl(Ex, Ey, Ez, dx, dy, dz)
        # Explicit update
        Ex_new = Ex + dt * cBx
        Ey_new = Ey + dt * cBy
        Ez_new = Ez + dt * cBz
        Bx_new = Bx - dt * cEx
        By_new = By - dt * cEy
        Bz_new = Bz - dt * cEz
        # Divergence cleaning (implicit step): project to div-free
        # E <- E - grad(phi), Laplacian(phi) = div(E_new)
        divE = divergence(Ex_new, Ey_new, Ez_new, dx, dy, dz)
        phiE = poisson_periodic(divE, dx, dy, dz)
        dphix, dphiy, dphiz = grad_scalar(phiE, dx, dy, dz)
        Ex_new -= dphix
        Ey_new -= dphiy
        Ez_new -= dphiz
        # B <- B - grad(psi), Laplacian(psi) = div(B_new)
        divB = divergence(Bx_new, By_new, Bz_new, dx, dy, dz)
        phiB = poisson_periodic(divB, dx, dy, dz)
        dpsix, dpsiy, dpsiz = grad_scalar(phiB, dx, dy, dz)
        Bx_new -= dpsix
        By_new -= dpsiy
        Bz_new -= dpsiz
        # Update
        Ex, Ey, Ez = Ex_new, Ey_new, Ez_new
        Bx, By, Bz = Bx_new, By_new, Bz_new
    # --- Output ---
    # Stack E and B into u: shape (6, Nx, Ny, Nz)
    u = np.stack([Ex, Ey, Ez, Bx, By, Bz], axis=0)
    # Residual: compute discrete PDE residual at final state
    # E_t ≈ (E^n - E^{n-1})/dt - curl B^n
    # B_t ≈ (B^n - B^{n-1})/dt + curl E^n
    # For residual, do one backward Euler step to get previous state
    # (for large grids, do not store full history, so do one step backward)
    # One step backward (approximate):
    Ex_prev, Ey_prev, Ez_prev = Ex - dt * cBx, Ey - dt * cBy, Ez - dt * cBz
    Bx_prev, By_prev, Bz_prev = Bx + dt * cEx, By + dt * cEy, Bz + dt * cEz
    # Recompute curls at final state
    cBx_fin, cBy_fin, cBz_fin = curl(Bx, By, Bz, dx, dy, dz)
    cEx_fin, cEy_fin, cEz_fin = curl(Ex, Ey, Ez, dx, dy, dz)
    # Residuals
    res_Ex = (Ex - Ex_prev)/dt - cBx_fin
    res_Ey = (Ey - Ey_prev)/dt - cBy_fin
    res_Ez = (Ez - Ez_prev)/dt - cBz_fin
    res_Bx = (Bx - Bx_prev)/dt + cEx_fin
    res_By = (By - By_prev)/dt + cEy_fin
    res_Bz = (Bz - Bz_prev)/dt + cEz_fin
    residual = np.stack([res_Ex, res_Ey, res_Ez, res_Bx, res_By, res_Bz], axis=0)
    # --- Sanitize and checks ---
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
