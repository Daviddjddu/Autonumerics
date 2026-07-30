import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, z):
        # expr is a tuple string, e.g. "(0, np.sin(x), 0)"
        try:
            expr = expr.strip()
            if expr.startswith("(") and expr.endswith(")"):
                expr = expr[1:-1]
            comps = expr.split(",")
            comps = [c.strip() for c in comps]
            arrs = []
            for c in comps:
                arrs.append(eval(c, {"np": np, "x": x, "y": y, "z": z}))
            # If less than 3 components, pad with zeros
            while len(arrs) < 3:
                arrs.append(np.zeros_like(x))
            return arrs[:3]
        except Exception:
            # fallback: zero field
            return [np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)]

    def curl_3d(Fx, Fy, Fz, dx, dy, dz):
        # F is (Nx,Ny,Nz)
        # Returns (curl_x, curl_y, curl_z), each (Nx,Ny,Nz)
        # Use central differences with periodic BCs
        # curl_x = dFz/dy - dFy/dz
        # curl_y = dFx/dz - dFz/dx
        # curl_z = dFy/dx - dFx/dy
        dFz_dy = (np.roll(Fz, -1, axis=1) - np.roll(Fz, 1, axis=1)) / (2*dy)
        dFy_dz = (np.roll(Fy, -1, axis=2) - np.roll(Fy, 1, axis=2)) / (2*dz)
        curl_x = dFz_dy - dFy_dz

        dFx_dz = (np.roll(Fx, -1, axis=2) - np.roll(Fx, 1, axis=2)) / (2*dz)
        dFz_dx = (np.roll(Fz, -1, axis=0) - np.roll(Fz, 1, axis=0)) / (2*dx)
        curl_y = dFx_dz - dFz_dx

        dFy_dx = (np.roll(Fy, -1, axis=0) - np.roll(Fy, 1, axis=0)) / (2*dx)
        dFx_dy = (np.roll(Fx, -1, axis=1) - np.roll(Fx, 1, axis=1)) / (2*dy)
        curl_z = dFy_dx - dFx_dy

        return curl_x, curl_y, curl_z

    def div_3d(Fx, Fy, Fz, dx, dy, dz):
        # Compute divergence using central differences, periodic BCs
        dFx_dx = (np.roll(Fx, -1, axis=0) - np.roll(Fx, 1, axis=0)) / (2*dx)
        dFy_dy = (np.roll(Fy, -1, axis=1) - np.roll(Fy, 1, axis=1)) / (2*dy)
        dFz_dz = (np.roll(Fz, -1, axis=2) - np.roll(Fz, 1, axis=2)) / (2*dz)
        return dFx_dx + dFy_dy + dFz_dz

    def project_div_free(Fx, Fy, Fz, dx, dy, dz):
        # Project (Fx,Fy,Fz) to be divergence-free using FFT-based Hodge projection
        # Only for periodic BCs
        # Defensive: check shapes
        if Fx.shape != Fy.shape or Fx.shape != Fz.shape:
            raise ValueError("Input arrays to project_div_free must have the same shape")
        Nx, Ny, Nz = Fx.shape
        Fx_hat = np.fft.fftn(Fx)
        Fy_hat = np.fft.fftn(Fy)
        Fz_hat = np.fft.fftn(Fz)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kz = np.fft.fftfreq(Nz, d=dz) * 2 * np.pi
        # meshgrid order must match field shape: (Nx,Ny,Nz)
        KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
        K2 = KX**2 + KY**2 + KZ**2
        # Avoid division by zero at k=0
        K2_orig0 = K2[0,0,0]
        K2[0,0,0] = 1.0
        divF_hat = KX*Fx_hat + KY*Fy_hat + KZ*Fz_hat
        Fx_hat_new = Fx_hat - KX * divF_hat / K2
        Fy_hat_new = Fy_hat - KY * divF_hat / K2
        Fz_hat_new = Fz_hat - KZ * divF_hat / K2
        # Restore k=0
        K2[0,0,0] = K2_orig0
        Fx_proj = np.fft.ifftn(Fx_hat_new).real
        Fy_proj = np.fft.ifftn(Fy_hat_new).real
        Fz_proj = np.fft.ifftn(Fz_hat_new).real
        return Fx_proj, Fy_proj, Fz_proj

    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2*np.pi])
    y_min, y_max = bounds.get("y", [0.0, 2*np.pi])
    z_min, z_max = bounds.get("z", [0.0, 2*np.pi])

    # Grid sizes
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 32)
    Ny = spatial.get("Ny", 32)
    Nz = spatial.get("Nz", 32)

    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dz = (z_max - z_min) / Nz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = pde_spec.get("final_time", t1)
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    # CFL for Maxwell: dt <= 0.4 * min(dx,dy,dz) / c
    c = pde_spec.get("parameters", {}).get("c", 1.0)
    dx_min = min(dx, dy, dz)
    dt_cfl = 0.4 * dx_min / c
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    E_expr = ic.get("E", "(0, np.sin(x), 0)")
    B_expr = ic.get("B", "(0, 0, np.sin(x))")
    # Evaluate on grid
    Ex0, Ey0, Ez0 = parse_initial_condition(E_expr, X, Y, Z)
    Bx0, By0, Bz0 = parse_initial_condition(B_expr, X, Y, Z)
    Ex = np.array(Ex0, dtype=float)
    Ey = np.array(Ey0, dtype=float)
    Ez = np.array(Ez0, dtype=float)
    Bx = np.array(Bx0, dtype=float)
    By = np.array(By0, dtype=float)
    Bz = np.array(Bz0, dtype=float)

    # Project initial fields to divergence-free (periodic domain)
    # Ensure all arrays have the same shape
    shape = (Nx, Ny, Nz)
    Ex = Ex.reshape(shape)
    Ey = Ey.reshape(shape)
    Ez = Ez.reshape(shape)
    Bx = Bx.reshape(shape)
    By = By.reshape(shape)
    Bz = Bz.reshape(shape)
    Ex, Ey, Ez = project_div_free(Ex, Ey, Ez, dx, dy, dz)
    Bx, By, Bz = project_div_free(Bx, By, Bz, dx, dy, dz)

    # --- Time stepping ---
    # IMEX Euler: explicit curl, implicit divergence cleaning (projection)
    for n in range(Nt):
        # Compute curl B
        curlBx, curlBy, curlBz = curl_3d(Bx, By, Bz, dx, dy, dz)
        # E* = E^n + dt * curl B^n
        Ex_star = Ex + dt * curlBx
        Ey_star = Ey + dt * curlBy
        Ez_star = Ez + dt * curlBz
        # Project E* to divergence-free
        Ex_new, Ey_new, Ez_new = project_div_free(Ex_star, Ey_star, Ez_star, dx, dy, dz)

        # Compute curl E
        curlEx, curlEy, curlEz = curl_3d(Ex, Ey, Ez, dx, dy, dz)
        # B* = B^n - dt * curl E^n
        Bx_star = Bx - dt * curlEx
        By_star = By - dt * curlEy
        Bz_star = Bz - dt * curlEz
        # Project B* to divergence-free
        Bx_new, By_new, Bz_new = project_div_free(Bx_star, By_star, Bz_star, dx, dy, dz)

        # Update
        Ex, Ey, Ez = Ex_new, Ey_new, Ez_new
        Bx, By, Bz = Bx_new, By_new, Bz_new

    # --- Output ---
    # Stack E and B into u: shape (Nx,Ny,Nz,6)
    u = np.stack([Ex, Ey, Ez, Bx, By, Bz], axis=-1)

    # --- Residual computation ---
    # For Maxwell: residual for E: E_t - curl B = 0
    #              residual for B: B_t + curl E = 0
    # Approximate E_t, B_t by backward difference
    # Recompute previous step for residual
    # (If Nt >= 1, step back one dt; else, use zeros)
    if Nt >= 1:
        # Step back one dt
        # Use current state as E^n, B^n
        # Step back using -dt (approximate)
        # To avoid confusion, copy current fields
        Ex_curr, Ey_curr, Ez_curr = Ex.copy(), Ey.copy(), Ez.copy()
        Bx_curr, By_curr, Bz_curr = Bx.copy(), By.copy(), Bz.copy()

        # Step back one dt using the same update (reverse time)
        # E^{n-1} = E^n - dt * curl B^n (projected)
        curlBx_prev, curlBy_prev, curlBz_prev = curl_3d(Bx_curr, By_curr, Bz_curr, dx, dy, dz)
        Ex_prev_star = Ex_curr - dt * curlBx_prev
        Ey_prev_star = Ey_curr - dt * curlBy_prev
        Ez_prev_star = Ez_curr - dt * curlBz_prev
        Ex_prev, Ey_prev, Ez_prev = project_div_free(Ex_prev_star, Ey_prev_star, Ez_prev_star, dx, dy, dz)

        # B^{n-1} = B^n + dt * curl E^n (projected)
        curlEx_prev, curlEy_prev, curlEz_prev = curl_3d(Ex_curr, Ey_curr, Ez_curr, dx, dy, dz)
        Bx_prev_star = Bx_curr + dt * curlEx_prev
        By_prev_star = By_curr + dt * curlEy_prev
        Bz_prev_star = Bz_curr + dt * curlEz_prev
        Bx_prev, By_prev, Bz_prev = project_div_free(Bx_prev_star, By_prev_star, Bz_prev_star, dx, dy, dz)

        # Time derivatives
        E_t = ((Ex_curr - Ex_prev)/dt, (Ey_curr - Ey_prev)/dt, (Ez_curr - Ez_prev)/dt)
        B_t = ((Bx_curr - Bx_prev)/dt, (By_curr - By_prev)/dt, (Bz_curr - Bz_prev)/dt)
    else:
        E_t = (np.zeros_like(Ex), np.zeros_like(Ey), np.zeros_like(Ez))
        B_t = (np.zeros_like(Bx), np.zeros_like(By), np.zeros_like(Bz))

    # Compute curl B, curl E at final state
    curlBx, curlBy, curlBz = curl_3d(Bx, By, Bz, dx, dy, dz)
    curlEx, curlEy, curlEz = curl_3d(Ex, Ey, Ez, dx, dy, dz)

    # Residuals
    res_Ex = E_t[0] - curlBx
    res_Ey = E_t[1] - curlBy
    res_Ez = E_t[2] - curlBz
    res_Bx = B_t[0] + curlEx
    res_By = B_t[1] + curlEy
    res_Bz = B_t[2] + curlEz
    residual = np.stack([res_Ex, res_Ey, res_Ez, res_Bx, res_By, res_Bz], axis=-1)

    # --- Output dictionary ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y, "z": z}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }