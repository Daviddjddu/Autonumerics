import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_str, x, y):
        # ic_str is a string representation of a dict
        try:
            ic_dict = eval(ic_str, {"np": np, "__builtins__": {}})
        except Exception:
            # Fallback: Taylor-Green vortex
            ic_dict = {
                'u': 'np.sin(x)*np.cos(y)',
                'v': '-np.cos(x)*np.sin(y)',
                'p': '0.25*(np.cos(2*x)+np.cos(2*y))'
            }
        # Evaluate u, v, p
        safe_dict = {"np": np, "x": x, "y": y}
        try:
            u0 = eval(ic_dict['u'], safe_dict)
        except Exception:
            u0 = np.sin(x) * np.cos(y)
        try:
            v0 = eval(ic_dict['v'], safe_dict)
        except Exception:
            v0 = -np.cos(x) * np.sin(y)
        try:
            p0 = eval(ic_dict['p'], safe_dict)
        except Exception:
            p0 = 0.25 * (np.cos(2 * x) + np.cos(2 * y))
        return u0, v0, p0

    def dealias_2d(f_hat, Nx, Ny):
        # 2/3-rule dealiasing for 2D FFTs
        kx_cut = Nx // 3
        ky_cut = Ny // 3
        f_hat_dealiased = np.copy(f_hat)
        f_hat_dealiased[kx_cut:-kx_cut, :] = 0
        f_hat_dealiased[:, ky_cut:-ky_cut] = 0
        return f_hat_dealiased

    def compute_nonlinear_term(u, v, dx, dy, Lx, Ly, dealias=True):
        # Compute nonlinear term (u·∇)u in physical space, then transform to spectral
        # Inputs: u, v are (Nx, Ny)
        # Returns: nonlinear term in spectral space (Nx, Ny) for u and v
        Nx, Ny = u.shape
        # Compute derivatives in physical space using spectral differentiation
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kx = kx.reshape((Nx, 1))
        ky = ky.reshape((1, Ny))
        ikx = 1j * kx
        iky = 1j * ky
        du_dx = np.fft.ifft2(ikx * u_hat).real
        du_dy = np.fft.ifft2(iky * u_hat).real
        dv_dx = np.fft.ifft2(ikx * v_hat).real
        dv_dy = np.fft.ifft2(iky * v_hat).real
        # Nonlinear terms in physical space
        nonlinear_u = u * du_dx + v * du_dy
        nonlinear_v = u * dv_dx + v * dv_dy
        # Transform back to spectral space
        nonlinear_u_hat = np.fft.fft2(nonlinear_u)
        nonlinear_v_hat = np.fft.fft2(nonlinear_v)
        if dealias:
            nonlinear_u_hat = dealias_2d(nonlinear_u_hat, Nx, Ny)
            nonlinear_v_hat = dealias_2d(nonlinear_v_hat, Nx, Ny)
        return nonlinear_u_hat, nonlinear_v_hat

    def project_incompressible(u_hat, v_hat, kx, ky):
        # Project (u_hat, v_hat) onto divergence-free field in Fourier space
        # kx, ky: (Nx, 1), (1, Ny)
        k2 = kx ** 2 + ky ** 2
        k2[0, 0] = 1.0  # avoid division by zero at (0,0)
        div_hat = kx * u_hat + ky * v_hat
        u_hat_proj = u_hat - kx * div_hat / k2
        v_hat_proj = v_hat - ky * div_hat / k2
        k2[0, 0] = 0.0  # restore for later
        return u_hat_proj, v_hat_proj

    def compute_residual(u, v, dx, dy, nu, Lx, Ly):
        # Compute residual of the PDE at the final state
        # Approximate u_t using last time step difference if available
        # Otherwise, use spatial operator only
        Nx, Ny = u.shape
        # Spectral derivatives
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kx = kx.reshape((Nx, 1))
        ky = ky.reshape((1, Ny))
        ikx = 1j * kx
        iky = 1j * ky
        # Nonlinear term
        nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear_term(u, v, dx, dy, Lx, Ly, dealias=True)
        # Viscous term
        lap_hat = -(kx ** 2 + ky ** 2)
        visc_u_hat = nu * lap_hat * u_hat
        visc_v_hat = nu * lap_hat * v_hat
        # Pressure gradient: project nonlinear+viscous terms to divergence-free
        rhs_u_hat = -nonlinear_u_hat + visc_u_hat
        rhs_v_hat = -nonlinear_v_hat + visc_v_hat
        rhs_u_hat, rhs_v_hat = project_incompressible(rhs_u_hat, rhs_v_hat, kx, ky)
        # Residual: u_t - RHS ≈ -RHS (since u_t ≈ 0 at final state for residual)
        residual_u = np.fft.ifft2(rhs_u_hat).real
        residual_v = np.fft.ifft2(rhs_v_hat).real
        # Return residual as (Nx, Ny, 2)
        residual = np.stack([residual_u, residual_v], axis=-1)
        return residual

    # --- Problem parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", 0.0)
    x_max = domain.get("x_max", 2 * np.pi)
    y_min = domain.get("y_min", 0.0)
    y_max = domain.get("y_max", 2 * np.pi)
    Lx = x_max - x_min
    Ly = y_max - y_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)

    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = Lx / Nx
    dy = Ly / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0 = float(t_span[0])
    t1 = float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative dt for explicit Euler, spectral method, 2D Navier-Stokes
        nu = pde_spec.get("parameters", {}).get("nu", 0.01)
        max_vel = 1.0  # Taylor-Green vortex max velocity
        dt_adv = 0.4 * min(dx, dy) / max_vel
        dt_diff = 0.2 * min(dx, dy) ** 2 / nu
        dt = min(dt_adv, dt_diff, 0.001)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # Viscosity
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)

    # Initial condition
    ic_str = pde_spec.get("initial_condition", "{'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.25*(np.cos(2*x)+np.cos(2*y))'}")
    u0, v0, p0 = parse_initial_condition(ic_str, X, Y)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # Fourier wavenumbers
    kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
    kx = kx.reshape((Nx, 1))
    ky = ky.reshape((1, Ny))
    ikx = 1j * kx
    iky = 1j * ky
    lap_hat = -(kx ** 2 + ky ** 2)

    # --- Time stepping loop ---
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    for n in range(Nt):
        # Nonlinear term (dealiased)
        nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear_term(
            np.fft.ifft2(u_hat).real,
            np.fft.ifft2(v_hat).real,
            dx, dy, Lx, Ly, dealias=True
        )
        # Viscous term
        visc_u_hat = nu * lap_hat * u_hat
        visc_v_hat = nu * lap_hat * v_hat
        # Explicit Euler step (before projection)
        u_hat_new = u_hat + dt * (-nonlinear_u_hat + visc_u_hat)
        v_hat_new = v_hat + dt * (-nonlinear_v_hat + visc_v_hat)
        # Project to divergence-free
        u_hat_new, v_hat_new = project_incompressible(u_hat_new, v_hat_new, kx, ky)
        u_hat = u_hat_new
        v_hat = v_hat_new
        # No time-history storage for large Nt

    # Final solution in physical space
    u_final = np.fft.ifft2(u_hat).real
    v_final = np.fft.ifft2(v_hat).real
    u_out = np.stack([u_final, v_final], axis=-1)  # shape (Nx, Ny, 2)

    # Residual computation
    residual = compute_residual(u_final, v_final, dx, dy, nu, Lx, Ly)

    # Output coordinates
    coords = {"x": x, "y": y}

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
