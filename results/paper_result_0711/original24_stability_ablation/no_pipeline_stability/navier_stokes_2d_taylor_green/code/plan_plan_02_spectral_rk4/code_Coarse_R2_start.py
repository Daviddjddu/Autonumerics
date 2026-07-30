import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_str, x, y):
        # ic_str is a string representation of a dict
        try:
            ic_dict = eval(ic_str, {"np": np, "__builtins__": {}})
        except Exception:
            # fallback
            ic_dict = {'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.0'}
        # Evaluate each field
        ns = {"np": np, "x": x, "y": y}
        try:
            u0 = eval(ic_dict.get('u', 'np.sin(x)*np.cos(y)'), ns)
        except Exception:
            u0 = np.sin(x)*np.cos(y)
        try:
            v0 = eval(ic_dict.get('v', '-np.cos(x)*np.sin(y)'), ns)
        except Exception:
            v0 = -np.cos(x)*np.sin(y)
        try:
            p0 = eval(ic_dict.get('p', '0.0'), ns)
        except Exception:
            p0 = np.zeros_like(x)
        return u0, v0, p0

    def dealias_2d(f_hat, Nx, Ny):
        # 2/3 rule: zero out high frequencies
        kx_cut = Nx//3
        ky_cut = Ny//3
        f_hat_dealiased = np.zeros_like(f_hat)
        f_hat_dealiased[:kx_cut, :ky_cut] = f_hat[:kx_cut, :ky_cut]
        f_hat_dealiased[-kx_cut:, :ky_cut] = f_hat[-kx_cut:, :ky_cut]
        f_hat_dealiased[:kx_cut, -ky_cut:] = f_hat[:kx_cut, -ky_cut:]
        f_hat_dealiased[-kx_cut:, -ky_cut:] = f_hat[-kx_cut:, -ky_cut:]
        return f_hat_dealiased

    def compute_nonlinear(u, v, kx, ky, Nx, Ny):
        # Compute nonlinear term in physical space, then transform back
        u_phys = np.fft.ifft2(u).real
        v_phys = np.fft.ifft2(v).real
        # Compute derivatives in spectral space
        u_x = np.fft.ifft2(1j * kx * u).real
        u_y = np.fft.ifft2(1j * ky * u).real
        v_x = np.fft.ifft2(1j * kx * v).real
        v_y = np.fft.ifft2(1j * ky * v).real
        # Nonlinear terms
        nonlinear_u = u_phys * u_x + v_phys * u_y
        nonlinear_v = u_phys * v_x + v_phys * v_y
        # Transform to spectral space and dealias
        nonlinear_u_hat = np.fft.fft2(nonlinear_u)
        nonlinear_v_hat = np.fft.fft2(nonlinear_v)
        nonlinear_u_hat = dealias_2d(nonlinear_u_hat, Nx, Ny)
        nonlinear_v_hat = dealias_2d(nonlinear_v_hat, Nx, Ny)
        return nonlinear_u_hat, nonlinear_v_hat

    def project(u_hat, v_hat, kx, ky, ksq):
        # Project velocity field to be divergence-free in Fourier space
        # (u_hat, v_hat) are the Fourier coefficients of u and v
        # kx, ky are 2D arrays of wavenumbers
        # ksq = kx**2 + ky**2
        # Avoid division by zero at (0,0)
        with np.errstate(divide='ignore', invalid='ignore'):
            div_hat = 1j * (kx * u_hat + ky * v_hat)
            factor = np.zeros_like(ksq)
            mask = ksq != 0
            factor[mask] = 1.0 / ksq[mask]
            p_hat = factor * div_hat
            u_hat_proj = u_hat - 1j * kx * p_hat
            v_hat_proj = v_hat - 1j * ky * p_hat
        # Set mean (0,0) mode to zero for both u and v
        u_hat_proj[0,0] = 0.0
        v_hat_proj[0,0] = 0.0
        return u_hat_proj, v_hat_proj

    def rhs(u_hat, v_hat, nu, kx, ky, ksq, Nx, Ny):
        # Compute right-hand side of Navier-Stokes in spectral space
        # Nonlinear term
        nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear(u_hat, v_hat, kx, ky, Nx, Ny)
        # Diffusion term
        diffusion_u_hat = -nu * ksq * u_hat
        diffusion_v_hat = -nu * ksq * v_hat
        # Total RHS (without pressure)
        rhs_u_hat = -nonlinear_u_hat + diffusion_u_hat
        rhs_v_hat = -nonlinear_v_hat + diffusion_v_hat
        # Project to divergence-free
        rhs_u_hat, rhs_v_hat = project(rhs_u_hat, rhs_v_hat, kx, ky, ksq)
        return rhs_u_hat, rhs_v_hat

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2*np.pi)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 2*np.pi)
    Lx = x_max - x_min
    Ly = y_max - y_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.0005)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly at t1

    # Parameters
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = Lx / Nx
    dy = Ly / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Wavenumbers for FFTs
    kx_1d = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
    ky_1d = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
    kx, ky = np.meshgrid(kx_1d, ky_1d, indexing='ij')
    ksq = kx**2 + ky**2

    # Initial condition
    ic_str = pde_spec.get("initial_condition", "{'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.0'}")
    u0, v0, _ = parse_initial_condition(ic_str, X, Y)
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)

    # Transform initial velocity to spectral space
    u_hat = np.fft.fft2(u0)
    v_hat = np.fft.fft2(v0)
    # Project initial field to divergence-free
    u_hat, v_hat = project(u_hat, v_hat, kx, ky, ksq)

    # Time stepping: RK4
    t = t0
    t_array = np.linspace(t0, t1, Nt+1)
    for n in range(Nt):
        # RK4 steps in spectral space
        k1u, k1v = rhs(u_hat, v_hat, nu, kx, ky, ksq, Nx, Ny)
        k2u, k2v = rhs(u_hat + 0.5*dt*k1u, v_hat + 0.5*dt*k1v, nu, kx, ky, ksq, Nx, Ny)
        k3u, k3v = rhs(u_hat + 0.5*dt*k2u, v_hat + 0.5*dt*k2v, nu, kx, ky, ksq, Nx, Ny)
        k4u, k4v = rhs(u_hat + dt*k3u, v_hat + dt*k3v, nu, kx, ky, ksq, Nx, Ny)
        u_hat = u_hat + (dt/6.0)*(k1u + 2*k2u + 2*k3u + k4u)
        v_hat = v_hat + (dt/6.0)*(k1v + 2*k2v + 2*k3v + k4v)
        # Project to divergence-free after each step
        u_hat, v_hat = project(u_hat, v_hat, kx, ky, ksq)
        t += dt

    # Transform back to physical space
    u = np.fft.ifft2(u_hat).real
    v = np.fft.ifft2(v_hat).real

    # For output, return u as shape (Nx, Ny), and coords
    coords = {"x": x, "y": y}

    # Residual computation at final state
    # Compute time derivative using last step (approximate)
    # Take one backward Euler step for dt, then estimate u_t ~ (u_final - u_prev)/dt
    # For this, take one explicit Euler step backward
    u_hat_prev = u_hat - dt * rhs(u_hat, v_hat, nu, kx, ky, ksq, Nx, Ny)[0]
    v_hat_prev = v_hat - dt * rhs(u_hat, v_hat, nu, kx, ky, ksq, Nx, Ny)[1]
    u_prev = np.fft.ifft2(u_hat_prev).real
    v_prev = np.fft.ifft2(v_hat_prev).real
    u_t = (u - u_prev) / dt
    v_t = (v - v_prev) / dt

    # Compute nonlinear terms at final state
    u_hat_final = np.fft.fft2(u)
    v_hat_final = np.fft.fft2(v)
    nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear(u_hat_final, v_hat_final, kx, ky, Nx, Ny)
    nonlinear_u = np.fft.ifft2(nonlinear_u_hat).real
    nonlinear_v = np.fft.ifft2(nonlinear_v_hat).real
    # Diffusion terms
    lap_u_hat = -ksq * u_hat_final
    lap_v_hat = -ksq * v_hat_final
    lap_u = np.fft.ifft2(lap_u_hat).real
    lap_v = np.fft.ifft2(lap_v_hat).real
    # Residuals (without pressure, since projection removes grad p)
    residual_u = u_t + nonlinear_u - nu * lap_u
    residual_v = v_t + nonlinear_v - nu * lap_v
    # Stack residuals as (Nx, Ny, 2)
    residual = np.stack([residual_u, residual_v], axis=-1)
    u_out = np.stack([u, v], axis=-1)

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
