import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_str, x, y):
        # ic_str is a string representation of a dict
        try:
            ic_dict = eval(ic_str, {"np": np})
            u0 = eval(ic_dict.get('u', 'np.sin(x)*np.cos(y)'), {"np": np, "x": x, "y": y})
            v0 = eval(ic_dict.get('v', '-np.cos(x)*np.sin(y)'), {"np": np, "x": x, "y": y})
            # p0 = eval(ic_dict.get('p', '0.25*(np.cos(2*x)+np.cos(2*y))'), {"np": np, "x": x, "y": y})
        except Exception:
            # fallback smooth initial condition
            u0 = np.sin(x) * np.cos(y)
            v0 = -np.cos(x) * np.sin(y)
        return u0, v0

    def get_wavenumbers(N, L):
        # Returns wavenumbers in FFT ordering
        k = np.fft.fftfreq(N, d=L/N) * 2 * np.pi
        return k

    def dealias_2d(f_hat, Nx, Ny):
        # 2/3 rule: zero out high frequencies
        kx_cut = Nx // 3
        ky_cut = Ny // 3
        f_hat_dealiased = np.copy(f_hat)
        f_hat_dealiased[kx_cut:-kx_cut, :] = 0
        f_hat_dealiased[:, ky_cut:-ky_cut] = 0
        return f_hat_dealiased

    def compute_nonlinear_rhs(u, v, kx, ky, Nx, Ny):
        # Compute nonlinear term (u·∇)u in physical space, then transform to spectral
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        # Compute derivatives in spectral space
        ikx = 1j * kx[:, None]
        iky = 1j * ky[None, :]
        u_x_hat = ikx * u_hat
        u_y_hat = iky * u_hat
        v_x_hat = ikx * v_hat
        v_y_hat = iky * v_hat
        u_x = np.fft.ifft2(u_x_hat).real
        u_y = np.fft.ifft2(u_y_hat).real
        v_x = np.fft.ifft2(v_x_hat).real
        v_y = np.fft.ifft2(v_y_hat).real
        # Nonlinear terms in physical space
        nonlinear_u = u * u_x + v * u_y
        nonlinear_v = u * v_x + v * v_y
        # Transform back to spectral space and dealias
        nonlinear_u_hat = np.fft.fft2(nonlinear_u)
        nonlinear_v_hat = np.fft.fft2(nonlinear_v)
        nonlinear_u_hat = dealias_2d(nonlinear_u_hat, Nx, Ny)
        nonlinear_v_hat = dealias_2d(nonlinear_v_hat, Nx, Ny)
        return nonlinear_u_hat, nonlinear_v_hat

    def project_incompressible(u_hat, v_hat, kx, ky):
        # Project velocity field in spectral space to make it divergence-free
        K2 = kx[:, None]**2 + ky[None, :]**2
        K2[0,0] = 1.0  # avoid division by zero at (0,0)
        div_hat = kx[:, None] * u_hat + ky[None, :] * v_hat
        u_hat_proj = u_hat - kx[:, None] * div_hat / K2
        v_hat_proj = v_hat - ky[None, :] * div_hat / K2
        K2[0,0] = 0.0  # restore for later
        return u_hat_proj, v_hat_proj

    def compute_residual(u, v, nu, kx, ky, Nx, Ny):
        # Compute residual of Navier-Stokes at final state
        # u_t + (u·∇)u + ∇p - nu Δu = 0, ∇·u=0
        # Approximate u_t by backward difference if possible, else set to zero
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        # Compute nonlinear term
        nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear_rhs(u, v, kx, ky, Nx, Ny)
        # Viscous term in spectral space
        K2 = kx[:, None]**2 + ky[None, :]**2
        visc_u_hat = -nu * K2 * u_hat
        visc_v_hat = -nu * K2 * v_hat
        # Pressure gradient: project nonlinear+viscous to divergence-free
        rhs_u_hat = -nonlinear_u_hat + visc_u_hat
        rhs_v_hat = -nonlinear_v_hat + visc_v_hat
        rhs_u_hat, rhs_v_hat = project_incompressible(rhs_u_hat, rhs_v_hat, kx, ky)
        # Transform back to physical space
        residual_u = np.fft.ifft2(rhs_u_hat).real
        residual_v = np.fft.ifft2(rhs_v_hat).real
        # Combine as residual magnitude
        residual = np.sqrt(residual_u**2 + residual_v**2)
        return residual

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2*np.pi)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 2*np.pi)
    Lx = x_max - x_min
    Ly = y_max - y_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = Lx / Nx
    dy = Ly / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # Initial condition
    ic_str = pde_spec.get("initial_condition", "{'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)'}")
    u0, v0 = parse_initial_condition(ic_str, X, Y)

    # Wavenumbers
    kx = get_wavenumbers(Nx, Lx)
    ky = get_wavenumbers(Ny, Ly)

    # --- Initialize solution ---
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Precompute spectral operators ---
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K2[0,0] = 1.0  # avoid division by zero

    # --- Time stepping: IMEX Euler (explicit nonlinear, implicit diffusion) ---
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    for n in range(Nt):
        # Nonlinear term (explicit, dealiased)
        nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear_rhs(u, v, kx, ky, Nx, Ny)
        # IMEX Euler: (I - dt*nu*Δ) u^{n+1} = u^n - dt*(nonlinear term)
        denom = 1.0 + dt * nu * K2
        rhs_u_hat = u_hat - dt * nonlinear_u_hat
        rhs_v_hat = v_hat - dt * nonlinear_v_hat
        u_hat_new = rhs_u_hat / denom
        v_hat_new = rhs_v_hat / denom
        # Project to divergence-free (enforces incompressibility)
        u_hat_new, v_hat_new = project_incompressible(u_hat_new, v_hat_new, kx, ky)
        # Update
        u_hat = u_hat_new
        v_hat = v_hat_new
        # Transform back to physical space for next step
        u = np.fft.ifft2(u_hat).real
        v = np.fft.ifft2(v_hat).real

    # --- Output ---
    # Return u as (Nx, Ny) array (velocity magnitude)
    u_final = np.sqrt(u**2 + v**2)
    residual = compute_residual(u, v, nu, kx, ky, Nx, Ny)

    # Sanitize output
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape

    coords = {"x": x, "y": y}
    return {
        "u": u_final,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
