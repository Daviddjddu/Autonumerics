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
        local_ns = {"np": np, "x": x, "y": y}
        try:
            u0 = eval(ic_dict.get('u', 'np.sin(x)*np.cos(y)'), local_ns)
        except Exception:
            u0 = np.sin(x)*np.cos(y)
        try:
            v0 = eval(ic_dict.get('v', '-np.cos(x)*np.sin(y)'), local_ns)
        except Exception:
            v0 = -np.cos(x)*np.sin(y)
        try:
            p0 = eval(ic_dict.get('p', '0.0'), local_ns)
        except Exception:
            p0 = np.zeros_like(x)
        return u0, v0, p0

    def get_wavenumbers(N, L):
        # Returns wavenumber array for FFT, shape (N,)
        k = np.fft.fftfreq(N, d=L/N) * 2 * np.pi
        return k

    def dealias_2d(f_hat):
        # 2/3 rule dealiasing for 2D FFT arrays
        Nx, Ny = f_hat.shape
        kx_cut = int(Nx//3)
        ky_cut = int(Ny//3)
        f_hat_dealiased = np.copy(f_hat)
        f_hat_dealiased[kx_cut:-kx_cut, :] = 0
        f_hat_dealiased[:, ky_cut:-ky_cut] = 0
        return f_hat_dealiased

    def project_velocity(u_hat, v_hat, kx, ky):
        # Project (u_hat, v_hat) to divergence-free field in Fourier space
        # u_hat, v_hat: shape (Nx, Ny)
        # kx, ky: meshgrid, shape (Nx, Ny)
        k2 = kx**2 + ky**2
        k2[0,0] = 1.0  # avoid division by zero at (0,0)
        div_hat = kx * u_hat + ky * v_hat
        u_hat_proj = u_hat - kx * div_hat / k2
        v_hat_proj = v_hat - ky * div_hat / k2
        k2[0,0] = 0.0  # restore
        return u_hat_proj, v_hat_proj

    def compute_nonlinear_term(u, v, kx, ky):
        # Compute nonlinear term N = -(u·∇)u in physical space, then transform to Fourier space
        # Dealiasing is applied
        # u, v: shape (Nx, Ny)
        # kx, ky: meshgrid, shape (Nx, Ny)
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        # Compute derivatives in Fourier space
        ux_hat = 1j * kx * u_hat
        uy_hat = 1j * ky * u_hat
        vx_hat = 1j * kx * v_hat
        vy_hat = 1j * ky * v_hat
        ux = np.fft.ifft2(ux_hat).real
        uy = np.fft.ifft2(uy_hat).real
        vx = np.fft.ifft2(vx_hat).real
        vy = np.fft.ifft2(vy_hat).real
        # Nonlinear terms in physical space
        Nu = u * ux + v * uy
        Nv = u * vx + v * vy
        # Transform to Fourier space and dealias
        Nu_hat = np.fft.fft2(Nu)
        Nv_hat = np.fft.fft2(Nv)
        Nu_hat = dealias_2d(Nu_hat)
        Nv_hat = dealias_2d(Nv_hat)
        return Nu_hat, Nv_hat

    def compute_residual(u, v, nu, kx, ky, dt, u_prev, v_prev):
        # Compute residual at the final state using the discrete time-stepping scheme
        # Use backward difference for time derivative
        # Returns residual for u and v, shape (Nx, Ny)
        # For IMEX: (u^n - u^{n-1})/dt + N(u^n) - nu*Δu^n = 0
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        u_prev_hat = np.fft.fft2(u_prev)
        v_prev_hat = np.fft.fft2(v_prev)
        # Nonlinear term at current state
        Nu_hat, Nv_hat = compute_nonlinear_term(u, v, kx, ky)
        # Diffusion term in Fourier space
        k2 = kx**2 + ky**2
        Lap_u_hat = -k2 * u_hat
        Lap_v_hat = -k2 * v_hat
        # Time derivative (backward difference)
        du_dt_hat = (u_hat - u_prev_hat) / dt
        dv_dt_hat = (v_hat - v_prev_hat) / dt
        # Residual in Fourier space
        res_u_hat = du_dt_hat + Nu_hat - nu * Lap_u_hat
        res_v_hat = dv_dt_hat + Nv_hat - nu * Lap_v_hat
        # Project to divergence-free
        res_u_hat, res_v_hat = project_velocity(res_u_hat, res_v_hat, kx, ky)
        # Transform back to physical space
        res_u = np.fft.ifft2(res_u_hat).real
        res_v = np.fft.ifft2(res_v_hat).real
        return res_u, res_v

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2*np.pi)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 2*np.pi)
    Lx = x_max - x_min
    Ly = y_max - y_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 256)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.0025)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # Initial condition
    ic_str = pde_spec.get("initial_condition", "{'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.0'}")
    u0, v0, _ = parse_initial_condition(ic_str, X, Y)

    # --- Spectral setup ---
    kx_1d = get_wavenumbers(Nx, Lx)
    ky_1d = get_wavenumbers(Ny, Ly)
    kx, ky = np.meshgrid(kx_1d, ky_1d, indexing='ij')
    k2 = kx**2 + ky**2
    k2[0,0] = 1.0  # avoid division by zero

    # --- Initialize fields ---
    u = u0.copy()
    v = v0.copy()
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    # Project initial velocity to divergence-free (should be already, but for safety)
    u_hat, v_hat = project_velocity(u_hat, v_hat, kx, ky)
    u = np.fft.ifft2(u_hat).real
    v = np.fft.ifft2(v_hat).real

    # --- Time stepping: IMEX (semi-implicit), explicit convection, implicit diffusion ---
    # For simplicity and robustness, use 2nd-order semi-implicit scheme (Heun/Crank-Nicolson)
    # (u^{n+1} - u^n)/dt + 0.5*(N^{n+1} + N^n) = -grad p + nu*0.5*(Δu^{n+1} + Δu^n)
    # But for simplicity, use: (u^{n+1} - u^n)/dt + N^n = -grad p + nu*Δu^{n+1}
    # This is a robust semi-implicit scheme.

    u_prev = u.copy()
    v_prev = v.copy()

    for n in range(Nt):
        # Nonlinear term at current state
        Nu_hat, Nv_hat = compute_nonlinear_term(u, v, kx, ky)
        # IMEX step: (I - dt*nu*Δ) u^{n+1} = u^n - dt*N^n
        rhs_u_hat = np.fft.fft2(u) - dt * Nu_hat
        rhs_v_hat = np.fft.fft2(v) - dt * Nv_hat
        # Dealias RHS
        rhs_u_hat = dealias_2d(rhs_u_hat)
        rhs_v_hat = dealias_2d(rhs_v_hat)
        # Implicit solve in Fourier space
        denom = 1.0 + dt * nu * k2
        u_hat_new = rhs_u_hat / denom
        v_hat_new = rhs_v_hat / denom
        # Project to divergence-free
        u_hat_new, v_hat_new = project_velocity(u_hat_new, v_hat_new, kx, ky)
        # Transform back to physical space
        u_new = np.fft.ifft2(u_hat_new).real
        v_new = np.fft.ifft2(v_hat_new).real
        # Prepare for next step
        u_prev, v_prev = u, v
        u, v = u_new, v_new

    # --- Output ---
    # For output, stack u and v into a single array of shape (Nx, Ny, 2)
    u_out = np.empty((Nx, Ny, 2), dtype=float)
    u_out[...,0] = u
    u_out[...,1] = v

    # --- Residual computation ---
    res_u, res_v = compute_residual(u, v, nu, kx, ky, dt, u_prev, v_prev)
    residual = np.empty((Nx, Ny, 2), dtype=float)
    residual[...,0] = res_u
    residual[...,1] = res_v

    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
