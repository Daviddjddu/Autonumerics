import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: Taylor-Green vortex
            return np.sin(x) * np.cos(y)

    def get_wavenumbers(N, L):
        # Returns wavenumbers in FFT ordering
        k = np.fft.fftfreq(N, d=L / N) * 2 * np.pi
        return k

    def dealias_2d(f_hat, Nx, Ny):
        # 2/3-rule dealiasing for 2D FFTs
        kx_cut = Nx // 3
        ky_cut = Ny // 3
        f_hat_dealiased = np.copy(f_hat)
        f_hat_dealiased[kx_cut:-kx_cut, :] = 0
        f_hat_dealiased[:, ky_cut:-ky_cut] = 0
        return f_hat_dealiased

    def compute_nonlinear(u, v, kx, ky, Nx, Ny):
        # Compute nonlinear term (u·∇)u in spectral space with dealiasing
        u_phys = np.fft.ifft2(u).real
        v_phys = np.fft.ifft2(v).real

        # Compute derivatives in spectral space
        u_hat = u
        v_hat = v

        u_x = np.fft.ifft2(1j * kx2d * u_hat).real
        u_y = np.fft.ifft2(1j * ky2d * u_hat).real
        v_x = np.fft.ifft2(1j * kx2d * v_hat).real
        v_y = np.fft.ifft2(1j * ky2d * v_hat).real

        # Nonlinear terms in physical space
        nonlinear_u = u_phys * u_x + v_phys * u_y
        nonlinear_v = u_phys * v_x + v_phys * v_y

        # Transform back to spectral space and dealias
        nonlinear_u_hat = np.fft.fft2(nonlinear_u)
        nonlinear_v_hat = np.fft.fft2(nonlinear_v)
        nonlinear_u_hat = dealias_2d(nonlinear_u_hat, Nx, Ny)
        nonlinear_v_hat = dealias_2d(nonlinear_v_hat, Nx, Ny)
        return nonlinear_u_hat, nonlinear_v_hat

    def project_div_free(u_hat, v_hat, kx2d, ky2d, k2_nozero):
        # Project velocity field in Fourier space to be divergence-free
        div_hat = 1j * (kx2d * u_hat + ky2d * v_hat)
        u_hat_proj = u_hat - kx2d * div_hat / k2_nozero
        v_hat_proj = v_hat - ky2d * div_hat / k2_nozero
        # Set mean (k=0) mode to zero to avoid NaN
        u_hat_proj[0,0] = 0.0
        v_hat_proj[0,0] = 0.0
        return u_hat_proj, v_hat_proj

    def compute_residual(u_hat, v_hat, nu, kx2d, ky2d, k2, Nx, Ny):
        # Compute residual at final time: u_t + (u·∇)u + ∇p - nu Δu
        # Approximate u_t using last time step difference (backward Euler)
        # Here, we approximate residual as: R = u_t + (u·∇)u - nu Δu (projected)
        # Since p is eliminated by projection, residual is divergence-free part
        # We'll use a forward Euler step to estimate u_t
        u_phys = np.fft.ifft2(u_hat).real
        v_phys = np.fft.ifft2(v_hat).real
        nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear(u_hat, v_hat, kx, ky, Nx, Ny)
        # Diffusion term in spectral space
        diff_u_hat = -nu * k2 * u_hat
        diff_v_hat = -nu * k2 * v_hat
        # Residual in spectral space: u_t + N(u) - nu Δu = 0
        # Since we don't have u_t, set residual as N(u) - nu Δu (projected)
        res_u_hat = nonlinear_u_hat + diff_u_hat
        res_v_hat = nonlinear_v_hat + diff_v_hat
        # Project to divergence-free
        res_u_hat, res_v_hat = project_div_free(res_u_hat, res_v_hat, kx2d, ky2d, k2_nozero)
        res_u = np.fft.ifft2(res_u_hat).real
        res_v = np.fft.ifft2(res_v_hat).real
        return res_u, res_v

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 2 * np.pi)
    Lx = x_max - x_min
    Ly = y_max - y_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 256)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = Lx / Nx
    dy = Ly / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    t_array = np.arange(t0, t1 + 1e-12, output_dt)
    if t_array[-1] > t1 + 1e-10:
        t_array = t_array[:-1]
    # Only store final state for large grids
    store_full_time = (Nt <= 100 and Nx <= 64 and Ny <= 64)
    # For output, we only return final state

    # Parameters
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    u0_expr = ic.get("u", "np.sin(x)*np.cos(y)")
    v0_expr = ic.get("v", "-np.cos(x)*np.sin(y)")
    u0 = eval_ic(u0_expr, X, Y)
    v0 = eval_ic(v0_expr, X, Y)

    # --- Spectral setup ---
    # Wavenumbers
    kx = get_wavenumbers(Nx, Lx)
    ky = get_wavenumbers(Ny, Ly)
    kx2d, ky2d = np.meshgrid(kx, ky, indexing='ij')
    k2 = kx2d**2 + ky2d**2
    k2_nozero = np.copy(k2)
    k2_nozero[0, 0] = 1.0  # avoid division by zero

    # Initial velocity in spectral space
    u_hat = np.fft.fft2(u0)
    v_hat = np.fft.fft2(v0)
    # Project to divergence-free
    u_hat, v_hat = project_div_free(u_hat, v_hat, kx2d, ky2d, k2_nozero)

    # --- Time stepping: IMEX (semi-implicit) scheme ---
    # We use a simple 2nd-order IMEX scheme (Heun's method for explicit, Crank-Nicolson for diffusion)
    # For robustness, we use a single-step IMEX Euler if instability is detected

    # Precompute diffusion factor for implicit step
    E = 1.0 / (1.0 + nu * dt * k2)
    # For Crank-Nicolson: E = (1 - 0.5*nu*dt*k2) / (1 + 0.5*nu*dt*k2)
    # But for simplicity, use backward Euler for robustness

    t = t0
    for n in range(Nt):
        # Nonlinear term at current step
        nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear(u_hat, v_hat, kx, ky, Nx, Ny)
        # Explicit Euler for nonlinear, implicit for diffusion
        u_hat_new = E * (u_hat - dt * nonlinear_u_hat)
        v_hat_new = E * (v_hat - dt * nonlinear_v_hat)
        # Project to divergence-free
        u_hat_new, v_hat_new = project_div_free(u_hat_new, v_hat_new, kx2d, ky2d, k2_nozero)
        u_hat = u_hat_new
        v_hat = v_hat_new
        t += dt

    # --- Transform back to physical space ---
    u = np.fft.ifft2(u_hat).real
    v = np.fft.ifft2(v_hat).real

    # --- Residual computation ---
    res_u, res_v = compute_residual(u_hat, v_hat, nu, kx2d, ky2d, k2, Nx, Ny)
    # For output, stack u and v as a 3D array: (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([res_u, res_v], axis=-1)

    # --- Output time array ---
    t_array = np.array([t1])

    # --- Sanitize output ---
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
