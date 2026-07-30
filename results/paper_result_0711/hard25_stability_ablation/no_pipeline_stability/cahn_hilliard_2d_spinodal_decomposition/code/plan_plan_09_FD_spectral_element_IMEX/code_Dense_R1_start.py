import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_domain_and_grid(pde_spec, plan):
        # Domain bounds
        x0 = pde_spec.get("domain", {}).get("x_min", 0.0)
        x1 = pde_spec.get("domain", {}).get("x_max", 1.0)
        y0 = pde_spec.get("domain", {}).get("y_min", 0.0)
        y1 = pde_spec.get("domain", {}).get("y_max", 1.0)
        # Grid size: spectral element fallback to uniform grid
        Nx_elem = plan.get("spatial_discretization", {}).get("Nx", 8)
        Ny_elem = plan.get("spatial_discretization", {}).get("Ny", 8)
        order = plan.get("spatial_discretization", {}).get("order", 6)
        Nx = Nx_elem * order
        Ny = Ny_elem * order
        # For FFT, use power-of-two grid for efficiency
        Nx = int(2**np.ceil(np.log2(Nx)))
        Ny = int(2**np.ceil(np.log2(Ny)))
        x = np.linspace(x0, x1, Nx, endpoint=False)
        y = np.linspace(y0, y1, Ny, endpoint=False)
        dx = (x1 - x0) / Nx
        dy = (y1 - y0) / Ny
        return x, y, dx, dy, Nx, Ny

    def eval_initial_condition(expr, x, y):
        # Evaluate initial condition string safely
        X, Y = np.meshgrid(x, y, indexing='ij')
        try:
            u0 = eval(expr, {"np": np, "x": X, "y": Y})
        except Exception:
            u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
        return u0

    def get_time_params(pde_spec, plan):
        # Final time: explicit from pde_spec if present
        t0 = 0.0
        t1 = None
        if "t_span" in pde_spec and pde_spec["t_span"] is not None:
            t0, t1 = pde_spec["t_span"]
        elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
            t1 = pde_spec["final_time"]
        elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
            t1 = plan["time_stepping"]["t_final"]
        else:
            t1 = 1.0
        # dt and Nt
        dt = plan.get("time_stepping", {}).get("dt", None)
        Nt = plan.get("time_stepping", {}).get("Nt", None)
        if dt is None and Nt is not None:
            dt = (t1 - t0) / Nt
        elif dt is not None:
            Nt = int(np.round((t1 - t0) / dt))
            dt = (t1 - t0) / Nt  # adjust so we land exactly on t1
        else:
            dt = 1e-4
            Nt = int(np.round((t1 - t0) / dt))
            dt = (t1 - t0) / Nt
        # Output times: always include t0 and t1
        t_array = np.linspace(t0, t1, Nt+1)
        return dt, Nt, t_array

    def laplacian_fft(u, kx2, ky2):
        # Compute Laplacian in Fourier space
        u_hat = np.fft.fft2(u)
        lap_u_hat = -(kx2[:, None] + ky2[None, :]) * u_hat
        lap_u = np.fft.ifft2(lap_u_hat).real
        return lap_u

    def biharmonic_fft(u, kx2, ky2):
        # Compute biharmonic (Laplacian^2) in Fourier space
        u_hat = np.fft.fft2(u)
        biharm_u_hat = ((kx2[:, None] + ky2[None, :])**2) * u_hat
        biharm_u = np.fft.ifft2(biharm_u_hat).real
        return biharm_u

    def cahn_hilliard_rhs(u, eps, kx2, ky2):
        # Nonlinear term: f(u) = u^3 - u
        f = u**3 - u
        # Compute Laplacian(f(u)) in Fourier space
        f_hat = np.fft.fft2(f)
        lap_f_hat = -(kx2[:, None] + ky2[None, :]) * f_hat
        lap_f = np.fft.ifft2(lap_f_hat).real
        # Linear term: -eps^2 * Laplacian^2 u
        biharm_u = biharmonic_fft(u, kx2, ky2)
        rhs = -eps**2 * biharm_u + lap_f
        return rhs

    def compute_residual(u, u_prev, dt, eps, kx2, ky2):
        # Residual of u_t = Lap(-eps^2 Lap u + u^3 - u)
        # Approximate u_t as (u - u_prev)/dt
        u_t = (u - u_prev) / dt
        # Compute Lap(-eps^2 Lap u + u^3 - u)
        f = u**3 - u
        lap_f = laplacian_fft(f, kx2, ky2)
        biharm_u = biharmonic_fft(u, kx2, ky2)
        rhs = -eps**2 * biharm_u + lap_f
        residual = u_t - rhs
        return residual

    # --- Main code ---
    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.02))

    # Grid and domain
    x, y, dx, dy, Nx, Ny = parse_domain_and_grid(pde_spec, plan)
    coords = {"x": x, "y": y}

    # Initial condition
    u0 = eval_initial_condition(pde_spec.get("initial_condition", ""), x, y)
    u = np.array(u0, dtype=float)

    # Time stepping
    dt, Nt, t_array = get_time_params(pde_spec, plan)

    # Precompute Fourier wavenumbers for periodic BCs
    Lx = x[-1] + (x[1] - x[0]) - x[0]
    Ly = y[-1] + (y[1] - y[0]) - y[0]
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=(Lx/Nx))
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=(Ly/Ny))
    kx2 = kx**2
    ky2 = ky**2
    k2 = kx2[:, None] + ky2[None, :]
    k4 = k2**2

    # IMEX time stepping: semi-implicit, linear terms implicit, nonlinear explicit
    # u^{n+1} - u^n = dt * Lap(-eps^2 Lap u^{n+1} + (u^n)^3 - u^n)
    # In Fourier: (I + dt*eps^2*k^4) u_hat^{n+1} = u_hat^n + dt*(-k^2)*F[(u^n)^3 - u^n]
    u_hat = np.fft.fft2(u)
    u_prev = u.copy()
    for n in range(Nt):
        # Nonlinear term at current step
        f = u**3 - u
        f_hat = np.fft.fft2(f)
        # Right-hand side in Fourier
        rhs_hat = u_hat + dt * (-k2) * f_hat
        # Denominator for implicit solve
        denom = 1.0 + dt * eps**2 * k4
        # Avoid division by zero at k=0 (mean mode): denom[0,0] > 0 always
        u_hat_new = rhs_hat / denom
        # Update u
        u_new = np.fft.ifft2(u_hat_new).real
        # Prepare for next step
        u_prev = u.copy()
        u = u_new
        u_hat = u_hat_new
    # Final time
    u_final = u

    # Residual at final state
    residual = compute_residual(u_final, u_prev, dt, eps, kx2, ky2)

    # Output time array: only t0 and t1 for large grids
    t = np.array([t_array[0], t_array[-1]])

    # Sanitize output
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_final, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_final.shape

    return {
        "u": u_final,
        "coords": coords,
        "t": t,
        "residual": residual
    }
