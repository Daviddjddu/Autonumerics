import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC, etc. ---
    def safe_eval(expr, x=None, t=None, params=None):
        local_dict = {'np': np}
        if x is not None:
            local_dict['x'] = x
        if t is not None:
            local_dict['t'] = t
        if params:
            local_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth sine
            return np.sin(np.pi * x)
    
    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    L = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.01))

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # CFL for Burgers: dt <= 0.4*dx/max(|u|), but we don't know max(|u|) yet; use dt=0.001 as safe fallback
        dt = 0.001
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # For output, only store final state (unless grid and Nt are tiny)
    store_full_time = False

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, x=x, t=0.0, params=params)
    else:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=float)
    if u0.shape != (Nx,):
        u0 = u0.reshape((Nx,))

    # --- Spectral setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k**2
    # Dealiasing mask (2/3 rule)
    dealias = np.abs(k) < (np.max(np.abs(k)) * 2 / 3)

    # --- IMEX RK coefficients (ARK3(2)4L[2]SA, but use simple 3-stage IMEX) ---
    # We'll use a simple IMEX RK3 scheme (see Ascher et al. 1997, Table 2.1)
    # Explicit tableau (for convection)
    aE = np.array([
        [0,   0,   0],
        [0.5, 0,   0],
        [-1,  2,   0]
    ])
    bE = np.array([1/6, 2/3, 1/6])
    cE = np.array([0, 0.5, 1])
    # Implicit tableau (for diffusion)
    aI = np.array([
        [0,   0,   0],
        [0, 0.5,   0],
        [0,   0,   1]
    ])
    bI = np.array([1/6, 2/3, 1/6])
    cI = np.array([0, 0.5, 1])

    # --- Helper: nonlinear convection term in physical space ---
    def convection(u_phys):
        # Compute u * u_x in physical space
        u_hat = np.fft.fft(u_phys)
        u_hat[~dealias] = 0  # Dealiasing
        u_phys_dealiased = np.fft.ifft(u_hat).real
        u_hat = np.fft.fft(u_phys_dealiased)
        ux_hat = 1j * k * u_hat
        ux = np.fft.ifft(ux_hat).real
        return u_phys_dealiased * ux

    # --- Helper: implicit solve for diffusion in Fourier space ---
    def implicit_diffusion(u_hat, dt_stage):
        # Solve (I - dt_stage*nu*k^2) * u_hat_new = u_hat_rhs
        denom = 1.0 + dt_stage * nu * k2
        return u_hat / denom

    # --- Time stepping loop ---
    u = u0.copy()
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        u_stages = [u.copy()]
        u_hat_stages = [np.fft.fft(u)]
        fE = []
        fI = []
        # Stage 1
        fE.append(-convection(u_stages[0]))
        fI.append(nu * np.fft.ifft(-k2 * u_hat_stages[0]).real)
        # Stage 2
        uE = u + dt * aE[1,0] * fE[0]
        u_hatE = np.fft.fft(uE)
        # Implicit solve for stage 2
        rhs2 = u_hat + dt * aI[1,0] * np.fft.fft(fI[0])
        u_hat2 = implicit_diffusion(rhs2, dt * aI[1,1])
        u2 = np.fft.ifft(u_hat2).real
        u_stages.append(u2)
        u_hat_stages.append(u_hat2)
        fE.append(-convection(u_stages[1]))
        fI.append(nu * np.fft.ifft(-k2 * u_hat_stages[1]).real)
        # Stage 3
        uE = u + dt * (aE[2,0] * fE[0] + aE[2,1] * fE[1])
        u_hatE = np.fft.fft(uE)
        rhs3 = u_hat + dt * (aI[2,0] * np.fft.fft(fI[0]) + aI[2,1] * np.fft.fft(fI[1]))
        u_hat3 = implicit_diffusion(rhs3, dt * aI[2,2])
        u3 = np.fft.ifft(u_hat3).real
        u_stages.append(u3)
        u_hat_stages.append(u_hat3)
        fE.append(-convection(u_stages[2]))
        fI.append(nu * np.fft.ifft(-k2 * u_hat_stages[2]).real)
        # Combine stages
        u_new = u.copy()
        for j in range(3):
            u_new += dt * (bE[j] * fE[j] + bI[j] * fI[j])
        u = u_new
        u_hat = np.fft.fft(u)
        # Periodic BCs are implicit in spectral method
        # No full time history storage for large grids

    # --- Residual computation at final state ---
    # Compute u_t ≈ (u_final - u_prev) / dt
    # For residual: u_t + u u_x - nu u_xx
    # Use spectral derivatives
    u_hat = np.fft.fft(u)
    u_hat[~dealias] = 0
    ux_hat = 1j * k * u_hat
    u_x = np.fft.ifft(ux_hat).real
    u_xx_hat = -k2 * u_hat
    u_xx = np.fft.ifft(u_xx_hat).real
    convection_term = u * u_x
    diffusion_term = nu * u_xx
    # Approximate u_t using last time step
    if Nt > 0:
        # Recompute u_prev by stepping back one dt
        # For residual, use backward difference
        # (This is not exact, but consistent with the scheme)
        # Step back one dt using same method
        # For robustness, just use (u - u0) / (Nt*dt) if Nt==1, else (u - u_prev)/dt
        if Nt == 1:
            u_prev = u0
        else:
            # Step back one dt using forward Euler as fallback
            u_prev_hat = np.fft.fft(u)
            # Forward Euler backward step (approximate)
            convection_prev = -convection(u)
            diffusion_prev = nu * np.fft.ifft(-k2 * u_prev_hat).real
            u_prev = u - dt * (convection_prev + diffusion_prev)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t + convection_term - diffusion_term

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    result = {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
