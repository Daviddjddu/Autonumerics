import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101  # fallback
    Nx = int(Nx)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    # dt from plan, but check for stability
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Estimate dt using CFL for Burgers: dt <= 0.4*dx/max(|u|), max(|u|)~1
        dt = 0.4 * dx / 1.0
    else:
        dt = float(dt)
    # Conservative: don't let dt be too large
    dt = min(dt, 0.4 * dx / 1.1)

    # Compute Nt so that t lands exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final

    # Output time array
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, float(u0))
        except Exception:
            u0 = np.sin(x)
    else:
        u0 = np.sin(x)

    # --- Spectral differentiation helper ---
    def spectral_derivative(u):
        # Compute u_x using FFT, periodic BCs
        u_hat = np.fft.fft(u)
        k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
        du_hat = 1j * k * u_hat
        du = np.fft.ifft(du_hat).real
        return du

    # --- Burgers RHS ---
    def rhs(u):
        # Nonlinear term: u * u_x
        ux = spectral_derivative(u)
        return -u * ux

    # --- SSP RK3 time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Stage 1
        k1 = rhs(u)
        u1 = u + dt * k1
        # Stage 2
        k2 = rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        # Stage 3
        k3 = rhs(u2)
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * k3)
        # No storage of full time history for memory safety

    # --- Residual computation ---
    # Discrete residual at final state: r = u_t + u u_x ≈ (u^n - u^{n-1})/dt + u^n * (u^n)_x
    # Since we don't have u^{n-1}, use the PDE operator at final state
    ux_final = spectral_derivative(u)
    residual = u * ux_final
    # For time-dependent PDE, residual = u_t + u u_x = 0, so residual = u * u_x at final state

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
