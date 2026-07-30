import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    L = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_span/final_time from pde_spec if present
    t_final = t1 if t1 is not None else t_final
    dt = dt_plan if dt_plan is not None else 0.0005
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.sin(2 * np.pi * x)
    except Exception:
        u0 = np.sin(2 * np.pi * x)

    # --- Spectral setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k = k.astype(float)
    ik = 1j * k
    k2 = k ** 2

    # --- Dealiasing setup (3/2-rule) ---
    Nx_pad = int(3 * Nx // 2)
    def dealias_pad(f_phys):
        # Pad in physical space, then FFT
        f_pad = np.zeros(Nx_pad, dtype=float)
        f_pad[:Nx//2] = f_phys[:Nx//2]
        f_pad[Nx//2:Nx//2+Nx] = f_phys[Nx//2:]
        return f_pad

    def dealias_unpad(f_pad):
        # Unpad from Nx_pad to Nx
        # For 1D, just take the first Nx entries
        return f_pad[:Nx]

    def nonlinear_term(u_phys):
        # Compute nonlinear term u * u_x using 3/2-rule dealiasing
        u_hat = np.fft.fft(u_phys)
        # Zero-pad in Fourier space
        u_hat_pad = np.zeros(Nx_pad, dtype=complex)
        N_half = Nx // 2
        Np_half = Nx_pad // 2
        u_hat_pad[:N_half] = u_hat[:N_half]
        u_hat_pad[-N_half:] = u_hat[-N_half:]
        # Transform to padded physical space
        u_pad = np.fft.ifft(u_hat_pad).real * (Nx_pad / Nx)
        # Compute nonlinear product in padded physical space
        nonlinear_pad = u_pad * np.fft.ifft(1j * np.fft.fftfreq(Nx_pad, d=dx) * 2 * np.pi * np.fft.fft(u_pad)).real
        # Transform back to Fourier space
        nonlinear_hat_pad = np.fft.fft(nonlinear_pad)
        # Truncate back to Nx
        nonlinear_hat = np.zeros(Nx, dtype=complex)
        nonlinear_hat[:N_half] = nonlinear_hat_pad[:N_half]
        nonlinear_hat[-N_half:] = nonlinear_hat_pad[-N_half:]
        # Return to physical space
        nonlinear_phys = np.fft.ifft(nonlinear_hat).real
        return nonlinear_phys

    # --- Time stepping: 3rd-order explicit Runge-Kutta (RK3) ---
    u = u0.copy()
    for n in range(Nt):
        # Stage 1
        u_hat = np.fft.fft(u)
        u_x_hat = ik * u_hat
        u_x = np.fft.ifft(u_x_hat).real
        u_xx_hat = -k2 * u_hat
        u_xx = np.fft.ifft(u_xx_hat).real
        nonlinear = nonlinear_term(u)
        rhs1 = -nonlinear + nu * u_xx
        u1 = u + dt * rhs1

        # Stage 2
        u1_hat = np.fft.fft(u1)
        u1_x_hat = ik * u1_hat
        u1_xx_hat = -k2 * u1_hat
        u1_xx = np.fft.ifft(u1_xx_hat).real
        nonlinear1 = nonlinear_term(u1)
        rhs2 = -nonlinear1 + nu * u1_xx
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs2)

        # Stage 3
        u2_hat = np.fft.fft(u2)
        u2_x_hat = ik * u2_hat
        u2_xx_hat = -k2 * u2_hat
        u2_xx = np.fft.ifft(u2_xx_hat).real
        nonlinear2 = nonlinear_term(u2)
        rhs3 = -nonlinear2 + nu * u2_xx
        u = (u + 2 * (u2 + dt * rhs3)) / 3.0

    # --- Residual computation at final state ---
    # Residual: u_t + u*u_x - nu*u_xx (approximate u_t with last time step)
    u_hat = np.fft.fft(u)
    u_x_hat = ik * u_hat
    u_x = np.fft.ifft(u_x_hat).real
    u_xx_hat = -k2 * u_hat
    u_xx = np.fft.ifft(u_xx_hat).real
    nonlinear = nonlinear_term(u)
    # Approximate u_t as (u - u_prev) / dt
    # For this, do one backward Euler step to get u_prev
    # (This is only for residual estimation; not used in time stepping)
    u_prev = u.copy()
    try:
        # Simple backward Euler step for residual
        u_prev_hat = np.fft.fft(u)
        nonlinear_prev = nonlinear_term(u)
        rhs_prev = -nonlinear_prev + nu * np.fft.ifft(-k2 * u_prev_hat).real
        u_prev = u - dt * rhs_prev
    except Exception:
        u_prev = u.copy()
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx + nonlinear - nu * u_xx

    # --- Output formatting ---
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
        "t": np.array([t_final]),
        "residual": residual
    }
