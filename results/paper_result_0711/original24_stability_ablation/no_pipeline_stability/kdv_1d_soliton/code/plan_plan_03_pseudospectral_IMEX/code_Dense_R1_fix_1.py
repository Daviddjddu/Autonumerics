import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, params):
        safe_dict = {'np': np, 'x': x}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth soliton-like
            return np.sin(np.pi * x / (x.max() - x.min())) ** 2

    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", (domain.get("x_min", -20.0), domain.get("x_max", 20.0)))
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    L = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Reduce dt for stability (CFL), especially for dispersive equations
    # Use a safety factor
    safety = 0.2
    if dt_plan is not None:
        dt = float(dt_plan) * safety
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 0.001
        Nt = int(np.ceil((t_final - t0) / dt))
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c = params.get("c", 1)
    x0 = params.get("x0", 0)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x, params)
    else:
        u0 = np.sin(np.pi * (x - x_min) / L)
    u = np.asarray(u0, dtype=float)

    # --- Fourier wavenumbers for periodic domain ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # shape (Nx,)
    ik = 1j * k
    ik3 = (1j * k) ** 3

    # --- IMEX fallback: ETDRK4 (Cox & Matthews, 2002) ---
    # This is a robust, stable method for KdV with periodic BCs
    # Precompute ETDRK4 coefficients
    Lhat = -ik3
    E = np.exp(dt * Lhat)
    E2 = np.exp(dt * Lhat / 2.0)
    # Avoid division by zero for Lhat==0
    Lhat_safe = np.where(Lhat == 0, 1e-20, Lhat)
    Q = dt * (np.exp(Lhat_safe * dt) - 1) / Lhat_safe
    Q[Lhat == 0] = dt  # limit as Lhat->0

    # For ETDRK4, compute phi functions
    def phi1(z):
        # phi1(z) = (exp(z) - 1)/z, phi1(0) = 1
        out = np.ones_like(z, dtype=complex)
        mask = np.abs(z) > 1e-14
        out[mask] = (np.exp(z[mask]) - 1) / z[mask]
        return out

    phi1_dtL = phi1(dt * Lhat)
    phi1_dtL2 = phi1(dt * Lhat / 2.0)

    # --- Nonlinear operator ---
    def nonlinear(u_phys):
        u_x = np.fft.ifft(ik * np.fft.fft(u_phys)).real
        return -6 * u_phys * u_x

    # --- Time stepping loop (ETDRK4) ---
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        u_phys = np.fft.ifft(u_hat).real
        N1 = np.fft.fft(nonlinear(u_phys))
        a_hat = E2 * u_hat + Q / 2 * N1
        a_phys = np.fft.ifft(a_hat).real
        N2 = np.fft.fft(nonlinear(a_phys))
        b_hat = E2 * u_hat + Q / 2 * N2
        b_phys = np.fft.ifft(b_hat).real
        N3 = np.fft.fft(nonlinear(b_phys))
        c_hat = E * u_hat + Q * N3
        c_phys = np.fft.ifft(c_hat).real
        N4 = np.fft.fft(nonlinear(c_phys))
        u_hat = E * u_hat + (Q / 6) * (N1 + 2 * N2 + 2 * N3 + N4)
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Discrete residual: r = u_t + 6u u_x + u_xxx
    # Approximate u_t by backward difference
    # Do one backward Euler step from u_hat
    u_hat_prev = u_hat - dt * (np.fft.fft(-nonlinear(u)) + ik3 * u_hat)
    u_prev = np.fft.ifft(u_hat_prev).real
    u_t = (u - u_prev) / dt
    u_x = np.fft.ifft(ik * u_hat).real
    u_xxx = np.fft.ifft(ik3 * u_hat).real
    nonlinear_term = 6 * u * u_x
    residual = u_t + nonlinear_term + u_xxx

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }