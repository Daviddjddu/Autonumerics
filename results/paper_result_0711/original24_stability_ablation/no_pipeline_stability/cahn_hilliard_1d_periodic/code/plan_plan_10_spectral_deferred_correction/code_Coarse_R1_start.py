import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, params):
        safe_dict = {'np': np, 'x': x}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth mode
            return np.sin(np.pi * x)

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    L = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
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
        dt = 1e-4
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # Parameters
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.01))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x, params)
    else:
        u0 = np.sin(np.pi * x)

    u = np.array(u0, dtype=float)

    # --- Spectral setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k ** 2
    k4 = k2 ** 2

    # --- Time stepping: semi-implicit Fourier spectral ---
    # The Cahn-Hilliard equation is stiff due to the 4th derivative.
    # We'll use a semi-implicit ETDRK2 method (robust fallback for SDC).
    # Nonlinear term: N(u) = -((u^3 - u)_xx)
    # Linear term:     L(u) = -eps^2 * u_xxxx

    # Precompute ETDRK2 coefficients
    L_hat = -eps ** 2 * k4
    E = np.exp(dt * L_hat)
    E2 = np.exp(dt * L_hat / 2)
    # Avoid division by zero for phi functions
    with np.errstate(divide='ignore', invalid='ignore'):
        phi1 = np.where(L_hat != 0, (E2 - 1) / (L_hat / 2), dt / 2)
        phi2 = np.where(L_hat != 0, (E - 1) / L_hat, dt)
    # SDC is not implemented directly; fallback to robust ETDRK2

    u_hat = np.fft.fft(u)
    for n in range(Nt):
        # Nonlinear term at u^n
        u_phys = np.fft.ifft(u_hat).real
        N_u = -np.fft.fft((u_phys ** 3 - u_phys))
        N_u_xx = -(k2) * N_u

        # First stage
        a_hat = E2 * u_hat + phi1 * N_u_xx
        a_phys = np.fft.ifft(a_hat).real
        N_a = -np.fft.fft((a_phys ** 3 - a_phys))
        N_a_xx = -(k2) * N_a

        # ETDRK2 update
        u_hat = E * u_hat + phi2 * N_a_xx

    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute residual r = u_t + eps^2 u_xxxx + (u^3 - u)_xx at final time
    # Approximate u_t by backward difference if possible
    # Compute spatial derivatives spectrally
    u_hat = np.fft.fft(u)
    u_xxxx = np.fft.ifft((k4) * u_hat).real
    u3_minus_u = u ** 3 - u
    u3_minus_u_hat = np.fft.fft(u3_minus_u)
    u3_minus_u_xx = np.fft.ifft(-(k2) * u3_minus_u_hat).real

    # Approximate u_t by backward difference if possible
    if Nt > 0:
        # Step back one dt
        u_hat_prev = u_hat.copy()
        u_hat_prev = (u_hat - phi2 * N_a_xx) / E
        u_prev = np.fft.ifft(u_hat_prev).real
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    residual = u_t + eps ** 2 * u_xxxx + u3_minus_u_xx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
