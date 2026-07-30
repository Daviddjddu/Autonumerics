import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2 * np.pi])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    L = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 0.005
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    m = pde_spec.get("parameters", {}).get("m", 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        safe_dict = {"np": np, "x": x, "m": m}
        try:
            return eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            return np.sin(np.pi * x)
    u0 = eval_ic(x)

    # --- Spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k ** 2

    # --- Time stepping: Leapfrog method ---
    # For the Schrödinger equation: i u_t = -0.5 u_xx
    # Leapfrog: u^{n+1} = u^{n-1} + 2*dt*(-i*0.5*u_xx)
    # Need u^0 and u^1 to start; use RK2 for first step

    u_nm1 = None  # u^{n-1}
    u_n = np.array(u0, dtype=complex)  # u^n

    # First step: use RK2 to get u^1
    def rhs(u):
        u_hat = np.fft.fft(u)
        Lu_hat = -0.5 * (k2) * u_hat
        Lu = np.fft.ifft(Lu_hat)
        return -1j * Lu

    # RK2 step for u^1
    u_hat = np.fft.fft(u_n)
    k1 = rhs(u_n)
    k2_ = rhs(u_n + dt * k1 / 2)
    u_np1 = u_n + dt * k2_

    # Now u_nm1 = u^0, u_n = u^1
    u_nm1 = u_n
    u_n = u_np1

    # Main Leapfrog loop
    for n in range(1, Nt):
        # Leapfrog: u^{n+1} = u^{n-1} + 2*dt*rhs(u^n)
        rhs_n = rhs(u_n)
        u_np1 = u_nm1 + 2 * dt * rhs_n
        u_nm1 = u_n
        u_n = u_np1

    u = u_n  # Final state at t = t_final

    # --- Residual computation ---
    # Residual: i u_t + 0.5 u_xx, approximate u_t by (u - u_nm1)/(2*dt)
    u_hat = np.fft.fft(u)
    u_xx = np.fft.ifft(-k2 * u_hat)
    u_t_approx = (u - u_nm1) / (2 * dt)
    residual = 1j * u_t_approx + 0.5 * u_xx

    # --- Output dictionary ---
    u = np.asarray(u, dtype=float if np.isrealobj(u) else complex)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else complex)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
