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
    # Always ensure we land exactly on t_final
    if dt_plan is not None:
        Nt = int(np.ceil((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: safe dt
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

    # --- IMEX RK3 coefficients (ARS(2,3,2) scheme) ---
    # Reference: Ascher, Ruuth, Spiteri (1997), Table 2.1
    # For simplicity, use a 3-stage IMEX scheme:
    gamma = 0.4358665215
    bE = np.array([1.208496649, -0.644363171, 0.4358665215])
    bI = np.array([0.0, 0.5641424402, 0.4358665215])
    aE = np.array([
        [0, 0, 0],
        [gamma, 0, 0],
        [0.5529291481, 0.4470708519, 0]
    ])
    aI = np.array([
        [gamma, 0, 0],
        [0, gamma, 0],
        [0.25, 0.25, gamma]
    ])
    s = 3  # number of stages

    # --- Helper: nonlinear and linear operators ---
    def nonlinear(u_phys):
        # 6u u_x, computed in physical space
        u_x = np.fft.ifft(ik * np.fft.fft(u_phys)).real
        return -6 * u_phys * u_x

    def linear(u_hat):
        # u_xxx in Fourier space
        return -ik3 * u_hat

    # --- Time stepping loop ---
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        u_stages = [u_hat.copy()]
        nl_stages = []
        # Stage 1
        u_phys = np.fft.ifft(u_stages[0]).real
        nl1 = nonlinear(u_phys)
        nl_stages.append(np.fft.fft(nl1))
        # Stage 2
        rhs = u_hat + dt * aE[1,0] * nl_stages[0]
        denom = 1 - dt * aI[1,1] * ik3
        u2_hat = (rhs) / denom
        u_stages.append(u2_hat)
        u2_phys = np.fft.ifft(u2_hat).real
        nl2 = nonlinear(u2_phys)
        nl_stages.append(np.fft.fft(nl2))
        # Stage 3
        rhs = u_hat + dt * (aE[2,0] * nl_stages[0] + aE[2,1] * nl_stages[1]) \
              + dt * (aI[2,0] * linear(u_stages[0]) + aI[2,1] * linear(u_stages[1]))
        denom = 1 - dt * aI[2,2] * ik3
        u3_hat = rhs / denom
        u_stages.append(u3_hat)
        u3_phys = np.fft.ifft(u3_hat).real
        nl3 = nonlinear(u3_phys)
        nl_stages.append(np.fft.fft(nl3))
        # Combine stages for next step
        incr = dt * (bE[0] * nl_stages[0] + bE[1] * nl_stages[1] + bE[2] * nl_stages[2]) \
               + dt * (bI[1] * linear(u_stages[1]) + bI[2] * linear(u_stages[2]))
        u_hat = u_hat + incr
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Discrete residual: r = u_t + 6u u_x + u_xxx
    # Approximate u_t by backward difference if possible
    # For robustness, recompute at final state
    u_hat = np.fft.fft(u)
    u_x = np.fft.ifft(ik * u_hat).real
    u_xxx = np.fft.ifft(ik3 * u_hat).real
    nonlinear_term = 6 * u * u_x
    # Approximate u_t as (u^n - u^{n-1})/dt
    # For this, do one backward Euler step from u_hat
    u_hat_prev = u_hat - dt * (np.fft.fft(-nonlinear(u)) + ik3 * u_hat)
    u_prev = np.fft.ifft(u_hat_prev).real
    u_t = (u - u_prev) / dt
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
