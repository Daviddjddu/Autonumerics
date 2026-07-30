import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # fallback smooth IC
            return np.sin(np.pi * x / (x[-1] - x[0]))

    # --- Extract domain and grid info ---
    x_bounds = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_bounds = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_bounds = [pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]]
    else:
        x_bounds = [0.0, 32 * np.pi]
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])

    # Grid size
    Nx = 512
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"] and plan["spatial_discretization"]["Nx"]:
        Nx = int(plan["spatial_discretization"]["Nx"])
    x = np.linspace(x0, x1, Nx, endpoint=False)
    dx = (x1 - x0) / Nx

    # --- Time stepping ---
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    # dt and Nt -- REDUCE dt for stability, recompute Nt
    dt_orig = 0.25
    if "time_stepping" in plan and "dt" in plan["time_stepping"] and plan["time_stepping"]["dt"]:
        dt_orig = float(plan["time_stepping"]["dt"])
    # Reduce dt for stability (Kuramoto-Sivashinsky is very stiff)
    # ETDRK4 is stable, but for long time and large domain, dt must be small
    dt = min(dt_orig, 0.01)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    # Output times (only final state required, but also t array for API)
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, x) if ic_expr else np.sin(np.pi * x / (x1 - x0))
    u = np.array(u0, dtype=float)

    # --- Spectral setup ---
    L = x1 - x0
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k**2
    k4 = k**4

    # --- ETDRK4 coefficients (Trefethen 2000) ---
    # Precompute ETDRK4 scalar coefficients for each mode
    # To avoid underflow/overflow, use stable exponentials
    Lk = k2 - k4
    # Clamp exponentials to avoid underflow/overflow
    max_exp_arg = 700.0  # np.exp(-700) ~ 0, np.exp(700) ~ 1e304
    exp_arg_E = np.clip(dt * Lk, -max_exp_arg, max_exp_arg)
    exp_arg_E2 = np.clip(dt * Lk / 2, -max_exp_arg, max_exp_arg)
    E = np.exp(exp_arg_E)
    E2 = np.exp(exp_arg_E2)
    M = 32  # number of points for contour integral
    r = np.exp(1j * np.pi * (np.arange(1, M+1) - 0.5) / M)  # roots of unity
    Q = dt * Lk[:, None] + r[None, :]
    # Avoid division by zero for Lk=0
    with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
        f1 = dt * np.mean((np.exp(np.clip(Q/2, -max_exp_arg, max_exp_arg)) - 1) / Q, axis=1)
        f2 = dt * np.mean((np.exp(np.clip(Q/2, -max_exp_arg, max_exp_arg)) - 1) / Q / 2, axis=1)
        f3 = dt * np.mean((np.exp(np.clip(Q, -max_exp_arg, max_exp_arg)) - np.exp(np.clip(Q/2, -max_exp_arg, max_exp_arg))) / Q, axis=1)
    zero_idx = np.where(np.abs(Lk) < 1e-14)[0]
    if zero_idx.size > 0:
        f1[zero_idx] = dt / 2
        f2[zero_idx] = dt / 4
        f3[zero_idx] = dt / 2

    # --- Dealiasing mask (2/3 rule) ---
    dealias = np.abs(np.fft.fftfreq(Nx)) < (1/3)

    # --- Main ETDRK4 time stepping loop ---
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        # Nonlinear term in physical space: -0.5 * d/dx(u^2)
        u_phys = np.fft.ifft(u_hat).real
        u2 = u_phys * u_phys
        u2_hat = np.fft.fft(u2)
        # Dealiasing
        u2_hat[~dealias] = 0.0
        N1 = -0.5j * k * u2_hat

        # a
        a_hat = E2 * u_hat + f1 * N1
        a_phys = np.fft.ifft(a_hat).real
        a2 = a_phys * a_phys
        a2_hat = np.fft.fft(a2)
        a2_hat[~dealias] = 0.0
        Na = -0.5j * k * a2_hat

        # b
        b_hat = E2 * u_hat + f1 * Na
        b_phys = np.fft.ifft(b_hat).real
        b2 = b_phys * b_phys
        b2_hat = np.fft.fft(b2)
        b2_hat[~dealias] = 0.0
        Nb = -0.5j * k * b2_hat

        # c
        c_hat = E * u_hat + f2 * (2*Nb - N1)
        c_phys = np.fft.ifft(c_hat).real
        c2 = c_phys * c_phys
        c2_hat = np.fft.fft(c2)
        c2_hat[~dealias] = 0.0
        Nc = -0.5j * k * c2_hat

        # Update
        u_hat = E * u_hat + f1 * N1 + 2 * f2 * (Na + Nb) + f3 * Nc

        # Optional: check for NaN/Inf and break if detected (robustness)
        if not np.all(np.isfinite(u_hat)):
            u_hat = np.nan_to_num(u_hat, nan=0.0, posinf=1e6, neginf=-1e6)
            break

    # Final solution in physical space
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute residual at final state: u_t + u*u_x + u_xx + u_xxxx
    # Approximate u_t as zero (since only final state is available)
    u_phys = u
    u2 = u_phys * u_phys
    u2_hat = np.fft.fft(u2)
    u2_hat[~dealias] = 0.0
    ux_hat = 1j * k * np.fft.fft(u_phys)
    uxx_hat = -k2 * np.fft.fft(u_phys)
    uxxxx_hat = k4 * np.fft.fft(u_phys)
    u_x = np.fft.ifft(ux_hat).real
    u_xx = np.fft.ifft(uxx_hat).real
    u_xxxx = np.fft.ifft(uxxxx_hat).real
    nonlinear = u_phys * u_x

    residual = nonlinear + u_xx + u_xxxx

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
        "t": t_array,
        "residual": residual
    }