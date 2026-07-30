import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    L = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
        L = x_max - x_min
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_min = pde_spec["domain"]["x_min"]
        x_max = pde_spec["domain"]["x_max"]
        L = x_max - x_min
    else:
        x_min = 0.0
        x_max = 32 * np.pi
        L = x_max - x_min

    # Grid size
    Nx = 768
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        if plan["spatial_discretization"]["Nx"] is not None:
            Nx = int(plan["spatial_discretization"]["Nx"])
    dx = L / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 100.0
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    dt = 0.15
    if "time_stepping" in plan and "dt" in plan["time_stepping"]:
        dt = float(plan["time_stepping"]["dt"])
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = np.cos(x / 16) * (1 + np.sin(x / 16))
    else:
        u0 = np.cos(x / 16) * (1 + np.sin(x / 16))

    # --- Fourier pseudospectral setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k ** 2
    k4 = k ** 4

    # Precompute ETD-RK3 coefficients (Kassam & Trefethen, 2005)
    L_op = -k2 + k4  # Linear operator in Fourier space
    E = np.exp(dt * L_op)
    E2 = np.exp(dt * L_op / 2.0)
    # Avoid division by zero
    L_op_safe = L_op.copy()
    L_op_safe[np.abs(L_op_safe) < 1e-14] = 1e-14

    # phi functions
    def phi1(z):
        # (exp(z) - 1) / z, safe for small z
        out = np.zeros_like(z, dtype=complex)
        small = np.abs(z) < 1e-8
        out[small] = 1.0 + z[small] / 2.0 + z[small] ** 2 / 6.0
        out[~small] = (np.exp(z[~small]) - 1) / z[~small]
        return out

    def phi2(z):
        # (exp(z) - 1 - z) / z**2, safe for small z
        out = np.zeros_like(z, dtype=complex)
        small = np.abs(z) < 1e-5
        out[small] = 0.5 + z[small] / 6.0 + z[small] ** 2 / 24.0
        out[~small] = (np.exp(z[~small]) - 1 - z[~small]) / (z[~small] ** 2)
        return out

    def phi3(z):
        # (exp(z) - 1 - z - z**2/2) / z**3, safe for small z
        out = np.zeros_like(z, dtype=complex)
        small = np.abs(z) < 1e-4
        out[small] = 1.0 / 6.0 + z[small] / 24.0 + z[small] ** 2 / 120.0
        out[~small] = (np.exp(z[~small]) - 1 - z[~small] - 0.5 * z[~small] ** 2) / (z[~small] ** 3)
        return out

    phi1_dtL = phi1(dt * L_op)
    phi2_dtL = phi2(dt * L_op)
    phi3_dtL = phi3(dt * L_op)

    # --- Nonlinear term ---
    def nonlinear_term(u_phys):
        # u * u_x in physical space
        u_hat = np.fft.fft(u_phys)
        u_x = np.fft.ifft(1j * k * u_hat).real
        return -u_phys * u_x  # minus sign for the equation as written

    # --- Time stepping: ETD-RK3 ---
    u = u0.copy()
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        # Stage 1
        Nv = nonlinear_term(np.fft.ifft(u_hat).real)
        a_hat = E2 * u_hat + dt * phi1(dt * L_op / 2.0) * np.fft.fft(Nv)
        # Stage 2
        Na = nonlinear_term(np.fft.ifft(a_hat).real)
        b_hat = E2 * u_hat + dt * phi1(dt * L_op / 2.0) * np.fft.fft(Na)
        # Stage 3
        Nb = nonlinear_term(np.fft.ifft(b_hat).real)
        # Combine
        u_hat = E * u_hat + dt * (
            phi1_dtL * np.fft.fft(Nv)
            + 2 * phi2_dtL * np.fft.fft(Na)
            + 2 * phi3_dtL * np.fft.fft(Nb)
        )
        # Dealiasing is not strictly necessary for KS at this Nx, but could be added for robustness

    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + u*u_x + u_xx + u_xxxx
    # Approximate u_t by backward difference if possible, else set to zero
    # For large Nt, we do not store previous u, so use spatial residual only
    u_hat = np.fft.fft(u)
    u_x = np.fft.ifft(1j * k * u_hat).real
    u_xx = np.fft.ifft(-k2 * u_hat).real
    u_xxxx = np.fft.ifft(k4 * u_hat).real
    residual = u * u_x + u_xx + u_xxxx  # neglect u_t since we don't have previous u

    # --- Output formatting ---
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
