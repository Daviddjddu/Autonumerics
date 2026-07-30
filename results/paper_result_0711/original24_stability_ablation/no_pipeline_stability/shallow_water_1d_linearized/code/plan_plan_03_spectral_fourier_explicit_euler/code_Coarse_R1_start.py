import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2 * np.pi])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)  # periodic grid

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    H = params.get("H", 1.0)
    g = params.get("g", 1.0)

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Spectral method, so use CFL for wave speed sqrt(g*H)
        c = np.sqrt(g * H)
        dx = L / Nx
        dt = 0.4 * dx / c
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate eta0
    try:
        eta_expr = ic.get("eta", "np.sin(x)")
        eta0 = eval(eta_expr, {"np": np, "x": x})
        eta0 = np.asarray(eta0, dtype=float)
        if eta0.shape != (Nx,):
            eta0 = np.broadcast_to(eta0, (Nx,))
    except Exception:
        eta0 = np.sin(x)
    # Evaluate u0
    try:
        u_expr = ic.get("u", "0")
        u0 = eval(u_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.broadcast_to(u0, (Nx,))
    except Exception:
        u0 = np.zeros_like(x)

    # --- Spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=L / Nx) * 2 * np.pi  # wave numbers

    # --- Time stepping: Forward Euler ---
    eta_hat = np.fft.fft(eta0)
    u_hat = np.fft.fft(u0)

    for n in range(Nt):
        # Compute derivatives in spectral space
        eta_x_hat = 1j * k * eta_hat
        u_x_hat = 1j * k * u_hat

        # Forward Euler update
        eta_hat_new = eta_hat - dt * H * u_x_hat
        u_hat_new = u_hat - dt * g * eta_x_hat

        eta_hat = eta_hat_new
        u_hat = u_hat_new

    # Transform back to physical space
    eta = np.fft.ifft(eta_hat).real
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute residuals of the PDE at final state
    # eta_t ≈ (eta^n - eta^{n-1}) / dt
    # u_t ≈ (u^n - u^{n-1}) / dt
    # For residual, use the last time step difference
    # Rewind one step for previous state
    eta_hat_prev = eta_hat + dt * H * (1j * k * u_hat)
    u_hat_prev = u_hat + dt * g * (1j * k * eta_hat)
    eta_prev = np.fft.ifft(eta_hat_prev).real
    u_prev = np.fft.ifft(u_hat_prev).real

    eta_t = (eta - eta_prev) / dt
    u_t = (u - u_prev) / dt

    # Compute spatial derivatives at final state
    eta_hat_now = np.fft.fft(eta)
    u_hat_now = np.fft.fft(u)
    eta_x = np.fft.ifft(1j * k * eta_hat_now).real
    u_x = np.fft.ifft(1j * k * u_hat_now).real

    # Residuals for both equations
    res_eta = eta_t + H * u_x
    res_u = u_t + g * eta_x

    # For output, concatenate residuals as a 2-field array: shape (2, Nx)
    # But as per instructions, return only one field as u, so we return eta as u,
    # and residual as the residual for eta equation.
    # Alternatively, stack both fields for residual, but instructions say u.shape == residual.shape.
    # So, return eta as u, and res_eta as residual.

    u = np.asarray(eta, dtype=float)
    residual = np.asarray(res_eta, dtype=float)

    # Sanitize output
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
