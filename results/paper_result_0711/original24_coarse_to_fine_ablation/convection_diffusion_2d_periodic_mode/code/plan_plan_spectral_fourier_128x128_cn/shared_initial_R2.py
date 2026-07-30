import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Parameters
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 1.0))
    nu = float(params.get("nu", 0.01))
    # Time
    t0 = 0.0
    t_final = 0.5
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Conservative dt for convection-diffusion
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        max_speed = max(abs(c_x), abs(c_y), 1e-10)
        dt_adv = 0.4 * min(dx, dy) / max_speed
        dt_diff = 0.2 * min(dx, dy)**2 / max(nu, 1e-10)
        dt = min(dt_adv, dt_diff, 0.01)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly at t_final
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    # --- Grids ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0, "c_x": c_x, "c_y": c_y, "nu": nu})
            u0 = np.asarray(u0, dtype=float)
        except Exception:
            u0 = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    else:
        u0 = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    # --- Spectral wavenumbers ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    # --- Precompute spectral operator for Crank-Nicolson ---
    # L = -c_x * d/dx - c_y * d/dy + nu * (d^2/dx^2 + d^2/dy^2)
    # In Fourier: L_hat = -i c_x kx - i c_y ky - nu (kx^2 + ky^2)
    # Crank-Nicolson: (I - dt/2 L) u^{n+1} = (I + dt/2 L) u^n
    L_hat = -1j * c_x * KX - 1j * c_y * KY - nu * (KX**2 + KY**2)
    A = 1.0 - 0.5 * dt * L_hat
    B = 1.0 + 0.5 * dt * L_hat
    # --- Time stepping ---
    u_hat = np.fft.fft2(u0)
    t = t0
    output_indices = set(np.round((t_array - t0) / dt).astype(int))
    u_save = None
    last_u = None
    for n in range(Nt):
        # Crank-Nicolson step in Fourier space
        rhs = B * u_hat
        u_hat = rhs / A
        t += dt
        if n == Nt - 1 or n in output_indices:
            last_u = np.fft.ifft2(u_hat).real
    u = last_u
    # --- Residual computation ---
    # Compute residual at final state: R = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t by (u^n - u^{n-1})/dt
    # For spatial derivatives, use spectral differentiation
    # Recompute u_hat for final u
    u_hat_final = np.fft.fft2(u)
    # u_x = ifft2(i*kx * u_hat)
    u_x = np.fft.ifft2(1j * KX * u_hat_final).real
    u_y = np.fft.ifft2(1j * KY * u_hat_final).real
    u_xx = np.fft.ifft2(-(KX**2) * u_hat_final).real
    u_yy = np.fft.ifft2(-(KY**2) * u_hat_final).real
    # Approximate u_t
    # Step back one step to get u_prev
    u_hat_prev = (A * u_hat_final) / B
    u_prev = np.fft.ifft2(u_hat_prev).real
    u_t = (u - u_prev) / dt
    residual = u_t + c_x * u_x + c_y * u_y - nu * (u_xx + u_yy)
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
