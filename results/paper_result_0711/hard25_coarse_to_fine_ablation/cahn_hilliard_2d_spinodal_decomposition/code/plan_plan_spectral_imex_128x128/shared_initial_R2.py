import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from PDE spec if present
    if "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.02))
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    # Time stepping
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 1e-3
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": 0.0})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                raise ValueError
        except Exception:
            # fallback
            u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    else:
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    u = u0.copy()
    # --- Spectral setup ---
    # Wavenumbers for FFT (periodic BCs)
    kx = 2*np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2*np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K4 = K2**2
    # --- IMEX Euler stepper ---
    # Linear operator: L = -eps^2 * Laplacian^2 - Laplacian
    # In Fourier: L_hat = -eps^2 * (k^2)^2 + k^2 = -eps^2*K4 + K2
    # IMEX Euler: (I - dt*L) u_hat^{n+1} = u_hat^n + dt*FFT[nonlinear(u^n)]
    # Nonlinear term: N(u) = -Delta(u^3 - u)
    def nonlinear_term(u):
        # N(u) = -Delta(u^3 - u)
        u3_minus_u = u**3 - u
        u3_minus_u_hat = np.fft.fft2(u3_minus_u)
        # Laplacian in Fourier: -K2 * u_hat
        lap_u3_minus_u_hat = -K2 * u3_minus_u_hat
        lap_u3_minus_u = np.fft.ifft2(lap_u3_minus_u_hat).real
        return lap_u3_minus_u
    # Precompute denominator for implicit solve
    # (I + dt*eps^2*K4 - dt*K2)
    denom = 1.0 + dt*eps**2*K4 - dt*K2
    # --- Time stepping ---
    for n in range(Nt):
        u_hat = np.fft.fft2(u)
        N_u = nonlinear_term(u)
        rhs = u_hat + dt * np.fft.fft2(N_u)
        u_hat_new = rhs / denom
        u = np.fft.ifft2(u_hat_new).real
    # --- Residual computation ---
    # Residual: u_t - Delta(-eps^2*Delta u + u^3 - u)
    # Approximate u_t by (u^n - u^{n-1})/dt
    # For residual, need u^{n-1}
    # Rewind one step to get u_prev
    u_prev = None
    if Nt > 0:
        # Step back one step for residual
        u = u0.copy()
        for n in range(Nt-1):
            u_hat = np.fft.fft2(u)
            N_u = nonlinear_term(u)
            rhs = u_hat + dt * np.fft.fft2(N_u)
            u_hat_new = rhs / denom
            u = np.fft.ifft2(u_hat_new).real
        u_prev = u.copy()
        # Step forward to get final u
        u_hat = np.fft.fft2(u)
        N_u = nonlinear_term(u)
        rhs = u_hat + dt * np.fft.fft2(N_u)
        u_hat_new = rhs / denom
        u = np.fft.ifft2(u_hat_new).real
    else:
        u_prev = u.copy()
    # Compute u_t
    u_t = (u - u_prev) / dt
    # Compute Delta(-eps^2*Delta u + u^3 - u)
    u_hat = np.fft.fft2(u)
    lap_u_hat = -K2 * u_hat
    lap_u = np.fft.ifft2(lap_u_hat).real
    u3_minus_u = u**3 - u
    u3_minus_u_hat = np.fft.fft2(u3_minus_u)
    lap_u3_minus_u_hat = -K2 * u3_minus_u_hat
    lap_u3_minus_u = np.fft.ifft2(lap_u3_minus_u_hat).real
    inner = -eps**2 * lap_u + u3_minus_u
    inner_hat = np.fft.fft2(inner)
    lap_inner_hat = -K2 * inner_hat
    lap_inner = np.fft.ifft2(lap_inner_hat).real
    residual = u_t - lap_inner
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
        "t": t_array,
        "residual": residual
    }
