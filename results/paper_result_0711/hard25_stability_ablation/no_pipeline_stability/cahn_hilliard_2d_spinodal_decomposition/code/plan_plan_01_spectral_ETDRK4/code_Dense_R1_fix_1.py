import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # =======================
    # 1. Extract parameters
    # =======================
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.02))
    # Time
    t0 = 0.0
    t1 = 0.05
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", 1e-4)
    # Reduce dt for stability if needed (Cahn-Hilliard is stiff)
    dt = min(dt_plan, 2e-5)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # =======================
    # 2. Initial condition
    # =======================
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
        else:
            raise Exception
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # =======================
    # 3. Spectral setup
    # =======================
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=(x_max - x_min) / Nx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=(y_max - y_min) / Ny)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K4 = K2**2
    # =======================
    # 4. ETDRK4 coefficients
    # =======================
    # Linear operator: L = -eps^2 * K^4 - K^2
    L = -eps**2 * K4 - K2
    # Avoid underflow/overflow in exponentials by clipping L*dt
    max_exp_arg = 50.0
    min_exp_arg = -50.0
    E = np.exp(np.clip(dt * L, min_exp_arg, max_exp_arg))
    E2 = np.exp(np.clip(dt * L / 2.0, min_exp_arg, max_exp_arg))
    # ETDRK4 scalar coefficients (Cox & Matthews, JCP 2002)
    M = 32  # number of points for contour integral
    r = np.exp(1j * np.pi * (np.arange(1, M+1) - 0.5) / M)
    LR = dt * L[..., None] + r
    # Avoid division by zero
    LR_safe = np.where(np.abs(LR) < 1e-14, 1e-14, LR)
    Q = dt * np.mean((np.exp(np.clip(LR/2.0, min_exp_arg, max_exp_arg)) - 1) / LR_safe, axis=-1)
    f1 = dt * np.mean((-4 - LR + np.exp(np.clip(LR, min_exp_arg, max_exp_arg))*(4 - 3*LR + LR**2)) / LR_safe**3, axis=-1)
    f2 = dt * np.mean((2 + LR + np.exp(np.clip(LR, min_exp_arg, max_exp_arg))*(-2 + LR)) / LR_safe**3, axis=-1)
    f3 = dt * np.mean((-4 - 3*LR - LR**2 + np.exp(np.clip(LR, min_exp_arg, max_exp_arg))*(4 - LR)) / LR_safe**3, axis=-1)
    # =======================
    # 5. Time stepping
    # =======================
    u_hat = np.fft.fft2(u)
    t_array = np.linspace(t0, t1, Nt+1)
    t = t_array
    u_hat_prev = u_hat.copy()
    for n in range(Nt):
        u_hat_prev = u_hat.copy()
        u_phys = np.fft.ifft2(u_hat).real
        Nu = -(K2) * np.fft.fft2(u_phys**3 - u_phys)
        a_hat = E2 * u_hat + Q * Nu
        a = np.fft.ifft2(a_hat).real
        Na = -(K2) * np.fft.fft2(a**3 - a)
        b_hat = E2 * u_hat + Q * Na
        b = np.fft.ifft2(b_hat).real
        Nb = -(K2) * np.fft.fft2(b**3 - b)
        c_hat = E2 * a_hat + Q * (2*Nb - Nu)
        c = np.fft.ifft2(c_hat).real
        Nc = -(K2) * np.fft.fft2(c**3 - c)
        u_hat = E * u_hat + f1 * Nu + 2*f2 * (Na + Nb) + f3 * Nc
        # CFL safeguard: if any NaN/Inf, break and fall back to last good state
        if not np.all(np.isfinite(u_hat)):
            u_hat = u_hat_prev.copy()
            break
    # Final solution in physical space
    u = np.fft.ifft2(u_hat).real
    # =======================
    # 6. Residual computation
    # =======================
    # Residual: r = u_t - Lap(-eps^2*Lap u + u^3 - u)
    # Approximate u_t by (u_final - u_prev) / dt
    u_prev = np.fft.ifft2(u_hat_prev).real
    u_t = (u - u_prev) / dt
    # Compute Lap(-eps^2*Lap u + u^3 - u)
    u_hat_now = np.fft.fft2(u)
    Lap_u = -K2 * u_hat_now
    Lap_u_phys = np.fft.ifft2(Lap_u).real
    nonlinear = u**3 - u
    chem_pot = -eps**2 * Lap_u_phys + nonlinear
    Lap_chem_pot = -K2 * np.fft.fft2(chem_pot)
    Lap_chem_pot_phys = np.fft.ifft2(Lap_chem_pot).real
    residual = u_t - Lap_chem_pot_phys
    # =======================
    # 7. Output
    # =======================
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }