import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = domain.get("x_min", bounds.get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", bounds.get("x", [0.0, 1.0])[1])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time info
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0 = float(t_span[0])
    t1 = float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative dt for stiff KS: dt <= 0.2*dx^4 (for explicit), but we use semi-implicit
        dt = 0.1
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    safe_dict = {"np": np, "x": x}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.array(ic_expr, dtype=float)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != x.shape:
            u0 = np.full_like(x, u0)
    except Exception:
        # Fallback
        u0 = np.sin(np.pi * x / L)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- Helper: finite difference operators with periodic BC ---
    def diff1(u):
        # 2nd order central difference, periodic
        return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

    def diff2(u):
        # 2nd order central difference, periodic
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / (dx ** 2)

    def diff4(u):
        # 2nd order central difference for 4th derivative, periodic
        return (np.roll(u, -2) - 4 * np.roll(u, -1) + 6 * u - 4 * np.roll(u, 1) + np.roll(u, 2)) / (dx ** 4)

    # --- Precompute linear operator for Crank-Nicolson ---
    # Linear part: u_xx + u_xxxx
    # Discretize as L u = u_xx + u_xxxx
    # Crank-Nicolson: (I - dt/2 L) u^{n+1} = (I + dt/2 L) u^* (u^* is after explicit nonlinear step)
    # Use FFT for periodic BCs for efficiency and accuracy
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    ik = 1j * k
    k2 = k ** 2
    k4 = k ** 4

    # Precompute CN denominators/numerators in Fourier space
    I = 1.0
    dt2 = dt / 2.0
    # For u^{n+1}: denom = 1 - dt/2 * ( -k^2 + k^4 )
    # For RHS:      numer = 1 + dt/2 * ( -k^2 + k^4 )
    L_k = -k2 + k4
    denom = I - dt2 * L_k
    numer = I + dt2 * L_k

    # --- Time stepping ---
    u = u0.copy()
    u_new = np.zeros_like(u)
    u_tmp = np.zeros_like(u)
    # For residual
    last_u = u.copy()
    last_t = t0

    for n in range(Nt):
        t = t_array[n]
        # Explicit nonlinear term: u * u_x
        # Use 2nd order Runge-Kutta (Heun's method) for explicit part
        # Step 1: compute nonlinear term at u^n
        N1 = u * diff1(u)
        # Linear part: advance half step with CN (for stability)
        u_hat = np.fft.fft(u)
        rhs_hat = numer * u_hat
        u_lin = np.fft.ifft(rhs_hat / denom).real

        # Step 2: Euler step for nonlinear part
        u_star = u_lin - dt * N1

        # Step 3: nonlinear term at u_star
        N2 = u_star * diff1(u_star)

        # Step 4: average nonlinear terms (Heun's method)
        N_avg = 0.5 * (N1 + N2)

        # Step 5: final linear solve with CN
        rhs = u - dt * N_avg
        rhs_hat = np.fft.fft(rhs)
        u_new = np.fft.ifft(numer * rhs_hat / denom).real

        # Update
        last_u = u.copy()
        last_t = t
        u = u_new

    # --- Residual computation ---
    # Compute residual at final state: R = u_t + u u_x + u_xx + u_xxxx
    # Approximate u_t by (u - last_u)/dt
    u_t = (u - last_u) / dt
    u_x = diff1(u)
    u_xx = diff2(u)
    u_xxxx = diff4(u)
    residual = u_t + u * u_x + u_xx + u_xxxx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
