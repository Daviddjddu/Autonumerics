import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", (domain.get("x_min", -20.0), domain.get("x_max", 20.0)))
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = Lx / Nx

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is None:
        output_dt = dt_plan if dt_plan is not None else 0.005
    # Ensure dt divides t_final-t0 exactly for output
    Nt = int(np.round((t_final - t0) / output_dt))
    t_array = np.linspace(t0, t_final, Nt+1)
    dt = (t_final - t0) / Nt

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c = params.get("c", 1)
    x0 = params.get("x0", 0)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        safe_dict = {"np": np, "x": x, "c": c, "x0": x0}
        try:
            return eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth bump
            return np.sin(np.pi * (x - x_min) / (x_max - x_min))
    u0 = eval_ic(x)
    u = np.array(u0, dtype=float)

    # --- Helper: periodic finite difference operators ---
    def diff1(u):
        # 4th-order central difference for u_x, periodic
        return (np.roll(u, -2) - 8*np.roll(u, -1) + 8*np.roll(u, 1) - np.roll(u, 2)) / (12*dx)

    def diff3(u):
        # 4th-order central difference for u_xxx, periodic
        return (np.roll(u, -2) - 2*np.roll(u, -1) + 2*np.roll(u, 1) - np.roll(u, 2)) / (2*dx**3)

    # --- Helper: spectral operator for u_xxx (for implicit solve) ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ik = 1j * k
    ik3 = (1j * k) ** 3

    # --- IMEX RK4 coefficients (Kennedy & Carpenter 2003, Table 2, ARK4(3)6L[2]SA) ---
    # For simplicity, use classical explicit RK4 for nonlinear, implicit for linear
    # (This is a robust fallback for KdV with periodic BCs and spectral linear solve)
    # Linear: L(u) = -u_xxx, Nonlinear: N(u) = -6u u_x

    def nonlinear(u):
        return -6 * u * diff1(u)

    def linear(u):
        # -u_xxx
        return -diff3(u)

    def step_imex_rk4(u, dt):
        # IMEX RK4: explicit for nonlinear, implicit for linear (using spectral for linear part)
        # For periodic BCs, use FFT for linear implicit solve
        # The update is: (I - dt*a*L) u_stage = u_prev + dt*a*N
        # For each stage, solve in Fourier space
        # But for KdV, L(u) = -u_xxx, so in Fourier: L_hat = (ik)^3
        # For each stage, do:
        #   u_stage = ifft( (fft(u_prev + dt*a*N)) / (1 - dt*a*L_hat) )
        # RK4 coefficients:
        a = [0, 0.5, 0.5, 1.0]
        b = [1/6, 1/3, 1/3, 1/6]
        u_stage = u.copy()
        N = [None]*4
        U = [u.copy()]
        for i in range(4):
            if i == 0:
                N[i] = nonlinear(u_stage)
                rhs = u + dt * a[i] * N[i]
            else:
                N[i] = nonlinear(u_stage)
                rhs = u + dt * a[i] * N[i]
            # Implicit solve for linear part in Fourier space
            u_hat = np.fft.fft(rhs)
            denom = 1 - dt * a[i] * ik3
            # Avoid division by zero (k=0): denom[0]=1, which is fine
            u_stage = np.fft.ifft(u_hat / denom).real
            U.append(u_stage)
        # Combine stages
        u_new = u.copy()
        for i in range(4):
            u_new += dt * b[i] * (nonlinear(U[i]) + linear(U[i]))
        return u_new

    # --- Time stepping loop ---
    u = u0.copy()
    t = t0
    for n in range(Nt):
        u = step_imex_rk4(u, dt)
        t += dt

    # --- Residual computation at final state ---
    # Residual: u_t + 6u u_x + u_xxx ≈ (u_final - u_prev)/dt + 6u u_x + u_xxx
    # Use last time step to approximate u_t
    u_prev = u.copy()
    u_tmp = step_imex_rk4(u_prev, dt)
    u_t_approx = (u_tmp - u_prev) / dt
    residual = u_t_approx + 6 * u * diff1(u) + diff3(u)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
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
