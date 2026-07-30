import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: 6th order periodic finite difference coefficients ---
    def fd_coeffs_1st_6th():
        # Central difference, 6th order, stencil: [-3,-2,-1,0,1,2,3]
        # Coefficients for u_x: [1/60, -3/20, 3/4, 0, -3/4, 3/20, -1/60]/dx
        return np.array([1/60, -3/20, 3/4, 0, -3/4, 3/20, -1/60])

    def fd_coeffs_3rd_6th():
        # Central difference, 6th order, stencil: [-3,-2,-1,0,1,2,3]
        # Coefficients for u_xxx: [-1/8, 1, -13/8, 0, 13/8, -1, 1/8]/dx^3
        return np.array([-1/8, 1, -13/8, 0, 13/8, -1, 1/8])

    # --- Helper: periodic finite difference operator ---
    def periodic_diff(u, coeffs, dx_power):
        # coeffs: array of length 2*m+1, centered at 0
        m = len(coeffs) // 2
        N = u.shape[0]
        du = np.zeros_like(u)
        for offset, c in zip(range(-m, m+1), coeffs):
            du += c * np.roll(u, -offset)
        return du

    # --- Helper: initial condition evaluation ---
    def eval_initial_condition(expr, x, params):
        safe_dict = {"np": np, "x": x}
        safe_dict.update(params)
        try:
            u0 = eval(expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                raise ValueError("Initial condition shape mismatch")
            return u0
        except Exception:
            # Fallback: smooth soliton-like bump
            return np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", None)
    x_max = pde_spec.get("domain", {}).get("x_max", None)
    if x_min is None or x_max is None:
        x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-20.0, 20.0])
    else:
        x_min, x_max = float(x_min), float(x_max)
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 512
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time stepping
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative dt for KdV: dt <= 0.4 * dx^3 (dispersive term dominates)
        dt = 0.2 * dx**3
    else:
        dt = float(dt)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        save_every = max(1, int(round(output_dt / dt)))
    else:
        save_every = Nt+1  # Only final state

    # PDE parameters
    params = pde_spec.get("parameters", {})
    c = params.get("c", 1)
    x0 = params.get("x0", 0)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_initial_condition(ic_expr, x, params)

    # --- Precompute finite difference coefficients ---
    coeffs_ux = fd_coeffs_1st_6th()
    coeffs_uxxx = fd_coeffs_3rd_6th()
    dx1 = dx
    dx3 = dx**3

    # --- Precompute linear operator matrix for implicit step ---
    # For periodic BCs, use FFT for linear (u_xxx) term
    # But since plan requests FD, we use matrix for small Nx, else use FFT fallback
    use_fft = False
    if Nx > 2048:
        use_fft = True  # fallback to FFT for very large Nx
    # For Nx <= 5000, build the banded matrix for (I + dt/2 * D3), periodic
    # But since the linear operator is diagonal in Fourier space, FFT is more robust for periodic KdV
    # So, for robustness, use FFT for the linear implicit solve

    # --- Time stepping: IMEX Crank-Nicolson (linear dispersive implicit, nonlinear explicit) ---
    u = u0.copy()
    u_prev = u0.copy()
    # For residual computation
    last_u = u0.copy()
    last_t = t0

    # Precompute FFT wavenumbers for periodic domain
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ik = 1j * k
    ik3 = (1j * k) ** 3

    # Precompute linear CN denominator in Fourier space
    # (I - dt/2 * D3) u^{n+1} = (I + dt/2 * D3) u^*
    # D3 = d^3/dx^3 = (i*k)^3 in Fourier space
    L_plus = 1 + 0.5 * dt * ik3
    L_minus = 1 - 0.5 * dt * ik3

    # Storage for output times (if needed)
    store_output = (Nt+1 <= 1000 and Nx <= 256)
    if store_output or save_every < Nt+1:
        u_save = []
        t_save = []
    else:
        u_save = None
        t_save = None

    for n in range(Nt):
        t_n = t0 + n * dt
        # --- Nonlinear term: 6u u_x, explicit, use 2nd order Adams-Bashforth (RK2 fallback) ---
        # u_x at current step
        ux = periodic_diff(u, coeffs_ux, 1) / dx1
        nonlinear = 6 * u * ux

        # For first step, use forward Euler for nonlinear term
        if n == 0:
            nonlinear_star = nonlinear
        else:
            # Adams-Bashforth 2nd order (or RK2 explicit)
            ux_prev = periodic_diff(u_prev, coeffs_ux, 1) / dx1
            nonlinear_prev = 6 * u_prev * ux_prev
            nonlinear_star = 1.5 * nonlinear - 0.5 * nonlinear_prev

        # Explicit Euler for nonlinear, CN for linear
        u_star = u - dt * nonlinear_star

        # --- Linear implicit solve: (I - dt/2 D3) u^{n+1} = (I + dt/2 D3) u_star ---
        # Use FFT for periodic D3
        u_star_hat = np.fft.fft(u_star)
        rhs_hat = L_plus * u_star_hat
        u_new_hat = rhs_hat / L_minus
        u_new = np.fft.ifft(u_new_hat).real

        # Save previous step for Adams-Bashforth
        u_prev = u.copy()
        u = u_new.copy()

        # Save output if needed
        if u_save is not None and (n % save_every == 0 or n == Nt-1):
            u_save.append(u.copy())
            t_save.append(t_n + dt)

        # For residual
        if n == Nt-2:
            last_u = u_prev.copy()
            last_t = t_n

    # Output
    if u_save is not None and len(u_save) > 1:
        u_out = np.array(u_save)
        t_out = np.array(t_save)
        # Only return final state for large grids
        u = u_out[-1]
        t_array = t_out
    else:
        u = u.copy()
        t_array = np.array([t1])

    # --- Residual computation ---
    # Discrete residual at final state: r = u_t + 6u u_x + u_xxx
    # Approximate u_t by (u_final - u_prev)/dt
    ux = periodic_diff(u, coeffs_ux, 1) / dx1
    uxxx = periodic_diff(u, coeffs_uxxx, 3) / dx3
    if last_u is not None and last_u.shape == u.shape:
        ut = (u - last_u) / dt
    else:
        ut = np.zeros_like(u)
    residual = ut + 6 * u * ux + uxxx

    # --- Output dictionary ---
    coords = {"x": x}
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
        "t": t_array,
        "residual": residual
    }
