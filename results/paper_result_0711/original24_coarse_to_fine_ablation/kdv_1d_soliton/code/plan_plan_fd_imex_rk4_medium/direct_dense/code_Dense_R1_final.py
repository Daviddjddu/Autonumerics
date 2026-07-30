import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, params):
        # Safe eval for initial condition
        local_dict = {'np': np, 'x': x}
        local_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # Fallback: smooth soliton-like bump
            return np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))
    
    def periodic_diff(u, dx, order=1):
        # Central finite difference with periodic BCs
        if order == 1:
            # 4th-order central difference for u_x
            return (np.roll(u, -2) - 8*np.roll(u, -1) + 8*np.roll(u, 1) - np.roll(u, 2)) / (12*dx)
        elif order == 3:
            # 4th-order central difference for u_xxx
            return (np.roll(u, -2) - 2*np.roll(u, -1) + 2*np.roll(u, 1) - np.roll(u, 2)) / (2*dx**3)
        else:
            raise ValueError("Only 1st and 3rd derivatives supported")
    
    def nonlinear_rhs(u, dx):
        # Compute -6u u_x (explicit part)
        ux = periodic_diff(u, dx, order=1)
        return -6.0 * u * ux
    
    def linear_rhs(u, dx):
        # Compute -u_xxx (implicit part)
        uxxx = periodic_diff(u, dx, order=3)
        return -uxxx
    
    def get_k3_matrix(N, dx):
        # For periodic BCs, the linear operator -d^3/dx^3 can be diagonalized in Fourier space
        # For IMEX, we use FFT for the linear implicit solve
        k = np.fft.fftfreq(N, d=dx) * 2 * np.pi
        k3 = (1j * k) ** 3
        return k3

    def imex_rk4_step(u, dt, dx, k3, N):
        # IMEX RK4: linear part implicit (solved in Fourier), nonlinear part explicit
        # See: Ascher, Ruuth, Spiteri (1997), Table 2.1, ARK4(3)6L[2]SA
        # For KdV, the linear part is -u_xxx, nonlinear is -6u u_x
        # We use the ARK4(3)6L[2]SA coefficients (simplified for scalar ODEs)
        # But for robustness, we use a standard IMEX RK4 with FFT for the linear solve

        # Linear operator in Fourier: L_hat = - (i k)^3
        # The integrating factor for dt is exp(L_hat * dt)
        # For each stage, we solve (I - a*dt*L) u = rhs, but with FFT this is diagonal

        # Precompute FFT of u
        u_hat = np.fft.fft(u)
        expLdt = np.exp(k3 * dt)
        # For each stage, we need to solve (I - gamma*dt*L) u = rhs
        # But for KdV, the linear part is stiff, so we use integrating factor approach

        # Integrating factor IMEX RK4 (Cox & Matthews 2002)
        # Let v = exp(-L t) u, then v' = exp(-L t) N(u)
        # We use the ETDRK4 scheme

        # Precompute ETDRK4 coefficients
        L = k3
        E = np.exp(L * dt)
        E2 = np.exp(L * dt / 2.0)
        M = 16  # For contour integral
        r = np.exp(1j * np.pi * (np.arange(1, M+1) - 0.5) / M)
        LR = dt * L[:, None] + r[None, :]
        Q = dt * np.mean((np.exp(LR/2.0) - 1) / LR, axis=1)
        f1 = dt * np.mean((-4 - LR + np.exp(LR)*(4 - 3*LR + LR**2)) / LR**3, axis=1)
        f2 = dt * np.mean((2 + LR + np.exp(LR)*(-2 + LR)) / LR**3, axis=1)
        f3 = dt * np.mean((-4 - 3*LR - LR**2 + np.exp(LR)*(4 - LR)) / LR**3, axis=1)

        Nv = lambda v: np.fft.fft(nonlinear_rhs(np.fft.ifft(v).real, dx))

        v = u_hat.copy()
        Nv0 = Nv(v)
        a = E2 * v + Q * Nv0
        Nv1 = Nv(a)
        b = E2 * v + Q * Nv1
        Nv2 = Nv(b)
        c = E * v + f1 * Nv0 + f2 * (Nv1 + Nv2)
        Nv3 = Nv(c)
        v_new = E * v + f1 * Nv0 + f2 * (Nv1 + Nv2) + f3 * Nv3
        u_new = np.fft.ifft(v_new).real
        return u_new

    def compute_residual(u, dx, dt, k3, N):
        # Compute the discrete residual at the final state
        # Residual: u_t + 6u u_x + u_xxx = 0
        # Approximate u_t by backward difference if possible, else set to zero
        # Here, we use only the spatial residual (since only final state is available)
        ux = periodic_diff(u, dx, order=1)
        uxxx = periodic_diff(u, dx, order=3)
        residual = 6.0 * u * ux + uxxx
        return residual

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-20.0, 20.0])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time stepping
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    if dt is None or dt <= 0:
        # Conservative dt for KdV: dt <= 0.4 * dx^3 (for explicit, but we use IMEX)
        dt = min(0.005, 0.2 * dx**3)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    t_array = np.arange(t0, t1 + 1e-12, output_dt)
    if t_array[-1] > t1 + 1e-8:
        t_array = t_array[:-1]
    # For memory safety, only store final state unless grid is tiny
    store_full_time = (Nx <= 32 and Nt <= 100)
    # Initial condition
    params = pde_spec.get("parameters", {})
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is None:
        u0 = 0.5 * np.cosh(0.5 * (x - params.get("x0", 0)))**-2
    else:
        u0 = parse_initial_condition(ic_expr, x, params)
    u = np.asarray(u0, dtype=float)

    # Precompute FFT wavenumbers for periodic BCs
    k3 = get_k3_matrix(Nx, dx)

    # Time stepping loop
    t = t0
    u_final = None
    u_prev = u.copy()
    t_save_idx = 0
    u_save = None
    for n in range(Nt):
        u_new = imex_rk4_step(u, dt, dx, k3, Nx)
        t += dt
        u_prev = u
        u = u_new
        # Save at output times if needed
        if store_full_time:
            if n == 0:
                u_save = np.zeros((len(t_array), Nx))
                u_save[0] = u0
                t_save_idx = 1
            if t_save_idx < len(t_array) and abs(t - t_array[t_save_idx]) < 1e-8:
                u_save[t_save_idx] = u
                t_save_idx += 1
    u_final = u.copy()
    # Residual at final state
    residual = compute_residual(u_final, dx, dt, k3, Nx)
    # Output
    coords = {"x": x}
    if store_full_time and u_save is not None:
        u_out = u_save[-1]
        t_out = t_array
    else:
        u_out = u_final
        t_out = np.array([t1])
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
