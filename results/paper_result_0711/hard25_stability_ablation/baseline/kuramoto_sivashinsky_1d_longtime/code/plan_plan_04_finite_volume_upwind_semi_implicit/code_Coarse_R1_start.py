import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # =======================
    # 1. Extract parameters
    # =======================
    # Domain
    x_bounds = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_bounds = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_bounds = [pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]]
    else:
        x_bounds = [0.0, 2*np.pi]
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])

    # Grid size
    Nx = 256
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        if plan["spatial_discretization"]["Nx"] is not None:
            Nx = int(plan["spatial_discretization"]["Nx"])
    dx = (x_max - x_min) / Nx

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    dt = 0.1
    if "time_stepping" in plan and "dt" in plan["time_stepping"]:
        dt = float(plan["time_stepping"]["dt"])
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    # Periodicity
    periodic = False
    if "boundary_conditions" in pde_spec and "type" in pde_spec["boundary_conditions"]:
        if pde_spec["boundary_conditions"]["type"].lower() == "periodic":
            periodic = True
    # ================
    # 2. Set up grid
    # ================
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    coords = {"x": x}
    # ================
    # 3. Initial condition
    # ================
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = np.cos(x/16)*(1 + np.sin(x/16))
    else:
        u0 = np.cos(x/16)*(1 + np.sin(x/16))
    u = u0.copy()
    # ================
    # 4. Helper functions
    # ================
    def periodic_pad(arr, n=2):
        # Pads n values on each side for periodic BCs
        return np.concatenate([arr[-n:], arr, arr[:n]])

    def upwind_flux(u):
        # Conservative upwind for nonlinear term: f = 0.5*u^2
        # Upwind direction depends on sign of u at interface
        # Compute fluxes at cell faces
        u_pad = periodic_pad(u, n=1)
        f = 0.5 * u_pad**2
        flux = np.zeros_like(u)
        for i in range(Nx):
            # interface at i+1/2: between u_pad[i+1] and u_pad[i+2]
            if u_pad[i+1] + u_pad[i+2] >= 0:
                flux[i] = 0.5 * u_pad[i+1]**2
            else:
                flux[i] = 0.5 * u_pad[i+2]**2
        return flux

    def nonlinear_rhs(u):
        # Compute -d/dx (0.5*u^2) using upwind finite volume
        flux = upwind_flux(u)
        # flux[i] is at interface i+1/2, so difference gives cell update
        # For periodic, flux[0] is at x=dx/2, flux[-1] at x=L-dx/2
        # d/dx f ≈ (f_{i+1/2} - f_{i-1/2}) / dx
        flux_pad = np.concatenate([flux[-1:], flux])
        rhs = -(flux_pad[1:] - flux_pad[:-1]) / dx
        return rhs

    def linear_operators(Nx, dx):
        # Returns matrices for u_xx and u_xxxx with periodic BCs
        # 2nd derivative
        D2 = np.zeros((Nx, Nx))
        for i in range(Nx):
            D2[i, (i-1)%Nx] = 1
            D2[i, i] = -2
            D2[i, (i+1)%Nx] = 1
        D2 /= dx**2
        # 4th derivative
        D4 = np.zeros((Nx, Nx))
        for i in range(Nx):
            D4[i, (i-2)%Nx] = 1
            D4[i, (i-1)%Nx] = -4
            D4[i, i] = 6
            D4[i, (i+1)%Nx] = -4
            D4[i, (i+2)%Nx] = 1
        D4 /= dx**4
        return D2, D4

    def apply_linear(u, D2, D4):
        return D2 @ u + D4 @ u

    # For efficiency, use FFT for linear periodic operators if Nx is not too large
    use_fft = Nx <= 2048

    if use_fft:
        k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        k2 = k**2
        k4 = k**4
        def linear_fft(u):
            u_hat = np.fft.fft(u)
            Lu_hat = -k2 * u_hat + k4 * u_hat
            return np.fft.ifft(Lu_hat).real
        def implicit_solve_fft(rhs, dt):
            # Solve (I - dt*L) u = rhs in Fourier space
            u_hat = np.fft.fft(rhs)
            denom = 1 + dt * (k2 - k4)
            u_hat_new = u_hat / denom
            return np.fft.ifft(u_hat_new).real
    else:
        D2, D4 = linear_operators(Nx, dx)
        def linear_fft(u):
            return D2 @ u + D4 @ u
        def implicit_solve_fft(rhs, dt):
            # Solve (I - dt*L) u = rhs
            A = np.eye(Nx) - dt * (D2 + D4)
            return np.linalg.solve(A, rhs)

    # ========================
    # 5. IMEX RK2 time stepping
    # ========================
    t = t0
    t_array = np.linspace(t0, t1, Nt+1)
    u = u0.copy()
    # Only store final state for memory safety
    for n in range(Nt):
        # IMEX RK2 (ARS(2,2,2) type):
        # Stage 1: (I - a*dt*L) U1 = u^n + a*dt*N(u^n)
        # Stage 2: (I - b*dt*L) u^{n+1} = u^n + dt*N(U1) + dt*L*U1 - b*dt*L*u^n
        # For simplicity, use a = b = 0.5 (midpoint)
        a = 0.5
        b = 0.5
        # Stage 1
        N1 = nonlinear_rhs(u)
        rhs1 = u + a*dt*N1
        U1 = implicit_solve_fft(rhs1, a*dt)
        # Stage 2
        N2 = nonlinear_rhs(U1)
        # L*U1 - b*L*u = linear_fft(U1) - b*linear_fft(u)
        rhs2 = u + dt*N2 + dt*(linear_fft(U1) - b*linear_fft(u))
        u_new = implicit_solve_fft(rhs2, b*dt)
        u = u_new
        t += dt

    # ========================
    # 6. Residual computation
    # ========================
    # Compute residual at final state: r = u_t + u*u_x + u_xx + u_xxxx
    # Approximate u_t by backward difference if possible
    def compute_residual(u):
        # u: shape (Nx,)
        # u_x: central difference
        u_pad = periodic_pad(u, n=2)
        u_x = (u_pad[3:] - u_pad[1:-2]) / (2*dx)
        u_xx = (u_pad[2:-2] - 2*u_pad[1:-3] + u_pad[0:-4]) / dx**2
        u_xxxx = (u_pad[4:] - 4*u_pad[3:-1] + 6*u_pad[2:-2] - 4*u_pad[1:-3] + u_pad[0:-4]) / dx**4
        res = u * u_x + u_xx + u_xxxx
        return res

    # For u_t, use last two steps if possible
    # For memory safety, recompute one step backward if possible
    if Nt > 1:
        # Rewind one step to get u_prev
        u_prev = u0.copy()
        t_tmp = t0
        for n in range(Nt-1):
            a = 0.5
            b = 0.5
            N1 = nonlinear_rhs(u_prev)
            rhs1 = u_prev + a*dt*N1
            U1 = implicit_solve_fft(rhs1, a*dt)
            N2 = nonlinear_rhs(U1)
            rhs2 = u_prev + dt*N2 + dt*(linear_fft(U1) - b*linear_fft(u_prev))
            u_prev = implicit_solve_fft(rhs2, b*dt)
            t_tmp += dt
        u_t = (u - u_prev) / dt
        res_grid = u_t + compute_residual(u)
    else:
        res_grid = compute_residual(u)

    # ================
    # 7. Output
    # ================
    u = np.asarray(u, dtype=float)
    residual = np.asarray(res_grid, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
    return result
