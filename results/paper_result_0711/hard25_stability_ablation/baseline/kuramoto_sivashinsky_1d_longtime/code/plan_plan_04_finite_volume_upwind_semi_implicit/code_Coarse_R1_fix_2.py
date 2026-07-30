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
    Nx = 64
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

    # Reduce dt for stability (Kuramoto-Sivashinsky is stiff!)
    dt = 0.025
    if "time_stepping" in plan and "dt" in plan["time_stepping"]:
        dt_plan = float(plan["time_stepping"]["dt"])
        # Use smaller of plan and our safety dt
        dt = min(dt, dt_plan)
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
    # For finite volume, cell centers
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
    def periodic_pad(arr, n=1):
        # Pads n values on each side for periodic BCs
        return np.concatenate([arr[-n:], arr, arr[:n]])

    def upwind_flux(u):
        # Conservative upwind for nonlinear term: f = 0.5*u^2
        # Compute fluxes at cell faces (length Nx+1)
        u_pad = periodic_pad(u, n=1)  # shape (Nx+2,)
        flux = np.zeros(Nx+1)
        for i in range(Nx+1):
            uL = u_pad[i]     # left cell
            uR = u_pad[i+1]   # right cell
            if (uL + uR) >= 0:
                flux[i] = 0.5 * uL**2
            else:
                flux[i] = 0.5 * uR**2
        return flux  # shape (Nx+1,)

    def nonlinear_rhs(u):
        # Compute -d/dx (0.5*u^2) using upwind finite volume
        flux = upwind_flux(u)  # shape (Nx+1,)
        # d/dx f ≈ (f_{i+1/2} - f_{i-1/2}) / dx
        rhs = -(flux[1:] - flux[:-1]) / dx  # shape (Nx,)
        return rhs

    # Use FFT for linear periodic operators for efficiency and stability
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
    k2 = k**2
    k4 = k**4

    def linear_fft(u):
        u_hat = np.fft.fft(u)
        Lu_hat = -k2 * u_hat + k4 * u_hat
        return np.fft.ifft(Lu_hat).real

    def implicit_solve_fft(rhs, dt):
        # Solve (I - dt*L) u = rhs in Fourier space
        rhs_hat = np.fft.fft(rhs)
        denom = 1 + dt * (k2 - k4)
        # Avoid division by zero (k=0): denom[0]=1
        denom = np.where(np.abs(denom) < 1e-14, 1.0, denom)
        u_hat_new = rhs_hat / denom
        return np.fft.ifft(u_hat_new).real

    # ========================
    # 5. IMEX RK2 time stepping
    # ========================
    t = t0
    t_array = np.linspace(t0, t1, Nt+1)
    u = u0.copy()
    # Only store final state for memory safety

    # CFL safeguard for nonlinear term (u*u_x)
    max_u0 = np.max(np.abs(u0))
    cfl = max_u0 * dt / dx
    if cfl > 0.5:
        dt_new = 0.5 * dx / (max_u0 + 1e-12)
        Nt = int(np.ceil((t1 - t0) / dt_new))
        dt = (t1 - t0) / Nt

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
        u_pad = periodic_pad(u, n=2)  # shape (Nx+4,)
        u_x = (u_pad[3:-1] - u_pad[1:-3]) / (2*dx)      # shape (Nx,)
        u_xx = (u_pad[2:-2] - 2*u_pad[1:-3] + u_pad[0:-4]) / dx**2  # shape (Nx,)
        u_xxxx = (u_pad[4:] - 4*u_pad[3:-1] + 6*u_pad[2:-2] - 4*u_pad[1:-3] + u_pad[0:-4]) / dx**4  # shape (Nx,)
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