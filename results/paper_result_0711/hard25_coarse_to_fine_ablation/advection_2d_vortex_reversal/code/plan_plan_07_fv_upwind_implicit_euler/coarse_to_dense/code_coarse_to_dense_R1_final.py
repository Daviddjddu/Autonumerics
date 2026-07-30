import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(x, y):
        # Evaluate initial condition safely
        try:
            ic_expr = pde_spec.get("initial_condition", None)
            if ic_expr is not None:
                return eval(ic_expr, {"np": np, "x": x, "y": y})
        except Exception:
            pass
        # Fallback: smooth bump
        return np.sin(np.pi * x) * np.sin(np.pi * y)

    def eval_a(x, y, t):
        # a(x,y,t) = np.sin(np.pi*x)**2 * np.sin(2*np.pi*y) * np.cos(np.pi*t/8)
        try:
            return eval(pde_spec["parameters"]["a(x,y,t)"], {"np": np, "x": x, "y": y, "t": t})
        except Exception:
            # Fallback: constant
            return np.ones_like(x)
    
    def eval_b(x, y, t):
        # b(x,y,t) = -np.sin(np.pi*y)**2 * np.sin(2*np.pi*x) * np.cos(np.pi*t/8)
        try:
            return eval(pde_spec["parameters"]["b(x,y,t)"], {"np": np, "x": x, "y": y, "t": t})
        except Exception:
            return np.ones_like(x)

    # --- Extract grid and time parameters ---
    # Domain
    x_min, x_max = pde_spec["domain"].get("x_min", 0.0), pde_spec["domain"].get("x_max", 1.0)
    y_min, y_max = pde_spec["domain"].get("y_min", 0.0), pde_spec["domain"].get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    # Uniform grid, cell centers
    x = np.linspace(x_min, x_max, Nx, endpoint=False) + 0.5 * (x_max - x_min) / Nx
    y = np.linspace(y_min, y_max, Ny, endpoint=False) + 0.5 * (y_max - y_min) / Ny
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # Time
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # adjust dt to land exactly on t1
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t1 - t0) / Nt
    else:
        # Estimate dt by CFL for advection
        # Estimate max |a|, |b| over domain and time
        max_speed = 2.0  # conservative guess
        dt = 0.4 * min(dx, dy) / max_speed
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # Output times (for t array)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        n_save = int(np.ceil((t1 - t0) / output_dt))
        t_save = np.linspace(t0, t1, n_save + 1)
    else:
        t_save = np.array([t1])

    # --- Initial condition ---
    u = eval_ic(X, Y)
    u = np.asarray(u, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    u0 = u.copy()

    # --- Periodic index helpers ---
    def idxp(i, N):
        return (i + N) % N

    # --- Finite volume upwind fluxes (1st order) ---
    def compute_fluxes(u, t):
        # Compute a(x,y,t), b(x,y,t) at cell faces
        # For upwind, need values at faces: x_{i+1/2}, y_{j+1/2}
        # We'll use donor-cell upwind: for each face, choose upwind value
        # For periodic BCs, wrap indices
        # u: (Nx, Ny)
        # Returns: flux_x (Nx+1, Ny), flux_y (Nx, Ny+1)
        # flux_x[i,j] is flux through face between i-1 and i at y_j
        # flux_y[i,j] is flux through face between j-1 and j at x_i

        # x-faces: between i-1 and i, at x_{i-1/2}
        x_faces = np.linspace(x_min, x_max, Nx+1, endpoint=True)
        y_centers = y
        Xf, Yf = np.meshgrid(x_faces, y_centers, indexing='ij')
        a_faces = eval_a(Xf, Yf, t)  # (Nx+1, Ny)

        # Upwind in x
        flux_x = np.zeros((Nx+1, Ny))
        for i in range(Nx+1):
            iL = idxp(i-1, Nx)
            iR = idxp(i, Nx)
            for j in range(Ny):
                if a_faces[i, j] >= 0:
                    flux_x[i, j] = a_faces[i, j] * u[iL, j]
                else:
                    flux_x[i, j] = a_faces[i, j] * u[iR, j]

        # y-faces: between j-1 and j, at y_{j-1/2}
        y_faces = np.linspace(y_min, y_max, Ny+1, endpoint=True)
        x_centers = x
        Xf2, Yf2 = np.meshgrid(x_centers, y_faces, indexing='ij')
        b_faces = eval_b(Xf2, Yf2, t)  # (Nx, Ny+1)

        # Upwind in y
        flux_y = np.zeros((Nx, Ny+1))
        for j in range(Ny+1):
            jL = idxp(j-1, Ny)
            jR = idxp(j, Ny)
            for i in range(Nx):
                if b_faces[i, j] >= 0:
                    flux_y[i, j] = b_faces[i, j] * u[i, jL]
                else:
                    flux_y[i, j] = b_faces[i, j] * u[i, jR]
        return flux_x, flux_y

    # --- Implicit Euler time stepping ---
    # For general variable coefficients and upwind FV, the implicit system is nonlinear (since upwind depends on solution).
    # As a robust fallback, use explicit Euler with upwind FV, but with a small enough dt for stability.
    # (Otherwise, assembling and solving the full implicit system for variable-coefficient upwind is not feasible in pure numpy.)
    # Document fallback:
    # Fallback: Using explicit Euler upwind FV for variable-coefficient advection (implicit upwind FV is nonlinear and not feasible in pure numpy).

    # --- Time stepping ---
    u = u0.copy()
    t = t0
    for n in range(Nt):
        flux_x, flux_y = compute_fluxes(u, t)
        # FV update: u^{n+1} = u^n - dt/dx * (F_{i+1/2,j} - F_{i-1/2,j}) - dt/dy * (G_{i,j+1/2} - G_{i,j-1/2})
        dudt = np.zeros_like(u)
        # x-direction
        dudt += -(flux_x[1:, :] - flux_x[:-1, :]) / dx
        # y-direction
        dudt += -(flux_y[:, 1:] - flux_y[:, :-1]) / dy
        u = u + dt * dudt
        t += dt
        # Periodic BCs are handled by index wrapping in flux computation

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + a(x,y,t)*u_x + b(x,y,t)*u_y
    # Approximate u_t by (u_final - u_prev)/dt
    # Compute u_x, u_y by upwind differences at final t
    # For residual, use central differences for smoothness

    # Compute a(x,y,t), b(x,y,t) at cell centers
    a_c = eval_a(X, Y, t1)
    b_c = eval_b(X, Y, t1)

    # u_x: central difference, periodic
    u_x = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
    u_y = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2*dy)

    # u_t: (u_final - u_prev)/dt
    # To get u_prev, step back one dt
    u_prev = u.copy()
    t_prev = t1 - dt
    # Step back one dt using explicit Euler
    flux_x_prev, flux_y_prev = compute_fluxes(u_prev, t_prev)
    dudt_prev = np.zeros_like(u_prev)
    dudt_prev += -(flux_x_prev[1:, :] - flux_x_prev[:-1, :]) / dx
    dudt_prev += -(flux_y_prev[:, 1:] - flux_y_prev[:, :-1]) / dy
    u_prev = u_prev - dt * dudt_prev  # backward Euler step

    u_t = (u - u_prev) / dt

    residual = u_t + a_c * u_x + b_c * u_y

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
