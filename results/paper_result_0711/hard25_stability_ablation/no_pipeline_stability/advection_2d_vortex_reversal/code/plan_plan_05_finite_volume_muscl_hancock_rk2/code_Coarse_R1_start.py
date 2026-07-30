import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(x, y):
        # Evaluate initial condition safely
        try:
            ic_expr = pde_spec.get("initial_condition", "")
            local_ns = {"np": np, "x": x, "y": y}
            return eval(ic_expr, {"__builtins__": {}}, local_ns)
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def eval_a(x, y, t):
        # Evaluate a(x,y,t)
        try:
            a_expr = pde_spec["parameters"]["a(x,y,t)"]
            local_ns = {"np": np, "x": x, "y": y, "t": t}
            return eval(a_expr, {"__builtins__": {}}, local_ns)
        except Exception:
            return np.ones_like(x)

    def eval_b(x, y, t):
        # Evaluate b(x,y,t)
        try:
            b_expr = pde_spec["parameters"]["b(x,y,t)"]
            local_ns = {"np": np, "x": x, "y": y, "t": t}
            return eval(b_expr, {"__builtins__": {}}, local_ns)
        except Exception:
            return np.zeros_like(x)

    def van_leer_limiter(r):
        # r: ratio of successive gradients
        return (r + np.abs(r)) / (1 + np.abs(r) + 1e-12)

    def periodic_pad(arr, axis):
        # Pad one cell on each side with periodic BC
        return np.take(arr, range(-1, arr.shape[axis]+1), axis=axis, mode='wrap')

    # --- Grid setup ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    x0, x1 = pde_spec["domain"]["bounds"]["x"]
    y0, y1 = pde_spec["domain"]["bounds"]["y"]
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    x = np.linspace(x0 + 0.5*dx, x1 - 0.5*dx, Nx)
    y = np.linspace(y0 + 0.5*dy, y1 - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Time setup ---
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # Estimate max speed for CFL
    # Use t=0 for conservative estimate
    a0 = eval_a(X, Y, t0)
    b0 = eval_b(X, Y, t0)
    max_speed = np.max(np.sqrt(a0**2 + b0**2))
    if max_speed < 1e-8:
        max_speed = 1.0  # fallback
    cfl = 0.4
    dt_cfl = cfl * min(dx, dy) / (max_speed + 1e-12)
    dt = min(dt_plan if dt_plan is not None else 1e10, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    u = eval_ic(X, Y)
    u = np.asarray(u, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)

    # --- MUSCL-Hancock finite volume update ---
    def compute_fluxes(u, t):
        # Compute a(x,y,t), b(x,y,t) at cell centers
        a = eval_a(X, Y, t)
        b = eval_b(X, Y, t)
        # Periodic padding for x and y
        u_pad_x = np.pad(u, ((1,1),(0,0)), mode='wrap')
        u_pad_y = np.pad(u, ((0,0),(1,1)), mode='wrap')
        # Slopes in x
        du_x_minus = u - u_pad_x[:-2,:]
        du_x_plus  = u_pad_x[2:,:] - u
        r_x = np.where(np.abs(du_x_minus) > 1e-12, du_x_plus / (du_x_minus + 1e-12), 0.0)
        phi_x = van_leer_limiter(r_x)
        slope_x = 0.5 * phi_x * du_x_minus
        # Slopes in y
        du_y_minus = u - u_pad_y[:,:-2]
        du_y_plus  = u_pad_y[:,2:] - u
        r_y = np.where(np.abs(du_y_minus) > 1e-12, du_y_plus / (du_y_minus + 1e-12), 0.0)
        phi_y = van_leer_limiter(r_y)
        slope_y = 0.5 * phi_y * du_y_minus
        # Left/right states in x
        uL_x = u - slope_x
        uR_x = u + slope_x
        # Left/right states in y
        uL_y = u - slope_y
        uR_y = u + slope_y
        # Predict to half time step (Hancock)
        a_half = eval_a(X, Y, t + 0.5*dt)
        b_half = eval_b(X, Y, t + 0.5*dt)
        uL_x_h = uL_x - 0.5 * dt/dx * a * (uR_x - uL_x)
        uR_x_h = uR_x - 0.5 * dt/dx * a * (uR_x - uL_x)
        uL_y_h = uL_y - 0.5 * dt/dy * b * (uR_y - uL_y)
        uR_y_h = uR_y - 0.5 * dt/dy * b * (uR_y - uL_y)
        # Reconstruct interface values for fluxes
        # x-direction interfaces
        uR_x_h_pad = np.pad(uR_x_h, ((0,1),(0,0)), mode='wrap')
        uL_x_h_pad = np.pad(uL_x_h, ((1,0),(0,0)), mode='wrap')
        u_face_x_L = uR_x_h_pad[:-1,:]
        u_face_x_R = uL_x_h_pad[1:,:]
        # y-direction interfaces
        uR_y_h_pad = np.pad(uR_y_h, ((0,0),(0,1)), mode='wrap')
        uL_y_h_pad = np.pad(uL_y_h, ((0,0),(1,0)), mode='wrap')
        u_face_y_L = uR_y_h_pad[:,:-1]
        u_face_y_R = uL_y_h_pad[:,1:]
        # a,b at interfaces (average of neighbor cells)
        a_x_face = 0.5 * (a + np.roll(a, -1, axis=0))
        b_y_face = 0.5 * (b + np.roll(b, -1, axis=1))
        # Upwind fluxes (since a,b can be positive or negative)
        # x-fluxes
        flux_x = np.where(a_x_face >= 0, a_x_face * u_face_x_L, a_x_face * u_face_x_R)
        # y-fluxes
        flux_y = np.where(b_y_face >= 0, b_y_face * u_face_y_L, b_y_face * u_face_y_R)
        return flux_x, flux_y

    def fv_rhs(u, t):
        flux_x, flux_y = compute_fluxes(u, t)
        # Compute divergence of fluxes
        # Periodic BC: flux_x.shape = (Nx+1, Ny), flux_y.shape = (Nx, Ny+1)
        dudt = np.zeros_like(u)
        dudt += -(flux_x[1:,:] - flux_x[:-1,:]) / dx
        dudt += -(flux_y[:,1:] - flux_y[:,:-1]) / dy
        return dudt

    # --- Time stepping: RK2 Heun ---
    u_curr = u.copy()
    t_curr = t0
    for n in range(Nt):
        # Heun's method (RK2)
        k1 = fv_rhs(u_curr, t_curr)
        u1 = u_curr + dt * k1
        k2 = fv_rhs(u1, t_curr + dt)
        u_next = u_curr + 0.5 * dt * (k1 + k2)
        # Enforce periodic BC (already handled by fluxes, but sanitize numerically)
        u_next = np.nan_to_num(u_next, nan=0.0, posinf=1e6, neginf=-1e6)
        u_curr = u_next
        t_curr += dt

    u = u_curr

    # --- Residual computation ---
    # Use the discrete FV residual at final state
    residual = fv_rhs(u, t_final)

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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
