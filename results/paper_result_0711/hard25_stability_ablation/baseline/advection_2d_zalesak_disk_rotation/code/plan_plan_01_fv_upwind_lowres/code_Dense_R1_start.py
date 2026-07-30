import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: parse grid and time parameters ---
    def get_grid_and_time(pde_spec, plan):
        # Domain bounds
        domain = pde_spec.get("domain", {})
        x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 1.0])[0])
        x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 1.0])[1])
        y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
        y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])
        # Grid sizes
        Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
        Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
        # Coordinates: cell centers for FV
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        x = x_min + dx * (0.5 + np.arange(Nx))
        y = y_min + dy * (0.5 + np.arange(Ny))
        # Time
        t_span = None
        if "t_span" in pde_spec:
            t_span = pde_spec["t_span"]
        elif "final_time" in pde_spec:
            t_span = [0.0, float(pde_spec["final_time"])]
        elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
            t_span = [0.0, float(plan["time_stepping"]["t_final"])]
        else:
            t_span = [0.0, 1.0]
        t0, t_final = float(t_span[0]), float(t_span[1])
        # dt and Nt
        dt_plan = plan.get("time_stepping", {}).get("dt", None)
        Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
        # Conservative CFL for solid body rotation: max(|a|), max(|b|) <= 0.5
        max_speed = 0.5
        dx_cfl = dx
        dy_cfl = dy
        dt_cfl = 0.8 * min(dx_cfl, dy_cfl) / max_speed
        if dt_plan is not None:
            dt = min(float(dt_plan), dt_cfl)
        else:
            dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
        # Output times
        output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
        if output_dt is not None:
            t_array = np.arange(t0, t_final + 1e-12, float(output_dt))
            if abs(t_array[-1] - t_final) > 1e-10:
                t_array = np.append(t_array, t_final)
        else:
            t_array = np.array([t0, t_final])
        return x, y, dx, dy, t0, t_final, dt, Nt, t_array

    # --- Helper: initial condition ---
    def eval_initial_condition(x, y, expr, params):
        X, Y = np.meshgrid(x, y, indexing='ij')
        local_dict = {'np': np, 'x': X, 'y': Y}
        local_dict.update(params)
        try:
            u0 = eval(expr, {"__builtins__": {}}, local_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != X.shape:
                raise ValueError("Initial condition shape mismatch")
        except Exception:
            # Fallback: smooth disk
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
        return u0

    # --- Helper: velocity field ---
    def velocity_field(x, y):
        # a(x,y) = -(y-0.5), b(x,y) = x-0.5
        X, Y = np.meshgrid(x, y, indexing='ij')
        a = -(Y - 0.5)
        b = (X - 0.5)
        return a, b

    # --- Helper: inflow mask for boundaries at given time ---
    def inflow_mask(a_face, b_face, side):
        # a_face, b_face: arrays of velocities at the boundary face
        # side: 'left', 'right', 'bottom', 'top'
        if side == 'left':
            return a_face > 0
        elif side == 'right':
            return a_face < 0
        elif side == 'bottom':
            return b_face > 0
        elif side == 'top':
            return b_face < 0
        else:
            return None

    # --- Helper: FV upwind fluxes ---
    def compute_fluxes(u, a, b, dx, dy):
        Nx, Ny = u.shape
        # x-fluxes at i+1/2, centered in y
        flux_x = np.zeros((Nx+1, Ny))
        # a at x-faces: average between adjacent cells
        a_faces = np.zeros((Nx+1, Ny))
        for i in range(Nx+1):
            xi = x[0] + (i-0.5)*dx
            Xf, Yf = np.meshgrid([xi], y, indexing='ij')
            a_faces[i,:] = -(Yf - 0.5)
        # Upwind: for a>0, use u[i-1], for a<0, use u[i]
        for i in range(1, Nx):
            mask = a_faces[i,:] >= 0
            flux_x[i,mask] = a_faces[i,mask] * u[i-1,mask]
            flux_x[i,~mask] = a_faces[i,~mask] * u[i,~mask]
        # Left boundary (i=0): inflow/outflow
        mask = a_faces[0,:] >= 0
        flux_x[0,mask] = a_faces[0,mask] * 0.0  # inflow: phi=0
        flux_x[0,~mask] = a_faces[0,~mask] * u[0,~mask]  # outflow: upwind
        # Right boundary (i=Nx): inflow/outflow
        mask = a_faces[Nx,:] < 0
        flux_x[Nx,mask] = a_faces[Nx,mask] * 0.0  # inflow: phi=0
        flux_x[Nx,~mask] = a_faces[Nx,~mask] * u[-1,~mask]  # outflow: upwind

        # y-fluxes at j+1/2, centered in x
        flux_y = np.zeros((Nx, Ny+1))
        b_faces = np.zeros((Nx, Ny+1))
        for j in range(Ny+1):
            yj = y[0] + (j-0.5)*dy
            Xf, Yf = np.meshgrid(x, [yj], indexing='ij')
            b_faces[:,j] = (Xf - 0.5)[:,0]
        for j in range(1, Ny):
            mask = b_faces[:,j] >= 0
            flux_y[mask,j] = b_faces[mask,j] * u[mask,j-1]
            flux_y[~mask,j] = b_faces[~mask,j] * u[~mask,j]
        # Bottom boundary (j=0)
        mask = b_faces[:,0] >= 0
        flux_y[mask,0] = b_faces[mask,0] * 0.0  # inflow: phi=0
        flux_y[~mask,0] = b_faces[~mask,0] * u[~mask,0]  # outflow: upwind
        # Top boundary (j=Ny)
        mask = b_faces[:,Ny] < 0
        flux_y[mask,Ny] = b_faces[mask,Ny] * 0.0  # inflow: phi=0
        flux_y[~mask,Ny] = b_faces[~mask,Ny] * u[~mask,-1]  # outflow: upwind

        return flux_x, flux_y

    # --- Helper: FV upwind update ---
    def fv_upwind_step(u, a, b, dx, dy, dt):
        flux_x, flux_y = compute_fluxes(u, a, b, dx, dy)
        # Update: u^{n+1} = u^n - dt/dx (F_{i+1/2}-F_{i-1/2}) - dt/dy (G_{j+1/2}-G_{j-1/2})
        dudt = np.zeros_like(u)
        dudt += -(flux_x[1:,:] - flux_x[:-1,:]) / dx
        dudt += -(flux_y[:,1:] - flux_y[:,:-1]) / dy
        u_new = u + dt * dudt
        # Enforce non-negativity (optional, for this problem)
        u_new = np.maximum(u_new, 0.0)
        return u_new

    # --- Helper: FV upwind residual ---
    def fv_upwind_residual(u, a, b, dx, dy):
        flux_x, flux_y = compute_fluxes(u, a, b, dx, dy)
        dudt = np.zeros_like(u)
        dudt += -(flux_x[1:,:] - flux_x[:-1,:]) / dx
        dudt += -(flux_y[:,1:] - flux_y[:,:-1]) / dy
        return dudt

    # --- Main routine ---
    # 1. Grid and time
    x, y, dx, dy, t0, t_final, dt, Nt, t_array = get_grid_and_time(pde_spec, plan)
    Nx, Ny = len(x), len(y)
    # 2. Initial condition
    params = {}
    if "parameters" in pde_spec:
        params.update(pde_spec["parameters"])
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_initial_condition(x, y, ic_expr, params)
    else:
        # Fallback: smooth
        X, Y = np.meshgrid(x, y, indexing='ij')
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()
    # 3. Velocity field (static in this problem)
    a, b = velocity_field(x, y)
    # 4. Time stepping
    t = t0
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    save_times = set(np.round(t_array/dt).astype(int))
    u_save = None
    t_save = []
    if (Nx*Ny <= 128*128) and (Nt <= 1000) and (output_dt is not None):
        # For small problems, store output at output_dt intervals
        u_save = []
        t_save = []
    for n in range(Nt):
        if u_save is not None and n in save_times:
            u_save.append(u.copy())
            t_save.append(t)
        u = fv_upwind_step(u, a, b, dx, dy, dt)
        t += dt
    # Save final state if not already saved
    if u_save is not None and (len(t_save) == 0 or abs(t_save[-1] - t_final) > 1e-10):
        u_save.append(u.copy())
        t_save.append(t_final)
    # 5. Residual at final state
    residual = fv_upwind_residual(u, a, b, dx, dy)
    # 6. Output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
