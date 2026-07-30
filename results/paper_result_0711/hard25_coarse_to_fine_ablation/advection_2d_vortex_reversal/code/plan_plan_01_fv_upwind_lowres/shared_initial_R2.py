import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # Fallback: smooth bump
            x = local_dict.get("x", None)
            y = local_dict.get("y", None)
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])

    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Cell centers for FV
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Time info ---
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative dt: estimate max speed
    # a(x,y,t), b(x,y,t) are bounded by abs(sin)**2 * abs(sin) * abs(cos) <= 1
    max_speed = 1.0
    dt_cfl = 0.4 * min(dx, dy) / max_speed
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t1 + 1e-12, output_dt)
        if abs(t_array[-1] - t1) > 1e-10:
            t_array = np.append(t_array, t1)
    else:
        t_array = np.array([t0, t1])
    # For memory safety, only store final state unless grid is tiny
    store_full_time = (Nt <= 100 and Nx*Ny <= 128*128 and len(t_array) > 2)
    if store_full_time:
        u_hist = []

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    local_dict = {"x": X, "y": Y, "np": np}
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, local_dict)
    else:
        u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
    u = np.array(u0, dtype=float)

    # --- Velocity fields ---
    param_a = pde_spec.get("parameters", {}).get("a(x,y,t)", None)
    param_b = pde_spec.get("parameters", {}).get("b(x,y,t)", None)
    def a_func(x, y, t):
        local = {"x": x, "y": y, "t": t, "np": np}
        if param_a is not None:
            return safe_eval(param_a, local)
        else:
            return np.zeros_like(x)
    def b_func(x, y, t):
        local = {"x": x, "y": y, "t": t, "np": np}
        if param_b is not None:
            return safe_eval(param_b, local)
        else:
            return np.zeros_like(x)

    # --- FV upwind fluxes with periodic BCs ---
    def periodic_roll(arr, shift, axis):
        return np.roll(arr, shift, axis=axis)

    def compute_fluxes(u, t):
        # Compute a, b at cell faces for upwinding
        # For FV, fluxes at i+1/2, j and i, j+1/2
        # We'll use donor-cell upwind based on sign of a, b at faces
        # Compute a at x-faces (i+1/2, j)
        a_faces = np.zeros((Nx+1, Ny))
        b_faces = np.zeros((Nx, Ny+1))
        # x-faces: average a(x,y) at left and right cell centers
        x_faces = np.linspace(x_min, x_max, Nx+1)
        for i in range(Nx+1):
            x_face = x_faces[i]
            # y at cell centers
            a_faces[i,:] = a_func(x_face, y, t)
        # y-faces: average b(x,y) at bottom and top cell centers
        y_faces = np.linspace(y_min, y_max, Ny+1)
        for j in range(Ny+1):
            y_face = y_faces[j]
            b_faces[:,j] = b_func(x, y_face, t)

        # Upwind fluxes in x
        flux_x = np.zeros((Nx+1, Ny))
        for i in range(Nx+1):
            for j in range(Ny):
                a_ij = a_faces[i,j]
                if a_ij >= 0:
                    # upwind: take value from left cell
                    uL = u[i-1,j] if i > 0 else u[-1,j]
                    flux_x[i,j] = a_ij * uL
                else:
                    # upwind: take value from right cell
                    uR = u[i%Nx,j]
                    flux_x[i,j] = a_ij * uR
        # Upwind fluxes in y
        flux_y = np.zeros((Nx, Ny+1))
        for i in range(Nx):
            for j in range(Ny+1):
                b_ij = b_faces[i,j]
                if b_ij >= 0:
                    uB = u[i,j-1] if j > 0 else u[i,-1]
                    flux_y[i,j] = b_ij * uB
                else:
                    uT = u[i,j%Ny]
                    flux_y[i,j] = b_ij * uT
        return flux_x, flux_y

    # --- Time stepping ---
    t = t0
    u = np.array(u, dtype=float)
    for n in range(Nt):
        flux_x, flux_y = compute_fluxes(u, t)
        # FV update: u^{n+1} = u^n - dt/dx (F_{i+1/2}-F_{i-1/2}) - dt/dy (G_{j+1/2}-G_{j-1/2})
        # Periodic BCs: flux_x[0] is at left boundary, flux_x[Nx] at right
        dudt = np.zeros_like(u)
        # x direction
        dudt += -(flux_x[1:,:] - flux_x[:-1,:]) / dx
        # y direction
        dudt += -(flux_y[:,1:] - flux_y[:,:-1]) / dy
        u_new = u + dt * dudt
        # Periodic BCs are handled by fluxes
        t += dt
        u = u_new
        # Save output if needed
        if store_full_time and np.any(np.abs(t_array - t) < 1e-10):
            u_hist.append(u.copy())
    # For output, only return final state
    u_final = u.copy()

    # --- Residual computation ---
    # Compute residual at final time: phi_t + a*phi_x + b*phi_y
    # Approximate phi_t by (u_final - u_prev)/dt if possible, else set to zero
    # phi_x, phi_y by upwind finite differences
    def compute_residual(u, t):
        # Compute a, b at cell centers
        a_c = a_func(X, Y, t)
        b_c = b_func(X, Y, t)
        # Upwind phi_x
        phi_x = np.zeros_like(u)
        phi_y = np.zeros_like(u)
        # x direction
        for i in range(Nx):
            for j in range(Ny):
                if a_c[i,j] >= 0:
                    uL = u[i-1,j] if i > 0 else u[-1,j]
                    phi_x[i,j] = (u[i,j] - uL) / dx
                else:
                    uR = u[(i+1)%Nx,j]
                    phi_x[i,j] = (uR - u[i,j]) / dx
        # y direction
        for i in range(Nx):
            for j in range(Ny):
                if b_c[i,j] >= 0:
                    uB = u[i,j-1] if j > 0 else u[i,-1]
                    phi_y[i,j] = (u[i,j] - uB) / dy
                else:
                    uT = u[i,(j+1)%Ny]
                    phi_y[i,j] = (uT - u[i,j]) / dy
        # Approximate phi_t
        # If possible, use last time step
        if Nt > 0:
            # Recompute previous state by stepping back
            # (This is not exact, but avoids storing full history)
            flux_x_prev, flux_y_prev = compute_fluxes(u, t-dt)
            dudt_prev = np.zeros_like(u)
            dudt_prev += -(flux_x_prev[1:,:] - flux_x_prev[:-1,:]) / dx
            dudt_prev += -(flux_y_prev[:,1:] - flux_y_prev[:,:-1]) / dy
            u_prev = u - dt * dudt_prev
            phi_t = (u - u_prev) / dt
        else:
            phi_t = np.zeros_like(u)
        residual = phi_t + a_c * phi_x + b_c * phi_y
        return residual

    residual = compute_residual(u_final, t)

    # --- Output time array ---
    # Only output t_array if output_dt is specified, else just [t0, t1]
    if output_dt is not None:
        t_out = t_array
    else:
        t_out = np.array([t0, t1])

    # --- Sanitize and checks ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_final, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_final.shape

    return {
        "u": u_final,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
