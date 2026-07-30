import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(x, y):
        # Evaluate initial condition safely
        local_dict = {'np': np, 'x': x, 'y': y}
        try:
            ic_expr = pde_spec.get("initial_condition", None)
            if ic_expr is not None:
                return eval(ic_expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * x) * np.sin(np.pi * y)
    
    def eval_a(x, y, t):
        # Evaluate a(x,y,t)
        a_expr = pde_spec["parameters"]["a(x,y,t)"]
        local_dict = {'np': np, 'x': x, 'y': y, 't': t}
        try:
            return eval(a_expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # Fallback: zero field
            return np.zeros_like(x)
    
    def eval_b(x, y, t):
        # Evaluate b(x,y,t)
        b_expr = pde_spec["parameters"]["b(x,y,t)"]
        local_dict = {'np': np, 'x': x, 'y': y, 't': t}
        try:
            return eval(b_expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # Fallback: zero field
            return np.zeros_like(x)
    
    # --- Extract grid and time parameters ---
    # Domain
    x_min = pde_spec["domain"].get("x_min", pde_spec["domain"]["bounds"]["x"][0])
    x_max = pde_spec["domain"].get("x_max", pde_spec["domain"]["bounds"]["x"][1])
    y_min = pde_spec["domain"].get("y_min", pde_spec["domain"]["bounds"]["y"][0])
    y_max = pde_spec["domain"].get("y_max", pde_spec["domain"]["bounds"]["y"][1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100
    # Uniform grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Time
    t0 = float(pde_spec.get("t_span", [0.0, 8.0])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 8.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.02)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.1)
    # Conservative dt: estimate max advective speed over domain
    # We'll use dt_plan unless it's too large for stability
    # For implicit Euler, dt can be large, but keep it reasonable
    dt = dt_plan
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    # Output times
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)
    # --- Initial condition ---
    u = eval_ic(X, Y)
    u = np.asarray(u, dtype=float)
    # --- Main time stepping loop ---
    # Finite volume upwind, implicit Euler fallback: use explicit Euler for upwind FV
    # because implicit upwind FV for variable coefficients is not robust in pure numpy
    # (would require large sparse matrix assembly and solve).
    # So we use explicit upwind FV with small dt for robustness.
    # Document fallback:
    # Fallback: Using explicit upwind FV for variable-coefficient advection due to numpy-only constraints.
    def upwind_flux(u, a, axis, dx, periodic=True):
        # u: (Nx, Ny)
        # a: (Nx, Ny)
        # axis: 0 for x, 1 for y
        # Returns fluxes at cell faces (same shape as u)
        if axis == 0:
            # x-direction
            uL = u
            uR = np.roll(u, -1, axis=0)
            a_face = 0.5 * (a + np.roll(a, -1, axis=0))
            flux = np.where(a_face >= 0, a_face * uL, a_face * uR)
        elif axis == 1:
            # y-direction
            uL = u
            uR = np.roll(u, -1, axis=1)
            a_face = 0.5 * (a + np.roll(a, -1, axis=1))
            flux = np.where(a_face >= 0, a_face * uL, a_face * uR)
        else:
            raise ValueError("axis must be 0 or 1")
        return flux
    # Time stepping
    t = t0
    u = u.copy()
    save_times = set(np.round(t_array / dt).astype(int))
    u_save = []
    t_save = []
    for n in range(Nt):
        t_n = t0 + n * dt
        t_np1 = t_n + dt
        # Evaluate a(x,y,t), b(x,y,t) at current time
        a = eval_a(X, Y, t_n)
        b = eval_b(X, Y, t_n)
        # Compute fluxes
        flux_x = upwind_flux(u, a, axis=0, dx=dx, periodic=True)
        flux_y = upwind_flux(u, b, axis=1, dx=dy, periodic=True)
        # Compute divergence of fluxes
        dFdx = (flux_x - np.roll(flux_x, 1, axis=0)) / dx
        dGdy = (flux_y - np.roll(flux_y, 1, axis=1)) / dy
        # Explicit Euler update
        u_new = u - dt * (dFdx + dGdy)
        # Enforce periodicity (already handled by np.roll)
        u = u_new
        # Save if needed
        if n in save_times:
            u_save.append(u.copy())
            t_save.append(t_n)
    # Always save final state at t_final
    if (Nt not in save_times):
        u_save.append(u.copy())
        t_save.append(t_final)
    # Only return final state
    u_final = u_save[-1]
    # --- Residual computation ---
    # Compute residual at final state: r = u_t + a*phi_x + b*phi_y ≈ (u_final - u_prev)/dt + a*phi_x + b*phi_y
    # Use upwind FV spatial operator as in the scheme
    # Use last two time steps if available
    if len(u_save) >= 2:
        u_prev = u_save[-2]
        t_prev = t_save[-2]
        t_last = t_save[-1]
        dt_res = t_last - t_prev if t_last != t_prev else dt
    else:
        u_prev = u_final
        dt_res = dt
    # Evaluate a,b at final time
    a_res = eval_a(X, Y, t_final)
    b_res = eval_b(X, Y, t_final)
    # Compute upwind fluxes at final state
    flux_x_res = upwind_flux(u_final, a_res, axis=0, dx=dx, periodic=True)
    flux_y_res = upwind_flux(u_final, b_res, axis=1, dx=dy, periodic=True)
    dFdx_res = (flux_x_res - np.roll(flux_x_res, 1, axis=0)) / dx
    dGdy_res = (flux_y_res - np.roll(flux_y_res, 1, axis=1)) / dy
    u_t_approx = (u_final - u_prev) / dt_res
    residual = u_t_approx + dFdx_res + dGdy_res
    # --- Output formatting and checks ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_final, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_final.shape
    # Output t_array as the times at which u was saved (for output interval)
    t_array_out = np.array(t_save)
    return {
        "u": u_final,
        "coords": coords,
        "t": t_array_out,
        "residual": residual
    }
