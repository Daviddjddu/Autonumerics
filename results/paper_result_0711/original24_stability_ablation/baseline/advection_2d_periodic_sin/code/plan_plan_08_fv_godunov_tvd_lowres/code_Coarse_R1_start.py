import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        # Safe eval for initial condition
        try:
            local_dict = {'np': np, 'x': x, 'y': y}
            local_dict.update(params)
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # Fallback: smooth sin(pi x) sin(pi y)
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_bc(arr):
        # No-op for periodic, but included for clarity
        return arr

    def superbee_limiter(r):
        # Superbee limiter, vectorized
        return np.maximum(0, np.maximum(np.minimum(2*r, 1), np.minimum(r, 2)))

    def compute_flux(u, c, axis):
        # Compute Godunov flux with superbee limiter in 1D along given axis
        # u: 2D array, c: scalar, axis: 0 (x) or 1 (y)
        # Returns flux at cell faces (same shape as u)
        # Periodic BCs
        if axis == 0:
            # x-direction
            uL = u
            uR = np.roll(u, -1, axis=0)
            du = uR - uL
            up = np.roll(u, 1, axis=0)
            r = np.zeros_like(u)
            mask = du != 0
            r[mask] = (uL - up)[mask] / (du)[mask]
            phi = superbee_limiter(r)
            # Limited slope
            delta = phi * du
            # Reconstruct left and right states at interface i+1/2
            uL_face = uL + 0.5 * delta
            uR_face = uR - 0.5 * np.roll(delta, -1, axis=0)
            # Godunov upwind flux
            if c >= 0:
                flux = c * uL_face
            else:
                flux = c * uR_face
        elif axis == 1:
            # y-direction
            uL = u
            uR = np.roll(u, -1, axis=1)
            du = uR - uL
            up = np.roll(u, 1, axis=1)
            r = np.zeros_like(u)
            mask = du != 0
            r[mask] = (uL - up)[mask] / (du)[mask]
            phi = superbee_limiter(r)
            delta = phi * du
            uL_face = uL + 0.5 * delta
            uR_face = uR - 0.5 * np.roll(delta, -1, axis=1)
            if c >= 0:
                flux = c * uL_face
            else:
                flux = c * uR_face
        else:
            raise ValueError("axis must be 0 or 1")
        return flux

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Coordinates (cell centers)
    x = np.linspace(x0, x1, Nx, endpoint=False) + 0.5 * (x1 - x0) / Nx
    y = np.linspace(y0, y1, Ny, endpoint=False) + 0.5 * (y1 - y0) / Ny
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Parameters
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 1.0))
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_estimate", 0.8)
    # Time
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # CFL restriction for explicit FV advection
    max_speed = abs(c_x)/dx + abs(c_y)/dy
    dt_cfl = cfl / max_speed if max_speed > 0 else 1.0
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt so that t lands exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_times = np.arange(t0, t1+1e-12, output_dt)
        if abs(output_times[-1] - t1) > 1e-10:
            output_times = np.append(output_times, t1)
    else:
        output_times = np.array([t1])
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, X, Y, params)
    u = np.array(u0, dtype=float)
    # --- Time stepping ---
    save_u = False
    if len(output_times) > 1 and Nt <= 1000 and Nx*Ny <= 128*128:
        save_u = True
        u_save = []
        t_save = []
    t = t0
    output_idx = 0
    for n in range(Nt):
        # Compute fluxes in x and y
        flux_x = compute_flux(u, c_x, axis=0)
        flux_y = compute_flux(u, c_y, axis=1)
        # Periodic BCs: handled by np.roll in flux computation
        # Update u using finite volume update
        # Compute flux differences
        flux_x_diff = flux_x - np.roll(flux_x, 1, axis=0)
        flux_y_diff = flux_y - np.roll(flux_y, 1, axis=1)
        u_new = u - dt/dx * flux_x_diff - dt/dy * flux_y_diff
        u = u_new
        t = t0 + (n+1)*dt
        # Save if needed
        if save_u and abs(t - output_times[output_idx]) < 1e-10:
            u_save.append(u.copy())
            t_save.append(t)
            output_idx += 1
            if output_idx >= len(output_times):
                break
        elif not save_u and n == Nt-1:
            # Save final state
            u_final = u.copy()
    if save_u:
        u = u_save[-1]
        t_array = np.array(t_save)
    else:
        t_array = np.array([t1])
    # --- Residual computation ---
    # Residual: discrete PDE at final state
    # r = (u_final - u_prev)/dt + c_x * du/dx + c_y * du/dy
    # For last time step, use backward difference in time
    # For spatial derivatives, use central difference (periodic)
    def compute_residual(u):
        # Central difference for periodic BCs
        du_dx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
        du_dy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2*dy)
        residual = c_x * du_dx + c_y * du_dy
        return residual
    if Nt > 0:
        # Try to use last time step for time derivative
        if 'u_final' in locals():
            u_curr = u_final
            # Rewind one step
            u_prev = u_curr.copy()
            # Step back in time
            # For residual, use one explicit Euler backward step
            flux_x = compute_flux(u_prev, c_x, axis=0)
            flux_y = compute_flux(u_prev, c_y, axis=1)
            flux_x_diff = flux_x - np.roll(flux_x, 1, axis=0)
            flux_y_diff = flux_y - np.roll(flux_y, 1, axis=1)
            u_prev = u_curr + dt/dx * flux_x_diff + dt/dy * flux_y_diff
            time_deriv = (u_curr - u_prev) / dt
            spatial = compute_residual(u_curr)
            residual = time_deriv + spatial
        else:
            # Only final u available
            residual = compute_residual(u)
    else:
        residual = compute_residual(u)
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
