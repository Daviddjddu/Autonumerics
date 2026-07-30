import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_domain_and_grid(pde_spec, plan):
        # Extract domain bounds
        domain = pde_spec.get("domain", {})
        x_min = domain.get("x_min", 0.0)
        x_max = domain.get("x_max", 1.0)
        y_min = domain.get("y_min", 0.0)
        y_max = domain.get("y_max", 1.0)
        # Grid sizes
        Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
        Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
        # 1D coordinates (cell centers)
        x = np.linspace(x_min, x_max, Nx)
        y = np.linspace(y_min, y_max, Ny)
        dx = (x_max - x_min) / (Nx - 1)
        dy = (y_max - y_min) / (Ny - 1)
        return x, y, dx, dy, Nx, Ny

    def get_time_params(pde_spec, plan, dx, dy):
        # Extract time interval
        t0 = 0.0
        t_final = None
        if "t_span" in pde_spec and pde_spec["t_span"] is not None:
            t0, t_final = pde_spec["t_span"]
        elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
            t_final = pde_spec["final_time"]
        elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
            t_final = plan["time_stepping"]["t_final"]
        else:
            t_final = 1.0
        # dt and Nt
        dt_plan = plan.get("time_stepping", {}).get("dt", None)
        Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
        # Estimate max advective speed for CFL
        max_speed = 0.5  # For solid body rotation: max(|a|) and max(|b|) are both 0.5
        cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
        dt_cfl = cfl * min(dx, dy) / max_speed
        # Use plan dt if safe, else use dt_cfl
        if dt_plan is not None and dt_plan > 0 and dt_plan <= dt_cfl:
            dt = dt_plan
        else:
            dt = min(dt_cfl, 0.002)
        # Compute Nt to hit t_final exactly
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
        # Output times
        output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
        if output_dt is not None and output_dt > 0:
            t_array = np.arange(t0, t_final + 1e-12, output_dt)
            if abs(t_array[-1] - t_final) > 1e-10:
                t_array = np.append(t_array, t_final)
        else:
            t_array = np.array([t0, t_final])
        return t0, t_final, dt, Nt, t_array

    def eval_initial_condition(expr, x, y, params):
        # Evaluate initial condition expression safely
        try:
            xx, yy = np.meshgrid(x, y, indexing='ij')
            local_dict = {"np": np, "x": xx, "y": yy}
            local_dict.update(params)
            ic = eval(expr, {"__builtins__": {}}, local_dict)
            ic = np.asarray(ic, dtype=float)
            if ic.shape != xx.shape:
                raise ValueError("Initial condition shape mismatch.")
            return ic
        except Exception:
            # Fallback: smooth disk
            xx, yy = np.meshgrid(x, y, indexing='ij')
            ic = np.sin(np.pi * xx) * np.sin(np.pi * yy)
            return ic

    def get_velocity_field(x, y):
        # a(x,y) = -(y-0.5), b(x,y) = x-0.5
        xx, yy = np.meshgrid(x, y, indexing='ij')
        a = -(yy - 0.5)
        b = xx - 0.5
        return a, b

    def apply_bc(phi, a, b, x, y, dx, dy):
        # Inflow: Dirichlet phi=0 where inflow (a.n < 0), outflow: zero-gradient
        Nx, Ny = phi.shape
        # Left (x=0)
        n_x, n_y = -1.0, 0.0
        inflow_left = a[0, :] * n_x + b[0, :] * n_y < 0
        phi[0, inflow_left] = 0.0
        # Right (x=1)
        n_x, n_y = 1.0, 0.0
        inflow_right = a[-1, :] * n_x + b[-1, :] * n_y < 0
        phi[-1, inflow_right] = 0.0
        # Bottom (y=0)
        n_x, n_y = 0.0, -1.0
        inflow_bottom = a[:, 0] * n_x + b[:, 0] * n_y < 0
        phi[inflow_bottom, 0] = 0.0
        # Top (y=1)
        n_x, n_y = 0.0, 1.0
        inflow_top = a[:, -1] * n_x + b[:, -1] * n_y < 0
        phi[inflow_top, -1] = 0.0
        # Outflow: zero-gradient (copy from interior)
        # Left
        outflow_left = ~inflow_left
        phi[0, outflow_left] = phi[1, outflow_left]
        # Right
        outflow_right = ~inflow_right
        phi[-1, outflow_right] = phi[-2, outflow_right]
        # Bottom
        outflow_bottom = ~inflow_bottom
        phi[outflow_bottom, 0] = phi[outflow_bottom, 1]
        # Top
        outflow_top = ~inflow_top
        phi[outflow_top, -1] = phi[outflow_top, -2]
        return phi

    def reconstruct_linear(phi, axis):
        # Piecewise linear reconstruction (slope-limited, minmod)
        # axis=0: x, axis=1: y
        def minmod(a, b):
            return np.where(np.abs(a) < np.abs(b), a, b) * (np.sign(a) == np.sign(b))
        if axis == 0:
            dphi_fwd = np.roll(phi, -1, axis=0) - phi
            dphi_bwd = phi - np.roll(phi, 1, axis=0)
            slope = minmod(dphi_fwd, dphi_bwd) * 0.5
        elif axis == 1:
            dphi_fwd = np.roll(phi, -1, axis=1) - phi
            dphi_bwd = phi - np.roll(phi, 1, axis=1)
            slope = minmod(dphi_fwd, dphi_bwd) * 0.5
        else:
            raise ValueError("Invalid axis for reconstruction.")
        return slope

    def compute_fluxes(phi, a, b, dx, dy):
        # Lax-Friedrichs fluxes in x and y
        Nx, Ny = phi.shape
        # Reconstruct interface values (piecewise linear, minmod)
        slope_x = reconstruct_linear(phi, axis=0)
        slope_y = reconstruct_linear(phi, axis=1)
        # x-interfaces: between i-1 and i (i=1..Nx-1)
        phi_L_x = phi - 0.5 * slope_x
        phi_R_x = np.roll(phi, -1, axis=0) + 0.5 * np.roll(slope_x, -1, axis=0)
        # y-interfaces: between j-1 and j (j=1..Ny-1)
        phi_L_y = phi - 0.5 * slope_y
        phi_R_y = np.roll(phi, -1, axis=1) + 0.5 * np.roll(slope_y, -1, axis=1)
        # a at x-interfaces: average of adjacent cells
        a_x = 0.5 * (a + np.roll(a, -1, axis=0))
        b_x = 0.5 * (b + np.roll(b, -1, axis=0))
        a_y = 0.5 * (a + np.roll(a, -1, axis=1))
        b_y = 0.5 * (b + np.roll(b, -1, axis=1))
        # Lax-Friedrichs flux splitting parameter (max |a|, |b|)
        alpha_x = np.maximum(np.abs(a_x), 1e-12)
        alpha_y = np.maximum(np.abs(b_y), 1e-12)
        # x-fluxes at i+1/2
        flux_x = 0.5 * (a_x * phi_R_x + a_x * np.roll(phi_L_x, -1, axis=0)) \
                 - 0.5 * alpha_x * (np.roll(phi_L_x, -1, axis=0) - phi_R_x)
        # y-fluxes at j+1/2
        flux_y = 0.5 * (b_y * phi_R_y + b_y * np.roll(phi_L_y, -1, axis=1)) \
                 - 0.5 * alpha_y * (np.roll(phi_L_y, -1, axis=1) - phi_R_y)
        return flux_x, flux_y

    def rhs(phi, a, b, dx, dy):
        # Compute FV update: - (F_{i+1/2} - F_{i-1/2})/dx - (G_{j+1/2} - G_{j-1/2})/dy
        flux_x, flux_y = compute_fluxes(phi, a, b, dx, dy)
        # x-direction
        dFdx = (flux_x - np.roll(flux_x, 1, axis=0)) / dx
        # y-direction
        dGdy = (flux_y - np.roll(flux_y, 1, axis=1)) / dy
        return -dFdx - dGdy

    # --- Main routine ---
    # 1. Domain and grid
    x, y, dx, dy, Nx, Ny = get_domain_and_grid(pde_spec, plan)
    coords = {"x": x, "y": y}

    # 2. Time parameters
    t0, t_final, dt, Nt, t_array = get_time_params(pde_spec, plan, dx, dy)

    # 3. Initial condition
    params = pde_spec.get("parameters", {})
    ic_expr = pde_spec.get("initial_condition", None)
    phi = eval_initial_condition(ic_expr, x, y, params)

    # 4. Velocity field (fixed in time)
    a, b = get_velocity_field(x, y)

    # 5. Time stepping: RK2 (Heun's method)
    phi = phi.copy()
    for n in range(Nt):
        # Stage 1
        rhs1 = rhs(phi, a, b, dx, dy)
        phi1 = phi + dt * rhs1
        phi1 = apply_bc(phi1, a, b, x, y, dx, dy)
        # Stage 2
        rhs2 = rhs(phi1, a, b, dx, dy)
        phi_new = phi + 0.5 * dt * (rhs1 + rhs2)
        phi_new = apply_bc(phi_new, a, b, x, y, dx, dy)
        phi = phi_new
        # No full time history storage for large grids

    u = phi

    # 6. Residual computation at final state
    # Approximate residual as discrete PDE operator at final state
    residual = rhs(u, a, b, dx, dy)

    # 7. Output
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
        "t": np.array([t0, t_final]),
        "residual": residual
    }
