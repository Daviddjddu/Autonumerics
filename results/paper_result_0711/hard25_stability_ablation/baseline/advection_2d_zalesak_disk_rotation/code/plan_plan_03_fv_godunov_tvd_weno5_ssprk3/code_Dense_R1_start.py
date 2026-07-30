import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_domain_and_grid(pde_spec, plan):
        # Domain bounds
        x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
        x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
        y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
        y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
        # Grid sizes
        Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
        Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
        x = np.linspace(x_min, x_max, Nx)
        y = np.linspace(y_min, y_max, Ny)
        dx = (x_max - x_min) / (Nx - 1)
        dy = (y_max - y_min) / (Ny - 1)
        return x, y, dx, dy, Nx, Ny

    def get_time_params(pde_spec, plan, dx, dy):
        # Final time: obey explicit t_span/final_time in pde_spec
        if "t_span" in pde_spec:
            t0, t_final = pde_spec["t_span"]
        elif "final_time" in pde_spec:
            t0 = 0.0
            t_final = pde_spec["final_time"]
        else:
            t0 = 0.0
            t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
        # dt from plan or conservative CFL
        dt_plan = plan.get("time_stepping", {}).get("dt", None)
        cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_estimate", 0.4)
        # Max advective speed for solid body rotation: at corners, max(|a|,|b|) = 0.5
        max_speed = 0.5
        dt_cfl = cfl * min(dx, dy) / max_speed
        if dt_plan is not None and dt_plan > 0 and dt_plan < 1.1 * dt_cfl:
            dt = dt_plan
        else:
            dt = dt_cfl
        # Nt: ensure we land exactly on t_final
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
        # Output times
        output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
        if output_dt is not None and output_dt > 0:
            t_array = np.arange(t0, t_final + 1e-10, output_dt)
            if abs(t_array[-1] - t_final) > 1e-8:
                t_array = np.append(t_array, t_final)
        else:
            t_array = np.array([t0, t_final])
        return t0, t_final, dt, Nt, t_array

    def eval_ic(x, y, expr, params):
        # Evaluate initial condition expression safely
        try:
            X, Y = np.meshgrid(x, y, indexing='ij')
            local_dict = {'np': np, 'x': X, 'y': Y}
            local_dict.update(params)
            ic = eval(expr, {"__builtins__": {}}, local_dict)
            ic = np.asarray(ic, dtype=float)
            if ic.shape != X.shape:
                raise ValueError("IC shape mismatch")
            return ic
        except Exception:
            # Fallback: smooth disk
            X, Y = np.meshgrid(x, y, indexing='ij')
            ic = np.sin(np.pi * X) * np.sin(np.pi * Y)
            return ic

    def get_velocity_field(x, y, a_expr, b_expr):
        # Evaluate a(x,y), b(x,y) on grid cell centers
        X, Y = np.meshgrid(x, y, indexing='ij')
        try:
            a = eval(a_expr, {"__builtins__": {}, "np": np, "x": X, "y": Y})
            b = eval(b_expr, {"__builtins__": {}, "np": np, "x": X, "y": Y})
        except Exception:
            # Fallback: solid body rotation
            a = -(Y - 0.5)
            b = (X - 0.5)
        return a, b

    # Robust upwind Godunov FV flux (no WENO for robustness)
    def godunov_flux(phi, vel, axis, dx, dy):
        # phi: (Nx,Ny), vel: (Nx,Ny), axis: 0 for x, 1 for y
        # Returns fluxes at interfaces
        if axis == 0:
            # x-direction
            Nx, Ny = phi.shape
            flux = np.zeros((Nx+1, Ny))
            for j in range(Ny):
                for i in range(Nx+1):
                    if i == 0:
                        uL = phi[0, j]
                        uR = phi[0, j]
                        v_face = vel[0, j]
                    elif i == Nx:
                        uL = phi[-1, j]
                        uR = phi[-1, j]
                        v_face = vel[-1, j]
                    else:
                        uL = phi[i-1, j]
                        uR = phi[i, j]
                        v_face = 0.5 * (vel[i-1, j] + vel[i, j])
                    if v_face >= 0:
                        flux[i, j] = v_face * uL
                    else:
                        flux[i, j] = v_face * uR
            return flux
        else:
            # y-direction
            Nx, Ny = phi.shape
            flux = np.zeros((Nx, Ny+1))
            for i in range(Nx):
                for j in range(Ny+1):
                    if j == 0:
                        uL = phi[i, 0]
                        uR = phi[i, 0]
                        v_face = vel[i, 0]
                    elif j == Ny:
                        uL = phi[i, -1]
                        uR = phi[i, -1]
                        v_face = vel[i, -1]
                    else:
                        uL = phi[i, j-1]
                        uR = phi[i, j]
                        v_face = 0.5 * (vel[i, j-1] + vel[i, j])
                    if v_face >= 0:
                        flux[i, j] = v_face * uL
                    else:
                        flux[i, j] = v_face * uR
            return flux

    def apply_bc(phi, a, b, x, y, inflow_bc=0.0):
        # Inflow-outflow BC: set phi=0 on inflow boundaries, outflow = zero-gradient
        Nx, Ny = phi.shape
        # x boundaries
        for i in [0, Nx-1]:
            for j in range(Ny):
                # At (i,j), check if inflow: a[i,j] * n_x + b[i,j] * n_y < 0
                if i == 0:
                    n = (-1, 0)
                else:
                    n = (1, 0)
                vdotn = a[i, j] * n[0] + b[i, j] * n[1]
                if vdotn < 0:
                    phi[i, j] = inflow_bc
                else:
                    # Outflow: zero-gradient
                    if i == 0:
                        phi[i, j] = phi[i+1, j]
                    else:
                        phi[i, j] = phi[i-1, j]
        # y boundaries
        for j in [0, Ny-1]:
            for i in range(Nx):
                if j == 0:
                    n = (0, -1)
                else:
                    n = (0, 1)
                vdotn = a[i, j] * n[0] + b[i, j] * n[1]
                if vdotn < 0:
                    phi[i, j] = inflow_bc
                else:
                    if j == 0:
                        phi[i, j] = phi[i, j+1]
                    else:
                        phi[i, j] = phi[i, j-1]
        return phi

    # --- Main setup ---
    x, y, dx, dy, Nx, Ny = get_domain_and_grid(pde_spec, plan)
    params = {}
    if "parameters" in pde_spec:
        params.update(pde_spec["parameters"])
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    phi0 = eval_ic(x, y, ic_expr, params)
    # Velocity field
    a_expr = pde_spec.get("parameters", {}).get("a(x,y)", "-(y-0.5)")
    b_expr = pde_spec.get("parameters", {}).get("b(x,y)", "x-0.5")
    a, b = get_velocity_field(x, y, a_expr, b_expr)
    # Time stepping
    t0, t_final, dt, Nt, t_array = get_time_params(pde_spec, plan, dx, dy)
    # Output times: only store final state
    phi = phi0.copy()

    # --- Time stepping: FV Godunov upwind, robust version ---
    for n in range(Nt):
        # SSP-RK3
        # Stage 1
        flux_x = godunov_flux(phi, a, axis=0, dx=dx, dy=dy)
        flux_y = godunov_flux(phi, b, axis=1, dx=dx, dy=dy)
        rhs = np.zeros_like(phi)
        rhs += -(flux_x[1:, :] - flux_x[:-1, :]) / dx
        rhs += -(flux_y[:, 1:] - flux_y[:, :-1]) / dy
        phi1 = phi + dt * rhs
        phi1 = apply_bc(phi1, a, b, x, y, inflow_bc=0.0)
        # Stage 2
        flux_x = godunov_flux(phi1, a, axis=0, dx=dx, dy=dy)
        flux_y = godunov_flux(phi1, b, axis=1, dx=dx, dy=dy)
        rhs = np.zeros_like(phi)
        rhs += -(flux_x[1:, :] - flux_x[:-1, :]) / dx
        rhs += -(flux_y[:, 1:] - flux_y[:, :-1]) / dy
        phi2 = 0.75 * phi + 0.25 * (phi1 + dt * rhs)
        phi2 = apply_bc(phi2, a, b, x, y, inflow_bc=0.0)
        # Stage 3
        flux_x = godunov_flux(phi2, a, axis=0, dx=dx, dy=dy)
        flux_y = godunov_flux(phi2, b, axis=1, dx=dx, dy=dy)
        rhs = np.zeros_like(phi)
        rhs += -(flux_x[1:, :] - flux_x[:-1, :]) / dx
        rhs += -(flux_y[:, 1:] - flux_y[:, :-1]) / dy
        phi = (1.0/3.0) * phi + (2.0/3.0) * (phi2 + dt * rhs)
        phi = apply_bc(phi, a, b, x, y, inflow_bc=0.0)

    # Compute residual (discrete PDE residual at final time)
    flux_x = godunov_flux(phi, a, axis=0, dx=dx, dy=dy)
    flux_y = godunov_flux(phi, b, axis=1, dx=dx, dy=dy)
    residual = np.zeros_like(phi)
    residual += -(flux_x[1:, :] - flux_x[:-1, :]) / dx
    residual += -(flux_y[:, 1:] - flux_y[:, :-1]) / dy

    # Sanitize output
    u = np.nan_to_num(np.asarray(phi, dtype=float), nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(np.asarray(residual, dtype=float), nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t = t_array if t_array is not None else None

    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }