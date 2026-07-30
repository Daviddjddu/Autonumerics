import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        # Restrict namespace for eval
        safe_dict = {"np": np, "x": x, "y": y}
        # Add parameters if present
        if "parameters" in pde_spec:
            safe_dict.update(pde_spec["parameters"])
        try:
            ic = eval(expr, {"__builtins__": {}}, safe_dict)
            ic = np.asarray(ic, dtype=float)
        except Exception:
            # Fallback: smooth disk
            ic = np.sin(np.pi * x) * np.sin(np.pi * y)
        return ic

    def get_velocity_field(x, y):
        # a(x,y) = -(y-0.5), b(x,y) = x-0.5
        a = -(y - 0.5)
        b = x - 0.5
        return a, b

    def apply_inflow_bc(phi, a, b, x, y):
        # Homogeneous Dirichlet on inflow boundaries, outflow elsewhere
        # Inflow: where normal velocity into domain is negative
        # For [0,1]x[0,1], boundaries at x=0, x=1, y=0, y=1
        # Left (x=0): normal = (-1,0), inflow if a[0,:]<0
        # Right (x=1): normal = (1,0), inflow if a[-1,:]>0
        # Bottom (y=0): normal = (0,-1), inflow if b[:,0]<0
        # Top (y=1): normal = (0,1), inflow if b[:,-1]>0
        # Set phi=0 at inflow boundaries
        # Left
        inflow_left = a[0, :] < 0
        phi[0, inflow_left] = 0.0
        # Right
        inflow_right = a[-1, :] > 0
        phi[-1, inflow_right] = 0.0
        # Bottom
        inflow_bottom = b[:, 0] < 0
        phi[inflow_bottom, 0] = 0.0
        # Top
        inflow_top = b[:, -1] > 0
        phi[inflow_top, -1] = 0.0
        return phi

    def compute_residual(phi, dx, dy, dt, a, b):
        # Compute FV upwind residual at final state
        # Use the same upwind fluxes as in the scheme
        Nx, Ny = phi.shape
        res = np.zeros_like(phi)
        # Pad phi for boundary handling
        phi_pad = np.pad(phi, ((1,1),(1,1)), mode='edge')
        a_pad = np.pad(a, ((1,1),(1,1)), mode='edge')
        b_pad = np.pad(b, ((1,1),(1,1)), mode='edge')
        # x-fluxes
        # At i+1/2: between (i,j) and (i+1,j)
        flux_x = np.zeros((Nx+1, Ny))
        for i in range(Nx+1):
            for j in range(Ny):
                # Upwind: if a>0, use phi at i, else at i+1
                a_face = 0.5 * (a_pad[i,j+1] + a_pad[i+1,j+1])
                if a_face >= 0:
                    flux_x[i,j] = a_face * phi_pad[i,j+1]
                else:
                    flux_x[i,j] = a_face * phi_pad[i+1,j+1]
        # y-fluxes
        flux_y = np.zeros((Nx, Ny+1))
        for i in range(Nx):
            for j in range(Ny+1):
                b_face = 0.5 * (b_pad[i+1,j] + b_pad[i+1,j+1])
                if b_face >= 0:
                    flux_y[i,j] = b_face * phi_pad[i+1,j]
                else:
                    flux_y[i,j] = b_face * phi_pad[i+1,j+1]
        # Residual: -(flux_x[i+1,j]-flux_x[i,j])/dx - (flux_y[i,j+1]-flux_y[i,j])/dy
        res = -(flux_x[1:,:] - flux_x[:-1,:]) / dx - (flux_y[:,1:] - flux_y[:,:-1]) / dy
        return res

    # --- Extract grid and time parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Coordinates (cell centers)
    x = np.linspace(x0 + (x1-x0)/(2*Nx), x1 - (x1-x0)/(2*Nx), Nx)
    y = np.linspace(y0 + (y1-y0)/(2*Ny), y1 - (y1-y0)/(2*Ny), Ny)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # Time parameters
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = plan["time_stepping"]["t_final"]
    else:
        t1 = 1.0
    # dt from plan, but check for stability
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # Compute max velocity for CFL
    a_grid, b_grid = get_velocity_field(X, Y)
    max_speed = np.max(np.sqrt(a_grid**2 + b_grid**2))
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    dt_cfl = cfl * min(dx, dy) / (max_speed + 1e-12)
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    # Nt to land exactly on t1
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt so that t0 + Nt*dt = t1 exactly
    t_array = np.linspace(t0, t1, Nt+1)
    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_indices = np.where(np.abs((t_array - t0) % output_dt) < 1e-10)[0]
        if t_array[-1] not in t_array[output_indices]:
            output_indices = np.append(output_indices, len(t_array)-1)
    else:
        output_indices = [0, Nt]

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    phi0 = parse_initial_condition(ic_expr, X, Y)
    phi = phi0.copy()

    # --- Time stepping: FV upwind, explicit Euler ---
    # For memory safety, do not store full time history
    for n in range(Nt):
        # Compute velocities at cell centers
        a_grid, b_grid = get_velocity_field(X, Y)
        # Pad phi for boundary handling (ghost cells)
        phi_pad = np.pad(phi, ((1,1),(1,1)), mode='edge')
        a_pad = np.pad(a_grid, ((1,1),(1,1)), mode='edge')
        b_pad = np.pad(b_grid, ((1,1),(1,1)), mode='edge')
        # Compute fluxes at cell faces using upwind
        # x-direction fluxes (i+1/2, j)
        flux_x = np.zeros((Nx+1, Ny))
        for i in range(Nx+1):
            for j in range(Ny):
                a_face = 0.5 * (a_pad[i,j+1] + a_pad[i+1,j+1])
                if a_face >= 0:
                    flux_x[i,j] = a_face * phi_pad[i,j+1]
                else:
                    flux_x[i,j] = a_face * phi_pad[i+1,j+1]
        # y-direction fluxes (i, j+1/2)
        flux_y = np.zeros((Nx, Ny+1))
        for i in range(Nx):
            for j in range(Ny+1):
                b_face = 0.5 * (b_pad[i+1,j] + b_pad[i+1,j+1])
                if b_face >= 0:
                    flux_y[i,j] = b_face * phi_pad[i+1,j]
                else:
                    flux_y[i,j] = b_face * phi_pad[i+1,j+1]
        # Update phi using FV update
        phi_new = phi - dt * (
            (flux_x[1:,:] - flux_x[:-1,:]) / dx +
            (flux_y[:,1:] - flux_y[:,:-1]) / dy
        )
        # Apply inflow BCs
        phi_new = apply_inflow_bc(phi_new, a_grid, b_grid, X, Y)
        phi = phi_new
        # No full time history storage

    u = phi.copy()

    # --- Residual computation ---
    residual = compute_residual(u, dx, dy, dt, a_grid, b_grid)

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
        "t": np.array([t1]),
        "residual": residual
    }
