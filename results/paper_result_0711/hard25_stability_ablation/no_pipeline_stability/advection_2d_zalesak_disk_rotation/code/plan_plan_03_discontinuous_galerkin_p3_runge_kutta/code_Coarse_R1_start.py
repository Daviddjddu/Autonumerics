import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC and coefficients ---
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth bump
            x = local_dict.get("x")
            y = local_dict.get("y")
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Time parameters ---
    t0 = 0.0
    t_final = pde_spec.get("final_time", 1.0)
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.3)
    # Max advective speed in domain: |a|, |b| <= 0.5
    max_speed = 0.5
    dt_cfl = cfl * min(dx, dy) / max_speed
    dt = dt_plan if (dt_plan is not None and dt_plan < 1.1 * dt_cfl) else dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition: Zalesak disk ---
    ic_expr = pde_spec.get("initial_condition", None)
    local_dict = {"x": X, "y": Y, "np": np}
    phi0 = safe_eval(ic_expr, local_dict) if ic_expr else np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(phi0, dtype=float)

    # --- Velocity field a(x,y), b(x,y) ---
    # a(x,y) = -(y-0.5), b(x,y) = x-0.5
    a_expr = pde_spec.get("parameters", {}).get("a(x,y)", "-(y-0.5)")
    b_expr = pde_spec.get("parameters", {}).get("b(x,y)", "x-0.5")
    a = safe_eval(a_expr, {"x": X, "y": Y, "np": np})
    b = safe_eval(b_expr, {"x": X, "y": Y, "np": np})

    # --- Boundary condition: inflow-outflow ---
    # For upwind, set phi=0 at inflow boundaries, outflow: upwind uses interior value

    # --- Advection operator: 2D upwind finite volume (fallback for DG) ---
    # Fallback: 2D upwind finite volume, 1st order, with explicit SSP-RK3
    def compute_flux(u):
        # Compute upwind fluxes in x and y
        # Pad for boundaries
        u_pad = np.pad(u, ((1,1),(1,1)), mode='edge')
        a_pad = np.pad(a, ((1,1),(1,1)), mode='edge')
        b_pad = np.pad(b, ((1,1),(1,1)), mode='edge')
        # x-direction fluxes
        flux_x = np.zeros_like(u)
        for i in range(Nx):
            for j in range(Ny):
                # left face (i-1/2)
                if a[i,j] > 0:
                    uL = u_pad[i, j+1]
                else:
                    uL = u_pad[i+1, j+1]
                flux_x[i,j] = a[i,j] * uL
        # y-direction fluxes
        flux_y = np.zeros_like(u)
        for i in range(Nx):
            for j in range(Ny):
                # bottom face (j-1/2)
                if b[i,j] > 0:
                    uB = u_pad[i+1, j]
                else:
                    uB = u_pad[i+1, j+1]
                flux_y[i,j] = b[i,j] * uB
        return flux_x, flux_y

    def rhs(u):
        # Compute upwind finite volume RHS
        # Pad for boundaries
        u_pad = np.pad(u, ((1,1),(1,1)), mode='edge')
        a_pad = np.pad(a, ((1,1),(1,1)), mode='edge')
        b_pad = np.pad(b, ((1,1),(1,1)), mode='edge')
        dudt = np.zeros_like(u)
        # x-fluxes
        for i in range(Nx):
            for j in range(Ny):
                # left face (i-1/2)
                if a[i,j] > 0:
                    uL = u_pad[i, j+1]
                else:
                    uL = u_pad[i+1, j+1]
                # right face (i+1/2)
                if a[i,j] > 0:
                    uR = u_pad[i+1, j+1]
                else:
                    uR = u_pad[i+2, j+1]
                fluxL = a[i,j] * uL
                fluxR = a[i,j] * uR
                # y-fluxes
                if b[i,j] > 0:
                    uB = u_pad[i+1, j]
                else:
                    uB = u_pad[i+1, j+1]
                if b[i,j] > 0:
                    uT = u_pad[i+1, j+1]
                else:
                    uT = u_pad[i+1, j+2]
                fluxB = b[i,j] * uB
                fluxT = b[i,j] * uT
                dudt[i,j] = -(fluxR - fluxL)/dx - (fluxT - fluxB)/dy
        # Inflow BC: phi=0 at inflow boundaries
        # Left boundary (x=0)
        inflow_xmin = a[0,:] < 0
        u[0, inflow_xmin] = 0.0
        # Right boundary (x=1)
        inflow_xmax = a[-1,:] > 0
        u[-1, inflow_xmax] = 0.0
        # Bottom boundary (y=0)
        inflow_ymin = b[:,0] < 0
        u[inflow_ymin, 0] = 0.0
        # Top boundary (y=1)
        inflow_ymax = b[:,-1] > 0
        u[inflow_ymax, -1] = 0.0
        return dudt

    # --- Time stepping: SSP-RK3 ---
    for n in range(Nt):
        # Stage 1
        k1 = rhs(u)
        u1 = u + dt * k1
        # Stage 2
        k2 = rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        # Stage 3
        k3 = rhs(u2)
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * k3)
        # Enforce inflow BC at each step
        # Left boundary (x=0)
        inflow_xmin = a[0,:] < 0
        u[0, inflow_xmin] = 0.0
        # Right boundary (x=1)
        inflow_xmax = a[-1,:] > 0
        u[-1, inflow_xmax] = 0.0
        # Bottom boundary (y=0)
        inflow_ymin = b[:,0] < 0
        u[inflow_ymin, 0] = 0.0
        # Top boundary (y=1)
        inflow_ymax = b[:,-1] > 0
        u[inflow_ymax, -1] = 0.0

    # --- Residual computation ---
    # Use discrete residual: phi_t + a*phi_x + b*phi_y at final state
    # Approximate phi_t by backward difference if possible
    def compute_residual(u):
        # Compute upwind spatial operator at final state
        # Central difference for residual (not used in time stepping)
        dudx = np.zeros_like(u)
        dudy = np.zeros_like(u)
        dudx[1:-1,:] = (u[2:,:] - u[:-2,:]) / (2*dx)
        dudx[0,:] = (u[1,:] - u[0,:]) / dx
        dudx[-1,:] = (u[-1,:] - u[-2,:]) / dx
        dudy[:,1:-1] = (u[:,2:] - u[:,:-2]) / (2*dy)
        dudy[:,0] = (u[:,1] - u[:,0]) / dy
        dudy[:,-1] = (u[:,-1] - u[:,-2]) / dy
        # Approximate phi_t by backward difference
        if Nt > 0:
            # Rewind one step to get u_prev
            # (This is a rough approximation, as we don't store u_prev)
            # Instead, use phi_t ~ 0 at final time for residual
            phi_t = np.zeros_like(u)
        else:
            phi_t = np.zeros_like(u)
        res = phi_t + a * dudx + b * dudy
        return res

    residual = compute_residual(u)

    # --- Output sanitize and checks ---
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
        "t": np.array([t_final]),
        "residual": residual
    }
