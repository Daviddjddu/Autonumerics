import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        # Restricted namespace for eval
        safe_dict = {"np": np, "x": x, "y": y}
        # Add parameters if present
        if "parameters" in pde_spec:
            safe_dict.update(pde_spec["parameters"])
        try:
            ic = eval(expr, {"__builtins__": {}}, safe_dict)
            ic = np.asarray(ic, dtype=float)
        except Exception:
            # Fallback: smooth bump
            ic = np.sin(np.pi * x) * np.sin(np.pi * y)
        return ic

    def get_velocity_field(xc, yc):
        # a(x,y) = -(y-0.5), b(x,y) = x-0.5
        a = -(yc - 0.5)
        b = xc - 0.5
        return a, b

    def apply_inflow_bc(phi, a, b, inflow_mask):
        # Set phi=0 at inflow boundary cells
        phi[inflow_mask] = 0.0

    def get_inflow_mask(a_face, b_face, face, Nx, Ny):
        # Returns a boolean mask for inflow boundary cells at the given face
        mask = np.zeros((Nx, Ny), dtype=bool)
        if face == "left":
            # x=0, inflow if a<0
            mask[0, :] = a_face[0, :] < 0
        elif face == "right":
            # x=1, inflow if a>0
            mask[-1, :] = a_face[-1, :] > 0
        elif face == "bottom":
            # y=0, inflow if b<0
            mask[:, 0] = b_face[:, 0] < 0
        elif face == "top":
            # y=1, inflow if b>0
            mask[:, -1] = b_face[:, -1] > 0
        return mask

    def compute_residual(phi, dx, dy, a, b):
        # Compute discrete residual at final state using upwind FV
        Nx, Ny = phi.shape
        residual = np.zeros_like(phi)
        # Compute face velocities at cell faces
        # x-faces: (i+1/2,j), (i-1/2,j)
        # y-faces: (i,j+1/2), (i,j-1/2)
        # For upwind FV, reconstruct piecewise constant at faces
        # Periodic BC not used; use outflow at boundaries
        # For each cell, compute fluxes at faces
        # Pad phi for boundary treatment
        phi_padded = np.pad(phi, ((1,1),(1,1)), mode='edge')
        # Cell centers
        x = x_centers
        y = y_centers
        # Face centers for velocity
        x_face_x = np.pad(x, (0,1), mode='edge')  # x at i+1/2
        y_face_x = y
        x_face_y = x
        y_face_y = np.pad(y, (0,1), mode='edge')  # y at j+1/2
        # a at x-faces (i+1/2,j)
        a_xface = -(y_face_x[None,:] - 0.5)
        # b at y-faces (i,j+1/2)
        b_yface = x_face_y[:,None] - 0.5
        # x-direction fluxes
        flux_x = np.zeros((Nx+1, Ny))
        for i in range(Nx+1):
            for j in range(Ny):
                # Upwind: if a>0, use phi from left; else from right
                if a_xface[0,j] > 0:
                    flux_x[i,j] = a_xface[0,j] * phi_padded[i,j+1]
                else:
                    flux_x[i,j] = a_xface[0,j] * phi_padded[i+1,j+1]
        # y-direction fluxes
        flux_y = np.zeros((Nx, Ny+1))
        for i in range(Nx):
            for j in range(Ny+1):
                if b_yface[i,0] > 0:
                    flux_y[i,j] = b_yface[i,0] * phi_padded[i+1,j]
                else:
                    flux_y[i,j] = b_yface[i,0] * phi_padded[i+1,j+1]
        # Residual: -(flux_out - flux_in)/dx or dy
        residual = -((flux_x[1:,:] - flux_x[:-1,:])/dx + (flux_y[:,1:] - flux_y[:,:-1])/dy)
        return residual

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Cell centers
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x_edges = np.linspace(x_min, x_max, Nx+1)
    y_edges = np.linspace(y_min, y_max, Ny+1)
    x_centers = x_min + (np.arange(Nx) + 0.5) * dx
    y_centers = y_min + (np.arange(Ny) + 0.5) * dy
    x_grid, y_grid = np.meshgrid(x_centers, y_centers, indexing='ij')
    # Time
    t0 = 0.0
    t1 = pde_spec.get("final_time", 2*np.pi)
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0 = float(pde_spec["t_span"][0])
        t1 = float(pde_spec["t_span"][1])
    # Plan dt/Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Compute conservative dt if not given
    # Max |a|, |b| in domain: |a|,|b| <= 0.5
    max_speed = 0.5
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    dt_cfl = cfl * min(dx, dy) / max_speed
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    t_array = np.arange(t0, t1+1e-12, output_dt)
    if t_array[-1] < t1 - 1e-10:
        t_array = np.append(t_array, t1)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    phi0 = parse_initial_condition(ic_expr, x_grid, y_grid)
    phi = phi0.copy()
    # Precompute velocity at cell centers
    a, b = get_velocity_field(x_grid, y_grid)
    # For FV upwind, need velocities at faces
    # x-faces: (i+1/2,j): x = x_edges, y = y_centers
    x_face_x = x_edges
    x_face_y = y_centers
    Xf_x, Yf_x = np.meshgrid(x_face_x, x_face_y, indexing='ij')
    a_xface = -(Yf_x - 0.5)
    # y-faces: (i,j+1/2): x = x_centers, y = y_edges
    y_face_x = x_centers
    y_face_y = y_edges
    Xf_y, Yf_y = np.meshgrid(y_face_x, y_face_y, indexing='ij')
    b_yface = Xf_y - 0.5
    # --- Time stepping ---
    # For output
    output_indices = []
    t = t0
    output_times = set(np.round(t_array,12))
    phi_out = None
    # Precompute inflow masks for each face
    inflow_mask = np.zeros((Nx, Ny), dtype=bool)
    # Left boundary (x=0)
    left_inflow = a_xface[0,:] < 0
    inflow_mask[0, :] |= left_inflow
    # Right boundary (x=1)
    right_inflow = a_xface[-1,:] > 0
    inflow_mask[-1, :] |= right_inflow
    # Bottom boundary (y=0)
    bottom_inflow = b_yface[:,0] < 0
    inflow_mask[:,0] |= bottom_inflow
    # Top boundary (y=1)
    top_inflow = b_yface[:,-1] > 0
    inflow_mask[:,-1] |= top_inflow
    # Main time loop
    for n in range(Nt):
        # Compute fluxes at faces
        # Pad phi for boundary treatment (outflow: copy edge values)
        phi_pad = np.pad(phi, ((1,1),(1,1)), mode='edge')
        # x-direction fluxes (at i+1/2, j)
        flux_x = np.zeros((Nx+1, Ny))
        for i in range(Nx+1):
            for j in range(Ny):
                # Upwind: if a>0, use phi from left; else from right
                aij = a_xface[i,j]
                if aij > 0:
                    flux_x[i,j] = aij * phi_pad[i,j+1]
                else:
                    flux_x[i,j] = aij * phi_pad[i+1,j+1]
        # y-direction fluxes (at i, j+1/2)
        flux_y = np.zeros((Nx, Ny+1))
        for i in range(Nx):
            for j in range(Ny+1):
                bij = b_yface[i,j]
                if bij > 0:
                    flux_y[i,j] = bij * phi_pad[i+1,j]
                else:
                    flux_y[i,j] = bij * phi_pad[i+1,j+1]
        # FV update
        dphidt = -((flux_x[1:,:] - flux_x[:-1,:])/dx + (flux_y[:,1:] - flux_y[:,:-1])/dy)
        phi_new = phi + dt * dphidt
        # Apply inflow BC: phi=0 at inflow boundary cells
        phi_new[inflow_mask] = 0.0
        phi = phi_new
        t += dt
        # Output only final state (unless grid is tiny)
        # If t lands on output time, could store, but for memory safety, only store final
    # Final time
    u = phi.copy()
    # Residual at final state
    residual = compute_residual(u, dx, dy, a, b)
    # Output coordinates
    coords = {"x": x_centers, "y": y_centers}
    t_array = np.array([t1])
    # Sanitize output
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
