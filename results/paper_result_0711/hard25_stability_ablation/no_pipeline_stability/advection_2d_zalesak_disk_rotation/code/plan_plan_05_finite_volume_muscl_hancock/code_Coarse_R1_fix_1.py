import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter."""
        result = np.zeros_like(a)
        mask = (a * b) > 0
        result[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return result

    def get_velocity_field(xc, yc):
        # a(x,y) = -(y-0.5), b(x,y) = x-0.5
        a = -(yc - 0.5)
        b = xc - 0.5
        return a, b

    def eval_ic(xc, yc):
        # Zalesak disk initial condition
        R = 0.15
        slot_width = 0.05
        slot_depth = 0.25
        slot_center = (0.5, 0.75)
        x = xc
        y = yc
        r = np.sqrt((x - slot_center[0]) ** 2 + (y - slot_center[1]) ** 2)
        in_disk = r <= R
        in_slot = (np.abs(x - slot_center[0]) <= slot_width / 2) & (y >= slot_center[1] - R) & (y <= slot_center[1] + R - slot_depth)
        phi = np.where(in_disk & ~in_slot, 1.0, 0.0)
        return phi

    def apply_bc(phi, a_face, b_face, x_faces, y_faces, t):
        # Inflow-outflow BC: set phi=0 at inflow faces, outflow = zero-gradient
        # phi: (Nx, Ny)
        # a_face, b_face: velocities at faces (for x or y faces)
        # x_faces, y_faces: face coordinates
        # t: current time
        Nx, Ny = phi.shape
        # x-faces: i=0 (left), i=Nx (right)
        # y-faces: j=0 (bottom), j=Ny (top)
        # Left boundary (i=0): x=0
        inflow_left = a_face[0, :] < 0
        phi[0, inflow_left] = 0.0
        # Right boundary (i=Nx-1): x=1
        inflow_right = a_face[-1, :] > 0
        phi[-1, inflow_right] = 0.0
        # Bottom boundary (j=0): y=0
        inflow_bottom = b_face[:, 0] < 0
        phi[inflow_bottom, 0] = 0.0
        # Top boundary (j=Ny-1): y=1
        inflow_top = b_face[:, -1] > 0
        phi[inflow_top, -1] = 0.0
        # Outflow: zero-gradient (copy from adjacent cell)
        # Left outflow
        outflow_left = ~inflow_left
        phi[0, outflow_left] = phi[1, outflow_left]
        # Right outflow
        outflow_right = ~inflow_right
        phi[-1, outflow_right] = phi[-2, outflow_right]
        # Bottom outflow
        outflow_bottom = ~inflow_bottom
        phi[outflow_bottom, 0] = phi[outflow_bottom, 1]
        # Top outflow
        outflow_top = ~inflow_top
        phi[outflow_top, -1] = phi[outflow_top, -2]
        return phi

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    # Time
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
    # dt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = dt_plan if dt_plan is not None else 0.002
    # Coordinates (cell centers and faces)
    x_faces = np.linspace(x_min, x_max, Nx + 1)
    y_faces = np.linspace(y_min, y_max, Ny + 1)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    xc = x_min + (np.arange(Nx) + 0.5) * dx
    yc = y_min + (np.arange(Ny) + 0.5) * dy
    x_grid, y_grid = np.meshgrid(xc, yc, indexing='ij')
    # For faces
    x_face_grid, y_face_grid = np.meshgrid(x_faces, yc, indexing='ij')  # x-faces
    x_face_grid_y, y_face_grid_y = np.meshgrid(xc, y_faces, indexing='ij')  # y-faces

    # --- Initial condition ---
    try:
        # Evaluate initial condition string if possible
        x = x_grid
        y = y_grid
        phi0 = eval(pde_spec["initial_condition"], {"np": np, "x": x, "y": y})
    except Exception:
        phi0 = eval_ic(x_grid, y_grid)

    phi = phi0.copy()

    # --- Precompute velocities at faces for BCs ---
    # x-faces: (Nx+1, Ny)
    a_xface, _ = get_velocity_field(x_face_grid, y_face_grid)
    # y-faces: (Nx, Ny+1)
    _, b_yface = get_velocity_field(x_face_grid_y, y_face_grid_y)

    # --- Time stepping ---
    # Compute conservative dt if needed
    # Max |a|, |b| over domain: for solid body rotation, max(|a|) = 0.5, max(|b|) = 0.5
    max_a = 0.5
    max_b = 0.5
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    dt_cfl = cfl * min(dx / max_a, dy / max_b)
    if dt > dt_cfl:
        dt = dt_cfl * 0.99  # Slightly under CFL
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- MUSCL-Hancock finite volume update ---
    # For memory safety, do not store full time history
    phi_prev = phi.copy()
    for n in range(Nt):
        t = t_array[n]
        # 1. Compute limited slopes in x and y
        # Pad phi for easy slope computation
        phi_pad = np.pad(phi, ((1, 1), (1, 1)), mode='edge')
        # Slopes in x
        dxm = phi_pad[1:Nx+1, 1:Ny+1] - phi_pad[0:Nx, 1:Ny+1]
        dxp = phi_pad[2:Nx+2, 1:Ny+1] - phi_pad[1:Nx+1, 1:Ny+1]
        slope_x = minmod(dxm, dxp)
        # Slopes in y
        dym = phi_pad[1:Nx+1, 1:Ny+1] - phi_pad[1:Nx+1, 0:Ny]
        dyp = phi_pad[1:Nx+1, 2:Ny+2] - phi_pad[1:Nx+1, 1:Ny+1]
        slope_y = minmod(dym, dyp)
        # 2. Reconstruct left/right and bottom/top states at faces
        # x-faces: between i-1 and i
        phi_L_x = phi - 0.5 * slope_x
        phi_R_x = phi + 0.5 * slope_x
        # y-faces: between j-1 and j
        phi_L_y = phi - 0.5 * slope_y
        phi_R_y = phi + 0.5 * slope_y
        # 3. Evolve to half time step (predictor)
        # Compute velocities at cell centers
        a_cc, b_cc = get_velocity_field(x_grid, y_grid)
        phi_L_x_half = phi_L_x - 0.5 * dt / dx * a_cc * (phi_R_x - phi_L_x) \
                                 - 0.5 * dt / dy * b_cc * (phi_R_y - phi_L_y)
        phi_R_x_half = phi_R_x - 0.5 * dt / dx * a_cc * (phi_R_x - phi_L_x) \
                                 - 0.5 * dt / dy * b_cc * (phi_R_y - phi_L_y)
        phi_L_y_half = phi_L_y - 0.5 * dt / dx * a_cc * (phi_R_x - phi_L_x) \
                                 - 0.5 * dt / dy * b_cc * (phi_R_y - phi_L_y)
        phi_R_y_half = phi_R_y - 0.5 * dt / dx * a_cc * (phi_R_x - phi_L_x) \
                                 - 0.5 * dt / dy * b_cc * (phi_R_y - phi_L_y)
        # 4. Compute fluxes at faces using upwind
        # x-direction fluxes at i+1/2, j
        # For each face, need left state from i, right state from i+1
        # Prepare arrays for faces
        # Pad half-step states for faces
        phi_L_x_half_pad = np.pad(phi_L_x_half, ((0,1),(0,0)), mode='edge')
        phi_R_x_half_pad = np.pad(phi_R_x_half, ((1,0),(0,0)), mode='edge')
        # Velocities at x-faces
        a_xface, _ = get_velocity_field(x_faces[:, None], yc[None, :])
        # Upwind flux
        flux_x = np.where(a_xface >= 0, a_xface * phi_L_x_half_pad, a_xface * phi_R_x_half_pad)
        # y-direction fluxes at i, j+1/2
        phi_L_y_half_pad = np.pad(phi_L_y_half, ((0,0),(0,1)), mode='edge')
        phi_R_y_half_pad = np.pad(phi_R_y_half, ((0,0),(1,0)), mode='edge')
        _, b_yface = get_velocity_field(xc[:, None], y_faces[None, :])
        flux_y = np.where(b_yface >= 0, b_yface * phi_L_y_half_pad, b_yface * phi_R_y_half_pad)
        # 5. Compute RK2 update
        # First stage (Euler)
        divF = (flux_x[1:Nx+1, :] - flux_x[0:Nx, :]) / dx + (flux_y[:,1:Ny+1] - flux_y[:,0:Ny]) / dy
        phi1 = phi - dt * divF
        # Apply BCs to phi1
        phi1 = apply_bc(phi1, a_xface, b_yface, x_faces, y_faces, t + dt)
        # Second stage
        # Recompute slopes and fluxes at phi1
        phi1_pad = np.pad(phi1, ((1, 1), (1, 1)), mode='edge')
        dxm1 = phi1_pad[1:Nx+1, 1:Ny+1] - phi1_pad[0:Nx, 1:Ny+1]
        dxp1 = phi1_pad[2:Nx+2, 1:Ny+1] - phi1_pad[1:Nx+1, 1:Ny+1]
        slope_x1 = minmod(dxm1, dxp1)
        dym1 = phi1_pad[1:Nx+1, 1:Ny+1] - phi1_pad[1:Nx+1, 0:Ny]
        dyp1 = phi1_pad[1:Nx+1, 2:Ny+2] - phi1_pad[1:Nx+1, 1:Ny+1]
        slope_y1 = minmod(dym1, dyp1)
        phi_L_x1 = phi1 - 0.5 * slope_x1
        phi_R_x1 = phi1 + 0.5 * slope_x1
        phi_L_y1 = phi1 - 0.5 * slope_y1
        phi_R_y1 = phi1 + 0.5 * slope_y1
        a_cc1, b_cc1 = get_velocity_field(x_grid, y_grid)
        phi_L_x1_half = phi_L_x1 - 0.5 * dt / dx * a_cc1 * (phi_R_x1 - phi_L_x1) \
                                   - 0.5 * dt / dy * b_cc1 * (phi_R_y1 - phi_L_y1)
        phi_R_x1_half = phi_R_x1 - 0.5 * dt / dx * a_cc1 * (phi_R_x1 - phi_L_x1) \
                                   - 0.5 * dt / dy * b_cc1 * (phi_R_y1 - phi_L_y1)
        phi_L_y1_half = phi_L_y1 - 0.5 * dt / dx * a_cc1 * (phi_R_x1 - phi_L_x1) \
                                   - 0.5 * dt / dy * b_cc1 * (phi_R_y1 - phi_L_y1)
        phi_R_y1_half = phi_R_y1 - 0.5 * dt / dx * a_cc1 * (phi_R_x1 - phi_L_x1) \
                                   - 0.5 * dt / dy * b_cc1 * (phi_R_y1 - phi_L_y1)
        phi_L_x1_half_pad = np.pad(phi_L_x1_half, ((0,1),(0,0)), mode='edge')
        phi_R_x1_half_pad = np.pad(phi_R_x1_half, ((1,0),(0,0)), mode='edge')
        a_xface1, _ = get_velocity_field(x_faces[:, None], yc[None, :])
        flux_x1 = np.where(a_xface1 >= 0, a_xface1 * phi_L_x1_half_pad, a_xface1 * phi_R_x1_half_pad)
        phi_L_y1_half_pad = np.pad(phi_L_y1_half, ((0,0),(0,1)), mode='edge')
        phi_R_y1_half_pad = np.pad(phi_R_y1_half, ((0,0),(1,0)), mode='edge')
        _, b_yface1 = get_velocity_field(xc[:, None], y_faces[None, :])
        flux_y1 = np.where(b_yface1 >= 0, b_yface1 * phi_L_y1_half_pad, b_yface1 * phi_R_y1_half_pad)
        divF1 = (flux_x1[1:Nx+1, :] - flux_x1[0:Nx, :]) / dx + (flux_y1[:,1:Ny+1] - flux_y1[:,0:Ny]) / dy
        phi2 = 0.5 * (phi + phi1 - dt * divF1)
        # Apply BCs to phi2
        phi2 = apply_bc(phi2, a_xface, b_yface, x_faces, y_faces, t + dt)
        phi_prev = phi.copy()
        phi = phi2

    u = np.nan_to_num(np.asarray(phi, dtype=float), nan=0.0, posinf=1e6, neginf=-1e6)

    # --- Residual computation ---
    # Compute discrete residual at final state: res = phi_t + a*phi_x + b*phi_y
    # Approximate phi_t by backward difference if possible, else set to zero
    # Compute spatial derivatives using upwind (as in fluxes)
    # Pad u for derivatives
    u_pad = np.pad(u, ((1,1),(1,1)), mode='edge')
    # Compute a(x,y), b(x,y) at cell centers
    a_cc, b_cc = get_velocity_field(x_grid, y_grid)
    # Upwind phi_x
    phi_x = np.zeros_like(u)
    phi_y = np.zeros_like(u)
    # x-direction
    mask_x_pos = a_cc >= 0
    mask_x_neg = a_cc < 0
    phi_x[mask_x_pos] = (u[mask_x_pos] - u_pad[0:Nx,1:Ny+1][mask_x_pos]) / dx
    phi_x[mask_x_neg] = (u_pad[2:Nx+2,1:Ny+1][mask_x_neg] - u[mask_x_neg]) / dx
    # y-direction
    mask_y_pos = b_cc >= 0
    mask_y_neg = b_cc < 0
    phi_y[mask_y_pos] = (u[mask_y_pos] - u_pad[1:Nx+1,0:Ny][mask_y_pos]) / dy
    phi_y[mask_y_neg] = (u_pad[1:Nx+1,2:Ny+2][mask_y_neg] - u[mask_y_neg]) / dy
    # Approximate phi_t by backward difference if possible
    if Nt > 0:
        phi_t = (u - phi_prev) / dt
    else:
        phi_t = np.zeros_like(u)
    residual = phi_t + a_cc *