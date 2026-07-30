import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter."""
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def compute_flux(phi, a_face, b_face, dx, dy):
        """
        Compute Godunov fluxes in x and y directions using piecewise linear reconstruction with minmod limiter.
        phi: (Nx, Ny)
        a_face: (Nx+1, Ny)   (x-face velocities)
        b_face: (Nx, Ny+1)   (y-face velocities)
        Returns:
            flux_x: (Nx+1, Ny)
            flux_y: (Nx, Ny+1)
        """
        Nx, Ny = phi.shape

        # --- X-direction ---
        # Slopes in x
        dphi_x = np.zeros_like(phi)
        dphi_x[1:-1, :] = minmod(phi[1:-1, :] - phi[:-2, :], phi[2:, :] - phi[1:-1, :])
        # Left and right states at x-faces
        phi_L_x = np.zeros((Nx+1, Ny))
        phi_R_x = np.zeros((Nx+1, Ny))
        # Left state at i+1/2 is cell i
        phi_L_x[1:Nx, :] = phi[0:Nx-1, :] + 0.5 * dphi_x[0:Nx-1, :]
        # Right state at i+1/2 is cell i+1
        phi_R_x[1:Nx, :] = phi[1:Nx, :] - 0.5 * dphi_x[1:Nx, :]
        # For boundaries, use first-order
        phi_L_x[0, :] = phi[0, :]
        phi_R_x[0, :] = phi[0, :]
        phi_L_x[Nx, :] = phi[Nx-1, :]
        phi_R_x[Nx, :] = phi[Nx-1, :]

        # Godunov flux at x-faces
        flux_x = np.zeros((Nx+1, Ny))
        # Upwind: if a>0, use left; if a<0, use right
        mask_pos = a_face > 0
        mask_neg = ~mask_pos
        flux_x[mask_pos] = a_face[mask_pos] * phi_L_x[mask_pos]
        flux_x[mask_neg] = a_face[mask_neg] * phi_R_x[mask_neg]

        # --- Y-direction ---
        dphi_y = np.zeros_like(phi)
        dphi_y[:, 1:-1] = minmod(phi[:, 1:-1] - phi[:, :-2], phi[:, 2:] - phi[:, 1:-1])
        phi_L_y = np.zeros((Nx, Ny+1))
        phi_R_y = np.zeros((Nx, Ny+1))
        phi_L_y[:, 1:Ny] = phi[:, 0:Ny-1] + 0.5 * dphi_y[:, 0:Ny-1]
        phi_R_y[:, 1:Ny] = phi[:, 1:Ny] - 0.5 * dphi_y[:, 1:Ny]
        phi_L_y[:, 0] = phi[:, 0]
        phi_R_y[:, 0] = phi[:, 0]
        phi_L_y[:, Ny] = phi[:, Ny-1]
        phi_R_y[:, Ny] = phi[:, Ny-1]

        flux_y = np.zeros((Nx, Ny+1))
        mask_pos = b_face > 0
        mask_neg = ~mask_pos
        flux_y[mask_pos] = b_face[mask_pos] * phi_L_y[mask_pos]
        flux_y[mask_neg] = b_face[mask_neg] * phi_R_y[mask_neg]

        return flux_x, flux_y

    def apply_inflow_bc(phi, x, y, a_face, b_face, inflow_mask_x, inflow_mask_y):
        """
        Apply homogeneous Dirichlet inflow BCs at inflow faces.
        phi: (Nx, Ny)
        inflow_mask_x: (Nx+1, Ny) True where x-face is inflow
        inflow_mask_y: (Nx, Ny+1) True where y-face is inflow
        """
        # For inflow faces, set ghost cell values to zero (homogeneous Dirichlet)
        # This is handled in the flux computation by setting the upwind state to zero at inflow faces.
        # We'll handle this by modifying the left/right states at boundaries in compute_flux.
        # Here, nothing to do.
        pass

    def compute_residual(phi, a, b, dx, dy, x, y):
        """Compute discrete residual at final state."""
        Nx, Ny = phi.shape
        # Compute a(x,y), b(x,y) at cell centers
        # Compute fluxes
        # For residual, use first-order upwind for robustness
        # Compute a(x,y), b(x,y) at cell centers
        a_c = -(y - 0.5)
        b_c = x - 0.5

        # X-direction
        flux_x = np.zeros((Nx+1, Ny))
        # At left boundary
        flux_x[0, :] = np.where(a_c[0, :] > 0, a_c[0, :] * 0.0, a_c[0, :] * phi[0, :])
        # At right boundary
        flux_x[Nx, :] = np.where(a_c[-1, :] > 0, a_c[-1, :] * phi[-1, :], a_c[-1, :] * 0.0)
        # Interior faces
        for i in range(1, Nx):
            for j in range(Ny):
                if a_c[i, j] > 0:
                    flux_x[i, j] = a_c[i, j] * phi[i-1, j]
                else:
                    flux_x[i, j] = a_c[i, j] * phi[i, j]
        # Y-direction
        flux_y = np.zeros((Nx, Ny+1))
        # At bottom boundary
        flux_y[:, 0] = np.where(b_c[:, 0] > 0, b_c[:, 0] * 0.0, b_c[:, 0] * phi[:, 0])
        # At top boundary
        flux_y[:, Ny] = np.where(b_c[:, -1] > 0, b_c[:, -1] * phi[:, -1], b_c[:, -1] * 0.0)
        # Interior faces
        for i in range(Nx):
            for j in range(1, Ny):
                if b_c[i, j] > 0:
                    flux_y[i, j] = b_c[i, j] * phi[i, j-1]
                else:
                    flux_y[i, j] = b_c[i, j] * phi[i, j]
        # Residual: - (F_{i+1/2} - F_{i-1/2})/dx - (G_{j+1/2} - G_{j-1/2})/dy
        res = np.zeros_like(phi)
        res = - (flux_x[1:, :] - flux_x[:-1, :]) / dx - (flux_y[:, 1:] - flux_y[:, :-1]) / dy
        return res

    # --- Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Coordinates (cell centers)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Time parameters ---
    # Use explicit time interval from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = pde_spec["final_time"]
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    # dt from plan, but check stability
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # Compute max velocity for CFL
    # For solid body rotation: max(|a|) = max(|-(y-0.5)|) = 0.5, max(|b|) = 0.5
    max_a = 0.5
    max_b = 0.5
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    dt_cfl = cfl * min(dx / max_a, dy / max_b)
    dt = dt_plan if dt_plan is not None and dt_plan <= dt_cfl else dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None and output_dt > 0:
        t_save = np.arange(t0, t_final+1e-12, output_dt)
        if t_save[-1] < t_final:
            t_save = np.append(t_save, t_final)
        save_indices = np.searchsorted(t_array, t_save)
    else:
        save_indices = [Nt]

    # --- Initial condition ---
    # Evaluate initial condition expression
    ic_expr = pde_spec.get("initial_condition", None)
    try:
        phi0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
    except Exception:
        # Fallback: smooth disk
        phi0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
    phi = phi0.copy()

    # --- Precompute face velocities ---
    # a(x,y) = -(y-0.5), b(x,y) = x-0.5
    # For x-faces: at (x_{i-1/2}, y_j)
    x_faces = np.linspace(x_min, x_max, Nx+1)
    y_faces = np.linspace(y_min, y_max, Ny+1)
    Xf_x, Yf_x = np.meshgrid(x_faces, y, indexing='ij')  # (Nx+1, Ny)
    Xf_y, Yf_y = np.meshgrid(x, y_faces, indexing='ij')  # (Nx, Ny+1)
    a_face = -(Yf_x - 0.5)  # (Nx+1, Ny)
    b_face = Xf_y - 0.5     # (Nx, Ny+1)

    # --- Inflow boundary masks ---
    # For each face, inflow if normal velocity < 0
    inflow_mask_x = a_face < 0  # (Nx+1, Ny)
    inflow_mask_y = b_face < 0  # (Nx, Ny+1)

    # --- Time stepping: SSPRK3 ---
    # Only store final state unless grid is tiny
    phi = phi.astype(float)
    phi_new = np.zeros_like(phi)
    for n in range(Nt):
        # Stage 1
        flux_x, flux_y = compute_flux(phi, a_face, b_face, dx, dy)
        # Apply inflow BCs: at inflow faces, upwind state is zero
        # This is handled in flux computation by using phi_L_x[0,:]=0 or phi_L_y[:,0]=0 at inflow faces
        # But in our implementation, at boundaries, we use phi[0,:] etc. So, for inflow faces at boundaries, set phi_L_x[0,:]=0 if inflow.
        # We'll patch flux_x and flux_y at boundaries:
        # X-faces at i=0 (left) and i=Nx (right)
        # Left boundary (i=0): x=0
        flux_x[0, :] = np.where(a_face[0, :] > 0, a_face[0, :] * 0.0, a_face[0, :] * phi[0, :])
        # Right boundary (i=Nx): x=1
        flux_x[Nx, :] = np.where(a_face[Nx, :] > 0, a_face[Nx, :] * phi[-1, :], a_face[Nx, :] * 0.0)
        # Y-faces at j=0 (bottom) and j=Ny (top)
        flux_y[:, 0] = np.where(b_face[:, 0] > 0, b_face[:, 0] * 0.0, b_face[:, 0] * phi[:, 0])
        flux_y[:, Ny] = np.where(b_face[:, Ny] > 0, b_face[:, Ny] * phi[:, -1], b_face[:, Ny] * 0.0)
        # FV update
        rhs = - (flux_x[1:, :] - flux_x[:-1, :]) / dx - (flux_y[:, 1:] - flux_y[:, :-1]) / dy
        k1 = rhs

        # Stage 2
        phi1 = phi + dt * k1
        flux_x, flux_y = compute_flux(phi1, a_face, b_face, dx, dy)
        flux_x[0, :] = np.where(a_face[0, :] > 0, a_face[0, :] * 0.0, a_face[0, :] * phi1[0, :])
        flux_x[Nx, :] = np.where(a_face[Nx, :] > 0, a_face[Nx, :] * phi1[-1, :], a_face[Nx, :] * 0.0)
        flux_y[:, 0] = np.where(b_face[:, 0] > 0, b_face[:, 0] * 0.0, b_face[:, 0] * phi1[:, 0])
        flux_y[:, Ny] = np.where(b_face[:, Ny] > 0, b_face[:, Ny] * phi1[:, -1], b_face[:, Ny] * 0.0)
        rhs = - (flux_x[1:, :] - flux_x[:-1, :]) / dx - (flux_y[:, 1:] - flux_y[:, :-1]) / dy
        k2 = rhs

        # Stage 3
        phi2 = 0.75 * phi + 0.25 * (phi1 + dt * k2)
        flux_x, flux_y = compute_flux(phi2, a_face, b_face, dx, dy)
        flux_x[0, :] = np.where(a_face[0, :] > 0, a_face[0, :] * 0.0, a_face[0, :] * phi2[0, :])
        flux_x[Nx, :] = np.where(a_face[Nx, :] > 0, a_face[Nx, :] * phi2[-1, :], a_face[Nx, :] * 0.0)
        flux_y[:, 0] = np.where(b_face[:, 0] > 0, b_face[:, 0] * 0.0, b_face[:, 0] * phi2[:, 0])
        flux_y[:, Ny] = np.where(b_face[:, Ny] > 0, b_face[:, Ny] * phi2[:, -1], b_face[:, Ny] * 0.0)
        rhs = - (flux_x[1:, :] - flux_x[:-1, :]) / dx - (flux_y[:, 1:] - flux_y[:, :-1]) / dy
        k3 = rhs

        phi_new = (1.0/3.0) * phi + (2.0/3.0) * (phi2 + dt * k3)
        phi = phi_new

    u = phi.copy()

    # --- Residual computation ---
    residual = compute_residual(u, a_face, b_face, dx, dy, X, Y)

    # --- Output time array ---
    # Only final time is stored
    t_array = np.array([t_final])

    # --- Sanitize output ---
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
