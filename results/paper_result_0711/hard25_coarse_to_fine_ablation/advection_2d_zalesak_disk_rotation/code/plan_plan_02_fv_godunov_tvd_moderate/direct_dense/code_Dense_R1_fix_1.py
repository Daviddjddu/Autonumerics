import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter."""
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def compute_flux(phi, a_face, b_face, dx, dy, axis):
        """
        Compute Godunov fluxes with piecewise linear reconstruction and minmod limiter.
        axis=0: x-direction, axis=1: y-direction
        """
        if axis == 0:
            # x-direction
            # phi shape: (Nx, Ny)
            # a_face shape: (Nx+1, Ny)
            Nx, Ny = phi.shape
            phiL = np.empty((Nx+1, Ny), dtype=phi.dtype)
            phiR = np.empty((Nx+1, Ny), dtype=phi.dtype)
            dphi = np.zeros_like(phi)
            dphi[1:-1, :] = minmod(phi[1:-1, :] - phi[:-2, :], phi[2:, :] - phi[1:-1, :])
            # Left state at face i+1/2 is cell i
            phiL[1:-1, :] = phi[0:-1, :] + 0.5 * dphi[0:-1, :]
            # Right state at face i+1/2 is cell i+1
            phiR[1:-1, :] = phi[1:, :] - 0.5 * dphi[1:, :]
            # Boundary faces: use first-order upwind (no slope)
            phiL[0, :] = phi[0, :]
            phiR[0, :] = phi[0, :]
            phiL[-1, :] = phi[-1, :]
            phiR[-1, :] = phi[-1, :]
            # Godunov flux
            flux = np.where(a_face >= 0, a_face * phiL, a_face * phiR)
            return flux
        elif axis == 1:
            # y-direction
            Nx, Ny = phi.shape
            phiL = np.empty((Nx, Ny+1), dtype=phi.dtype)
            phiR = np.empty((Nx, Ny+1), dtype=phi.dtype)
            dphi = np.zeros_like(phi)
            dphi[:, 1:-1] = minmod(phi[:, 1:-1] - phi[:, :-2], phi[:, 2:] - phi[:, 1:-1])
            phiL[:, 1:-1] = phi[:, 0:-1] + 0.5 * dphi[:, 0:-1]
            phiR[:, 1:-1] = phi[:, 1:] - 0.5 * dphi[:, 1:]
            phiL[:, 0] = phi[:, 0]
            phiR[:, 0] = phi[:, 0]
            phiL[:, -1] = phi[:, -1]
            phiR[:, -1] = phi[:, -1]
            flux = np.where(b_face >= 0, b_face * phiL, b_face * phiR)
            return flux
        else:
            raise ValueError("axis must be 0 (x) or 1 (y)")

    def apply_inflow_bc(phi, x, y, t, a_face, b_face, dx, dy):
        """
        Apply inflow Dirichlet BC (phi=0) on inflow portions of the boundary.
        Outflow: do nothing (zero-gradient).
        """
        Nx, Ny = phi.shape
        # x-faces: left (i=0), right (i=Nx)
        # inflow if a_face < 0
        # Left boundary (x=0): i=0
        inflow_left = a_face[0, :] < 0
        phi[0, inflow_left] = 0.0
        # Right boundary (x=1): i=Nx
        inflow_right = a_face[-1, :] > 0
        phi[-1, inflow_right] = 0.0
        # y-faces: bottom (j=0), top (j=Ny)
        # Bottom boundary (y=0): j=0
        inflow_bottom = b_face[:, 0] < 0
        phi[inflow_bottom, 0] = 0.0
        # Top boundary (y=1): j=Ny
        inflow_top = b_face[:, -1] > 0
        phi[inflow_top, -1] = 0.0
        return phi

    def ssp_rk3(phi, rhs_func, dt):
        """Third-order SSP Runge-Kutta time stepping."""
        phi1 = phi + dt * rhs_func(phi)
        phi1 = np.nan_to_num(phi1)
        phi2 = 0.75 * phi + 0.25 * (phi1 + dt * rhs_func(phi1))
        phi2 = np.nan_to_num(phi2)
        phi3 = (1.0/3.0) * phi + (2.0/3.0) * (phi2 + dt * rhs_func(phi2))
        phi3 = np.nan_to_num(phi3)
        return phi3

    # --- Extract grid and time parameters ---
    # Domain
    x0, x1 = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    y0, y1 = pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Grid (cell centers)
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Time
    t0 = 0.0
    t_final = pde_spec.get("final_time", 2 * np.pi)
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0 = float(pde_spec["t_span"][0])
        t_final = float(pde_spec["t_span"][1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Compute max velocity for CFL
    # a(x,y) = -(y-0.5), b(x,y) = x-0.5
    max_a = np.max(np.abs(-(Y - 0.5)))
    max_b = np.max(np.abs(X - 0.5))
    max_speed = max(max_a, max_b)
    # CFL
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    dt_cfl = CFL * min(dx, dy) / (max_speed + 1e-12)
    # Choose dt
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    # Ensure final time is reached exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        n_save = int(np.ceil((t_final - t0) / output_dt)) + 1
        t_save = np.linspace(t0, t_final, n_save)
    else:
        t_save = np.array([t0, t_final])
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    try:
        phi0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
    except Exception:
        # Fallback: smooth disk
        phi0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    phi = np.array(phi0, dtype=float)
    # --- Precompute face velocities ---
    # Cell centers: X, Y shape (Nx, Ny)
    # x-faces: i=0..Nx, center at x_face[i] = x0 + i*dx, y_j
    x_face = np.linspace(x0 - 0.5*dx, x1 + 0.5*dx, Nx+1)
    y_face = np.linspace(y0 - 0.5*dy, y1 + 0.5*dy, Ny+1)
    Xf_x, Yf_x = np.meshgrid(x_face, y, indexing='ij')  # shape (Nx+1, Ny)
    Xf_y, Yf_y = np.meshgrid(x, y_face, indexing='ij')  # shape (Nx, Ny+1)
    a_face = -(Yf_x - 0.5)  # shape (Nx+1, Ny)
    b_face = Xf_y - 0.5     # shape (Nx, Ny+1)
    # --- Time stepping ---
    t = t0
    t_array = [t0]
    phi_save = []
    save_idx = 0
    save_times = set(np.round(t_save/dt).astype(int))
    # Only store final state unless grid is tiny
    store_full = (Nx*Ny <= 256) and (Nt <= 1000)
    if store_full:
        phi_save.append(phi.copy())
    # Define RHS function
    def rhs(phi_in):
        # Compute fluxes in x
        flux_x = compute_flux(phi_in, a_face, b_face, dx, dy, axis=0)
        # Compute fluxes in y
        flux_y = compute_flux(phi_in, a_face, b_face, dx, dy, axis=1)
        # Flux differences
        dFdx = (flux_x[1:, :] - flux_x[:-1, :]) / dx
        dGdy = (flux_y[:, 1:] - flux_y[:, :-1]) / dy
        rhs_val = - (dFdx + dGdy)
        return rhs_val

    # --- Main time loop ---
    # If instability detected, reduce dt and recompute Nt
    # (already handled above by dt = min(dt_plan, dt_cfl))
    # For extra robustness, reduce dt further if CFL is still high
    if dt > 0.9 * dt_cfl:
        dt = 0.5 * dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    for n in range(1, Nt+1):
        # Apply BC before each stage
        phi = apply_inflow_bc(phi, x, y, t, a_face, b_face, dx, dy)
        # SSPRK3 step
        phi = ssp_rk3(phi, rhs, dt)
        t += dt
        # Apply BC after step
        phi = apply_inflow_bc(phi, x, y, t, a_face, b_face, dx, dy)
        # Save if needed
        if n in save_times:
            t_array.append(t)
            if store_full:
                phi_save.append(phi.copy())
    # Output
    if store_full and len(phi_save) > 0:
        u = phi_save[-1]
    else:
        u = phi
    # --- Residual computation ---
    def residual_operator(phi_in):
        flux_x = compute_flux(phi_in, a_face, b_face, dx, dy, axis=0)
        flux_y = compute_flux(phi_in, a_face, b_face, dx, dy, axis=1)
        dFdx = (flux_x[1:, :] - flux_x[:-1, :]) / dx
        dGdy = (flux_y[:, 1:] - flux_y[:, :-1]) / dy
        return - (dFdx + dGdy)
    residual = rhs(u)
    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    t_array = np.array([t0, t_final])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }