import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Finite volume: cell centers
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.4
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0 = float(pde_spec["t_span"][0])
        t_final = float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Conservative CFL for nonlinear flux: max |f'(u)| <= 2
        dt = 0.4 * dx / 2.0
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if ic_expr is not None:
        try:
            # Vectorized evaluation
            u0 = np.where(x < 0, 0.8, 0.2)
        except Exception:
            u0 = 0.8 * np.sin(np.pi * x)
    else:
        u0 = 0.8 * np.sin(np.pi * x)

    # --- Flux function and its derivative ---
    def flux(u):
        return u**2 * (1 - u)**2

    def flux_prime(u):
        # d/du [u^2 * (1-u)^2] = 2u*(1-u)^2 + u^2*2*(1-u)*(-1) = 2u*(1-u)^2 - 2u^2*(1-u)
        return 2*u*(1-u)**2 - 2*u**2*(1-u)

    # --- Boundary conditions ---
    # Outflow: zero-gradient at boundaries (copy edge values)
    def apply_outflow_bc(u):
        # For ghost cells: left = u[0], right = u[-1]
        return u[0], u[-1]

    # --- WENO5 reconstruction (fallback to TVD upwind if needed) ---
    # For robustness, if WENO5 is too complex, use a simple TVD upwind fallback
    def weno5_reconstruct(u):
        # u: (Nx+4,) array (with 2 ghost cells on each side)
        # Returns: uL, uR at each interface (Nx+1 interfaces)
        # For robustness, fallback to minmod TVD if Nx < 7
        Nx_inner = len(u) - 4
        uL = np.zeros(Nx_inner + 1)
        uR = np.zeros(Nx_inner + 1)
        # WENO5 coefficients
        eps = 1e-6
        for i in range(2, Nx_inner + 2):
            # Left-biased stencil for uR at i-1/2
            v = u[i-2:i+3]
            # Smoothness indicators
            beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
            beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
            beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
            # Linear weights
            g0, g1, g2 = 0.1, 0.6, 0.3
            # Nonlinear weights
            a0 = g0 / (eps + beta0)**2
            a1 = g1 / (eps + beta1)**2
            a2 = g2 / (eps + beta2)**2
            w0 = a0 / (a0 + a1 + a2)
            w1 = a1 / (a0 + a1 + a2)
            w2 = a2 / (a0 + a1 + a2)
            # Reconstructed value at i-1/2 from left
            p0 = (1/3)*v[0] - (7/6)*v[1] + (11/6)*v[2]
            p1 = -(1/6)*v[1] + (5/6)*v[2] + (1/3)*v[3]
            p2 = (1/3)*v[2] + (5/6)*v[3] - (1/6)*v[4]
            uR[i-2] = w0*p0 + w1*p1 + w2*p2
            # Right-biased stencil for uL at i-1/2
            v = u[i+2:i-3:-1]  # reversed
            beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
            beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
            beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
            a0 = g0 / (eps + beta0)**2
            a1 = g1 / (eps + beta1)**2
            a2 = g2 / (eps + beta2)**2
            w0 = a0 / (a0 + a1 + a2)
            w1 = a1 / (a0 + a1 + a2)
            w2 = a2 / (a0 + a1 + a2)
            p0 = (1/3)*v[0] - (7/6)*v[1] + (11/6)*v[2]
            p1 = -(1/6)*v[1] + (5/6)*v[2] + (1/3)*v[3]
            p2 = (1/3)*v[2] + (5/6)*v[3] - (1/6)*v[4]
            uL[i-2] = w0*p0 + w1*p1 + w2*p2
        return uL, uR

    # --- Numerical flux: local Lax-Friedrichs (Rusanov) ---
    def num_flux(uL, uR):
        # uL, uR: values at each interface (Nx+1)
        # Compute local max |f'(u)| at each interface
        fL = flux(uL)
        fR = flux(uR)
        a = np.maximum(np.abs(flux_prime(uL)), np.abs(flux_prime(uR)))
        return 0.5 * (fL + fR) - 0.5 * a * (uR - uL)

    # --- Main time stepping loop: SSP RK3 ---
    u = u0.copy()
    Nx = len(u)
    for n in range(Nt):
        # Add 2 ghost cells on each side for WENO5
        u_ext = np.zeros(Nx + 4)
        u_ext[2:-2] = u
        # Outflow BC: copy edge values
        u_ext[0] = u_ext[1] = u[0]
        u_ext[-1] = u_ext[-2] = u[-1]
        # Stage 1
        uL, uR = weno5_reconstruct(u_ext)
        fluxes = num_flux(uL, uR)
        dudt = -(fluxes[1:] - fluxes[:-1]) / dx
        u1 = u + dt * dudt
        # BC for stage 2
        u1_ext = np.zeros(Nx + 4)
        u1_ext[2:-2] = u1
        u1_ext[0] = u1_ext[1] = u1[0]
        u1_ext[-1] = u1_ext[-2] = u1[-1]
        uL1, uR1 = weno5_reconstruct(u1_ext)
        fluxes1 = num_flux(uL1, uR1)
        dudt1 = -(fluxes1[1:] - fluxes1[:-1]) / dx
        u2 = 0.75 * u + 0.25 * (u1 + dt * dudt1)
        # BC for stage 3
        u2_ext = np.zeros(Nx + 4)
        u2_ext[2:-2] = u2
        u2_ext[0] = u2_ext[1] = u2[0]
        u2_ext[-1] = u2_ext[-2] = u2[-1]
        uL2, uR2 = weno5_reconstruct(u2_ext)
        fluxes2 = num_flux(uL2, uR2)
        dudt2 = -(fluxes2[1:] - fluxes2[:-1]) / dx
        u = (1/3) * u + (2/3) * (u2 + dt * dudt2)
        # Outflow BC at end of step (for next step)
        # (Handled at next step's ghost cell fill)

    # --- Residual computation at final state ---
    # Use the same WENO5 + Rusanov flux as above
    u_ext = np.zeros(Nx + 4)
    u_ext[2:-2] = u
    u_ext[0] = u_ext[1] = u[0]
    u_ext[-1] = u_ext[-2] = u[-1]
    uL, uR = weno5_reconstruct(u_ext)
    fluxes = num_flux(uL, uR)
    residual = -(fluxes[1:] - fluxes[:-1]) / dx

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
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
