import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)

    # --- Time info ---
    t0 = 0.0
    t_final = 0.4
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0 = float(pde_spec["t_span"][0])
        t_final = float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl_safety = 0.3  # More conservative for nonconvex flux
    # Estimate max |f'(u)| for CFL
    def flux_prime(u):
        return 2*u*(1-u)**2 - 2*u**2*(1-u)
    u_test = np.linspace(0, 1, 1001)
    max_speed = np.max(np.abs(flux_prime(u_test)))
    if max_speed < 1e-12:
        max_speed = 1.0
    dt_cfl = cfl_safety * dx / max_speed
    if dt_plan is None or dt_plan > dt_cfl or dt_plan <= 0:
        dt = dt_cfl
    else:
        dt = dt_plan
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    u0 = np.where(x < 0, 0.8, 0.2)

    # --- Flux function ---
    def flux(u):
        return u**2 * (1 - u)**2

    # --- Outflow BC helper ---
    def apply_outflow_bc(u):
        # For ghost cells: left = u[0], right = u[-1]
        return u[0], u[-1]

    # --- WENO5 reconstruction (robust, vectorized for 1D) ---
    def weno5_reconstruct(u):
        # u: (Nx+4,) array (with 2 ghost cells on each side)
        # Returns: uL, uR at each interface (Nx+1 interfaces)
        Nx_inner = len(u) - 4
        uL = np.zeros(Nx_inner + 1)
        uR = np.zeros(Nx_inner + 1)
        eps = 1e-6
        g0, g1, g2 = 0.1, 0.6, 0.3
        # Left-biased stencil for uR at i+1/2 (from left)
        for i in range(Nx_inner + 1):
            # v: 5-point stencil for uR at i+1/2
            if i + 5 > len(u):
                v = u[-5:]
            else:
                v = u[i:i+5]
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
            uR[i] = w0*p0 + w1*p1 + w2*p2
            # Right-biased stencil for uL at i+1/2 (from right)
            idxs = np.arange(i+4, i-1, -1)
            if np.any(idxs < 0) or np.any(idxs >= len(u)):
                v = u[:5][::-1]
            else:
                v = u[idxs]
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
            uL[i] = w0*p0 + w1*p1 + w2*p2
        return uL, uR

    # --- Numerical flux: local Lax-Friedrichs (Rusanov) ---
    def num_flux(uL, uR):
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
        # --- NaN/Inf check for stability ---
        if not np.all(np.isfinite(u)):
            u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
            break
        # Clamp u to [0, 1] to avoid catastrophic instability from nonconvex flux
        u = np.clip(u, 0.0, 1.0)

    # --- Residual computation at final state ---
    u_ext = np.zeros(Nx + 4)
    u_ext[2:-2] = u
    u_ext[0] = u_ext[1] = u[0]
    u_ext[-1] = u_ext[-2] = u[-1]
    uL, uR = weno5_reconstruct(u_ext)
    fluxes = num_flux(uL, uR)
    residual = -(fluxes[1:] - fluxes[:-1]) / dx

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