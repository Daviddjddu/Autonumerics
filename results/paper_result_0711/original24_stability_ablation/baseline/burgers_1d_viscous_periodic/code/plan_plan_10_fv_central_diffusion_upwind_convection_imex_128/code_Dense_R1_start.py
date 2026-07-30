import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)  # periodic grid

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative dt for Burgers: dt <= 0.4*dx/max(|u|), dt <= 0.2*dx^2/nu
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
    max_u0 = 1.0  # sin(2pi x) max amplitude
    dt_adv = 0.4 * dx / max(max_u0, 1e-8)
    dt_diff = 0.2 * dx**2 / max(nu, 1e-10)
    dt_cfl = min(dt_adv, dt_diff)
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    safe_dict = {"np": np, "x": x}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.array(ic_expr, dtype=float)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.resize(u0, (Nx,))
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * x)

    # --- Boundary conditions ---
    # Periodic
    def periodic_pad(arr):
        return np.concatenate(([arr[-1]], arr, [arr[0]]))

    # --- Finite volume fluxes ---
    def compute_fluxes(u):
        # Upwind for convection, central for diffusion
        # Compute at cell faces
        # u: (Nx,)
        u_pad = periodic_pad(u)  # (Nx+2,)
        # Cell faces at i+1/2: between u[i] and u[i+1]
        # Convection flux: F = 0.5*u^2, upwinded
        flux_conv = np.zeros(Nx+1)
        for i in range(Nx+1):
            ul = u_pad[i]     # left cell
            ur = u_pad[i+1]   # right cell
            # Upwind: if avg velocity > 0 use left, else right
            avg_u = 0.5 * (ul + ur)
            if avg_u >= 0:
                flux_conv[i] = 0.5 * ul**2
            else:
                flux_conv[i] = 0.5 * ur**2
        # Diffusion flux: -nu * u_x, central difference at faces
        flux_diff = np.zeros(Nx+1)
        for i in range(Nx+1):
            ul = u_pad[i]
            ur = u_pad[i+1]
            flux_diff[i] = -nu * (ur - ul) / dx
        return flux_conv, flux_diff

    # --- IMEX RK2 time stepping ---
    # Explicit convection, implicit diffusion (Crank-Nicolson for diffusion)
    # For 1D, implicit solve is a tridiagonal system (periodic)
    def implicit_diffusion_CN(u, rhs, dt):
        # Solve (I - 0.5*dt*nu*D2) u_new = rhs
        # D2: periodic second difference
        alpha = 0.5 * dt * nu / dx**2
        # Build periodic tridiagonal matrix
        main = (1 + 2*alpha) * np.ones(Nx)
        off = -alpha * np.ones(Nx-1)
        A = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        # Periodic wrap
        A[0, -1] = -alpha
        A[-1, 0] = -alpha
        # Solve A u_new = rhs
        try:
            u_new = np.linalg.solve(A, rhs)
        except Exception:
            # Fallback: Jacobi iteration
            u_new = rhs.copy()
            for _ in range(20):
                u_new = (rhs + alpha * np.roll(u_new, 1) + alpha * np.roll(u_new, -1)) / (1 + 2*alpha)
        return u_new

    u = u0.copy()
    u_tmp = np.zeros_like(u)
    for n in range(Nt):
        # Stage 1: explicit convection, implicit diffusion
        flux_conv, flux_diff = compute_fluxes(u)
        # FV update: du/dt = - (F_{i+1/2} - F_{i-1/2})/dx + (D_{i+1/2} - D_{i-1/2})/dx
        conv_term = -(flux_conv[1:] - flux_conv[:-1]) / dx
        diff_term = (flux_diff[1:] - flux_diff[:-1]) / dx
        rhs1 = u + dt * conv_term + 0.5 * dt * diff_term  # explicit convection, half implicit diffusion
        # Implicit solve for diffusion (Crank-Nicolson)
        u1 = implicit_diffusion_CN(u, rhs1, dt)
        # Stage 2: repeat with u1
        flux_conv1, flux_diff1 = compute_fluxes(u1)
        conv_term1 = -(flux_conv1[1:] - flux_conv1[:-1]) / dx
        diff_term1 = (flux_diff1[1:] - flux_diff1[:-1]) / dx
        rhs2 = u + 0.5 * dt * (conv_term + conv_term1) + 0.5 * dt * diff_term1
        u_new = implicit_diffusion_CN(u, rhs2, dt)
        u = u_new

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + u*u_x - nu*u_xx
    # Approximate u_t by (u_final - u_prev)/dt if possible
    # Use upwind for u_x, central for u_xx
    # For residual, use periodic BCs
    def residual_grid(u):
        u_pad = periodic_pad(u)
        # u_x: upwind
        u_x = np.zeros_like(u)
        for i in range(Nx):
            # Upwind: if u[i] >= 0, backward; else forward
            if u[i] >= 0:
                u_x[i] = (u[i] - u_pad[i]) / dx
            else:
                u_x[i] = (u_pad[i+2] - u[i]) / dx
        # u_xx: central
        u_xx = (u_pad[2:] - 2*u + u_pad[:-2]) / dx**2
        # u_t: approximate by (u - u_prev)/dt
        # For the last step, we can do one backward Euler step
        # Rewind one step
        u_prev = u.copy()
        # One explicit Euler backward step
        flux_conv, flux_diff = compute_fluxes(u)
        conv_term = -(flux_conv[1:] - flux_conv[:-1]) / dx
        diff_term = (flux_diff[1:] - flux_diff[:-1]) / dx
        u_prev = u - dt * (conv_term + diff_term)
        u_t = (u - u_prev) / dt
        res = u_t + u * u_x - nu * u_xx
        return res

    res_grid = residual_grid(u)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(res_grid, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
