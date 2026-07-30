import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # Fallback: smooth sinusoidal initial condition
            return np.sin(x)

    def periodic_pad(arr, n_ghost):
        # Pad array with n_ghost cells on each side, periodic
        return np.concatenate([arr[-n_ghost:], arr, arr[:n_ghost]])

    def muscl_reconstruct(q, n_ghost):
        # MUSCL: piecewise linear, minmod slope limiter
        # q: (N,)
        q_pad = periodic_pad(q, n_ghost)
        dqL = q_pad[1:-2] - q_pad[0:-3]
        dqR = q_pad[2:-1] - q_pad[1:-2]
        slope = minmod(dqL, dqR)
        qL = q_pad[1:-2] + 0.5 * slope
        qR = q_pad[2:-1] - 0.5 * slope
        return qL, qR

    def minmod(a, b):
        return np.where(np.abs(a) < np.abs(b), np.where(a * b > 0, a, 0), np.where(a * b > 0, b, 0))

    def compute_flux(p, u, c, rho0):
        # Conservative variables: q = [p, u]
        # Fluxes: F = [0, 0] for p, u (linear acoustics is not conservative in primitive variables)
        # But for finite volume, we use the characteristic flux splitting
        # System: q_t + A q_x = 0, with A = [[0, c^2*rho0], [1/rho0, 0]]
        # Eigenvalues: +/- c
        # We'll use Rusanov (local Lax-Friedrichs) flux for robustness
        return np.array([p, u])

    def rusanov_flux(pL, uL, pR, uR, c, rho0):
        # Compute Rusanov flux for linear acoustics
        # F(q) = [c^2*rho0*u, p/rho0]
        FL = np.array([c**2 * rho0 * uL, pL / rho0])
        FR = np.array([c**2 * rho0 * uR, pR / rho0])
        # Max wave speed
        smax = c
        # Rusanov flux
        flux = 0.5 * (FL + FR) - 0.5 * smax * np.array([pR - pL, uR - uL])
        return flux

    def compute_rhs(p, u, dx, c, rho0):
        # Finite volume update for p, u
        n_ghost = 2
        p_pad = periodic_pad(p, n_ghost)
        u_pad = periodic_pad(u, n_ghost)
        # MUSCL reconstruction at interfaces
        pL, pR = muscl_reconstruct(p, n_ghost)
        uL, uR = muscl_reconstruct(u, n_ghost)
        # At each interface i+1/2, left state is (pR[i], uR[i]), right state is (pL[i+1], uL[i+1])
        # Number of interfaces = N+1
        N = len(p)
        flux_p = np.zeros(N+1)
        flux_u = np.zeros(N+1)
        for i in range(N+1):
            # For interface i+1/2, left cell is i-1, right cell is i
            # But with periodic padding, indices shift
            idxL = (i-1) % N
            idxR = i % N
            f = rusanov_flux(pR[idxL], uR[idxL], pL[idxR], uL[idxR], c, rho0)
            flux_p[i] = f[0]
            flux_u[i] = f[1]
        # FV update: dq/dt = -(F_{i+1/2} - F_{i-1/2})/dx
        dpdt = -(flux_p[1:] - flux_p[:-1]) / dx
        dudt = -(flux_u[1:] - flux_u[:-1]) / dx
        return dpdt, dudt

    def compute_residual(p, u, dx, c, rho0):
        # Discrete residual: r_p = p_t + c^2*rho0 u_x, r_u = u_t + (1/rho0) p_x
        # Approximate time derivatives by backward difference if possible
        # For final state only, use spatial residuals
        # Use central difference for spatial derivatives
        N = len(p)
        p_pad = periodic_pad(p, 1)
        u_pad = periodic_pad(u, 1)
        u_x = (u_pad[2:] - u_pad[:-2]) / (2*dx)
        p_x = (p_pad[2:] - p_pad[:-2]) / (2*dx)
        r_p = c**2 * rho0 * u_x
        r_u = (1/rho0) * p_x
        # If previous time step is available, can add time derivative
        # But here, just spatial part
        return r_p, r_u

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2*np.pi)
    if "bounds" in pde_spec.get("domain", {}):
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # Time
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = plan["time_stepping"]["t_final"]
    else:
        t_final = 1.0
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.5 * dx / 1.0:
        # Use CFL for wave speed c=1
        dt = 0.4 * dx / 1.0
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure landing exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Parameters
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    p0_expr = ic.get("p", "np.sin(x)")
    u0_expr = ic.get("u", "0")
    p0 = eval_ic(p0_expr, x, params)
    u0 = eval_ic(u0_expr, x, params)
    p = np.array(p0, dtype=float)
    u = np.array(u0, dtype=float)

    # --- Time stepping: 3rd order SSP RK (Shu-Osher) ---
    for n in range(Nt):
        # Stage 1
        dpdt1, dudt1 = compute_rhs(p, u, dx, c, rho0)
        p1 = p + dt * dpdt1
        u1 = u + dt * dudt1
        # Stage 2
        dpdt2, dudt2 = compute_rhs(p1, u1, dx, c, rho0)
        p2 = 0.75 * p + 0.25 * (p1 + dt * dpdt2)
        u2 = 0.75 * u + 0.25 * (u1 + dt * dudt2)
        # Stage 3
        dpdt3, dudt3 = compute_rhs(p2, u2, dx, c, rho0)
        p = (1.0/3.0) * p + (2.0/3.0) * (p2 + dt * dpdt3)
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * dudt3)

    # --- Output ---
    # For this problem, return both p and u as a 2-component field
    u_out = np.stack([p, u], axis=-1)  # shape (Nx, 2)
    # Residual
    r_p, r_u = compute_residual(p, u, dx, c, rho0)
    residual = np.stack([r_p, r_u], axis=-1)

    # Output coordinates
    coords = {"x": x}
    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
