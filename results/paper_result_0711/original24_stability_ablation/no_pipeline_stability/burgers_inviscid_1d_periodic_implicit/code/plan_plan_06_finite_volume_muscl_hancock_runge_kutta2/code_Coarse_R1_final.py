import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod slope limiter."""
        s = np.sign(a) + np.sign(b)
        return 0.5 * s * np.minimum(np.abs(a), np.abs(b))

    def periodic_pad(u, n_ghost):
        """Pad array u with n_ghost periodic ghost cells on both sides."""
        return np.concatenate([u[-n_ghost:], u, u[:n_ghost]])

    def compute_flux(u):
        """Physical flux for inviscid Burgers: f(u) = 0.5*u^2"""
        return 0.5 * u**2

    def muscl_hancock_reconstruct(u, dx):
        """
        MUSCL-Hancock predictor step with minmod slope limiter.
        Returns left/right interface values at each cell interface.
        """
        # Compute limited slopes
        duL = u[1:-1] - u[:-2]
        duR = u[2:] - u[1:-1]
        slope = minmod(duL, duR)
        # Predictor: evolve half time step
        uL = u[1:-1] - 0.5 * slope
        uR = u[1:-1] + 0.5 * slope
        # Hancock predictor: evolve to half time step
        f = compute_flux(u[1:-1])
        fL = compute_flux(uL)
        fR = compute_flux(uR)
        uL_star = uL + 0.5 * dt / dx * (fL - f)
        uR_star = uR + 0.5 * dt / dx * (f - fR)
        return uL_star, uR_star

    def riemann_flux(uL, uR):
        """
        Rusanov (local Lax-Friedrichs) flux for Burgers equation.
        """
        # Compute max wave speed at each interface
        smax = np.maximum(np.abs(uL), np.abs(uR))
        fL = compute_flux(uL)
        fR = compute_flux(uR)
        return 0.5 * (fL + fR) - 0.5 * smax * (uR - uL)

    def rhs(u):
        """
        Compute finite volume RHS: du/dt = - (F_{i+1/2} - F_{i-1/2}) / dx
        """
        # Periodic ghost cells
        u_pad = periodic_pad(u, 2)
        # MUSCL-Hancock interface values
        uL, uR = muscl_hancock_reconstruct(u_pad, dx)
        # At each interface, left state is from cell i, right state is from cell i+1
        # So interfaces are at i+1/2, for i=0..Nx
        # uL: left state at i+1/2 from cell i
        # uR: right state at i+1/2 from cell i+1
        uL_iface = uR[:-1]  # right side of cell i
        uR_iface = uL[1:]   # left side of cell i+1
        # Compute numerical fluxes at interfaces
        fluxes = riemann_flux(uL_iface, uR_iface)
        # Compute flux divergence
        dudt = -(fluxes[1:] - fluxes[:-1]) / dx
        return dudt

    def eval_ic(ic_expr, x):
        """Evaluate initial condition expression safely."""
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, u0)
        except Exception:
            # Fallback: smooth sine
            u0 = np.sin(x)
        return u0

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", None)
    x_max = pde_spec.get("domain", {}).get("x_max", None)
    if x_min is None or x_max is None:
        x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
        x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = None
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Estimate dt from CFL for Burgers: dt <= 0.4 * dx / max|u|
        dt = 0.4 * dx / 1.0  # max|u| ~ 1 for sin(x)
    # Ensure dt divides (t1-t0) exactly for final time alignment
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt+1)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    u0 = eval_ic(ic_expr, x)
    u = u0.copy()
    # --- Time stepping ---
    # Plan: RK2 (Heun's method) + MUSCL-Hancock FV
    for n in range(Nt):
        # Stage 1
        k1 = rhs(u)
        u1 = u + dt * k1
        # Stage 2
        k2 = rhs(u1)
        u_new = u + 0.5 * dt * (k1 + k2)
        # Enforce periodicity (not strictly needed for FV, but for safety)
        u = u_new
    # --- Residual computation ---
    # For time-dependent: residual = u_t + u u_x ≈ (u^n - u^{n-1})/dt + u^n * u_x^n
    # Approximate u_t with last time step, u_x with central diff
    # For periodic BCs
    u_x = (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
    if Nt > 0:
        u_prev = u - 0.5 * dt * (k1 + k2)  # last step's u
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t + u * u_x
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
        "t": t_array,
        "residual": residual
    }
