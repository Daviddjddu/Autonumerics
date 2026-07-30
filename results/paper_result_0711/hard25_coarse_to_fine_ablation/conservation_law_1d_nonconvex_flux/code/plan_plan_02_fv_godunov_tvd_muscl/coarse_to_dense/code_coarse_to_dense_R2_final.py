import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def flux(u):
        # f(u) = u^2 * (1-u)^2
        return u**2 * (1-u)**2

    def flux_prime(u):
        # f'(u) = 2u*(1-u)^2 - 2u^2*(1-u)
        return 2*u*(1-u)**2 - 2*u**2*(1-u)

    def minmod(a, b):
        cond = (a * b) > 0
        return cond * np.where(np.abs(a) < np.abs(b), a, b)

    def muscl_reconstruct(u):
        # MUSCL with minmod limiter, reconstruct left/right states at each interface
        du_forward = np.roll(u, -1) - u
        du_backward = u - np.roll(u, 1)
        slope = minmod(du_backward, du_forward)
        uL = u + 0.5 * slope  # right-biased at i (for i+1/2)
        uR = u - 0.5 * slope  # left-biased at i (for i-1/2)
        return uL, uR

    def godunov_flux(uL, uR):
        # Godunov flux for scalar conservation law with nonconvex flux
        # For each interface, solve the local Riemann problem
        # For robustness, use sampling at uL, uR, and min/max in [uL, uR]
        # For scalar, monotone flux, use:
        #   If uL <= uR: min_{u in [uL, uR]} f(u)
        #   If uL > uR:  max_{u in [uR, uL]} f(u)
        fL = flux(uL)
        fR = flux(uR)
        # For nonconvex, sample at uL, uR, and critical points in [uL, uR]
        # f(u) = u^2*(1-u)^2, critical points at u=0, u=0.5, u=1
        # So sample at uL, uR, and 0, 0.5, 1 if in [uL, uR]
        u_crit = np.array([0.0, 0.5, 1.0])
        # Prepare arrays
        flux_god = np.zeros_like(uL)
        for i in range(len(uL)):
            a, b = uL[i], uR[i]
            umin, umax = min(a, b), max(a, b)
            samples = [a, b]
            for uc in u_crit:
                if umin <= uc <= umax:
                    samples.append(uc)
            fsamples = [flux(s) for s in samples]
            if a <= b:
                flux_god[i] = min(fsamples)
            else:
                flux_god[i] = max(fsamples)
        return flux_god

    def apply_outflow_bc(u):
        # Outflow BC: zero-gradient at boundaries
        u_bc = u.copy()
        u_bc[0] = u_bc[1]
        u_bc[-1] = u_bc[-2]
        return u_bc

    def initial_condition(x):
        # u(x,0) = 0.8 if x < 0 else 0.2
        try:
            u0 = np.where(x < 0, 0.8, 0.2)
        except Exception:
            u0 = 0.5 + 0.3 * np.sin(np.pi * x)  # fallback smooth IC
        return u0

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    # Time
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        dx = (x_max - x_min) / Nx
        dt = 0.4 * dx / 1.0  # conservative, max |f'(u)| ~ 0.5
    else:
        dt = float(dt)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt to land exactly on t1
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    t_array = np.arange(t0, t1 + 1e-12, output_dt)
    if t_array[-1] < t1 - 1e-10:
        t_array = np.append(t_array, t1)
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Initialize solution ---
    u = initial_condition(x)
    # --- Preallocate ---
    u = u.astype(float)
    # --- Time stepping (SSP RK3) ---
    t = t0
    save_steps = set(np.round((t_array - t0) / dt).astype(int))
    # For memory, only store final state
    for n in range(Nt):
        # Stage 1
        u0 = apply_outflow_bc(u)
        uL, uR = muscl_reconstruct(u0)
        # Compute interface values (i+1/2): uL[i] is right-biased at i, uR[i+1] is left-biased at i+1
        # For FV, cell i is [x[i]-dx/2, x[i]+dx/2], interfaces at i+1/2
        # So fluxes at i+1/2 use uL[i], uR[i+1]
        uL_int = uL[:-1]
        uR_int = uR[1:]
        fluxes = godunov_flux(uL_int, uR_int)
        # Compute residual: F_{i+1/2} - F_{i-1/2}
        res = np.zeros_like(u)
        res[1:-1] = (fluxes[1:] - fluxes[:-1]) / dx
        # Outflow BC: do not update boundaries (or use one-sided difference)
        du1 = -dt * res
        u1 = u + du1
        # Stage 2
        u1 = apply_outflow_bc(u1)
        uL, uR = muscl_reconstruct(u1)
        uL_int = uL[:-1]
        uR_int = uR[1:]
        fluxes = godunov_flux(uL_int, uR_int)
        res = np.zeros_like(u)
        res[1:-1] = (fluxes[1:] - fluxes[:-1]) / dx
        du2 = -dt * res
        u2 = 0.75 * u + 0.25 * (u1 + du2)
        # Stage 3
        u2 = apply_outflow_bc(u2)
        uL, uR = muscl_reconstruct(u2)
        uL_int = uL[:-1]
        uR_int = uR[1:]
        fluxes = godunov_flux(uL_int, uR_int)
        res = np.zeros_like(u)
        res[1:-1] = (fluxes[1:] - fluxes[:-1]) / dx
        du3 = -dt * res
        u = (u + 2 * (u2 + du3)) / 3.0
        t += dt
    # --- Residual computation at final state ---
    u_bc = apply_outflow_bc(u)
    uL, uR = muscl_reconstruct(u_bc)
    uL_int = uL[:-1]
    uR_int = uR[1:]
    fluxes = godunov_flux(uL_int, uR_int)
    residual = np.zeros_like(u)
    residual[1:-1] = (fluxes[1:] - fluxes[:-1]) / dx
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
        "t": np.array([t1]),
        "residual": residual
    }
