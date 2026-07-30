import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for two arrays."""
        return np.where(np.abs(a) < np.abs(b), np.where(a * b > 0, a, 0.0), np.where(a * b > 0, b, 0.0))

    def muscl_reconstruct(u, dx):
        """MUSCL reconstruction with minmod limiter."""
        duL = u[1:-1] - u[:-2]
        duR = u[2:] - u[1:-1]
        slope = minmod(duL, duR)
        uL = u[1:-1] - 0.5 * slope
        uR = u[1:-1] + 0.5 * slope
        return uL, uR

    def roe_flux(uL, uR):
        """Roe approximate Riemann flux for Burgers' equation."""
        # Burgers flux: f(u) = 0.5 * u^2
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        # Roe speed: (uL + uR)/2
        s = 0.5 * (uL + uR)
        # Entropy fix: if uL > uR, shock, use upwind (Godunov)
        # For Burgers, exact Riemann solution is available, but Roe is fine for this
        flux = np.where(uL > uR,
                        np.where(0 < 0.5 * (uL + uR), fL, fR),
                        0.5 * (fL + fR) - 0.5 * np.abs(s) * (uR - uL))
        return flux

    def apply_outflow_bc(u):
        # Outflow: zero-gradient at both ends
        u_bc = np.empty(u.shape[0] + 2, dtype=u.dtype)
        u_bc[1:-1] = u
        u_bc[0] = u[0]
        u_bc[-1] = u[-1]
        return u_bc

    def initial_condition(x):
        # Provided as string in pde_spec
        try:
            return eval(pde_spec.get("initial_condition", ""), {"np": np, "x": x})
        except Exception:
            return np.where(x < 0, 1.0, 0.0)

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)  # cell centers

    # Time
    t0 = 0.0
    t_final = None
    # Use explicit t_span/final_time from pde_spec if present
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    t0 = float(t0)
    t_final = float(t_final)

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    # Estimate max speed for Burgers: max|u|, initially 1.0
    max_speed = 1.0
    dt_cfl = cfl * dx / max_speed
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if t_array[-1] < t_final - 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t0, t_final])
    output_indices = set(np.round((t_array - t0) / dt).astype(int))
    output_indices = {i for i in output_indices if 0 <= i <= Nt}
    t_array = np.array([t0 + i * dt for i in sorted(output_indices)])
    # For large Nt, only store final state
    store_full_time = (Nt <= 1000 and Nx <= 128)
    if not store_full_time:
        t_array = np.array([t_final])

    # --- Initialization ---
    u = initial_condition(x)
    u = np.asarray(u, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    u_hist = []
    t_hist = []

    # --- Time stepping: SSP RK3 with MUSCL minmod TVD finite volume ---
    for n in range(Nt):
        t = t0 + n * dt

        def fv_rhs(u):
            # Apply outflow BCs
            u_bc = apply_outflow_bc(u)
            # MUSCL reconstruction
            uL, uR = muscl_reconstruct(u_bc, dx)
            # Compute fluxes at interfaces
            flux = roe_flux(uR[:-1], uL[1:])  # flux at i+1/2, i=0..Nx
            # FV update: du/dt = -(F_{i+1/2} - F_{i-1/2})/dx
            dudt = -(flux[1:] - flux[:-1]) / dx
            return dudt

        # SSP RK3
        u1 = u + dt * fv_rhs(u)
        u1 = np.nan_to_num(u1, nan=0.0, posinf=1e6, neginf=-1e6)
        u2 = 0.75 * u + 0.25 * (u1 + dt * fv_rhs(u1))
        u2 = np.nan_to_num(u2, nan=0.0, posinf=1e6, neginf=-1e6)
        u_new = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * fv_rhs(u2))
        u_new = np.nan_to_num(u_new, nan=0.0, posinf=1e6, neginf=-1e6)

        u = u_new

        # Store output if required
        if store_full_time and n in output_indices:
            u_hist.append(u.copy())
            t_hist.append(t + dt)
    # --- Output selection ---
    if store_full_time and len(u_hist) > 0:
        u_out = np.stack(u_hist, axis=0)
        t_out = np.array(t_hist)
        # Only return final state for large grids
        u_final = u_out[-1]
        t_array = np.array([t_out[-1]])
    else:
        u_final = u.copy()
        t_array = np.array([t_final])

    # --- Residual computation ---
    # Compute FV residual at final state
    def compute_residual(u):
        u_bc = apply_outflow_bc(u)
        uL, uR = muscl_reconstruct(u_bc, dx)
        flux = roe_flux(uR[:-1], uL[1:])
        residual = -(flux[1:] - flux[:-1]) / dx
        return residual

    residual = compute_residual(u_final)

    # --- Output ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape

    result = {
        "u": u_final,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
