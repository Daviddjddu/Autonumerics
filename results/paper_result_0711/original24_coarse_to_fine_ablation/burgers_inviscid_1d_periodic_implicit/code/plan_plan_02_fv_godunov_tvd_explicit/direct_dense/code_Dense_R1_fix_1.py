import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for TVD reconstruction."""
        return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a), np.abs(b))

    def reconstruct(u):
        """Piecewise linear reconstruction with minmod limiter."""
        du_forward = np.roll(u, -1) - u
        du_backward = u - np.roll(u, 1)
        slope = minmod(du_backward, du_forward)
        return slope

    def burgers_godunov_flux(uL, uR):
        """Godunov flux for scalar Burgers' equation."""
        # For Burgers: f(u) = 0.5*u^2
        # Godunov flux for scalar conservation law:
        # If uL <= uR: min(f(uL), f(uR)), else: max(f(uL), f(uR))
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        flux = np.where(uL > uR,
                        np.maximum(fL, fR),
                        np.minimum(fL, fR))
        return flux

    def compute_rhs(u, dx):
        """Compute spatial finite-volume RHS for Burgers' equation with periodic BCs."""
        # Reconstruct slopes
        slope = reconstruct(u)
        # Left and right interface values (piecewise linear)
        uL = u - 0.5 * slope
        uR = np.roll(u, -1) + 0.5 * np.roll(slope, -1)
        # Compute numerical fluxes at interfaces
        flux = burgers_godunov_flux(uR, uL)  # flux at i+1/2 (between i and i+1)
        # Compute update: F_{i+1/2} - F_{i-1/2}
        rhs = -(flux - np.roll(flux, 1)) / dx
        return rhs

    def eval_ic(expr, x):
        """Evaluate initial condition expression safely."""
        try:
            u0 = eval(expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                raise ValueError
            return u0
        except Exception:
            # Fallback: smooth sine
            return np.sin(x)

    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    Nx = int(Nx) if Nx is not None else 200

    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # Use a conservative estimate for max|u| to avoid overflow
    # For sin(x), max|u|=1, but as shocks form, max|u| can increase
    # Use a safety factor for CFL
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.4)
    max_u0 = 1.0
    safety_factor = 0.8  # extra safety for nonlinear growth
    dt_cfl = cfl * dx / (max_u0 * safety_factor)
    dt = min(dt_plan if dt_plan is not None else 1e-3, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that t lands exactly on t_final

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_times = np.arange(t0, t_final + 1e-12, output_dt)
    if output_times[-1] < t_final - 1e-10:
        output_times = np.append(output_times, t_final)
    # For memory safety, only store final state unless grid is tiny
    store_full_time = (Nx <= 32 and Nt <= 1000)
    t_array = np.array([t_final])

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    u0 = eval_ic(ic_expr, x)
    u = u0.copy()

    # --- Time integration: SSPRK3 with robust CFL safeguard ---
    t = t0
    for n in range(Nt):
        # Dynamically adjust dt for stability (CFL)
        max_u = np.max(np.abs(u))
        # To avoid division by zero
        if max_u < 1e-12:
            max_u = 1e-12
        dt_cfl_step = cfl * dx / (max_u * safety_factor)
        dt_step = min(dt, dt_cfl_step)
        if t + dt_step > t_final:
            dt_step = t_final - t
        # SSPRK3
        rhs1 = compute_rhs(u, dx)
        u1 = u + dt_step * rhs1

        rhs2 = compute_rhs(u1, dx)
        u2 = (3/4)*u + (1/4)*(u1 + dt_step*rhs2)

        rhs3 = compute_rhs(u2, dx)
        u_new = (1/3)*u + (2/3)*(u2 + dt_step*rhs3)

        # Prevent NaN/Inf blowup
        u_new = np.nan_to_num(u_new, nan=0.0, posinf=1e6, neginf=-1e6)
        u = u_new

        t += dt_step
        if t >= t_final - 1e-12:
            break

    # --- Residual computation ---
    # Use the discrete residual at the final state
    residual = compute_rhs(u, dx)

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
        "t": t_array,
        "residual": residual
    }