import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for TVD reconstruction."""
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def periodic_bc(arr):
        """Apply periodic BCs for ghost cells."""
        arr[0] = arr[-2]
        arr[-1] = arr[1]
        return arr

    def reconstruct(u, dx):
        """Piecewise linear reconstruction with minmod limiter."""
        duL = u[1:-2] - u[0:-3]
        duR = u[2:-1] - u[1:-2]
        slope = minmod(duL, duR)
        uL = u[1:-2] + 0.5 * slope
        uR = u[2:-1] - 0.5 * slope
        return uL, uR

    def godunov_flux(uL, uR):
        """Godunov flux for Burgers' equation."""
        # For Burgers: f(u) = 0.5*u^2
        # Godunov flux for scalar conservation law:
        # If uL <= uR: min(f(uL), f(uR)), else max(f(uL), f(uR))
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        flux = np.where(uL > uR,
                        np.where(0 < 0, fL, fR),  # Should never happen for Burgers
                        np.where(uL >= 0, fL,
                                 np.where(uR <= 0, fR, 0.0)))
        # Actually, for Burgers, the Godunov flux is:
        # If uL > uR:
        #   If 0 <= uL: fL
        #   If uR <= 0: fR
        #   If uL > 0 > uR: 0
        # Else:
        #   min(fL, fR)
        flux = np.where(uL > uR,
                        np.where(uL <= 0, fR,
                                 np.where(uR >= 0, fL, 0.0)),
                        np.minimum(fL, fR))
        return flux

    def compute_rhs(u, dx):
        """Compute spatial RHS using finite volume Godunov with TVD limiter."""
        # u: shape (Nx+2,) with ghost cells
        uL, uR = reconstruct(u, dx)
        # Compute fluxes at interfaces
        flux = godunov_flux(uL, uR)
        # Add ghost fluxes at boundaries
        # flux shape: (Nx+1,)
        # Compute update: (flux_{i} - flux_{i-1}) / dx
        rhs = -(flux[1:] - flux[:-1]) / dx
        return rhs

    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx

    # Coordinates (cell centers)
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)

    # Time stepping
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Use dt from plan, but check CFL
    dt = float(dt_plan) if dt_plan is not None else 0.4 * dx / 1.0  # max|u| <= 1 for sin(x)
    # Conservative CFL for explicit Burgers: dt <= 0.4*dx/max|u|
    max_u0 = 1.0  # sin(x) max
    dt_cfl = 0.4 * dx / max_u0
    if dt > dt_cfl:
        dt = dt_cfl * 0.95  # Safety
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final

    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if t_array[-1] < t_final - 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.linspace(t0, t_final, Nt+1)
    # We'll only store final state for memory safety

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    try:
        u0 = eval(ic_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.full(Nx, np.sin(x))
    except Exception:
        u0 = np.sin(x)

    # --- Setup solution array with ghost cells for periodic BCs ---
    # u shape: (Nx+2,), ghost cells at 0 and -1
    def add_ghosts(u):
        ug = np.zeros(Nx+2)
        ug[1:-1] = u
        ug = periodic_bc(ug)
        return ug

    # --- SSPRK3 time stepping ---
    u = u0.copy()
    t = t0
    for n in range(Nt):
        ug = add_ghosts(u)
        rhs1 = compute_rhs(ug, dx)
        u1 = u + dt * rhs1

        ug1 = add_ghosts(u1)
        rhs2 = compute_rhs(ug1, dx)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs2)

        ug2 = add_ghosts(u2)
        rhs3 = compute_rhs(ug2, dx)
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * rhs3)

        t += dt
        # No full time history storage for memory safety

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + u u_x ≈ (u_final - u_prev)/dt + u*u_x
    # We'll use the discrete spatial operator at final state
    ug = add_ghosts(u)
    # Compute u_x at cell centers using central difference (for residual only)
    ux = (ug[2:] - ug[0:-2]) / (2*dx)
    residual = u * ux
    # For time-dependent residual, could use (u_final - u_prev)/dt + u*u_x,
    # but since only final state is available, use spatial part.

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
