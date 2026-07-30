import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def flux(u):
        # f(u) = u^2 * (1-u)^2
        return u**2 * (1-u)**2

    def flux_prime(u):
        # f'(u) = 2u*(1-u)^2 - 2u^2*(1-u)
        #       = 2u*(1-u)*(1-u - u)
        #       = 2u*(1-u)*(1-2u)
        return 2*u*(1-u)*(1-2*u)

    def initial_condition(x):
        # u(x,0) = 0.8 if x < 0 else 0.2
        return np.where(x < 0, 0.8, 0.2)

    def compute_residual(u, dx):
        # Compute residual: r = - (f(u)_x) using upwind finite volume
        # Use same numerical flux as in time stepping
        N = u.shape[0]
        # Reconstruct interface values (piecewise constant)
        uL = u[:-1]
        uR = u[1:]
        # Compute local speeds for Godunov flux
        sL = flux_prime(uL)
        sR = flux_prime(uR)
        # Compute Godunov flux at each interface
        # For scalar conservation law, Godunov flux for nonconvex: use min/max of f in [uL,uR]
        # For robustness, use local Lax-Friedrichs flux as fallback
        alpha = np.maximum(np.abs(sL), np.abs(sR))
        fL = flux(uL)
        fR = flux(uR)
        num_flux = 0.5*(fL + fR) - 0.5*alpha*(uR - uL)
        # Residual: -(num_flux_{i+1/2} - num_flux_{i-1/2}) / dx
        res = np.zeros_like(u)
        # Internal cells
        res[1:-1] = -(num_flux[1:] - num_flux[:-1]) / dx
        # Boundaries: outflow (zero gradient)
        res[0] = 0.0
        res[-1] = 0.0
        return res

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    # Plan may override t_final, but explicit PDE statement takes precedence
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use output_dt if present for t array
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)

    # Grid
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # Initial condition
    try:
        u0 = eval(pde_spec.get("initial_condition", "0.8 if x < 0 else 0.2"), {"np": np, "x": x})
    except Exception:
        u0 = np.where(x < 0, 0.8, 0.2)

    u = np.asarray(u0, dtype=float)

    # Time stepping
    # Compute dt based on CFL if not given, else check stability
    max_speed = np.max(np.abs(flux_prime(u)))
    if max_speed < 1e-12:
        max_speed = 1.0  # fallback
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.9)
    dt_cfl = cfl * dx / max_speed
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl  # reduce for stability
    else:
        dt = dt_cfl
    # Ensure final time is reached exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # For output, use output_dt if present and divides t_final-t0
    if output_dt is not None:
        output_dt = float(output_dt)
        N_save = int(np.round((t_final - t0) / output_dt))
        t_save = np.linspace(t0, t_final, N_save+1)
    else:
        t_save = np.array([t0, t_final])

    # --- Time integration: SSP RK3 finite volume upwind (Godunov/Lax-Friedrichs) ---
    # For nonconvex flux, use local Lax-Friedrichs flux for robustness
    # Outflow BC: copy boundary values from interior (zero gradient)
    u = u.copy()
    for n in range(Nt):
        # Stage 1
        u1 = u.copy()
        # Compute numerical fluxes at interfaces
        uL = u1[:-1]
        uR = u1[1:]
        sL = flux_prime(uL)
        sR = flux_prime(uR)
        alpha = np.maximum(np.abs(sL), np.abs(sR))
        fL = flux(uL)
        fR = flux(uR)
        num_flux = 0.5*(fL + fR) - 0.5*alpha*(uR - uL)
        # Update interior cells
        dudt = np.zeros_like(u1)
        dudt[1:-1] = -(num_flux[1:] - num_flux[:-1]) / dx
        # Outflow BC: copy boundary values from interior
        dudt[0] = 0.0
        dudt[-1] = 0.0
        u1 = u + dt * dudt

        # Stage 2
        u2 = u1.copy()
        uL = u2[:-1]
        uR = u2[1:]
        sL = flux_prime(uL)
        sR = flux_prime(uR)
        alpha = np.maximum(np.abs(sL), np.abs(sR))
        fL = flux(uL)
        fR = flux(uR)
        num_flux = 0.5*(fL + fR) - 0.5*alpha*(uR - uL)
        dudt = np.zeros_like(u2)
        dudt[1:-1] = -(num_flux[1:] - num_flux[:-1]) / dx
        dudt[0] = 0.0
        dudt[-1] = 0.0
        u2 = 0.75*u + 0.25*(u1 + dt*dudt)

        # Stage 3
        u3 = u2.copy()
        uL = u3[:-1]
        uR = u3[1:]
        sL = flux_prime(uL)
        sR = flux_prime(uR)
        alpha = np.maximum(np.abs(sL), np.abs(sR))
        fL = flux(uL)
        fR = flux(uR)
        num_flux = 0.5*(fL + fR) - 0.5*alpha*(uR - uL)
        dudt = np.zeros_like(u3)
        dudt[1:-1] = -(num_flux[1:] - num_flux[:-1]) / dx
        dudt[0] = 0.0
        dudt[-1] = 0.0
        u = (1.0/3.0)*u + (2.0/3.0)*(u2 + dt*dudt)

        # Outflow BC: copy boundary values from interior
        u[0] = u[1]
        u[-1] = u[-2]

    # --- Residual computation at final state ---
    residual = compute_residual(u, dx)

    # --- Output assembly ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    t_out = np.array([t_final])
    result = {
        "u": u,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
    return result
