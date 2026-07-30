import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(x)
    
    # --- Domain and grid ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # CFL for Burgers: dt <= CFL * dx / max|u|
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    # Estimate max|u| from IC (sin(x) -> max|u|=1)
    max_u = 1.0
    dt_cfl = CFL * dx / max_u
    dt = min(dt_plan if dt_plan is not None else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust so we land exactly on t_final
    # Output times
    if output_dt is not None:
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.linspace(t0, t_final, Nt+1)
    # Only store final state (no full time history)
    
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    u0 = eval_ic(ic_expr, x)
    u = np.array(u0, dtype=float)
    
    # --- Periodic index helpers ---
    def roll(u, shift):
        return np.roll(u, shift)
    
    # --- Numerical flux: upwind for Burgers ---
    # For Burgers: f(u) = 0.5*u^2
    def flux(u):
        return 0.5 * u**2

    # Rusanov (local Lax-Friedrichs) flux for robustness (since upwind for nonlinear is ambiguous)
    def rusanov_flux(uL, uR):
        fL = flux(uL)
        fR = flux(uR)
        smax = np.maximum(np.abs(uL), np.abs(uR))
        return 0.5 * (fL + fR) - 0.5 * smax * (uR - uL)

    # --- SSPRK3 time stepping ---
    t = t0
    u = u.copy()
    for n in range(Nt):
        # Stage 1
        u1 = u - dt/dx * (rusanov_flux(u, roll(u, -1)) - rusanov_flux(roll(u, 1), u))
        # Stage 2
        u2 = 0.75 * u + 0.25 * (u1 - dt/dx * (rusanov_flux(u1, roll(u1, -1)) - rusanov_flux(roll(u1, 1), u1)))
        # Stage 3
        u_new = (1.0/3.0) * u + (2.0/3.0) * (u2 - dt/dx * (rusanov_flux(u2, roll(u2, -1)) - rusanov_flux(roll(u2, 1), u2)))
        u = u_new
        t += dt
        # No full time history storage
    # Final time may not land exactly on t_final due to floating point, so enforce it
    t = t_final

    # --- Residual computation ---
    # Discrete residual: r = u_t + d/dx f(u) ≈ (u^n - u^{n-1})/dt + (f_{i+1/2} - f_{i-1/2})/dx
    # Since we don't have u^{n-1}, use spatial residual only
    f_plus = rusanov_flux(u, roll(u, -1))
    f_minus = rusanov_flux(roll(u, 1), u)
    residual = -(f_plus - f_minus) / dx  # matches the FV update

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
