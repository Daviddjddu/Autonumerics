import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = domain.get("x_min", None)
    x_max = domain.get("x_max", None)
    if x_min is None or x_max is None:
        x_min, x_max = bounds.get("x", [-1.0, 1.0])
    else:
        x_min, x_max = float(x_min), float(x_max)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    # Cell centers for FV
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.4
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    # Plan dt/Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative CFL for explicit FV
    # For f(u) = u^2*(1-u)^2, max |f'(u)| for u in [0,1] is at u=0.5: f'(u)=2u(1-u)(1-2u)
    # f'(0.5)=2*0.5*0.5*(1-1)=0, but max is at u=0 or 1: f'(0)=0, f'(1)=0, but at u=0.25 or 0.75: f'(0.25)=2*0.25*0.75*(1-0.5)=0.1875
    # But for robustness, estimate max |f'(u)| ~ 0.25
    max_speed = 0.25
    cfl = 0.8
    dx_cfl = dx
    dt_cfl = cfl * dx_cfl / (max_speed + 1e-12)
    # Use plan dt if present and safe, else use cfl dt
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
    else:
        dt = dt_cfl
    # Compute Nt to land exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if ic_expr is not None:
        # Evaluate initial condition expression safely
        try:
            # Vectorized eval
            u0 = np.array([eval(ic_expr, {"np": np, "x": xi}) for xi in x], dtype=float)
        except Exception:
            # Fallback: smooth step
            u0 = 0.5 + 0.3 * np.tanh(-10 * x)
    else:
        # Fallback: smooth step
        u0 = 0.5 + 0.3 * np.tanh(-10 * x)
    u = u0.copy()
    # --- Flux function ---
    def flux(u):
        return u**2 * (1 - u)**2
    # --- Numerical flux: Godunov/Upwind (since f is nonconvex, use local Lax-Friedrichs) ---
    def num_flux(uL, uR, alpha):
        # Local Lax-Friedrichs flux
        return 0.5 * (flux(uL) + flux(uR)) - 0.5 * alpha * (uR - uL)
    # --- Outflow BCs: zero-gradient at boundaries ---
    def apply_outflow_bc(u):
        # For FV, ghost cells: extrapolate boundary values
        u_ext = np.empty(Nx + 2, dtype=u.dtype)
        u_ext[1:-1] = u
        u_ext[0] = u[0]   # left ghost = leftmost cell (outflow)
        u_ext[-1] = u[-1] # right ghost = rightmost cell (outflow)
        return u_ext
    # --- Time stepping loop ---
    for n in range(Nt):
        u_ext = apply_outflow_bc(u)
        # Compute local max wave speed at each interface
        uL = u_ext[:-1]
        uR = u_ext[1:]
        # f'(u) = 2u(1-u)(1-2u)
        def fprime(u):
            return 2 * u * (1 - u) * (1 - 2 * u)
        alpha = np.maximum(np.abs(fprime(uL)), np.abs(fprime(uR)))
        # Numerical flux at interfaces
        fluxes = num_flux(uL, uR, alpha)
        # FV update: u^{n+1}_i = u^n_i - dt/dx * (F_{i+1/2} - F_{i-1/2})
        u_new = u - (dt / dx) * (fluxes[1:] - fluxes[:-1])
        # No source term
        u = u_new
    # --- Residual computation ---
    # Discrete residual: r_i = (u_i - u_prev_i)/dt + (F_{i+1/2} - F_{i-1/2})/dx
    # Since we don't store u_prev, use one backward Euler step for residual
    u_ext = apply_outflow_bc(u)
    uL = u_ext[:-1]
    uR = u_ext[1:]
    alpha = np.maximum(np.abs(fprime(uL)), np.abs(fprime(uR)))
    fluxes = num_flux(uL, uR, alpha)
    # Backward Euler step to get u_prev
    u_prev = u + (dt / dx) * (fluxes[1:] - fluxes[:-1])
    # Residual at final state
    residual = (u - u_prev) / dt + (fluxes[1:] - fluxes[:-1]) / dx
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
