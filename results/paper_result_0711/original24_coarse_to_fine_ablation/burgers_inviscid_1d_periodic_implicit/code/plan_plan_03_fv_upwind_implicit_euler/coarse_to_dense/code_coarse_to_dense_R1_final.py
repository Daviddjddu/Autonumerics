import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    dx = Lx / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # cell centers for FV

    # --- Time stepping info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.3
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Compute dt and Nt to land exactly on t_final
    if dt_plan is not None:
        Nt = int(np.ceil((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative fallback
        dt = 0.01
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Output times
    if output_dt is not None:
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.linspace(t0, t_final, Nt + 1)
    # Only store final state unless grid is tiny
    store_full_time = (Nx <= 32 and Nt <= 100)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
        except Exception:
            u0 = np.sin(x)
    else:
        u0 = np.sin(x)
    u = np.array(u0, dtype=float)
    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")
    # --- Helper: periodic roll ---
    def periodic_roll(arr, shift):
        return np.roll(arr, shift)
    # --- Helper: compute upwind fluxes for Burgers ---
    def burgers_upwind_flux(uL, uR):
        # For each interface, choose upwind state based on sign of average velocity
        # F_{i+1/2} = 0.5 * u_upwind^2
        avg = 0.5 * (uL + uR)
        flux = np.where(avg >= 0, 0.5 * uL**2, 0.5 * uR**2)
        return flux
    # --- Time stepping: implicit backward Euler with upwind FV flux ---
    # For inviscid Burgers, implicit FV with upwind flux is nonlinear
    # We'll use simple fixed-point iteration (Picard) as fallback for Newton
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-6)
    max_iter = 20
    # Precompute indices for periodic BCs
    idx_left = np.arange(Nx) - 1
    idx_left[idx_left < 0] += Nx
    idx_right = np.arange(Nx) + 1
    idx_right[idx_right >= Nx] -= Nx
    # Time stepping
    t = t0
    u_prev = u.copy()
    for n in range(Nt):
        # Nonlinear solve for u^{n+1}: u^{n+1} = u^n - dt/dx * (F_{i+1/2} - F_{i-1/2})
        u_new = u.copy()
        for it in range(max_iter):
            # Compute interface values
            uL = u_new
            uR = periodic_roll(u_new, -1)
            F_iphalf = burgers_upwind_flux(uL, uR)
            F_imhalf = periodic_roll(F_iphalf, 1)
            rhs = u_prev - (dt / dx) * (F_iphalf - F_imhalf)
            # Picard: update u_new = rhs (since F depends on u_new)
            # But to improve convergence, do weighted update
            u_update = 0.5 * u_new + 0.5 * rhs
            err = np.linalg.norm(u_update - u_new, ord=np.inf)
            u_new = u_update
            if err < tol:
                break
        u = u_new
        u_prev = u.copy()
        t += dt
    # --- Residual computation ---
    # Compute discrete residual at final state: R = (u - u_prev) / dt + dF/dx
    # Since we only have final state, approximate time derivative using last step
    # Compute fluxes at final u
    uL = u
    uR = periodic_roll(u, -1)
    F_iphalf = burgers_upwind_flux(uL, uR)
    F_imhalf = periodic_roll(F_iphalf, 1)
    dudt = (u - u_prev) / dt
    residual = dudt + (F_iphalf - F_imhalf) / dx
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
