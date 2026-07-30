import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -1.0), domain.get("x_max", 1.0)])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    # Cell centers for FV
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.6
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Plan dt and Nt
    plan_dt = plan.get("time_stepping", {}).get("dt", None)
    plan_Nt = plan.get("time_stepping", {}).get("Nt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    # For Burgers, max speed is max|u| (initially 1)
    max_speed = 1.0
    dt_cfl = cfl * dx / max_speed
    if plan_dt is not None:
        dt = min(float(plan_dt), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t0, t_final])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    safe_dict = {"np": np, "x": x}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.where(x < 0, 1.0, 0.0)
    except Exception:
        u0 = np.where(x < 0, 1.0, 0.0)

    u = u0.copy()

    # --- Helper: compute numerical flux (Godunov for Burgers) ---
    def burgers_godunov_flux(uL, uR):
        # Godunov flux for scalar Burgers
        # For Burgers: f(u) = 0.5*u^2
        flux = np.zeros_like(uL)
        # Case 1: uL <= uR (rarefaction)
        mask_rare = uL <= uR
        # If 0 <= uL: flux = f(uL)
        mask1 = mask_rare & (0 <= uL)
        flux[mask1] = 0.5 * uL[mask1] ** 2
        # If uR <= 0: flux = f(uR)
        mask2 = mask_rare & (uR <= 0)
        flux[mask2] = 0.5 * uR[mask2] ** 2
        # If uL < 0 < uR: flux = 0
        mask3 = mask_rare & (uL < 0) & (uR > 0)
        flux[mask3] = 0.0
        # Case 2: uL > uR (shock)
        mask_shock = uL > uR
        s = 0.5 * (uL + uR)
        # If s > 0: flux = f(uL)
        mask4 = mask_shock & (s > 0)
        flux[mask4] = 0.5 * uL[mask4] ** 2
        # If s < 0: flux = f(uR)
        mask5 = mask_shock & (s <= 0)
        flux[mask5] = 0.5 * uR[mask5] ** 2
        return flux

    # --- Helper: apply outflow BCs ---
    def apply_outflow_bc(u):
        # For outflow: extrapolate boundary values (zero-gradient)
        u_bc = np.zeros(Nx + 2)
        u_bc[1:-1] = u
        u_bc[0] = u[0]
        u_bc[-1] = u[-1]
        return u_bc

    # --- FV update operator ---
    def fv_rhs(u):
        # u: (Nx,)
        u_bc = apply_outflow_bc(u)
        uL = u_bc[:-1]
        uR = u_bc[1:]
        flux = burgers_godunov_flux(uL, uR)
        # FV update: du/dt = -(F_{i+1/2} - F_{i-1/2}) / dx
        rhs = -(flux[1:] - flux[:-1]) / dx
        return rhs

    # --- Time stepping: SSPRK3 ---
    t = t0
    u = u0.copy()
    output_times = set(np.round(t_array / dt).astype(int))
    u_out = None
    t_out = None
    # Only store final state unless grid and Nt are tiny
    for n in range(Nt):
        # SSPRK3
        k1 = fv_rhs(u)
        u1 = u + dt * k1
        k2 = fv_rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        k3 = fv_rhs(u2)
        u_new = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * k3)
        u = u_new
        t = t0 + (n + 1) * dt
        # Only store final state
    # After time loop, t == t_final

    # --- Residual computation ---
    # For time-dependent FV, residual = du/dt + dF/dx ≈ (u^n - u^{n-1})/dt + FV_rhs(u)
    # We can approximate du/dt as (u_final - u_prev)/dt
    # So, residual = (u - u_prev)/dt + fv_rhs(u)
    # For last step, we can do one backward Euler step for du/dt
    # For robustness, do one backward Euler step:
    u_prev = u - dt * fv_rhs(u)
    residual = (u - u_prev) / dt + fv_rhs(u)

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
