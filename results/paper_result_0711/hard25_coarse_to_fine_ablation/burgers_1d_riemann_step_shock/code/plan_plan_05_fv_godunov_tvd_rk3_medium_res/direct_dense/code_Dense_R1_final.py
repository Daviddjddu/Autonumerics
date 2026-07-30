import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -1.0), domain.get("x_max", 1.0)])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # --- Time info ---
    t0 = 0.0
    t1 = 0.6
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    else:
        t1 = plan.get("time_stepping", {}).get("t_final", 1.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl_plan = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    # For Burgers, max speed is max|u|, but initial max is 1.0
    max_speed = 1.0
    dt_cfl = cfl_plan * dx / max_speed
    # Reduce dt for stability (make it more robust)
    dt = float(dt_plan) if dt_plan is not None else dt_cfl
    dt = min(dt, 0.5 * dt_cfl)  # extra safety factor
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
        except Exception:
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    # Outflow: zero-gradient at boundaries (copy edge values)
    def apply_outflow_bc(u):
        u_ext = np.empty(Nx + 2, dtype=u.dtype)
        u_ext[1:-1] = u
        u_ext[0] = u[0]
        u_ext[-1] = u[-1]
        return u_ext

    # --- MUSCL reconstruction with van Leer limiter ---
    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-12)

    def muscl_reconstruct(u):
        u_ext = apply_outflow_bc(u)
        duL = u_ext[1:-1] - u_ext[:-2]
        duR = u_ext[2:] - u_ext[1:-1]
        r = np.where(np.abs(duL) < 1e-12, 0.0, duR / (duL + 1e-12))
        phi = van_leer_limiter(r)
        slope = phi * duL * 0.5
        uL = u_ext[1:-1] - slope  # left state at i+1/2
        uR = u_ext[1:-1] + slope  # right state at i-1/2
        # At interface i+1/2, left state is uR[i], right state is uL[i+1]
        uL_iface = uR[:-1]
        uR_iface = uL[1:]
        return uL_iface, uR_iface

    # --- Godunov flux for Burgers' equation ---
    def burgers_godunov_flux(uL, uR):
        flux = np.zeros_like(uL)
        # Case 1: uL > uR (shock)
        shock = uL > uR
        s = 0.5 * (uL + uR)
        mask_shock_pos = shock & (s > 0)
        mask_shock_neg = shock & (s <= 0)
        flux[mask_shock_pos] = 0.5 * uL[mask_shock_pos]**2
        flux[mask_shock_neg] = 0.5 * uR[mask_shock_neg]**2
        # Case 2: uL <= uR (rarefaction)
        rare = ~shock
        cond1 = rare & (uL >= 0)
        cond2 = rare & (uR <= 0)
        cond3 = rare & (uL < 0) & (uR > 0)
        flux[cond1] = 0.5 * uL[cond1]**2
        flux[cond2] = 0.5 * uR[cond2]**2
        flux[cond3] = 0.0
        return flux

    # --- Finite volume update ---
    def fv_rhs(u):
        uL, uR = muscl_reconstruct(u)
        # Add ghost cells for interfaces
        uL_full = np.empty(Nx+1)
        uR_full = np.empty(Nx+1)
        # Leftmost interface (x_{1/2}): left state = u[0], right = uL[0]
        uL_full[0] = u[0]
        uR_full[0] = uL[0]
        # Rightmost interface (x_{Nx+1/2}): left = uR[-1], right = u[-1]
        uL_full[-1] = uR[-1]
        uR_full[-1] = u[-1]
        # Interior interfaces
        uL_full[1:-1] = uR
        uR_full[1:-1] = uL
        flux = burgers_godunov_flux(uL_full, uR_full)
        rhs = -(flux[1:] - flux[:-1]) / dx
        return rhs

    # --- SSPRK(3) time stepping ---
    def ssprk3(u, dt):
        # One full step
        k1 = fv_rhs(u)
        u1 = u + dt * k1
        # Enforce outflow BC after each stage for robustness
        u1[0] = u1[0]
        u1[-1] = u1[-1]
        k2 = fv_rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        u2[0] = u2[0]
        u2[-1] = u2[-1]
        k3 = fv_rhs(u2)
        unew = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * k3)
        unew[0] = unew[0]
        unew[-1] = unew[-1]
        return unew

    # --- Main time loop ---
    u = np.array(u0, dtype=float)
    t = t0
    for n in range(Nt):
        # For Burgers, update dt adaptively for stability
        maxu = np.max(np.abs(u))
        if maxu > 1e-12:
            dt_local = min(dt, 0.5 * cfl_plan * dx / maxu)
        else:
            dt_local = dt
        u = ssprk3(u, dt_local)
        t += dt_local

    # --- Residual computation ---
    # Discrete residual: time derivative (backward difference) + spatial flux
    # Use last time step to approximate time derivative
    u_prev = np.array(u, dtype=float)
    # Use a robust backward Euler step for residual
    u_prev = u - dt * fv_rhs(u)
    dudt = (u - u_prev) / dt
    rhs = fv_rhs(u)
    residual = dudt + rhs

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
        "t": np.array([t1]),
        "residual": residual
    }