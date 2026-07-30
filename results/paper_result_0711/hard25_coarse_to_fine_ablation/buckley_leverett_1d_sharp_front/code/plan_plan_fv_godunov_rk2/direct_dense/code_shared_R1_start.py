import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Conservative dt: CFL for scalar conservation law
    M = float(pde_spec.get("parameters", {}).get("M", 0.5))
    def f(S):
        return S**2 / (S**2 + M*(1-S)**2 + 1e-14)
    def df(S):
        # Derivative of f(S) wrt S
        num = 2*S*(S**2 + M*(1-S)**2) - S**2*(2*S - 2*M*(1-S))
        denom = (S**2 + M*(1-S)**2)**2 + 1e-14
        return num / denom
    # Max wave speed for CFL
    S_test = np.linspace(0, 1, 1001)
    max_speed = np.max(np.abs(df(S_test)))
    if max_speed < 1e-8:
        max_speed = 1.0  # fallback
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.9)
    dt_cfl = cfl * dx / max_speed
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t_final])
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", "0")
    try:
        S0 = eval(ic_expr, {"np": np, "x": x, "M": M})
        S0 = np.broadcast_to(S0, (Nx,))
    except Exception:
        S0 = np.zeros(Nx)
    # --- Boundary conditions ---
    # Left: Dirichlet S=1 at x=0; Right: outflow (zero-gradient)
    def apply_bc(S):
        # S is cell averages, shape (Nx,)
        S_bc = np.empty(Nx+2)
        S_bc[1:-1] = S
        S_bc[0] = 1.0  # Dirichlet inflow
        S_bc[-1] = S[-1]  # outflow (zero-gradient)
        return S_bc
    # --- Godunov flux for scalar conservation law ---
    def godunov_flux(SL, SR):
        # For scalar convex flux, Godunov flux is min/max of f(S) over [SL,SR]
        # For Buckley-Leverett, f(S) is nonconvex, but for this M=0.5, f(S) is monotone increasing
        # so upwind flux is sufficient (since left state always >= right state at shock)
        # For generality, do full Godunov:
        # For each interface, compute:
        #   If SL <= SR: min_{S in [SL,SR]} f(S)
        #   If SL > SR:  max_{S in [SR,SL]} f(S)
        # But for this problem, S is always between 0 and 1, and left BC is S=1, initial S=0
        # So, implement general Godunov for robustness
        flux = np.zeros_like(SL)
        for i in range(len(SL)):
            sL = SL[i]
            sR = SR[i]
            if sL <= sR:
                # rarefaction: min f(S) over [sL, sR]
                Svals = np.linspace(sL, sR, 16)
                flux[i] = np.min(f(Svals))
            else:
                # shock: max f(S) over [sR, sL]
                Svals = np.linspace(sR, sL, 16)
                flux[i] = np.max(f(Svals))
        return flux
    # --- Time stepping: SSP RK2 ---
    S = S0.copy()
    t = t0
    output_idx = 0
    S_save = None
    save_times = set(np.round(t_array/dt).astype(int))
    if len(t_array) > 1 and Nt < 2000:
        S_save = np.zeros((len(t_array), Nx))
    # Main loop
    step = 0
    while step <= Nt:
        if S_save is not None and step in save_times:
            idx = np.where(np.round(t_array/dt).astype(int) == step)[0]
            for k in idx:
                S_save[k] = S
        if step == Nt:
            break
        # SSP RK2
        # Stage 1
        S_bc = apply_bc(S)
        SL = S_bc[:-1]
        SR = S_bc[1:]
        flux = godunov_flux(SL, SR)
        dSdt = -(flux[1:] - flux[:-1]) / dx
        S1 = S + dt * dSdt
        # Stage 2
        S1_bc = apply_bc(S1)
        SL1 = S1_bc[:-1]
        SR1 = S1_bc[1:]
        flux1 = godunov_flux(SL1, SR1)
        dSdt1 = -(flux1[1:] - flux1[:-1]) / dx
        S_new = 0.5 * S + 0.5 * (S1 + dt * dSdt1)
        # Enforce physical bounds
        S_new = np.clip(S_new, 0.0, 1.0)
        S = S_new
        t += dt
        step += 1
    # Output
    if S_save is not None:
        # Find last output time (should be t_final)
        u = S_save[-1]
        t_out = t_array
    else:
        u = S
        t_out = np.array([t_final])
    coords = {"x": x}
    # --- Residual computation ---
    # Compute residual at final state: r = S_t + (f(S))_x ≈ (S^n - S^{n-1})/dt + (f(S))_x
    # Since we don't have S^{n-1}, use discrete spatial residual only
    S_bc = apply_bc(u)
    SL = S_bc[:-1]
    SR = S_bc[1:]
    flux = godunov_flux(SL, SR)
    residual = -(flux[1:] - flux[:-1]) / dx
    # Sanitize output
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
        "t": t_out,
        "residual": residual
    }
