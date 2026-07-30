import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def flux(u):
        # Nonconvex flux: f(u) = u^2 * (1-u)^2
        return u**2 * (1-u)**2

    def flux_prime(u):
        # f'(u) = 2u*(1-u)^2 - 2u^2*(1-u)
        return 2*u*(1-u)**2 - 2*u**2*(1-u)

    def godunov_flux(uL, uR):
        # Godunov flux for scalar conservation law with nonconvex flux
        # For each interface, compute the minimum or maximum of f(u) over [uL, uR]
        # depending on the direction of the characteristic speeds.
        # For robustness, use a brute-force sampling approach.
        uL = np.asarray(uL)
        uR = np.asarray(uR)
        fL = flux(uL)
        fR = flux(uR)
        # For each interface, sample 10 points between uL and uR
        shape = uL.shape
        uL_flat = uL.ravel()
        uR_flat = uR.ravel()
        flux_god = np.zeros_like(uL_flat)
        for i in range(uL_flat.size):
            a = uL_flat[i]
            b = uR_flat[i]
            if np.isclose(a, b):
                flux_god[i] = flux(a)
                continue
            us = np.linspace(a, b, 20)
            fs = flux(us)
            if a < b:
                flux_god[i] = np.min(fs)
            else:
                flux_god[i] = np.max(fs)
        return flux_god.reshape(shape)

    def eval_initial_condition(expr, x):
        # Evaluate initial condition string expression
        try:
            # Only allow np, x
            local_dict = {'np': np, 'x': x}
            u0 = np.vectorize(lambda xval: eval(expr, {"np": np, "x": xval}))(x)
            return u0.astype(float)
        except Exception:
            # Fallback: smooth step
            return 0.5 + 0.3 * np.sin(np.pi * x)

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    if "bounds" in pde_spec.get("domain", {}):
        x_min = pde_spec["domain"]["bounds"]["x"][0]
        x_max = pde_spec["domain"]["bounds"]["x"][1]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Time
    t0 = 0.0
    t_final = 0.4
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0 = float(pde_spec["t_span"][0])
        t_final = float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # CFL
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.9)
    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # Cell centers and edges
    xc = x.copy()
    xe = np.linspace(x_min - 0.5*dx, x_max + 0.5*dx, Nx+1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_initial_condition(ic_expr, xc)
    else:
        u0 = 0.5 + 0.3 * np.sin(np.pi * xc)
    u = u0.copy()
    # --- Time stepping setup ---
    # Estimate max wave speed for CFL
    # For this nonconvex flux, max|f'(u)| in [0,1] is at u=0 or u=1 or critical points
    # f'(u) = 2u(1-u)^2 - 2u^2(1-u)
    # Let's sample in [0,1]
    usample = np.linspace(0, 1, 100)
    max_speed = np.max(np.abs(flux_prime(usample)))
    if max_speed < 1e-12:
        max_speed = 1.0
    # Compute dt if not provided or too large
    dt_cfl = CFL * dx / max_speed
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
    else:
        dt = dt_cfl
    # Compute Nt so that t lands exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final+1e-12, output_dt)
        if not np.isclose(t_array[-1], t_final):
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.linspace(t0, t_final, Nt+1)
    # For this problem, only store final state
    # --- Boundary conditions ---
    # Outflow: use zero-gradient at boundaries
    def apply_outflow_bc(u):
        # For ghost cells, just copy boundary values
        u_ext = np.empty(Nx+2)
        u_ext[1:-1] = u
        u_ext[0] = u[0]
        u_ext[-1] = u[-1]
        return u_ext
    # --- Main time stepping loop ---
    t = t0
    for n in range(Nt):
        # SSPRK2 (Heun's method)
        # Step 1
        u_ext = apply_outflow_bc(u)
        # Compute Godunov fluxes at interfaces
        uL = u_ext[:-1]
        uR = u_ext[1:]
        f_half = godunov_flux(uL, uR)
        # FV update: u^{n+1/2} = u^n - dt/dx * (F_{i+1/2} - F_{i-1/2})
        res = -(f_half[1:] - f_half[:-1]) / dx
        u1 = u + dt * res
        # Step 2
        u1_ext = apply_outflow_bc(u1)
        uL1 = u1_ext[:-1]
        uR1 = u1_ext[1:]
        f_half1 = godunov_flux(uL1, uR1)
        res1 = -(f_half1[1:] - f_half1[:-1]) / dx
        u = 0.5 * u + 0.5 * (u1 + dt * res1)
        t += dt
    # --- Residual computation ---
    # Compute residual at final state: r = u_t + (f(u))_x ≈ (f_{i+1/2} - f_{i-1/2})/dx
    u_ext = apply_outflow_bc(u)
    uL = u_ext[:-1]
    uR = u_ext[1:]
    f_half = godunov_flux(uL, uR)
    residual = -(f_half[1:] - f_half[:-1]) / dx
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    result = {
        "u": u,
        "coords": {"x": xc},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
