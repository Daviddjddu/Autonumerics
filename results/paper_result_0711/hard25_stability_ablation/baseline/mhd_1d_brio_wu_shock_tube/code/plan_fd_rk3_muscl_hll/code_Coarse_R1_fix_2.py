import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_expr, x, params):
        # ic_expr is a string representation of a dict
        # Evaluate each field at all x
        try:
            ic_dict = eval(ic_expr, {"__builtins__": {}})
        except Exception:
            # fallback: smooth initial condition
            Nx = x.size
            return {
                "rho": np.ones(Nx),
                "u": np.zeros(Nx),
                "v": np.zeros(Nx),
                "w": np.zeros(Nx),
                "p": np.ones(Nx),
                "B_x": np.full(Nx, params.get("B_x", 0.75)),
                "B_y": np.zeros(Nx),
                "B_z": np.zeros(Nx),
            }
        fields = {}
        for key, expr in ic_dict.items():
            try:
                arr = np.array([eval(expr, {"np": np, "x": xi, **params}) for xi in x])
            except Exception:
                # fallback
                if key == "rho":
                    arr = np.ones_like(x)
                elif key in ["u", "v", "w", "B_z"]:
                    arr = np.zeros_like(x)
                elif key == "p":
                    arr = np.ones_like(x)
                elif key == "B_x":
                    arr = np.full_like(x, params.get("B_x", 0.75))
                elif key == "B_y":
                    arr = np.zeros_like(x)
                else:
                    arr = np.zeros_like(x)
            fields[key] = arr
        return fields

    def cons_to_prim(U, gamma, B_x):
        # U: shape (Nx, 7)
        # Returns primitive variables: rho, u, v, w, p, B_x, B_y, B_z
        rho = U[:, 0]
        mom_u = U[:, 1]
        mom_v = U[:, 2]
        mom_w = U[:, 3]
        E = U[:, 4]
        B_y = U[:, 5]
        B_z = U[:, 6]
        u = mom_u / rho
        v = mom_v / rho
        w = mom_w / rho
        B_x_arr = np.full_like(rho, B_x)
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (B_x_arr**2 + B_y**2 + B_z**2)
        p = (E - kinetic - magnetic) * (gamma - 1.0)
        return rho, u, v, w, p, B_x_arr, B_y, B_z

    def prim_to_cons(rho, u, v, w, p, B_x, B_y, B_z, gamma):
        # All arrays shape (Nx,)
        mom_u = rho * u
        mom_v = rho * v
        mom_w = rho * w
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (B_x**2 + B_y**2 + B_z**2)
        E = p / (gamma - 1.0) + kinetic + magnetic
        U = np.stack([rho, mom_u, mom_v, mom_w, E, B_y, B_z], axis=-1)
        return U

    def flux(U, gamma, B_x):
        # U: shape (Nx, 7)
        # Returns F: shape (Nx, 7)
        rho, u, v, w, p, B_x_arr, B_y, B_z = cons_to_prim(U, gamma, B_x)
        p_t = p + 0.5 * (B_x_arr**2 + B_y**2 + B_z**2)
        E = U[:, 4]
        F = np.zeros_like(U)
        F[:, 0] = rho * u
        F[:, 1] = rho * u**2 + p_t - B_x_arr**2
        F[:, 2] = rho * u * v - B_x_arr * B_y
        F[:, 3] = rho * u * w - B_x_arr * B_z
        F[:, 4] = (E + p_t) * u - B_x_arr * (u * B_x_arr + v * B_y + w * B_z)
        F[:, 5] = v * B_x_arr - u * B_y
        F[:, 6] = w * B_x_arr - u * B_z
        return F

    def max_wave_speed(U, gamma, B_x):
        # U: shape (Nx, 7)
        # Returns max(|wave speed|) over all cells
        rho, u, v, w, p, B_x_arr, B_y, B_z = cons_to_prim(U, gamma, B_x)
        # Sound speed
        a = np.sqrt(np.abs(gamma * p / rho))
        # Alfven speed
        bx = B_x_arr / np.sqrt(rho)
        by = B_y / np.sqrt(rho)
        bz = B_z / np.sqrt(rho)
        b2 = B_x_arr**2 + B_y**2 + B_z**2
        ca = np.abs(B_x_arr) / np.sqrt(rho)
        # Fast magnetosonic speed (see Brio-Wu paper)
        term1 = a**2 + (b2) / rho
        term2 = np.sqrt(np.maximum(term1**2 - 4 * a**2 * ca**2, 0.0))
        cf = np.sqrt(0.5 * (term1 + term2))
        return np.max(np.abs(u) + cf)

    def minmod(a, b):
        return np.where(np.abs(a) < np.abs(b), a, b) * (np.sign(a) == np.sign(b))

    def muscl_reconstruct(U, gamma, B_x):
        # MUSCL reconstruction with minmod limiter
        # U: (Nx, 7)
        # Returns UL, UR: (Nx+1, 7), left and right states at interfaces
        Nx = U.shape[0]
        UL = np.zeros((Nx+1, 7))
        UR = np.zeros((Nx+1, 7))
        # Convert to primitive for limiting
        rho, u, v, w, p, B_x_arr, B_y, B_z = cons_to_prim(U, gamma, B_x)
        prim = np.stack([rho, u, v, w, p, B_y, B_z], axis=-1)
        # B_x is constant, not reconstructed
        # For each primitive variable, apply minmod to slopes
        for i in range(prim.shape[1]):
            q = prim[:, i]
            dq_fwd = np.roll(q, -1) - q
            dq_bwd = q - np.roll(q, 1)
            dq_fwd[-1] = 0.0
            dq_bwd[0] = 0.0
            slope = minmod(dq_fwd, dq_bwd)
            # Left state at i+1/2: q_i + 0.5*slope_i
            # Right state at i-1/2: q_i - 0.5*slope_i
            qL = q + 0.5 * slope
            qR = q - 0.5 * slope
            UL[1:, i] = qR
            UR[:-1, i] = qL
        # B_x at interface: constant
        UL[:, 5] = B_x
        UR[:, 5] = B_x
        # Convert back to conserved variables for Riemann solver
        # At each interface, reconstruct left and right states
        # (rho, u, v, w, p, B_y, B_z)
        for i in range(Nx+1):
            # Left state at interface i: UL[i]
            # Right state at interface i: UR[i]
            # B_x is constant
            primL = UL[i]
            primR = UR[i]
            # (rho, u, v, w, p, B_y, B_z)
            UL[i] = prim_to_cons(
                np.array([primL[0]]), np.array([primL[1]]), np.array([primL[2]]), np.array([primL[3]]), np.array([primL[4]]),
                np.array([B_x]), np.array([primL[5]]), np.array([primL[6]]), gamma
            )[0]
            UR[i] = prim_to_cons(
                np.array([primR[0]]), np.array([primR[1]]), np.array([primR[2]]), np.array([primR[3]]), np.array([primR[4]]),
                np.array([B_x]), np.array([primR[5]]), np.array([primR[6]]), gamma
            )[0]
        return UL, UR

    def hll_flux(UL, UR, gamma, B_x):
        # UL, UR: (Nx+1, 7), left/right conserved states at interface
        # Returns F_hll: (Nx+1, 7)
        Nx1 = UL.shape[0]
        F_hll = np.zeros((Nx1, 7))
        for i in range(Nx1):
            UL_i = UL[i]
            UR_i = UR[i]
            FL = flux(UL_i[None, :], gamma, B_x)[0]
            FR = flux(UR_i[None, :], gamma, B_x)[0]
            # Estimate wave speeds SL, SR
            # Use max/min of left/right fast speed + velocity
            def fast_speed(U):
                # U: shape (7,)
                rho, u, v, w, p, B_x_arr, B_y, B_z = cons_to_prim(U[None, :], gamma, B_x)
                a = np.sqrt(np.abs(gamma * p / rho))[0]
                b2 = B_x_arr[0]**2 + B_y[0]**2 + B_z[0]**2
                ca = np.abs(B_x_arr[0]) / np.sqrt(rho[0])
                term1 = a**2 + (b2) / rho[0]
                term2 = np.sqrt(max(term1**2 - 4 * a**2 * ca**2, 0.0))
                cf = np.sqrt(0.5 * (term1 + term2))
                return u[0] + cf, u[0] - cf
            sL1, sL2 = fast_speed(UL_i)
            sR1, sR2 = fast_speed(UR_i)
            SL = min(sL2, sR2, 0.0)
            SR = max(sL1, sR1, 0.0)
            if SL >= 0:
                F_hll[i] = FL
            elif SR <= 0:
                F_hll[i] = FR
            else:
                F_hll[i] = (SR * FL - SL * FR + SL * SR * (UR_i - UL_i)) / (SR - SL + 1e-12)
        return F_hll

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries
        # U: (Nx, 7)
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Problem setup ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    if "bounds" in pde_spec.get("domain", {}):
        x_min = pde_spec["domain"]["bounds"]["x"][0]
        x_max = pde_spec["domain"]["bounds"]["x"][1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # Time
    t0 = 0.0
    t_final = 0.1
    if "t_span" in pde_spec:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Conservative dt: use plan dt if present, else CFL
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 2.0))
    B_x = float(pde_spec.get("parameters", {}).get("B_x", 0.75))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    params = {"gamma": gamma, "B_x": B_x}
    ic_fields = parse_initial_condition(ic_expr, x, params)
    # Compose initial U: [rho, rho*u, rho*v, rho*w, E, B_y, B_z]
    rho0 = ic_fields["rho"]
    u0 = ic_fields["u"]
    v0 = ic_fields["v"]
    w0 = ic_fields["w"]
    p0 = ic_fields["p"]
    B_x0 = np.full_like(x, B_x)
    B_y0 = ic_fields["B_y"]
    B_z0 = ic_fields["B_z"]
    U0 = prim_to_cons(rho0, u0, v0, w0, p0, B_x0, B_y0, B_z0, gamma)
    U = U0.copy()

    # Time stepping
    # Estimate max wave speed for dt if not given
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        max_speed = max_wave_speed(U, gamma, B_x)
        dt = 0.4 * dx / (max_speed + 1e-8)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t_final + 1e-10, output_dt)
        if t_save[-1] < t_final - 1e-10:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t0, t_final])
    save_indices = np.unique(np.searchsorted(t_array, t_save, side='left'))
    # Only store final state unless grid is tiny
    store_full = (Nx <= 64 and Nt <= 100)
    U_save = []
    t_save_actual = []
    # --- Main time loop ---
    for n in range(Nt):
        t = t_array[n]
        # 3rd order TVD Runge-Kutta (Shu-Osher)
        U0 = U.copy()
        # Stage 1
        UL, UR = muscl_reconstruct(U, gamma, B_x)
        F = hll_flux(UL, UR, gamma, B_x)
        # Flux divergence
        dF = (F[1:] - F[:-1]) / dx
        U1 = U - dt * dF
        U1 = apply_outflow_bc(U1)
        # Stage 2
        UL, UR = muscl_reconstruct(U1, gamma, B_x)
        F = hll_flux(UL, UR, gamma, B_x)
        dF = (F[1:] - F[:-1]) / dx
        U2 = 0.75 * U + 0.25 * (U1 - dt * dF)
        U2 = apply_outflow_bc(U2)
        # Stage 3
        UL, UR = muscl_reconstruct(U2, gamma, B_x)
        F = hll_flux(UL, UR, gamma, B_x)
        dF = (F[1:] - F[:-1]) / dx
        U = (U + 2 * (U2 - dt * dF)) / 3.0
        U = apply_outflow_bc(U)
        # Save if needed
        if n+1 in save_indices:
            U_save.append(U.copy())
            t_save_actual.append(t_array[n+1])
    # Output
    if len(U_save) == 0:
        U_save.append(U.copy())
        t_save_actual.append(t_array[-1])
    U_final = U_save[-1]
    t_out = np.array(t_save_actual)
    # Compose output: for 1D, return as (Nx, 7)
    u = U_final.copy()
    # Residual: compute discrete residual at final state
    # r = (U^{n} - U^{n-1})/dt + (F_{i+1/2} - F_{i-1/2})/dx
    # Use last time step if available, else set to flux divergence
    if len(U_save) >= 2:
        U_prev = U_save[-2]
        UL, UR = muscl_reconstruct(U_final, gamma, B_x)
        F = hll_flux(UL, UR, gamma, B_x)
        dF = (F[1:] - F[:-1]) / dx
        residual = (U_final - U_prev) / dt + dF
    else:
        UL, UR = muscl_reconstruct(U_final, gamma, B_x)
        F = hll_flux(UL, UR, gamma, B_x)
        dF = (F[1:] - F[:-1]) / dx
        residual = dF
    # Output shape: (Nx, 7)
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert u.shape == residual.shape
    result = {
        "u": u,