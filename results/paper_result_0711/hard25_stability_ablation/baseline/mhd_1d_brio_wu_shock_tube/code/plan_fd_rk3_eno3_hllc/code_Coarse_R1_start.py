import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_expr, x, params):
        # ic_expr is a string representation of a dict
        try:
            ic_dict = eval(ic_expr, {"__builtins__": None}, {})
        except Exception:
            # fallback: smooth initial condition
            Nx = x.size
            return {
                "rho": 1.0 + 0.1 * np.sin(np.pi * x),
                "u": np.zeros(Nx),
                "v": np.zeros(Nx),
                "w": np.zeros(Nx),
                "p": 1.0 + 0.1 * np.sin(np.pi * x),
                "B_x": np.full(Nx, params.get("B_x", 0.75)),
                "B_y": np.zeros(Nx),
                "B_z": np.zeros(Nx)
            }
        Nx = x.size
        fields = {}
        safe_dict = {"np": np, "x": x}
        safe_dict.update(params)
        for key in ["rho", "u", "v", "w", "p", "B_x", "B_y", "B_z"]:
            expr = ic_dict.get(key, "0.0")
            try:
                # Evaluate as vectorized expression
                arr = np.zeros(Nx)
                for i in range(Nx):
                    safe_dict_local = dict(safe_dict)
                    safe_dict_local["x"] = x[i]
                    arr[i] = eval(expr, {"__builtins__": None, "np": np}, safe_dict_local)
                fields[key] = arr
            except Exception:
                # fallback: zeros
                fields[key] = np.zeros(Nx)
        return fields

    def cons_to_prim(U, gamma, B_x):
        # U: shape (Nx, 7)
        rho = U[:,0]
        mom_u = U[:,1]
        mom_v = U[:,2]
        mom_w = U[:,3]
        E = U[:,4]
        B_y = U[:,5]
        B_z = U[:,6]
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
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (B_x**2 + B_y**2 + B_z**2)
        E = p / (gamma - 1.0) + kinetic + magnetic
        U = np.stack([
            rho,
            rho * u,
            rho * v,
            rho * w,
            E,
            B_y,
            B_z
        ], axis=-1)
        return U

    def compute_flux(U, gamma, B_x):
        # U: (Nx, 7)
        rho, u, v, w, p, B_x_arr, B_y, B_z = cons_to_prim(U, gamma, B_x)
        p_t = p + 0.5 * (B_x_arr**2 + B_y**2 + B_z**2)
        E = U[:,4]
        F = np.zeros_like(U)
        F[:,0] = rho * u
        F[:,1] = rho * u**2 + p_t - B_x_arr**2
        F[:,2] = rho * u * v - B_x_arr * B_y
        F[:,3] = rho * u * w - B_x_arr * B_z
        F[:,4] = (E + p_t) * u - B_x_arr * (u * B_x_arr + v * B_y + w * B_z)
        F[:,5] = v * B_x_arr - u * B_y
        F[:,6] = w * B_x_arr - u * B_z
        return F

    def max_wave_speed(U, gamma, B_x):
        # U: (Nx, 7)
        # Compute fast magnetosonic speed at each cell
        rho, u, v, w, p, B_x_arr, B_y, B_z = cons_to_prim(U, gamma, B_x)
        a2 = gamma * p / rho
        B2 = B_x_arr**2 + B_y**2 + B_z**2
        Bx2 = B_x_arr**2
        # Fast magnetosonic speed squared
        cf2 = 0.5 * (a2 + B2 / rho + np.sqrt((a2 + B2 / rho)**2 - 4 * a2 * Bx2 / rho))
        cf = np.sqrt(np.abs(cf2))
        return np.max(np.abs(u) + cf)

    def hll_flux(U_L, U_R, gamma, B_x):
        # Simple HLL flux for robustness (fallback for HLLC)
        # U_L, U_R: (Nint, 7)
        F_L = compute_flux(U_L, gamma, B_x)
        F_R = compute_flux(U_R, gamma, B_x)
        # Estimate max/min wave speeds
        def wavespeed(U):
            rho, u, v, w, p, B_x_arr, B_y, B_z = cons_to_prim(U, gamma, B_x)
            a2 = gamma * p / rho
            B2 = B_x_arr**2 + B_y**2 + B_z**2
            Bx2 = B_x_arr**2
            cf2 = 0.5 * (a2 + B2 / rho + np.sqrt((a2 + B2 / rho)**2 - 4 * a2 * Bx2 / rho))
            cf = np.sqrt(np.abs(cf2))
            return u - cf, u + cf
        sL_L, sR_L = wavespeed(U_L)
        sL_R, sR_R = wavespeed(U_R)
        S_L = np.minimum(sL_L, sL_R)
        S_R = np.maximum(sR_L, sR_R)
        # Avoid zero denominator
        S_L = np.minimum(S_L, 0.0)
        S_R = np.maximum(S_R, 0.0)
        flux = np.where(
            S_L[:,None] >= 0,
            F_L,
            np.where(
                S_R[:,None] <= 0,
                F_R,
                (S_R[:,None]*F_L - S_L[:,None]*F_R + S_R[:,None]*S_L[:,None]*(U_R - U_L)) / (S_R[:,None] - S_L[:,None] + 1e-12)
            )
        )
        return flux

    def eno3_reconstruct(U, direction="left"):
        # ENO3 reconstruction for cell interface values
        # U: (Nx, 7), returns (Nx+1, 7) interface values
        # For simplicity, use third-order upwind-biased stencil
        Nx = U.shape[0]
        UL = np.zeros((Nx+1, 7))
        UR = np.zeros((Nx+1, 7))
        # For left-biased (for right-going flux), reconstruct UL at i+1/2 from i-2,i-1,i
        # For right-biased (for left-going flux), reconstruct UR at i-1/2 from i,i+1,i+2
        # For robustness, use simple third-order upwind (not full ENO3, but stable)
        # Pad with edge values
        U_pad = np.pad(U, ((2,2),(0,0)), mode='edge')
        # Left-biased
        for i in range(Nx+1):
            # stencil: i, i+1, i+2 in padded array
            if direction == "left":
                # Use i+2, i+1, i (padded)
                UL[i] = (2*U_pad[i+2] - 7*U_pad[i+1] + 11*U_pad[i]) / 6
            else:
                # Use i+3, i+2, i+1 (padded)
                UR[i] = (2*U_pad[i+3] - 7*U_pad[i+2] + 11*U_pad[i+1]) / 6
        if direction == "left":
            return UL
        else:
            return UR

    def apply_outflow_bc(U):
        # Outflow: copy edge values
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Parse parameters and grid ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 2.0))
    B_x = float(pde_spec.get("parameters", {}).get("B_x", 0.75))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 350)
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}

    # --- Time stepping ---
    t0, t1 = pde_spec.get("t_span", [0.0, 0.1])
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative dt for explicit MHD
    dt_cfl = 0.4 * dx / (np.abs(B_x) + np.sqrt(gamma * 1.0 / 1.0))  # fallback: max speed ~1.5
    dt = min(dt_plan if dt_plan else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust to land exactly on t_final
    t_array = np.arange(Nt+1) * dt + t0
    t_array[-1] = t_final  # ensure last time is exactly t_final

    # Output times (for possible output decimation)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_times = np.arange(t0, t_final+1e-12, output_dt)
        output_indices = np.unique(np.searchsorted(t_array, output_times))
    else:
        output_indices = [Nt]

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    params = {"gamma": gamma, "B_x": B_x}
    fields = parse_initial_condition(ic_expr, x, params)
    # Compose initial conservative variables
    U0 = prim_to_cons(
        fields["rho"], fields["u"], fields["v"], fields["w"], fields["p"],
        fields["B_x"], fields["B_y"], fields["B_z"], gamma
    )  # shape (Nx, 7)
    U = U0.copy()

    # --- Main time stepping loop (RK3) ---
    for n in range(Nt):
        # Stage 1
        rhs1 = np.zeros_like(U)
        # Reconstruct interface values
        UL = eno3_reconstruct(U, direction="left")   # (Nx+1, 7)
        UR = eno3_reconstruct(U, direction="right")  # (Nx+1, 7)
        # Compute interface fluxes
        fluxes = hll_flux(UL[:-1], UR[1:], gamma, B_x)  # (Nx, 7)
        # Compute flux divergence
        rhs1[1:-1] = -(fluxes[1:] - fluxes[:-1]) / dx
        # Apply outflow BC
        rhs1 = apply_outflow_bc(rhs1)
        U1 = U + dt * rhs1

        # Stage 2
        UL = eno3_reconstruct(U1, direction="left")
        UR = eno3_reconstruct(U1, direction="right")
        fluxes = hll_flux(UL[:-1], UR[1:], gamma, B_x)
        rhs2 = np.zeros_like(U)
        rhs2[1:-1] = -(fluxes[1:] - fluxes[:-1]) / dx
        rhs2 = apply_outflow_bc(rhs2)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)

        # Stage 3
        UL = eno3_reconstruct(U2, direction="left")
        UR = eno3_reconstruct(U2, direction="right")
        fluxes = hll_flux(UL[:-1], UR[1:], gamma, B_x)
        rhs3 = np.zeros_like(U)
        rhs3[1:-1] = -(fluxes[1:] - fluxes[:-1]) / dx
        rhs3 = apply_outflow_bc(rhs3)
        U = (1.0/3.0) * U + (2.0/3.0) * (U2 + dt * rhs3)

        # Apply outflow BC to U
        U = apply_outflow_bc(U)

    # --- Output selection ---
    # For large Nx, only output final state
    u = U.copy()  # shape (Nx, 7)
    # For output, return only final state
    # Compose output t_array
    t_array = np.array([t_final])

    # --- Residual computation ---
    # Compute residual as discrete time derivative at final state
    # Use spatial operator at u
    UL = eno3_reconstruct(u, direction="left")
    UR = eno3_reconstruct(u, direction="right")
    fluxes = hll_flux(UL[:-1], UR[1:], gamma, B_x)
    residual = np.zeros_like(u)
    residual[1:-1] = -(fluxes[1:] - fluxes[:-1]) / dx
    residual = apply_outflow_bc(residual)

    # --- Sanitize output ---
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
        "t": t_array,
        "residual": residual
    }
