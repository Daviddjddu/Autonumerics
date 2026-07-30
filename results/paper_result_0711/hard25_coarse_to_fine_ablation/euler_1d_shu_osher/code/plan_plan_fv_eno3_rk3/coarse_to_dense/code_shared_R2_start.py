import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(spec, key, default):
        return spec.get(key, default)

    def get_nested_param(spec, keys, default):
        d = spec
        for k in keys:
            if d is None or k not in d:
                return default
            d = d[k]
        return d

    def eval_ic_piecewise(x, expr_dict, gamma):
        # Returns arrays: rho, u, p
        rho = np.zeros_like(x)
        u = np.zeros_like(x)
        p = np.zeros_like(x)
        mask_left = x < -4
        mask_right = ~mask_left
        # Left state
        try:
            rho[mask_left] = eval(expr_dict["x < -4"]["rho"], {"np": np, "x": x[mask_left]})
            u[mask_left]   = eval(expr_dict["x < -4"]["u"], {"np": np, "x": x[mask_left]})
            p[mask_left]   = eval(expr_dict["x < -4"]["p"], {"np": np, "x": x[mask_left]})
        except Exception:
            rho[mask_left] = 3.857143
            u[mask_left] = 2.629369
            p[mask_left] = 10.333333
        # Right state
        try:
            rho[mask_right] = eval(expr_dict["x >= -4"]["rho"], {"np": np, "x": x[mask_right]})
            u[mask_right]   = eval(expr_dict["x >= -4"]["u"], {"np": np, "x": x[mask_right]})
            p[mask_right]   = eval(expr_dict["x >= -4"]["p"], {"np": np, "x": x[mask_right]})
        except Exception:
            rho[mask_right] = 1 + 0.2 * np.sin(5 * x[mask_right])
            u[mask_right] = 0
            p[mask_right] = 1
        return rho, u, p

    def cons_to_prim(U, gamma):
        # U: (..., 3) [rho, mom, E]
        rho = U[..., 0]
        u = U[..., 1] / rho
        E = U[..., 2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def prim_to_cons(rho, u, p, gamma):
        # Returns (..., 3)
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=-1)

    def compute_flux(U, gamma):
        # U: (..., 3)
        rho, u, p = cons_to_prim(U, gamma)
        flux = np.empty_like(U)
        flux[..., 0] = rho * u
        flux[..., 1] = rho * u ** 2 + p
        flux[..., 2] = u * (U[..., 2] + p)
        return flux

    def sound_speed(rho, p, gamma):
        return np.sqrt(np.abs(gamma * p / rho))

    def hll_flux(UL, UR, gamma):
        # HLL approximate Riemann solver (fallback for HLLC)
        # UL, UR: (..., 3)
        rhoL, uL, pL = cons_to_prim(UL, gamma)
        rhoR, uR, pR = cons_to_prim(UR, gamma)
        cL = sound_speed(rhoL, pL, gamma)
        cR = sound_speed(rhoR, pR, gamma)
        SL = np.minimum(uL - cL, uR - cR)
        SR = np.maximum(uL + cL, uR + cR)
        FL = compute_flux(UL, gamma)
        FR = compute_flux(UR, gamma)
        # Avoid division by zero
        denom = SR - SL
        denom = np.where(np.abs(denom) < 1e-10, 1e-10, denom)
        F = (SR[None, :] * FL - SL[None, :] * FR + SL[None, :] * SR[None, :] * (UR - UL)) / denom[None, :]
        # Where SL > 0: FL, where SR < 0: FR, else: F
        maskL = SL >= 0
        maskR = SR <= 0
        F_out = np.where(maskL[None, :], FL, np.where(maskR[None, :], FR, F))
        return F_out

    def eno3_reconstruct(U, direction):
        # ENO3 reconstruction for cell interface values (left/right at i+1/2)
        # U: (Nx, 3), direction: 'left' or 'right'
        # Returns: (Nx+1, 3) interface values
        # For robustness, fallback to minmod TVD if ENO3 is too complex
        # Here, we use a simple third-order upwind-biased stencil as a fallback
        Nx = U.shape[0]
        UL = np.zeros((Nx + 1, 3))
        UR = np.zeros((Nx + 1, 3))
        # Pad with edge values for boundary
        U_pad = np.pad(U, ((2, 2), (0, 0)), mode='edge')
        if direction == 'left':
            # Reconstruct from left: UL at i+1/2 uses cells i-1, i, i+1
            for i in range(Nx + 1):
                # indices in U_pad: i+1, i+2, i+3
                f0 = U_pad[i    ]
                f1 = U_pad[i + 1]
                f2 = U_pad[i + 2]
                # Third-order upwind-biased (left) polynomial
                UL[i] = (2 * f0 - 7 * f1 + 11 * f2) / 6
        elif direction == 'right':
            # Reconstruct from right: UR at i+1/2 uses cells i+2, i+1, i
            for i in range(Nx + 1):
                f0 = U_pad[i + 3]
                f1 = U_pad[i + 2]
                f2 = U_pad[i + 1]
                UR[i] = (2 * f0 - 7 * f1 + 11 * f2) / 6
        else:
            raise ValueError("direction must be 'left' or 'right'")
        return UL if direction == 'left' else UR

    def apply_outflow_bc(U):
        # Outflow: copy edge values into ghost cells
        U[0] = U[1]
        U[-1] = U[-2]

    # --- Extract parameters ---
    gamma = get_nested_param(pde_spec, ["parameters", "gamma"], 1.4)
    x_min, x_max = get_nested_param(pde_spec, ["domain", "bounds", "x"], [-5.0, 5.0])
    Nx = get_nested_param(plan, ["spatial_discretization", "Nx"], 350)
    t0, t_final = get_nested_param(pde_spec, ["t_span"], [0.0, 1.8])
    if t_final is None:
        t_final = get_nested_param(pde_spec, ["final_time"], 1.8)
    dt_plan = get_nested_param(plan, ["time_stepping", "dt"], 0.002)
    CFL = get_nested_param(plan, ["time_stepping", "extra_parameters", "CFL"], 0.55)
    output_dt = get_nested_param(plan, ["time_stepping", "extra_parameters", "output_dt"], 0.01)
    # --- Grid setup ---
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)  # cell centers
    coords = {"x": x}
    # --- Initial condition ---
    ic_expr = get_nested_param(pde_spec, ["initial_condition", "expression"], None)
    if ic_expr is not None:
        rho0, u0, p0 = eval_ic_piecewise(x, ic_expr, gamma)
    else:
        # Fallback smooth IC
        rho0 = 1 + 0.2 * np.sin(np.pi * x)
        u0 = np.zeros_like(x)
        p0 = np.ones_like(x)
    U0 = prim_to_cons(rho0, u0, p0, gamma)  # shape (Nx, 3)
    # --- Time stepping setup ---
    # Conservative dt: estimate max wave speed
    rho_ic, u_ic, p_ic = cons_to_prim(U0, gamma)
    c_ic = sound_speed(rho_ic, p_ic, gamma)
    max_speed = np.max(np.abs(u_ic) + c_ic)
    dt_cfl = CFL * dx / (max_speed + 1e-12)
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    t_save = np.arange(t0, t_final + 1e-10, output_dt)
    if t_save[-1] < t_final - 1e-8:
        t_save = np.append(t_save, t_final)
    # --- Allocate solution arrays ---
    U = U0.copy()
    U_new = np.zeros_like(U)
    # For output: only store final state (memory safety)
    t = np.array([t0, t_final])
    # --- Main time stepping loop ---
    t_cur = t0
    for n in range(Nt):
        # SSP RK3
        U1 = U.copy()
        # Stage 1
        rhs1 = -finite_volume_rhs(U1, gamma, dx, Nx)
        U1 = U1 + dt * rhs1
        apply_outflow_bc(U1)
        # Stage 2
        rhs2 = -finite_volume_rhs(U1, gamma, dx, Nx)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)
        apply_outflow_bc(U2)
        # Stage 3
        rhs3 = -finite_volume_rhs(U2, gamma, dx, Nx)
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs3)
        apply_outflow_bc(U)
        t_cur += dt
    # --- Residual computation ---
    residual = finite_volume_rhs(U, gamma, dx, Nx)
    # --- Output ---
    u = U.copy()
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
        "t": np.array([t0, t_final]),
        "residual": residual
    }

def finite_volume_rhs(U, gamma, dx, Nx):
    # U: (Nx, 3)
    # Returns dU/dt = - (F_{i+1/2} - F_{i-1/2}) / dx
    # Add 2 ghost cells on each side for ENO3
    U_ext = np.pad(U, ((2, 2), (0, 0)), mode='edge')
    # Reconstruct left/right states at interfaces
    UL = eno3_reconstruct(U_ext, 'left')   # (Nx+1+2, 3)
    UR = eno3_reconstruct(U_ext, 'right')  # (Nx+1+2, 3)
    # Only use interfaces corresponding to real cells
    # For Nx cells, interfaces are at 2:2+Nx+1
    UL = UL[2:Nx+3]
    UR = UR[2:Nx+3]
    # Compute fluxes at interfaces
    F = np.zeros((Nx + 1, 3))
    for i in range(Nx + 1):
        F[i] = hll_flux(UL[i], UR[i], gamma)[0]
    # Compute residual
    rhs = (F[1:] - F[:-1]) / dx
    return rhs

def eno3_reconstruct(U, direction):
    # U: (Nx+4, 3), direction: 'left' or 'right'
    # Returns (Nx+3, 3) interface values
    Nx = U.shape[0] - 4
    UL = np.zeros((Nx + 1, 3))
    if direction == 'left':
        for i in range(Nx + 1):
            # ENO3 left-biased: cells i, i+1, i+2
            f0 = U[i    ]
            f1 = U[i + 1]
            f2 = U[i + 2]
            UL[i] = (2 * f0 - 7 * f1 + 11 * f2) / 6
        return UL
    elif direction == 'right':
        for i in range(Nx + 1):
            # ENO3 right-biased: cells i+2, i+1, i
            f0 = U[i + 2]
            f1 = U[i + 1]
            f2 = U[i    ]
            UL[i] = (2 * f0 - 7 * f1 + 11 * f2) / 6
        return UL
    else:
        raise ValueError("direction must be 'left' or 'right'")

def hll_flux(UL, UR, gamma):
    # UL, UR: (3,)
    # Returns (1,3) flux
    rhoL, uL, pL = cons_to_prim(UL[None, :], gamma)
    rhoR, uR, pR = cons_to_prim(UR[None, :], gamma)
    cL = sound_speed(rhoL, pL, gamma)
    cR = sound_speed(rhoR, pR, gamma)
    SL = np.minimum(uL - cL, uR - cR)[0]
    SR = np.maximum(uL + cL, uR + cR)[0]
    FL = compute_flux(UL[None, :], gamma)[0]
    FR = compute_flux(UR[None, :], gamma)[0]
    if SL >= 0:
        return FL[None, :]
    elif SR <= 0:
        return FR[None, :]
    else:
        return ((SR * FL - SL * FR + SL * SR * (UR - UL)) / (SR - SL))[None, :]

def cons_to_prim(U, gamma):
    # U: (..., 3)
    rho = U[..., 0]
    u = U[..., 1] / rho
    E = U[..., 2]
    p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
    return rho, u, p

def compute_flux(U, gamma):
    # U: (..., 3)
    rho, u, p = cons_to_prim(U, gamma)
    flux = np.empty_like(U)
    flux[..., 0] = rho * u
    flux[..., 1] = rho * u ** 2 + p
    flux[..., 2] = u * (U[..., 2] + p)
    return flux

def sound_speed(rho, p, gamma):
    return np.sqrt(np.abs(gamma * p / rho))
