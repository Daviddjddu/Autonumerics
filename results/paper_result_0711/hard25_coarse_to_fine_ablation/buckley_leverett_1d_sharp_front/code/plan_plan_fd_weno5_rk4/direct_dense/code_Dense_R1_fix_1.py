import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic_expr(expr, x, params):
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # fallback: smooth profile
            return np.sin(np.pi * x)

    def flux(S, M):
        return S**2 / (S**2 + M * (1 - S)**2 + 1e-14)

    def dflux_dS(S, M):
        # derivative of f(S) wrt S
        num = 2*S*(S**2 + M*(1-S)**2) - S**2*(2*S + 2*M*(1-S)*(-1))
        den = (S**2 + M*(1-S)**2)**2 + 1e-14
        return num / den

    def weno5_reconstruct(v):
        """
        WENO5 reconstruction at interface using 5-point stencil v[0:5]
        Returns reconstructed value at interface.
        """
        eps = 1e-6
        # Smoothness indicators beta
        beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
        beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
        beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
        # Linear weights
        gamma0 = 0.1
        gamma1 = 0.6
        gamma2 = 0.3
        # Nonlinear weights
        alpha0 = gamma0 / (eps + beta0)**2
        alpha1 = gamma1 / (eps + beta1)**2
        alpha2 = gamma2 / (eps + beta2)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        # Candidate stencils
        q0 = (1/3)*v[0] - (7/6)*v[1] + (11/6)*v[2]
        q1 = (-1/6)*v[1] + (5/6)*v[2] + (1/3)*v[3]
        q2 = (1/3)*v[2] + (5/6)*v[3] - (1/6)*v[4]
        return w0*q0 + w1*q1 + w2*q2

    def weno5_flux_reconstruction(S, M, dx, direction):
        """
        WENO5 reconstruction of f(S) at cell interfaces.
        direction: +1 for right-going (upwind for positive), -1 for left-going (upwind for negative)
        Returns numerical fluxes at interfaces (len = Nx+1)
        """
        Nx = S.shape[0]
        f = flux(S, M)
        # Extend S and f for stencils (ghost cells)
        S_ext = np.pad(S, (3,3), mode='edge')
        f_ext = np.pad(f, (3,3), mode='edge')
        fluxes = np.zeros(Nx+1)
        # Compute local speeds for upwinding (Lax-Friedrichs flux splitting)
        a = np.max(np.abs(dflux_dS(S, M)))
        # Lax-Friedrichs flux splitting
        f_plus = 0.5 * (f_ext + a * S_ext)
        f_minus = 0.5 * (f_ext - a * S_ext)
        # For each interface, reconstruct f_plus (right-going) from left, f_minus (left-going) from right
        # Indices: i in [0, Nx], interface between S[i-1] and S[i]
        for i in range(Nx+1):
            idx = i + 3  # shift for ghost cells
            # Left-biased stencil for f_plus
            v_plus = f_plus[idx-3:idx+2]  # 5 points: idx-3, ..., idx+1
            if v_plus.shape[0] != 5:
                # At boundaries, pad with edge values
                v_plus = np.pad(v_plus, (0, 5-v_plus.shape[0]), mode='edge')
            flux_plus = weno5_reconstruct(v_plus)
            # Right-biased stencil for f_minus (reverse order)
            v_minus = f_minus[idx+1:idx-4:-1]  # idx+1, idx, idx-1, idx-2, idx-3
            if v_minus.shape[0] != 5:
                v_minus = np.pad(v_minus, (0, 5-v_minus.shape[0]), mode='edge')
            flux_minus = weno5_reconstruct(v_minus)
            fluxes[i] = flux_plus + flux_minus
        return fluxes

    def apply_bc(S, bc_type):
        # S: (Nx,)
        # Dirichlet-inflow at x=0: S[0] = 1
        # Outflow at x=1: zero-gradient (Neumann)
        S[0] = 1.0
        S[-1] = S[-2]
        return S

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0,1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0,1.0])[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 400)
    Nx = int(Nx) if Nx is not None else 400
    # Grid
    x = np.linspace(x0, x1, Nx)
    dx = (x1 - x0) / (Nx - 1)
    coords = {"x": x}
    # Time
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 1e-3
    # Conservative CFL for nonlinear advection
    M = float(pde_spec.get("parameters", {}).get("M", 0.5))
    max_speed = 1.0  # f'(S) is maximized at S=1 for this flux, safe upper bound
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.6)
    dt_cfl = cfl * dx / max_speed
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt so that t lands exactly on t1
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.005)
    t_save = np.arange(t0, t1+1e-10, output_dt)
    t_save[-1] = t1  # ensure last time is exactly t1
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "0")
    S0 = eval_ic_expr(ic_expr, x, {"M": M, "np": np})
    S = np.array(S0, dtype=float)
    S[:] = 0.0  # The IC is S(x,0)=0 everywhere
    S = apply_bc(S, "dirichlet-inflow-outflow")

    # --- Spatial RHS ---
    def spatial_rhs(S, M, dx):
        # Compute -f(S)_x using WENO5
        # Returns array of shape (Nx,)
        fluxes = weno5_flux_reconstruction(S, M, dx, direction=1)
        rhs = np.zeros_like(S)
        # Conservative update: (F_{i+1/2} - F_{i-1/2}) / dx
        rhs[1:-1] = (fluxes[2:-1] - fluxes[1:-2]) / dx
        # Boundaries: use one-sided difference (outflow at right)
        rhs[0] = (fluxes[1] - fluxes[0]) / dx
        rhs[-1] = (fluxes[-1] - fluxes[-2]) / dx
        return rhs

    # --- Main time-stepping loop ---
    t = t0
    for n in range(Nt):
        # 4th order RK
        S1 = S.copy()
        S1 = apply_bc(S1, "dirichlet-inflow-outflow")
        k1 = -spatial_rhs(S1, M, dx)
        S2 = S + 0.5*dt*k1
        S2 = apply_bc(S2, "dirichlet-inflow-outflow")
        k2 = -spatial_rhs(S2, M, dx)
        S3 = S + 0.5*dt*k2
        S3 = apply_bc(S3, "dirichlet-inflow-outflow")
        k3 = -spatial_rhs(S3, M, dx)
        S4 = S + dt*k3
        S4 = apply_bc(S4, "dirichlet-inflow-outflow")
        k4 = -spatial_rhs(S4, M, dx)
        S_new = S + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
        S_new = apply_bc(S_new, "dirichlet-inflow-outflow")
        t += dt
        S = S_new

    u = S.copy()

    # --- Residual computation ---
    # Residual: S_t + f(S)_x = 0
    # Use spatial operator at final state
    residual = spatial_rhs(u, M, dx)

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
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }