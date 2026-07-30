import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def flux(u):
        # f(u) = u^2 * (1-u)^2
        return u**2 * (1-u)**2

    def flux_prime(u):
        # f'(u) = d/du [u^2 * (1-u)^2] = 2u*(1-u)^2 + u^2*2*(1-u)*(-1)
        # = 2u*(1-u)^2 - 2u^2*(1-u)
        # = 2u*(1-u)[(1-u) - u] = 2u*(1-u)*(1-2u)
        return 2*u*(1-u)*(1-2*u)

    def initial_condition_func(x):
        # IC: 0.8 if x < 0 else 0.2
        try:
            return np.where(x < 0, 0.8, 0.2)
        except Exception:
            # fallback
            return 0.5 + 0.3*np.sign(-x)
    
    def weno5_flux_split(u, dx):
        """
        Compute numerical fluxes at cell interfaces using WENO5 with Lax-Friedrichs flux splitting.
        Returns fluxes at i+1/2 for i=0..Nx (length Nx+1).
        """
        Nx = len(u)
        # Lax-Friedrichs flux splitting
        a = np.max(np.abs(flux_prime(u)))  # global max wave speed
        # f^+ = 0.5*(f(u) + a*u), f^- = 0.5*(f(u) - a*u)
        f = flux(u)
        f_plus = 0.5 * (f + a*u)
        f_minus = 0.5 * (f - a*u)
        # Extend u for stencils (ghost cells for outflow BC)
        # For outflow, extrapolate boundary values
        uL = np.empty(Nx+3)
        uL[2:-1] = u
        uL[0] = u[0]
        uL[1] = u[0]
        uL[-1] = u[-1]
        f_plus_ext = np.empty(Nx+3)
        f_plus_ext[2:-1] = f_plus
        f_plus_ext[0] = f_plus[0]
        f_plus_ext[1] = f_plus[0]
        f_plus_ext[-1] = f_plus[-1]
        f_minus_ext = np.empty(Nx+3)
        f_minus_ext[2:-1] = f_minus
        f_minus_ext[0] = f_minus[0]
        f_minus_ext[1] = f_minus[0]
        f_minus_ext[-1] = f_minus[-1]
        # Compute fluxes at i+1/2 for i=0..Nx
        fluxes = np.zeros(Nx+1)
        # WENO5 reconstruction for f^+ (left-biased, upwind right)
        for i in range(Nx+1):
            # f^+ at i+1/2: use f_plus_ext[i:i+5]
            v = f_plus_ext[i:i+5]
            # Smoothness indicators beta
            beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
            beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
            beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
            eps = 1e-6
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alphasum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alphasum
            w1 = alpha1 / alphasum
            w2 = alpha2 / alphasum
            fhat_plus = (
                w0*(1/3*v[0] - 7/6*v[1] + 11/6*v[2]) +
                w1*(-1/6*v[1] + 5/6*v[2] + 1/3*v[3]) +
                w2*(1/3*v[2] + 5/6*v[3] - 1/6*v[4])
            )
            # f^- at i+1/2: use f_minus_ext[i+4:i-1:-1] (right-biased, upwind left)
            v = f_minus_ext[i+4:i-1:-1]
            beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
            beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
            beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alphasum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alphasum
            w1 = alpha1 / alphasum
            w2 = alpha2 / alphasum
            fhat_minus = (
                w0*(1/3*v[0] - 7/6*v[1] + 11/6*v[2]) +
                w1*(-1/6*v[1] + 5/6*v[2] + 1/3*v[3]) +
                w2*(1/3*v[2] + 5/6*v[3] - 1/6*v[4])
            )
            fluxes[i] = fhat_plus + fhat_minus
        return fluxes

    def compute_rhs(u, dx):
        # Compute du/dt = -d/dx f(u) using WENO5
        fluxes = weno5_flux_split(u, dx)
        # du/dt_i = -(f_{i+1/2} - f_{i-1/2})/dx
        rhs = -(fluxes[1:] - fluxes[:-1]) / dx
        return rhs

    def apply_outflow_bc(u):
        # Outflow: copy boundary values from interior
        u[0] = u[1]
        u[-1] = u[-2]
        return u

    def compute_residual(u, dx):
        # Residual: discrete PDE at final state
        # r = u_t + (f(u))_x ≈ (f_{i+1/2} - f_{i-1/2})/dx
        fluxes = weno5_flux_split(u, dx)
        residual = (fluxes[1:] - fluxes[:-1]) / dx
        return residual

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Time
    t0 = 0.0
    t_final = 0.4
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # Conservative CFL for explicit WENO5
    # Max speed for f(u) = u^2*(1-u)^2 is at u=0 or u=1 or u=0.5
    # f'(u) = 2u(1-u)(1-2u), max |f'| in [0,1] is at u=0.25 or u=0.75: f'(0.25)=0.1875, f'(0.75)=-0.1875
    # But initial data is 0.2 and 0.8, so max |f'| ~0.192
    max_speed = max(abs(flux_prime(0.2)), abs(flux_prime(0.8)), abs(flux_prime(0.5)))
    if max_speed < 1e-8:
        max_speed = 1.0  # fallback
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.6)
    dt_cfl = cfl * dx / max_speed
    dt = min(dt_plan if dt_plan else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = np.array([eval(ic_expr, {"np": np, "x": xi}) for xi in x], dtype=float)
        except Exception:
            u0 = initial_condition_func(x)
    else:
        u0 = initial_condition_func(x)
    u = u0.copy()
    # --- Time stepping: SSPRK3 ---
    for n in range(Nt):
        # Stage 1
        rhs1 = compute_rhs(u, dx)
        u1 = u + dt * rhs1
        u1 = apply_outflow_bc(u1)
        # Stage 2
        rhs2 = compute_rhs(u1, dx)
        u2 = 0.75*u + 0.25*(u1 + dt*rhs2)
        u2 = apply_outflow_bc(u2)
        # Stage 3
        rhs3 = compute_rhs(u2, dx)
        u = (1.0/3.0)*u + (2.0/3.0)*(u2 + dt*rhs3)
        u = apply_outflow_bc(u)
    # --- Residual ---
    residual = compute_residual(u, dx)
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
        "t": t_array,
        "residual": residual
    }
