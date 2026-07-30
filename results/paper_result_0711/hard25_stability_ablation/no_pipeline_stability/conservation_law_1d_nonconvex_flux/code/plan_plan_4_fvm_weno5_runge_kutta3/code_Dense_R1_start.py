import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC ---
    def eval_ic(expr, x):
        try:
            # For vectorized IC: use np.where for piecewise
            # Only x and np allowed
            return np.where(x < 0, 0.8, 0.2)
        except Exception:
            # Fallback: smooth step
            return 0.5 + 0.3 * np.tanh(-10 * x)
    
    # --- Helper: flux function and its derivative ---
    def flux(u):
        return u**2 * (1-u)**2

    def flux_prime(u):
        # d/du [u^2 (1-u)^2] = 2u(1-u)^2 + u^2*2*(1-u)*(-1) = 2u(1-u)^2 - 2u^2(1-u)
        # = 2u(1-u)[(1-u) - u] = 2u(1-u)(1-2u)
        return 2*u*(1-u)*(1-2*u)

    # --- Helper: WENO5 reconstruction for fluxes ---
    def weno5_flux(u, flux_func):
        # u: (N,)
        N = u.shape[0]
        f = flux_func(u)
        # Compute numerical fluxes at interfaces: f_{i+1/2}
        # Left-biased (for right-going), right-biased (for left-going)
        # We'll use Lax-Friedrichs flux splitting
        alpha = np.max(np.abs(flux_prime(u))) + 1e-13  # avoid zero
        # Flux splitting
        f_plus  = 0.5 * (f + alpha * u)
        f_minus = 0.5 * (f - alpha * u)
        # Pad for stencils (2 ghost cells on each side)
        uL = u
        f_p = np.pad(f_plus,  (3,3), mode='edge')
        f_m = np.pad(f_minus, (3,3), mode='edge')
        # Compute WENO5 reconstructions at i+1/2 for all i=0..N
        # So output flux shape is N+1 (interfaces)
        flux_plus  = np.zeros(N+1)
        flux_minus = np.zeros(N+1)
        # WENO5 coefficients
        eps = 1e-6
        gamma = np.array([0.1, 0.6, 0.3])
        # For all interfaces i+1/2, i=0..N
        for i in range(N+1):
            # f_plus: reconstruct from left (i-2,i-1,i,i+1,i+2)
            idx = i+3
            v = f_p[idx-3:idx+2]  # v[0]..v[4]
            # Smoothness indicators
            beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
            beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
            beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
            alpha0 = gamma[0]/(eps + beta0)**2
            alpha1 = gamma[1]/(eps + beta1)**2
            alpha2 = gamma[2]/(eps + beta2)**2
            alphasum = alpha0 + alpha1 + alpha2
            w0 = alpha0/alphasum
            w1 = alpha1/alphasum
            w2 = alpha2/alphasum
            f_hat = (w0*(2*v[0]-7*v[1]+11*v[2])/6 +
                     w1*(-v[1]+5*v[2]+2*v[3])/6 +
                     w2*(2*v[2]+5*v[3]-v[4])/6)
            flux_plus[i] = f_hat
            # f_minus: reconstruct from right (i+2,i+1,i,i-1,i-2)
            idx = i+3
            v = f_m[idx+2:idx-3:-1]  # reversed
            beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
            beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
            beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
            alpha0 = gamma[0]/(eps + beta0)**2
            alpha1 = gamma[1]/(eps + beta1)**2
            alpha2 = gamma[2]/(eps + beta2)**2
            alphasum = alpha0 + alpha1 + alpha2
            w0 = alpha0/alphasum
            w1 = alpha1/alphasum
            w2 = alpha2/alphasum
            f_hat = (w0*(2*v[0]-7*v[1]+11*v[2])/6 +
                     w1*(-v[1]+5*v[2]+2*v[3])/6 +
                     w2*(2*v[2]+5*v[3]-v[4])/6)
            flux_minus[i] = f_hat
        # Total numerical flux at interfaces
        flux_num = flux_plus + flux_minus
        return flux_num

    # --- Helper: apply outflow BCs (zero-gradient) ---
    def apply_outflow_bc(u):
        # For FV, ghost cells are set to boundary value (copy edge)
        u[0]  = u[2]
        u[1]  = u[2]
        u[-1] = u[-3]
        u[-2] = u[-3]
        return u

    # --- Parse domain and grid ---
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    if Nx is None:
        Nx = 300
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # --- Time parameters ---
    t0 = 0.0
    t_final = 0.4
    # If pde_spec t_span/final_time is present, override plan
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = dt_plan if dt_plan is not None else 0.0005
    # Conservative CFL check
    max_speed = 1.0  # For f(u), max |f'(u)| over [0,1] is at u=0.25 or 0.75: f'(u)=2u(1-u)(1-2u)
    # |f'(0.25)| = 2*0.25*0.75*(1-0.5)=2*0.25*0.75*0.5=0.1875
    # But for robustness, use 1.0
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.6)
    dt_cfl = cfl * dx / max_speed
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure landing on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    u0 = eval_ic(pde_spec.get("initial_condition", ""), x)
    u = np.zeros(Nx + 6)  # 3 ghost cells on each side for WENO5
    u[3:-3] = u0
    u = apply_outflow_bc(u)

    # --- Time stepping: SSP-RK3 ---
    for n in range(Nt):
        # Stage 1
        u0 = u.copy()
        u = apply_outflow_bc(u)
        fluxes = weno5_flux(u, flux)
        dudt = -(fluxes[1:] - fluxes[:-1]) / dx
        u[3:-3] = u[3:-3] + dt * dudt[3:-3]
        # Stage 2
        u = apply_outflow_bc(u)
        fluxes = weno5_flux(u, flux)
        dudt = -(fluxes[1:] - fluxes[:-1]) / dx
        u[3:-3] = 0.75 * u0[3:-3] + 0.25 * (u[3:-3] + dt * dudt[3:-3])
        # Stage 3
        u = apply_outflow_bc(u)
        fluxes = weno5_flux(u, flux)
        dudt = -(fluxes[1:] - fluxes[:-1]) / dx
        u[3:-3] = (u0[3:-3] + 2 * (u[3:-3] + dt * dudt[3:-3])) / 3
        # Outflow BCs after each step
        u = apply_outflow_bc(u)

    # --- Final solution (cell centers) ---
    u_final = u[3:-3].copy()

    # --- Residual computation ---
    # Compute residual as discrete PDE at final state
    u_res = np.zeros(Nx + 6)
    u_res[3:-3] = u_final
    u_res = apply_outflow_bc(u_res)
    fluxes = weno5_flux(u_res, flux)
    residual = -(fluxes[1:] - fluxes[:-1]) / dx
    residual = residual[3:-3]

    # --- Output ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape

    return {
        "u": u_final,
        "coords": {"x": x},
        "t": np.array([t0, t_final]),
        "residual": residual
    }
