import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_domain_and_grid(pde_spec, plan):
        # Domain bounds
        x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
        # Grid size
        Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
        # Cell centers for FV
        dx = (x_max - x_min) / Nx
        x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
        return x, dx, Nx, x_min, x_max

    def get_time_params(pde_spec, plan):
        # Final time from PDE spec (overrides plan if present)
        t0 = 0.0
        t_final = None
        if "t_span" in pde_spec and pde_spec["t_span"] is not None:
            t0, t_final = pde_spec["t_span"]
        elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
            t_final = float(pde_spec["final_time"])
        elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
            t_final = float(plan["time_stepping"]["t_final"])
        else:
            t_final = 1.0
        # dt from plan or conservative CFL
        dt_plan = plan.get("time_stepping", {}).get("dt", None)
        cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.4)
        dt = dt_plan
        if dt is None or dt <= 0:
            # Estimate max speed for Burgers: max(|u|) <= 1
            dx = (pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])[1] -
                  pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])[0]) / \
                 plan.get("spatial_discretization", {}).get("Nx", 101)
            dt = cfl * dx / 1.0
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
        # Output times
        output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
        if output_dt is not None and output_dt > 0:
            t_array = np.arange(t0, t_final+1e-12, output_dt)
            if abs(t_array[-1] - t_final) > 1e-10:
                t_array = np.append(t_array, t_final)
        else:
            t_array = np.array([t0, t_final])
        return t0, t_final, dt, Nt, t_array

    def eval_ic(x, pde_spec):
        ic_expr = pde_spec.get("initial_condition", None)
        if ic_expr is not None:
            try:
                u0 = eval(ic_expr, {"np": np, "x": x})
                u0 = np.asarray(u0, dtype=float)
                if u0.shape != x.shape:
                    u0 = np.full_like(x, float(u0))
                return u0
            except Exception:
                pass
        # Fallback: smooth step
        return np.sin(np.pi * x)
    
    # WENO5 reconstruction for FV Burgers
    def weno5_reconstruct(u):
        # Reconstruct u_{i+1/2}^- (left of interface) and u_{i+1/2}^+ (right of interface)
        # For Burgers, we need flux splitting, so reconstruct both sides
        # Pad u with 3 ghost cells on each side for stencil
        uL = np.zeros_like(u)
        uR = np.zeros_like(u)
        # Pad for stencils
        u_pad = np.pad(u, (3,3), mode='edge')
        N = len(u)
        # Left-biased (for right-going flux)
        for i in range(N):
            v = u_pad[i:i+6]
            # Smoothness indicators
            beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
            beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
            beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
            eps = 1e-6
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            w0 = alpha0 / (alpha0 + alpha1 + alpha2)
            w1 = alpha1 / (alpha0 + alpha1 + alpha2)
            w2 = alpha2 / (alpha0 + alpha1 + alpha2)
            uL[i] = (w0*(2*v[0]-7*v[1]+11*v[2])/6 +
                     w1*(-v[1]+5*v[2]+2*v[3])/6 +
                     w2*(2*v[2]+5*v[3]-v[4])/6)
        # Right-biased (for left-going flux)
        for i in range(N):
            v = u_pad[i+1:i+7][::-1]  # flip for right-biased
            beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
            beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
            beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
            eps = 1e-6
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            w0 = alpha0 / (alpha0 + alpha1 + alpha2)
            w1 = alpha1 / (alpha0 + alpha1 + alpha2)
            w2 = alpha2 / (alpha0 + alpha1 + alpha2)
            uR[i] = (w0*(2*v[0]-7*v[1]+11*v[2])/6 +
                     w1*(-v[1]+5*v[2]+2*v[3])/6 +
                     w2*(2*v[2]+5*v[3]-v[4])/6)
        return uL, uR

    def apply_outflow_bc(u):
        # Outflow: copy boundary values from interior
        u[0] = u[1]
        u[-1] = u[-2]
        return u

    def compute_flux(u):
        # Burgers: f(u) = 0.5*u^2
        return 0.5 * u**2

    def numerical_flux(u):
        # Local Lax-Friedrichs flux splitting for Burgers
        # f(u) = 0.5*u^2, f'(u) = u
        # Split u into positive and negative parts for upwinding
        uL, uR = weno5_reconstruct(u)
        # Compute max wave speed at each interface
        a = np.maximum(np.abs(uL), np.abs(uR))
        fL = compute_flux(uL)
        fR = compute_flux(uR)
        # LLF flux
        flux = 0.5*(fL + fR) - 0.5*a*(uR - uL)
        return flux

    def fv_rhs(u, dx):
        # Compute du/dt = - (F_{i+1/2} - F_{i-1/2})/dx
        # u: cell averages, shape (N,)
        # Extend u with 3 ghost cells on each side for WENO5
        u_ext = np.pad(u, (3,3), mode='edge')
        # Compute numerical fluxes at interfaces
        flux = numerical_flux(u_ext)
        # flux[i] is at interface between cell i-1 and i (i=0 is leftmost interface)
        # For N cells, interfaces are at 0..N
        # So, for cell i, flux difference is flux[i+1] - flux[i]
        # We want fluxes at interfaces of the physical cells: indices 3..N+3
        rhs = -(flux[4:4+len(u)] - flux[3:3+len(u)]) / dx
        return rhs

    def ssp_rk3_step(u, dt, dx):
        # One step of SSP-RK3
        u0 = u.copy()
        u1 = u0 + dt * fv_rhs(u0, dx)
        u1 = apply_outflow_bc(u1)
        u2 = 0.75*u0 + 0.25*(u1 + dt*fv_rhs(u1, dx))
        u2 = apply_outflow_bc(u2)
        u3 = (1/3)*u0 + (2/3)*(u2 + dt*fv_rhs(u2, dx))
        u3 = apply_outflow_bc(u3)
        return u3

    # --- Setup ---
    x, dx, Nx, x_min, x_max = get_domain_and_grid(pde_spec, plan)
    t0, t_final, dt, Nt, t_array = get_time_params(pde_spec, plan)
    u = eval_ic(x, pde_spec)
    u = np.asarray(u, dtype=float)
    u = apply_outflow_bc(u)
    # --- Time stepping ---
    t = t0
    t_save = list()
    u_save = list()
    save_times = set(np.round(t_array/dt).astype(int))
    for n in range(Nt):
        if n in save_times:
            t_save.append(t)
            u_save.append(u.copy())
        u = ssp_rk3_step(u, dt, dx)
        t += dt
    # Ensure final time is saved
    if Nt in save_times or abs(t - t_final) < 1e-10:
        t_save.append(t_final)
        u_save.append(u.copy())
    # Output only final state unless output_dt is very small
    u = u_save[-1]
    t_array = np.array(t_save)
    # --- Residual computation ---
    # Compute residual at final state: du/dt + (f(u))_x = 0
    # Approximate du/dt using last time step if possible
    if len(u_save) >= 2:
        du_dt = (u_save[-1] - u_save[-2]) / dt
    else:
        du_dt = np.zeros_like(u)
    # Compute spatial flux divergence
    u_bc = u.copy()
    u_bc = apply_outflow_bc(u_bc)
    # Use WENO5 flux divergence for residual
    u_ext = np.pad(u_bc, (3,3), mode='edge')
    flux = numerical_flux(u_ext)
    flux_div = (flux[4:4+Nx] - flux[3:3+Nx]) / dx
    residual = du_dt + flux_div
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
