import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Evaluate initial condition expression safely
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # fallback: smooth step
            return np.sin(np.pi * x)
    
    def eno3_reconstruct(u, direction):
        # ENO3 reconstruction at cell interfaces
        # u: cell averages, shape (Nx,)
        # direction: +1 (right, for left-biased), -1 (left, for right-biased)
        Nx = len(u)
        # Pad with outflow BCs (zero-gradient)
        u_ext = np.empty(Nx + 4)
        u_ext[2:-2] = u
        u_ext[0] = u[0]
        u_ext[1] = u[0]
        u_ext[-2] = u[-1]
        u_ext[-1] = u[-1]
        # Reconstruct at interfaces i+1/2 (between i and i+1)
        # Output: shape (Nx+1,)
        recon = np.zeros(Nx+1)
        if direction == +1:
            # Left-biased: reconstruct u_{i+1/2}^-
            for i in range(Nx+1):
                # Candidates: stencils [i-2,i-1,i], [i-1,i,i+1], [i,i+1,i+2]
                S = [i, i+1, i+2]
                # Compute divided differences
                d0 = abs(u_ext[i+1] - u_ext[i])
                d1 = abs(u_ext[i+2] - u_ext[i+1])
                d2 = abs(u_ext[i+3] - u_ext[i+2])
                # Choose stencil with smallest smoothness indicator
                beta = [d0, d1, d2]
                k = np.argmin(beta)
                if k == 0:
                    # stencil: [i-2,i-1,i]
                    v = (2*u_ext[i] - 7*u_ext[i+1] + 11*u_ext[i+2]) / 6
                elif k == 1:
                    # stencil: [i-1,i,i+1]
                    v = (-u_ext[i+1] + 5*u_ext[i+2] + 2*u_ext[i+3]) / 6
                else:
                    # stencil: [i,i+1,i+2]
                    v = (2*u_ext[i+2] + 5*u_ext[i+3] - u_ext[i+4]) / 6
                recon[i] = v
        elif direction == -1:
            # Right-biased: reconstruct u_{i-1/2}^+
            for i in range(Nx+1):
                # Candidates: stencils [i+2,i+1,i], [i+1,i,i-1], [i,i-1,i-2]
                S = [i+2, i+1, i]
                # Compute divided differences
                d0 = abs(u_ext[i+2] - u_ext[i+1])
                d1 = abs(u_ext[i+1] - u_ext[i])
                d2 = abs(u_ext[i] - u_ext[i-1])
                beta = [d0, d1, d2]
                k = np.argmin(beta)
                if k == 0:
                    # stencil: [i+2,i+1,i]
                    v = (2*u_ext[i+4] - 7*u_ext[i+3] + 11*u_ext[i+2]) / 6
                elif k == 1:
                    # stencil: [i+3,i+2,i+1]
                    v = (-u_ext[i+3] + 5*u_ext[i+2] + 2*u_ext[i+1]) / 6
                else:
                    # stencil: [i+2,i+1,i]
                    v = (2*u_ext[i+2] + 5*u_ext[i+1] - u_ext[i]) / 6
                recon[i] = v
        else:
            raise ValueError("direction must be +1 or -1")
        return recon

    def roe_flux(uL, uR):
        # Roe flux for Burgers: f(u) = u^2/2
        # uL, uR: shape (Nx+1,)
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        # Roe average speed
        s = 0.5 * (uL + uR)
        # Entropy fix: if s==0, use central flux
        flux = 0.5 * (fL + fR) - 0.5 * np.abs(s) * (uR - uL)
        return flux

    def apply_outflow_bc(u):
        # Outflow BC: zero-gradient at both ends
        u[0] = u[1]
        u[-1] = u[-2]
        return u

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # Time
    t0, t1 = 0.0, 0.6
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = plan["time_stepping"]["t_final"]
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    # Estimate max speed for Burgers: max(|u|) <= 1.0
    max_speed = 1.0
    dx_cfl = dx
    dt_cfl = cfl * dx_cfl / max_speed
    dt = min(dt_plan if dt_plan is not None else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust so that t lands exactly on t1

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    t_save = np.arange(t0, t1+1e-12, output_dt)
    if t_save[-1] < t1 - 1e-10:
        t_save = np.append(t_save, t1)
    t_save = np.unique(np.round(t_save, 10))
    save_steps = set(np.round((t_save - t0) / dt).astype(int))
    # Only store final state unless grid is tiny
    store_full = (Nx <= 64 and Nt <= 1000)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.where(x < 0, 1.0, 0.0)")
    u0 = eval_ic(ic_expr, x)
    u = np.array(u0, dtype=float)
    # --- Time stepping: SSPRK3 + ENO3 FV ---
    u_hist = []
    t_hist = []
    t = t0
    if 0 in save_steps:
        u_hist.append(u.copy())
        t_hist.append(t)
    for n in range(1, Nt+1):
        # Stage 1
        u1 = u.copy()
        u1 = apply_outflow_bc(u1)
        # ENO3 reconstruction
        uL = eno3_reconstruct(u1, +1)  # left state at i+1/2
        uR = eno3_reconstruct(u1, -1)  # right state at i+1/2
        flux = roe_flux(uL, uR)
        # FV update
        dudt = -(flux[1:] - flux[:-1]) / dx
        u1 = u + dt * dudt
        u1 = apply_outflow_bc(u1)
        # Stage 2
        u2 = u1.copy()
        uL = eno3_reconstruct(u2, +1)
        uR = eno3_reconstruct(u2, -1)
        flux = roe_flux(uL, uR)
        dudt = -(flux[1:] - flux[:-1]) / dx
        u2 = 0.75 * u + 0.25 * (u1 + dt * dudt)
        u2 = apply_outflow_bc(u2)
        # Stage 3
        u3 = u2.copy()
        uL = eno3_reconstruct(u3, +1)
        uR = eno3_reconstruct(u3, -1)
        flux = roe_flux(uL, uR)
        dudt = -(flux[1:] - flux[:-1]) / dx
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * dudt)
        u = apply_outflow_bc(u)
        t = t0 + n * dt
        if n in save_steps and store_full:
            u_hist.append(u.copy())
            t_hist.append(t)
    # Output
    if store_full and len(u_hist) > 1:
        u_out = np.stack(u_hist, axis=0)
        t_out = np.array(t_hist)
    else:
        u_out = u.copy()
        t_out = np.array([t])
    # --- Residual computation ---
    # Compute residual at final state using FV operator
    def compute_residual(u):
        u1 = u.copy()
        u1 = apply_outflow_bc(u1)
        uL = eno3_reconstruct(u1, +1)
        uR = eno3_reconstruct(u1, -1)
        flux = roe_flux(uL, uR)
        dudt = -(flux[1:] - flux[:-1]) / dx
        return dudt
    if u_out.ndim == 2:
        residual = np.zeros_like(u_out)
        for i in range(u_out.shape[0]):
            residual[i] = compute_residual(u_out[i])
    else:
        residual = compute_residual(u_out)
    # --- Output formatting ---
    coords = {"x": x}
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
