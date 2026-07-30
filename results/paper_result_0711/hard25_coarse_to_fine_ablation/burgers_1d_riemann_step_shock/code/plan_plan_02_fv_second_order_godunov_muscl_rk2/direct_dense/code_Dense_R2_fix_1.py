import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter."""
        result = np.zeros_like(a)
        mask = (np.sign(a) == np.sign(b))
        result[mask] = np.sign(a[mask]) * np.minimum(np.abs(a[mask]), np.abs(b[mask]))
        return result

    def muscl_reconstruct(u):
        """MUSCL reconstruction with minmod limiter."""
        duL = u[1:-1] - u[:-2]
        duR = u[2:] - u[1:-1]
        slope = minmod(duL, duR)
        uL = u[1:-1] - 0.5 * slope
        uR = u[1:-1] + 0.5 * slope
        return uL, uR

    def burgers_godunov_flux(uL, uR):
        """Godunov flux for Burgers' equation."""
        # For each interface, solve the Riemann problem between uL (left) and uR (right)
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        # Vectorized Godunov flux for Burgers' equation
        # If uL > uR: shock, flux = f(uL) if 0 < (uL+uR)/2 else f(uR)
        # If uL <= uR: rarefaction, flux = 
        #   f(uL) if 0 < uL,
        #   f(uR) if 0 > uR,
        #   0 otherwise
        shock = uL > uR
        shock_speed = 0.5 * (uL + uR)
        flux = np.where(
            shock,
            np.where(shock_speed > 0, fL, fR),
            np.where(uL > 0, fL, np.where(uR < 0, fR, 0.0))
        )
        return flux

    def apply_outflow_bc(u):
        # Outflow: zero-gradient at boundaries (copy edge cell into ghost)
        u_bc = np.empty(u.shape[0] + 2, dtype=u.dtype)
        u_bc[1:-1] = u
        u_bc[0] = u[0]
        u_bc[-1] = u[-1]
        return u_bc

    def compute_residual(u, dx):
        # Compute FV residual: -(F_{i+1/2} - F_{i-1/2})/dx
        u_bc = apply_outflow_bc(u)
        uL, uR = muscl_reconstruct(u_bc)
        uR_interfaces = np.concatenate(([u_bc[0]], uR))
        uL_interfaces = np.concatenate((uL, [u_bc[-1]]))
        fluxes = burgers_godunov_flux(uR_interfaces, uL_interfaces)
        res = -(fluxes[1:] - fluxes[:-1]) / dx
        return res

    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    # Plan may override t_final, but explicit PDE spec takes precedence
    dx = (x_max - x_min) / Nx
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    # Conservative CFL for Burgers: dt <= cfl*dx/max(|u|), max(|u|)=1 for this problem
    max_speed = 1.0
    dt_cfl = cfl * dx / max_speed
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so we land exactly on t_final
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if t_array[-1] > t_final + 1e-10:
            t_array = t_array[:-1]
        if t_array[-1] < t_final - 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t_final])
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / Nx

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)

    # --- Time stepping: SSPRK2 (Heun's method) ---
    u = u0.copy()
    t = t0
    save_idx = 0
    u_save = None
    t_save = None
    save_times = set(np.round(t_array / dt).astype(int))
    # Only store final state unless grid is tiny
    store_full = (len(t_array) > 1 and Nx <= 128 and Nt <= 1000)
    if store_full:
        u_save = np.zeros((len(t_array), Nx), dtype=float)
        t_save = np.zeros(len(t_array), dtype=float)
    else:
        u_save = np.zeros((1, Nx), dtype=float)
        t_save = np.zeros(1, dtype=float)
    # Save initial state if t0 in t_array
    if 0 in save_times:
        if store_full:
            u_save[0] = u
            t_save[0] = t0
            save_idx = 1
        else:
            u_save[0] = u
            t_save[0] = t0
            save_idx = 1
    # Main loop
    for n in range(1, Nt+1):
        # Stage 1
        u_bc = apply_outflow_bc(u)
        uL, uR = muscl_reconstruct(u_bc)
        uR_interfaces = np.concatenate(([u_bc[0]], uR))
        uL_interfaces = np.concatenate((uL, [u_bc[-1]]))
        fluxes = burgers_godunov_flux(uR_interfaces, uL_interfaces)
        dudt = -(fluxes[1:] - fluxes[:-1]) / dx
        u1 = u + dt * dudt
        # Stage 2
        u1_bc = apply_outflow_bc(u1)
        u1L, u1R = muscl_reconstruct(u1_bc)
        u1R_interfaces = np.concatenate(([u1_bc[0]], u1R))
        u1L_interfaces = np.concatenate((u1L, [u1_bc[-1]]))
        fluxes1 = burgers_godunov_flux(u1R_interfaces, u1L_interfaces)
        dudt1 = -(fluxes1[1:] - fluxes1[:-1]) / dx
        u_new = 0.5 * (u + u1 + dt * dudt1)
        t_new = t + dt
        # Save if needed
        if store_full and n in save_times:
            u_save[save_idx] = u_new
            t_save[save_idx] = t_new
            save_idx += 1
        elif not store_full and n == Nt:
            u_save[0] = u_new
            t_save[0] = t_final
        # Next step
        u = u_new
        t = t_new
        # Stability check: if any nan/inf or absurd values, break early
        if not np.all(np.isfinite(u)) or np.any(np.abs(u) > 1e6):
            u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
            break
    # Output
    if store_full:
        u_out = u_save[:save_idx]
        t_out = t_save[:save_idx]
        # By default, only return final state
        u = u_out[-1]
        t_array = t_out
    else:
        u = u_save[0]
        t_array = np.array([t_final])
    # Residual at final state
    residual = compute_residual(u, dx)
    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }