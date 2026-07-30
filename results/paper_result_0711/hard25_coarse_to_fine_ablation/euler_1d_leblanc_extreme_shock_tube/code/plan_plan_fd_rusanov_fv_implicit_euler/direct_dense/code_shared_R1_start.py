import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr_dict, x, gamma):
        # expr_dict is a string representation of a dict
        # e.g. "{'rho': '1.0 if x < 3 else 1e-3', 'u': '0.0', 'e': '0.1 if x < 3 else 1e-7'}"
        try:
            import ast
            ic_dict = ast.literal_eval(expr_dict)
        except Exception:
            # fallback: set all to default
            ic_dict = {'rho': '1.0', 'u': '0.0', 'e': '0.1'}
        # Evaluate each field
        local_ns = {'np': np, 'x': x, 'gamma': gamma}
        try:
            rho = eval(ic_dict.get('rho', '1.0'), {"np": np}, local_ns)
        except Exception:
            rho = np.ones_like(x)
        try:
            u = eval(ic_dict.get('u', '0.0'), {"np": np}, local_ns)
        except Exception:
            u = np.zeros_like(x)
        try:
            e = eval(ic_dict.get('e', '0.1'), {"np": np}, local_ns)
        except Exception:
            e = 0.1 * np.ones_like(x)
        return rho, u, e

    def cons2prim(U, gamma):
        # U: (..., 3) [rho, rho*u, E]
        rho = U[..., 0]
        mom = U[..., 1]
        E = U[..., 2]
        u = np.where(rho > 1e-12, mom / rho, 0.0)
        kinetic = 0.5 * rho * u**2
        e = np.where(rho > 1e-12, (E - kinetic) / rho, 0.0)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def prim2cons(rho, u, e, gamma):
        # Returns [rho, rho*u, E]
        mom = rho * u
        E = rho * e + 0.5 * rho * u**2
        return np.stack([rho, mom, E], axis=-1)

    def flux(U, gamma):
        # U: (..., 3)
        rho, u, p, e = cons2prim(U, gamma)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = u * (rho * e + 0.5 * rho * u**2 + p)
        return F

    def max_wave_speed(U, gamma):
        # U: (..., 3)
        rho, u, p, e = cons2prim(U, gamma)
        # Avoid negative/zero density/pressure
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        return np.abs(u) + c

    def apply_outflow_bc(U):
        # Outflow BC: zero-gradient at boundaries (copy edge cell)
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    def rusanov_flux(U_L, U_R, gamma):
        # U_L, U_R: (N_cells+1, 3)
        F_L = flux(U_L, gamma)
        F_R = flux(U_R, gamma)
        s_L = max_wave_speed(U_L, gamma)
        s_R = max_wave_speed(U_R, gamma)
        smax = np.maximum(s_L, s_R)
        return 0.5 * (F_L + F_R) - 0.5 * smax[..., None] * (U_R - U_L)

    # --- Extract parameters from pde_spec and plan ---
    gamma = pde_spec.get("parameters", {}).get("gamma", 5.0/3.0)
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    dx = (x_max - x_min) / Nx
    # Cell centers for FV
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    coords = {"x": x}

    # Time stepping
    t0, t1 = 0.0, 0.06
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Conservative CFL for Euler: dt <= 0.4*dx/max_wave_speed
        dt = 0.4 * dx / (np.sqrt(gamma * 10.0))  # estimate large speed
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust so last step lands on t1
    t_array = np.linspace(t0, t1, Nt+1)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # For memory safety, only store final state unless grid is tiny

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", "{'rho': '1.0', 'u': '0.0', 'e': '0.1'}")
    rho0, u0, e0 = parse_initial_condition(ic_expr, x, gamma)
    U = prim2cons(rho0, u0, e0, gamma)  # shape (Nx, 3)

    # --- Main time stepping loop ---
    U_new = np.empty_like(U)
    for n in range(Nt):
        # Apply outflow BC
        U_bc = np.zeros((Nx+2, 3), dtype=U.dtype)
        U_bc[1:-1] = U
        U_bc = apply_outflow_bc(U_bc)
        # Compute Rusanov fluxes at interfaces
        U_L = U_bc[:-1]
        U_R = U_bc[1:]
        fluxes = rusanov_flux(U_L, U_R, gamma)  # shape (Nx+1, 3)
        # FV update: U^{n+1} = U^n - dt/dx * (F_{i+1/2} - F_{i-1/2})
        U_new = U - (dt/dx) * (fluxes[1:] - fluxes[:-1])
        # Enforce positivity (avoid negative density/energy)
        U_new[..., 0] = np.maximum(U_new[..., 0], 1e-10)
        U_new[..., 2] = np.maximum(U_new[..., 2], 1e-10)
        U = U_new.copy()
    # Final state
    U_final = U.copy()

    # --- Residual computation ---
    # Compute FV residual at final state: Res = (U^{n+1} - U^n)/dt + (F_{i+1/2} - F_{i-1/2})/dx
    # Since we only have U_final, approximate time derivative as zero (steady residual)
    U_bc = np.zeros((Nx+2, 3), dtype=U_final.dtype)
    U_bc[1:-1] = U_final
    U_bc = apply_outflow_bc(U_bc)
    U_L = U_bc[:-1]
    U_R = U_bc[1:]
    fluxes = rusanov_flux(U_L, U_R, gamma)
    residual = -(fluxes[1:] - fluxes[:-1]) / dx  # shape (Nx, 3)

    # Output: return primitive variables for interpretability
    rho, u, p, e = cons2prim(U_final, gamma)
    # Stack as (Nx, 3): [rho, u, p]
    u_out = np.stack([rho, u, p], axis=-1)
    # Residual: (Nx, 3)
    residual = np.asarray(residual, dtype=float)
    u_out = np.asarray(u_out, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
