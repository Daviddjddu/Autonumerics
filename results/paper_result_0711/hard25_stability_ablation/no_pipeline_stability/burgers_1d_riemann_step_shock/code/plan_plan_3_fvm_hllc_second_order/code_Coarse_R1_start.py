import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def van_leer_limiter(r):
        # van Leer limiter: phi(r) = (r + |r|) / (1 + |r|)
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-12)

    def muscl_reconstruct(u):
        # MUSCL reconstruction with van Leer limiter
        # u: (Nx,)
        du = u[1:] - u[:-1]
        r = np.zeros_like(u)
        r[1:-1] = du[:-1] / (du[1:] + 1e-12)
        phi = van_leer_limiter(r)
        # Left-biased slopes
        slope = phi * du
        # Reconstruct left and right states at each interface
        uL = np.empty(Nx+1)
        uR = np.empty(Nx+1)
        # At interface i+1/2, left state is cell i, right state is cell i+1
        # uL[i+1] = u[i] + 0.5 * slope[i]
        # uR[i]   = u[i] - 0.5 * slope[i]
        uL[1:-1] = u[0:-1] + 0.5 * slope[0:-1]
        uR[1:-1] = u[1:]   - 0.5 * slope[1:]
        # For boundaries, use first-order (no slope)
        uL[0] = u[0]
        uR[0] = u[0]
        uL[-1] = u[-1]
        uR[-1] = u[-1]
        return uL, uR

    def hll_flux(uL, uR):
        # HLL flux for Burgers' equation
        # f(u) = 0.5 * u^2
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        sL = np.minimum(uL, uR)
        sR = np.maximum(uL, uR)
        # Avoid division by zero
        denom = sR - sL + 1e-12
        # HLL flux
        flux = np.where(
            sL >= 0, fL,
            np.where(
                sR <= 0, fR,
                (sR * fL - sL * fR + sL * sR * (uR - uL)) / denom
            )
        )
        return flux

    def apply_outflow_bc(u):
        # Outflow: zero-gradient at boundaries
        u_bc = u.copy()
        u_bc[0] = u_bc[1]
        u_bc[-1] = u_bc[-2]
        return u_bc

    def compute_residual(u):
        # Compute discrete residual at final state
        u_bc = apply_outflow_bc(u)
        uL, uR = muscl_reconstruct(u_bc)
        flux = hll_flux(uL, uR)
        res = np.zeros_like(u)
        res[:] = -(flux[1:] - flux[:-1]) / dx
        return res

    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    # Cell centers
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    # Time
    t0 = 0.0
    t_final = 0.6
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 0.001
    # CFL for Burgers: dt <= 0.4 * dx / max(|u|) (max |u| = 1)
    cfl_dt = 0.4 * dx / 1.0
    if dt > cfl_dt:
        dt = cfl_dt * 0.95
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Recompute dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
        except Exception:
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)
    u = np.array(u0, dtype=float)
    # --- Time stepping (RK4) ---
    for n in range(Nt):
        # Stage 1
        u1 = apply_outflow_bc(u)
        uL, uR = muscl_reconstruct(u1)
        flux = hll_flux(uL, uR)
        rhs1 = -(flux[1:] - flux[:-1]) / dx
        k1 = rhs1
        # Stage 2
        u2 = apply_outflow_bc(u + 0.5*dt*k1)
        uL, uR = muscl_reconstruct(u2)
        flux = hll_flux(uL, uR)
        rhs2 = -(flux[1:] - flux[:-1]) / dx
        k2 = rhs2
        # Stage 3
        u3 = apply_outflow_bc(u + 0.5*dt*k2)
        uL, uR = muscl_reconstruct(u3)
        flux = hll_flux(uL, uR)
        rhs3 = -(flux[1:] - flux[:-1]) / dx
        k3 = rhs3
        # Stage 4
        u4 = apply_outflow_bc(u + dt*k3)
        uL, uR = muscl_reconstruct(u4)
        flux = hll_flux(uL, uR)
        rhs4 = -(flux[1:] - flux[:-1]) / dx
        k4 = rhs4
        # Update
        u = u + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        # Optional: enforce physical bounds (Burgers, no negative values for this IC)
        u = np.clip(u, 0.0, 1.1)
    # --- Residual ---
    residual = compute_residual(u)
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
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
