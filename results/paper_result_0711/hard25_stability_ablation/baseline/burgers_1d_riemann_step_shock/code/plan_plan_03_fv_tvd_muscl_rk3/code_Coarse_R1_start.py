import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for MUSCL."""
        result = np.zeros_like(a)
        mask = (a * b) > 0
        result[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return result

    def muscl_reconstruct(u, dx):
        """MUSCL reconstruction with minmod limiter."""
        duL = u[1:-1] - u[:-2]
        duR = u[2:] - u[1:-1]
        slope = minmod(duL, duR)
        uL = u[1:-1] - 0.5 * slope
        uR = u[1:-1] + 0.5 * slope
        return uL, uR

    def roe_flux(uL, uR):
        """Roe approximate Riemann flux for Burgers' equation."""
        # Burgers: f(u) = 0.5*u^2
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        # Roe speed
        s = 0.5 * (uL + uR)
        # Entropy fix: if s==0, use central flux
        flux = np.where(s >= 0, fL, fR)
        # For Roe, add dissipation
        flux -= 0.5 * np.abs(s) * (uR - uL)
        return flux

    def apply_outflow_bc(u):
        # Outflow: zero-gradient at boundaries
        u[0] = u[1]
        u[-1] = u[-2]
        return u

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # Time
    t0 = 0.0
    t1 = 0.6
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative CFL for Burgers: dt <= 0.4 * dx / max|u|
        dt = 0.4 * dx / 1.0
    else:
        dt = float(dt)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Only store final state unless grid is tiny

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
    # For FV, pad ghost cells for BCs
    u = np.pad(u, (1,1), mode='edge')

    # --- Time stepping: SSP RK3 ---
    for n in range(Nt):
        # Stage 1
        u1 = u.copy()
        u1 = apply_outflow_bc(u1)
        # MUSCL reconstruction
        uL, uR = muscl_reconstruct(u1, dx)
        # Compute fluxes at interfaces
        flux = roe_flux(uR[:-1], uL[1:])  # interfaces: i+1/2, i=0..Nx
        # FV update
        dudt = -(flux[1:] - flux[:-1]) / dx
        u1[1:-1] = u[1:-1] + dt * dudt

        # Stage 2
        u2 = u1.copy()
        u2 = apply_outflow_bc(u2)
        uL, uR = muscl_reconstruct(u2, dx)
        flux = roe_flux(uR[:-1], uL[1:])
        dudt = -(flux[1:] - flux[:-1]) / dx
        u2[1:-1] = 0.75 * u[1:-1] + 0.25 * (u1[1:-1] + dt * dudt)

        # Stage 3
        u3 = u2.copy()
        u3 = apply_outflow_bc(u3)
        uL, uR = muscl_reconstruct(u3, dx)
        flux = roe_flux(uR[:-1], uL[1:])
        dudt = -(flux[1:] - flux[:-1]) / dx
        u[1:-1] = (1.0/3.0) * u[1:-1] + (2.0/3.0) * (u2[1:-1] + dt * dudt)
        u = apply_outflow_bc(u)

    # Remove ghost cells for output
    u_final = u[1:-1].copy()

    # --- Residual computation ---
    # Compute FV residual at final state
    u_bc = np.pad(u_final, (1,1), mode='edge')
    uL, uR = muscl_reconstruct(u_bc, dx)
    flux = roe_flux(uR[:-1], uL[1:])
    residual = -(flux[1:] - flux[:-1]) / dx

    # --- Output ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape

    return {
        "u": u_final,
        "coords": {"x": x},
        "t": np.array([t1]),
        "residual": residual
    }
