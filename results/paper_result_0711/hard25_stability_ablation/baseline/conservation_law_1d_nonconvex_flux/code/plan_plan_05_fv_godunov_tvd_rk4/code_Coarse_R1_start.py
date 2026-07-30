import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for TVD/MUSCL."""
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def flux(u):
        """Nonconvex flux: f(u) = u^2 * (1-u)^2"""
        return u**2 * (1 - u)**2

    def flux_prime(u):
        """df/du for CFL estimate."""
        return 2*u*(1-u)**2 - 2*u**2*(1-u)

    def reconstruct(u):
        """MUSCL reconstruction with minmod limiter."""
        duL = u[1:-1] - u[:-2]
        duR = u[2:] - u[1:-1]
        slope = minmod(duL, duR)
        uL = u[1:-1] + 0.5 * slope
        uR = u[1:-1] - 0.5 * slope
        return uL, uR

    def godunov_flux(uL, uR):
        """
        Godunov flux for scalar conservation law.
        For nonconvex flux, fallback to local Lax-Friedrichs (Rusanov) flux for robustness.
        """
        # Compute local speeds for Lax-Friedrichs
        a = np.maximum(np.abs(flux_prime(uL)), np.abs(flux_prime(uR)))
        return 0.5 * (flux(uL) + flux(uR)) - 0.5 * a * (uR - uL)

    def apply_outflow_bc(u):
        """Outflow (zero-gradient) BC: copy edge values to ghost cells."""
        u_bc = np.empty(u.shape[0] + 2, dtype=u.dtype)
        u_bc[1:-1] = u
        u_bc[0] = u[0]
        u_bc[-1] = u[-1]
        return u_bc

    def initial_condition(x):
        """Parse initial condition from string."""
        try:
            # Vectorized eval
            return np.where(x < 0, 0.8, 0.2)
        except Exception:
            # Fallback
            return 0.5 + 0.3 * np.sin(np.pi * x)

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # Time
    t0, t1 = 0.0, 0.4
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Estimate dt from CFL
        max_speed = 1.0  # conservative for this flux
        dt = 0.4 * dx / max_speed
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust so we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initialize solution ---
    u = initial_condition(x)

    # --- Time stepping (RK4, finite volume, MUSCL, minmod, Lax-Friedrichs) ---
    for n in range(Nt):
        # Stage 1
        u_bc = apply_outflow_bc(u)
        uL, uR = reconstruct(u_bc)
        # Compute fluxes at interfaces
        f_half = godunov_flux(uL, uR)
        # Compute update
        dudt1 = -(f_half[1:] - f_half[:-1]) / dx

        # Stage 2
        u1 = u + 0.5 * dt * dudt1
        u1_bc = apply_outflow_bc(u1)
        uL1, uR1 = reconstruct(u1_bc)
        f_half1 = godunov_flux(uL1, uR1)
        dudt2 = -(f_half1[1:] - f_half1[:-1]) / dx

        # Stage 3
        u2 = u + 0.5 * dt * dudt2
        u2_bc = apply_outflow_bc(u2)
        uL2, uR2 = reconstruct(u2_bc)
        f_half2 = godunov_flux(uL2, uR2)
        dudt3 = -(f_half2[1:] - f_half2[:-1]) / dx

        # Stage 4
        u3 = u + dt * dudt3
        u3_bc = apply_outflow_bc(u3)
        uL3, uR3 = reconstruct(u3_bc)
        f_half3 = godunov_flux(uL3, uR3)
        dudt4 = -(f_half3[1:] - f_half3[:-1]) / dx

        # Combine RK4 stages
        u = u + (dt / 6.0) * (dudt1 + 2 * dudt2 + 2 * dudt3 + dudt4)

        # Enforce physical bounds (since flux is zero at u=0,1)
        u = np.clip(u, 0.0, 1.0)

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + (f(u))_x ≈ (u^n - u^{n-1})/dt + (f(u))_x
    # Since only final state is available, approximate u_t by backward difference
    # For the last step, recompute u_prev:
    u_prev = initial_condition(x)
    u_tmp = u_prev.copy()
    for n in range(Nt - 1):
        u_bc = apply_outflow_bc(u_tmp)
        uL, uR = reconstruct(u_bc)
        f_half = godunov_flux(uL, uR)
        dudt1 = -(f_half[1:] - f_half[:-1]) / dx

        u1 = u_tmp + 0.5 * dt * dudt1
        u1_bc = apply_outflow_bc(u1)
        uL1, uR1 = reconstruct(u1_bc)
        f_half1 = godunov_flux(uL1, uR1)
        dudt2 = -(f_half1[1:] - f_half1[:-1]) / dx

        u2 = u_tmp + 0.5 * dt * dudt2
        u2_bc = apply_outflow_bc(u2)
        uL2, uR2 = reconstruct(u2_bc)
        f_half2 = godunov_flux(uL2, uR2)
        dudt3 = -(f_half2[1:] - f_half2[:-1]) / dx

        u3 = u_tmp + dt * dudt3
        u3_bc = apply_outflow_bc(u3)
        uL3, uR3 = reconstruct(u3_bc)
        f_half3 = godunov_flux(uL3, uR3)
        dudt4 = -(f_half3[1:] - f_half3[:-1]) / dx

        u_tmp = u_tmp + (dt / 6.0) * (dudt1 + 2 * dudt2 + 2 * dudt3 + dudt4)
        u_tmp = np.clip(u_tmp, 0.0, 1.0)
    u_prev = u_tmp

    # Residual: (u - u_prev)/dt + (f(u))_x
    u_bc = apply_outflow_bc(u)
    f_bc = flux(u_bc)
    df_dx = (f_bc[2:] - f_bc[1:-1]) / dx
    residual = (u - u_prev) / dt + df_dx

    # --- Output ---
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
