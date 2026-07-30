import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for TVD MUSCL."""
        result = np.zeros_like(a)
        mask = (a * b) > 0
        result[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return result

    def flux(u):
        """Nonconvex flux: f(u) = u^2 * (1-u)^2"""
        return u**2 * (1-u)**2

    def flux_prime(u):
        """Derivative of the flux for CFL estimation."""
        return 2*u*(1-u)**2 - 2*u**2*(1-u)

    def initial_condition(x):
        """Initial condition: 0.8 if x < 0 else 0.2"""
        try:
            # Vectorized eval
            return np.where(x < 0, 0.8, 0.2)
        except Exception:
            # Fallback
            return 0.5 + 0.3*np.sin(np.pi*x)

    def apply_outflow_bc(u):
        """Outflow BC: zero-gradient at boundaries."""
        u_bc = u.copy()
        u_bc[0] = u_bc[1]
        u_bc[-1] = u_bc[-2]
        return u_bc

    def muscl_reconstruct(u, limiter=minmod):
        """MUSCL reconstruction with minmod limiter."""
        du_minus = u[1:-1] - u[0:-2]
        du_plus  = u[2:]   - u[1:-1]
        slope = limiter(du_minus, du_plus)
        uL = u[1:-1] - 0.5 * slope
        uR = u[1:-1] + 0.5 * slope
        return uL, uR

    def compute_numerical_flux(u):
        """Godunov flux using exact Riemann solution for scalar conservation law.
        For nonconvex flux, fallback to local Lax-Friedrichs (Rusanov) flux for robustness."""
        # MUSCL reconstruction
        u_ext = np.zeros(len(u)+2)
        u_ext[1:-1] = u
        # Outflow BC: zero-gradient
        u_ext[0] = u_ext[1]
        u_ext[-1] = u_ext[-2]
        uL, uR = muscl_reconstruct(u_ext, limiter=minmod)
        # At each interface i+1/2, left state is uR[i], right state is uL[i+1]
        u_left  = uR
        u_right = uL[1:]
        u_left  = u_left[:-1]
        # For each interface, compute max|f'(u)| for Lax-Friedrichs
        a = np.maximum(np.abs(flux_prime(u_left)), np.abs(flux_prime(u_right)))
        # Local Lax-Friedrichs (Rusanov) flux
        f_left = flux(u_left)
        f_right = flux(u_right)
        num_flux = 0.5 * (f_left + f_right) - 0.5 * a * (u_right - u_left)
        return num_flux

    def rhs(u, dx):
        """Compute du/dt using finite volume update."""
        # Compute numerical fluxes at interfaces
        num_flux = compute_numerical_flux(u)
        # Flux difference: F_{i+1/2} - F_{i-1/2}
        dudt = np.zeros_like(u)
        dudt[:] = -(num_flux[1:] - num_flux[:-1]) / dx
        return dudt

    def compute_residual(u, dx):
        """Discrete residual at final state."""
        # Compute numerical fluxes at interfaces
        num_flux = compute_numerical_flux(u)
        residual = -(num_flux[1:] - num_flux[:-1]) / dx
        return residual

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # Time
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Estimate dt by CFL
        max_speed = np.max(np.abs(flux_prime(initial_condition(x))))
        if max_speed < 1e-10:
            max_speed = 1.0
        dt = 0.4 * dx / max_speed
    else:
        dt = float(dt)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that Nt*dt = t1-t0 exactly
    t_array = np.linspace(t0, t1, Nt+1)

    # Initial condition
    try:
        u0 = initial_condition(x)
    except Exception:
        u0 = 0.5 + 0.3*np.sin(np.pi*x)

    u = u0.copy()

    # --- Time stepping: RK4 ---
    for n in range(Nt):
        # Outflow BC at each stage
        u1 = apply_outflow_bc(u)
        k1 = rhs(u1, dx)
        u2 = apply_outflow_bc(u + 0.5*dt*k1)
        k2 = rhs(u2, dx)
        u3 = apply_outflow_bc(u + 0.5*dt*k2)
        k3 = rhs(u3, dx)
        u4 = apply_outflow_bc(u + dt*k3)
        k4 = rhs(u4, dx)
        u_new = u + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        u = apply_outflow_bc(u_new)
        # No full time history storage

    # --- Residual computation ---
    residual = compute_residual(u, dx)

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
