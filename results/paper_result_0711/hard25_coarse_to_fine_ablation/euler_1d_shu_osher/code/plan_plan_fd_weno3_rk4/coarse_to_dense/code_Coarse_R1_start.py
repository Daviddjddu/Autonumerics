import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and grid ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec["domain"].get("x_min", -5.0), pde_spec["domain"].get("x_max", 5.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 450)
    if Nx is None:
        Nx = 450
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- Time parameters ---
    t0, t1 = 0.0, 1.8
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    # Conservative dt: estimate max wave speed
    # For Euler, max(|u| + c) ~ max initial |u| + sqrt(gamma*p/rho)
    # We'll use dt_plan if safe, else reduce for stability
    # CFL = 0.5
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    # --- Initial condition ---
    def initial_condition(x):
        # Piecewise: left x < -4, right x >= -4
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.333333, 1.0)
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.zeros((3, x.size))
        U[0] = rho
        U[1] = rho * u
        U[2] = E
        return U

    U = initial_condition(x)  # shape (3, Nx)

    # --- Helper functions for Euler fluxes ---
    def cons_to_prim(U):
        # U: shape (3, N)
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def prim_to_cons(rho, u, p):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.zeros((3, rho.size))
        U[0] = rho
        U[1] = rho * u
        U[2] = E
        return U

    def flux(U):
        # U: shape (3, N)
        rho, u, p = cons_to_prim(U)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    # --- WENO3 reconstruction for flux splitting ---
    # Fallback: use WENO3 for scalar, but for system, use componentwise Lax-Friedrichs flux splitting
    def max_wave_speed(U):
        rho, u, p = cons_to_prim(U)
        c = np.sqrt(np.abs(gamma * p / rho))
        return np.max(np.abs(u) + c)

    def lax_friedrichs_flux_split(U):
        # Split F(U) = F^+ + F^-, using global max wave speed
        F = flux(U)
        a = max_wave_speed(U)
        F_plus = 0.5 * (F + a * U)
        F_minus = 0.5 * (F - a * U)
        return F_plus, F_minus, a

    def weno3_reconstruct(f):
        # f: shape (3, N)
        # Returns left-biased (f_{i-1/2}^+) and right-biased (f_{i+1/2}^-)
        # Each output: shape (3, N)
        # For boundary, use simple copy (outflow BC)
        N = f.shape[1]
        fp = np.zeros_like(f)
        fm = np.zeros_like(f)
        # Left-biased (for F^+): reconstruct at i-1/2
        # Right-biased (for F^-): reconstruct at i+1/2
        # For each component
        for k in range(3):
            # Left-biased: reconstruct f_{i-1/2}^+ at i=1..N-1
            # Use stencil: f_{i-2}, f_{i-1}, f_{i}
            # For i=2..N-1
            f0 = f[k, :-2]
            f1 = f[k, 1:-1]
            f2 = f[k, 2:]
            # Smoothness indicators
            beta0 = (f0 - f1) ** 2
            beta1 = (f1 - f2) ** 2
            eps = 1e-6
            # Weights
            alpha0 = 1.0 / (eps + beta0) ** 2
            alpha1 = 1.0 / (eps + beta1) ** 2
            w0 = alpha0 / (alpha0 + alpha1)
            w1 = alpha1 / (alpha0 + alpha1)
            # Candidate stencils
            q0 = (3 * f0 + f1) / 4
            q1 = (f1 + 3 * f2) / 4
            # Reconstructed value at i-1/2
            fp[k, 2:] = w0 * q0 + w1 * q1
            # For first two points, use upwind (copy)
            fp[k, :2] = f[k, :2]
            # Right-biased: reconstruct f_{i+1/2}^- at i=0..N-3
            # Use stencil: f_{i+2}, f_{i+1}, f_{i}
            f0m = f[k, 2:]
            f1m = f[k, 1:-1]
            f2m = f[k, :-2]
            beta0m = (f0m - f1m) ** 2
            beta1m = (f1m - f2m) ** 2
            alpha0m = 1.0 / (eps + beta0m) ** 2
            alpha1m = 1.0 / (eps + beta1m) ** 2
            w0m = alpha0m / (alpha0m + alpha1m)
            w1m = alpha1m / (alpha0m + alpha1m)
            q0m = (3 * f0m + f1m) / 4
            q1m = (f1m + 3 * f2m) / 4
            fm[k, :-2] = w0m * q0m + w1m * q1m
            # For last two points, use upwind (copy)
            fm[k, -2:] = f[k, -2:]
        return fp, fm

    def compute_rhs(U):
        # Lax-Friedrichs flux splitting, WENO3 reconstruction
        F_plus, F_minus, a = lax_friedrichs_flux_split(U)
        # Reconstruct interface fluxes
        FpL, _ = weno3_reconstruct(F_plus)
        _, FmR = weno3_reconstruct(F_minus)
        # Compute numerical flux at i+1/2: F_{i+1/2} = FpL_{i+1/2} + FmR_{i+1/2}
        # FpL is left-biased at i+1/2 (i=0..N-2), FmR is right-biased at i+1/2
        # For each interface i+1/2, 0..N-2
        num_flux = FpL[:, 1:] + FmR[:, 1:]
        # Flux difference: (F_{i+1/2} - F_{i-1/2})/dx
        rhs = np.zeros_like(U)
        rhs[:, 1:-1] = -(num_flux[:, 1:] - num_flux[:, :-1]) / dx
        # Outflow BC: copy boundary values from adjacent cells (zero-gradient)
        rhs[:, 0] = 0.0
        rhs[:, -1] = 0.0
        return rhs

    # --- Time stepping: RK4 ---
    # Use dt from plan, but check for stability
    max_speed0 = max_wave_speed(U)
    dt_cfl = CFL * dx / (max_speed0 + 1e-8)
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, int(np.round((t1 - t0) / output_dt)) + 1)
    # Only store final state (no full time history)
    t = t0
    U_curr = U.copy()
    for n in range(Nt):
        # Outflow BC: copy boundary values from adjacent cells after each stage
        def apply_outflow(U):
            U[:, 0] = U[:, 1]
            U[:, -1] = U[:, -2]
            return U
        k1 = compute_rhs(U_curr)
        U1 = apply_outflow(U_curr + 0.5 * dt * k1)
        k2 = compute_rhs(U1)
        U2 = apply_outflow(U_curr + 0.5 * dt * k2)
        k3 = compute_rhs(U2)
        U3 = apply_outflow(U_curr + dt * k3)
        k4 = compute_rhs(U3)
        U_next = U_curr + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        U_next = apply_outflow(U_next)
        U_curr = U_next
        t += dt
    # Final state
    U_final = U_curr.copy()
    # Output: primitive variables for scoring
    rho, u, p = cons_to_prim(U_final)
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)
    u_out = u_out  # shape (Nx, 3)
    # Residual: discrete PDE residual at final state
    # Use last time step difference if possible
    residual = np.zeros_like(u_out)
    # Compute residual for each conserved variable
    # Residual for U: (U_final - U_prev)/dt + (F_{i+1/2} - F_{i-1/2})/dx
    # For simplicity, use only spatial residual at final state
    F = flux(U_final)
    # Numerical flux at interfaces: use simple average for residual
    F_face = 0.5 * (F[:, 1:] + F[:, :-1])
    resU = np.zeros_like(U_final)
    resU[:, 1:-1] = -(F_face[:, 1:] - F_face[:, :-1]) / dx
    # Map to primitive residuals (approximate, for scoring)
    # d(rho)/dt + d(rho*u)/dx = 0
    # d(rho*u)/dt + d(rho*u^2 + p)/dx = 0
    # d(E)/dt + d(u*(E+p))/dx = 0
    # We'll just report the residuals for [rho, u, p] as the residuals of [U0, U1/rho, p]
    residual[:, 0] = resU[0]
    residual[:, 1] = resU[1] / (U_final[0] + 1e-12)
    residual[:, 2] = (gamma - 1) * (resU[2] - 0.5 * resU[0] * (u ** 2))  # approximate
    # Sanitize output
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
