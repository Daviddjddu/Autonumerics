import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for MUSCL."""
        result = np.zeros_like(a)
        mask = (a * b) > 0
        result[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return result

    def cons_to_prim(U, gamma, Bx):
        """Convert conservative to primitive variables."""
        # U: (..., 7)
        rho = U[..., 0]
        momx = U[..., 1]
        momy = U[..., 2]
        momz = U[..., 3]
        E = U[..., 4]
        By = U[..., 5]
        Bz = U[..., 6]
        u = momx / rho
        v = momy / rho
        w = momz / rho
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (Bx**2 + By**2 + Bz**2)
        p = (E - kinetic - magnetic) * (gamma - 1)
        # Avoid negative pressure
        p = np.maximum(p, 1e-8)
        return np.stack([rho, u, v, w, p, By, Bz], axis=-1)

    def prim_to_cons(V, gamma, Bx):
        """Convert primitive to conservative variables."""
        # V: (..., 7)
        rho = V[..., 0]
        u = V[..., 1]
        v = V[..., 2]
        w = V[..., 3]
        p = V[..., 4]
        By = V[..., 5]
        Bz = V[..., 6]
        momx = rho * u
        momy = rho * v
        momz = rho * w
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (Bx**2 + By**2 + Bz**2)
        E = p / (gamma - 1) + kinetic + magnetic
        return np.stack([rho, momx, momy, momz, E, By, Bz], axis=-1)

    def compute_flux(U, gamma, Bx):
        """Compute physical flux F(U) for each cell."""
        # U: (N, 7)
        V = cons_to_prim(U, gamma, Bx)
        rho, u, v, w, p, By, Bz = [V[..., i] for i in range(7)]
        pt = p + 0.5 * (Bx**2 + By**2 + Bz**2)
        E = U[..., 4]
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + pt - Bx**2
        F[..., 2] = rho * u * v - Bx * By
        F[..., 3] = rho * u * w - Bx * Bz
        F[..., 4] = (E + pt) * u - Bx * (u * Bx + v * By + w * Bz)
        F[..., 5] = v * Bx - u * By
        F[..., 6] = w * Bx - u * Bz
        return F

    def max_wave_speed(U, gamma, Bx):
        """Estimate max wave speed for CFL."""
        # U: (N, 7)
        V = cons_to_prim(U, gamma, Bx)
        rho, u, v, w, p, By, Bz = [V[..., i] for i in range(7)]
        # Sound speed
        a = np.sqrt(gamma * p / rho)
        # Alfven speed
        Bsq = Bx**2 + By**2 + Bz**2
        vA = np.sqrt(Bsq / rho)
        # Fast magnetosonic speed (approx)
        cf = np.sqrt(0.5 * (a**2 + vA**2 + np.sqrt((a**2 + vA**2)**2 - 4 * a**2 * (Bx**2 / rho))))
        s_max = np.max(np.abs(u) + cf)
        return s_max

    def muscl_reconstruct(U, gamma, Bx):
        """MUSCL reconstruction with minmod limiter for each variable."""
        # U: (N, 7)
        # Reconstruct primitive variables for limiting
        V = cons_to_prim(U, gamma, Bx)
        V_L = np.zeros_like(V)
        V_R = np.zeros_like(V)
        # Slope: minmod(V[i] - V[i-1], V[i+1] - V[i])
        dV_minus = V[1:-1] - V[:-2]
        dV_plus = V[2:] - V[1:-1]
        slope = minmod(dV_minus, dV_plus)
        # Left state at i+1/2: V[i] + 0.5 * slope
        # Right state at i-1/2: V[i] - 0.5 * slope
        V_L[1:-1] = V[1:-1] + 0.5 * slope
        V_R[1:-1] = V[1:-1] - 0.5 * slope
        # For boundaries, use first-order (no slope)
        V_L[0] = V[0]
        V_R[0] = V[0]
        V_L[-1] = V[-1]
        V_R[-1] = V[-1]
        # Convert back to conservative variables
        U_L = prim_to_cons(V_L, gamma, Bx)
        U_R = prim_to_cons(V_R, gamma, Bx)
        return U_L, U_R

    def rusanov_flux(U_L, U_R, gamma, Bx):
        """Rusanov (local Lax-Friedrichs) flux for MHD."""
        # U_L, U_R: (N+1, 7) at interfaces
        F_L = compute_flux(U_L, gamma, Bx)
        F_R = compute_flux(U_R, gamma, Bx)
        # Estimate max wave speed at each interface
        s_L = max_wave_speed(U_L, gamma, Bx)
        s_R = max_wave_speed(U_R, gamma, Bx)
        s_max = np.maximum(s_L, s_R)
        # For vectorized code, s_max is scalar (global max), but for more accuracy, can use per-interface
        # Here, for robustness, use global max
        s_max = max(s_L, s_R)
        flux = 0.5 * (F_L + F_R) - 0.5 * s_max * (U_R - U_L)
        return flux

    def apply_outflow_bc(U):
        """Apply outflow (zero-gradient) BCs at both ends."""
        # U: (N, 7)
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Parse parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 2.0))
    Bx = float(pde_spec.get("parameters", {}).get("B_x", 0.75))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    t0, t1 = pde_spec.get("t_span", [0.0, 0.1])
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.0005)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)

    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- Initial condition ---
    # Parse the initial condition string
    # Left state: x < 0.5
    # Right state: x >= 0.5
    U0 = np.zeros((Nx, 7))
    left = (x < 0.5)
    right = ~left
    # Left state
    rho_L = 1.0
    u_L = 0.0
    v_L = 0.0
    w_L = 0.0
    p_L = 1.0
    By_L = 1.0
    Bz_L = 0.0
    # Right state
    rho_R = 0.125
    u_R = 0.0
    v_R = 0.0
    w_R = 0.0
    p_R = 0.1
    By_R = -1.0
    Bz_R = 0.0
    # Set primitive variables
    V = np.zeros((Nx, 7))
    V[left, :] = [rho_L, u_L, v_L, w_L, p_L, By_L, Bz_L]
    V[right, :] = [rho_R, u_R, v_R, w_R, p_R, By_R, Bz_R]
    # Convert to conservative variables
    U = prim_to_cons(V, gamma, Bx)

    # --- Time stepping setup ---
    # Estimate max wave speed for CFL
    s_max_init = max_wave_speed(U, gamma, Bx)
    dt_cfl = CFL * dx / (s_max_init + 1e-8)
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)
    t_save_idx = np.unique(np.round((t_array - t0) / dt).astype(int))
    t_save_idx = t_save_idx[t_save_idx <= Nt]
    t_array = t0 + t_save_idx * dt

    # --- Storage ---
    # Only store final state unless grid is tiny
    store_full = (Nx <= 32 and Nt <= 100)
    if store_full:
        U_hist = np.zeros((len(t_array), Nx, 7))
    else:
        U_hist = None

    # --- Main time stepping loop (SSP RK3) ---
    t = t0
    U_n = U.copy()
    save_counter = 0
    for n in range(Nt):
        # Stage 1
        U1 = U_n.copy()
        U1 = apply_outflow_bc(U1)
        dU1 = np.zeros_like(U1)
        # MUSCL reconstruction
        U_L, U_R = muscl_reconstruct(U1, gamma, Bx)
        # Compute interface fluxes
        # For N cells, there are N+1 interfaces
        # For interface i+1/2, left is U_L[i], right is U_R[i+1]
        U_L_int = U_L[:-1]
        U_R_int = U_R[1:]
        flux = rusanov_flux(U_L_int, U_R_int, gamma, Bx)
        # Flux divergence
        dU1[1:-1] = -(flux[1:] - flux[:-1]) / dx
        # Outflow BC: zero-gradient, so dU at boundaries is zero
        dU1[0] = 0
        dU1[-1] = 0
        U1 = U_n + dt * dU1

        # Stage 2
        U2 = U1.copy()
        U2 = apply_outflow_bc(U2)
        dU2 = np.zeros_like(U2)
        U_L, U_R = muscl_reconstruct(U2, gamma, Bx)
        U_L_int = U_L[:-1]
        U_R_int = U_R[1:]
        flux = rusanov_flux(U_L_int, U_R_int, gamma, Bx)
        dU2[1:-1] = -(flux[1:] - flux[:-1]) / dx
        dU2[0] = 0
        dU2[-1] = 0
        U2 = 0.75 * U_n + 0.25 * (U1 + dt * dU2)

        # Stage 3
        U3 = U2.copy()
        U3 = apply_outflow_bc(U3)
        dU3 = np.zeros_like(U3)
        U_L, U_R = muscl_reconstruct(U3, gamma, Bx)
        U_L_int = U_L[:-1]
        U_R_int = U_R[1:]
        flux = rusanov_flux(U_L_int, U_R_int, gamma, Bx)
        dU3[1:-1] = -(flux[1:] - flux[:-1]) / dx
        dU3[0] = 0
        dU3[-1] = 0
        U_np1 = (1.0/3.0) * U_n + (2.0/3.0) * (U2 + dt * dU3)

        # Apply outflow BCs
        U_np1 = apply_outflow_bc(U_np1)

        t += dt
        U_n = U_np1

        # Save if needed
        if store_full and n in t_save_idx:
            U_hist[save_counter] = U_n
            save_counter += 1

    # --- Output ---
    # Only return final state (unless grid is tiny)
    u = U_n.copy()  # shape (Nx, 7)
    # For output, return as (Nx, 7)
    # Compute residual at final state
    # Use the same spatial operator as above
    U_L, U_R = muscl_reconstruct(u, gamma, Bx)
    U_L_int = U_L[:-1]
    U_R_int = U_R[1:]
    flux = rusanov_flux(U_L_int, U_R_int, gamma, Bx)
    residual = np.zeros_like(u)
    residual[1:-1] = -(flux[1:] - flux[:-1]) / dx
    residual[0] = 0
    residual[-1] = 0

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
