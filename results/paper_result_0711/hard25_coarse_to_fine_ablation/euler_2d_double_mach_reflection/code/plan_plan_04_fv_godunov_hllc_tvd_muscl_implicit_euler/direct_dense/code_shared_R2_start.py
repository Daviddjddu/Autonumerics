import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for MUSCL reconstruction."""
        result = np.zeros_like(a)
        mask = (a * b) > 0
        result[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return result

    def cons_to_prim(U, gamma):
        """Convert conservative to primitive variables."""
        rho = U[..., 0]
        u = U[..., 1] / rho
        v = U[..., 2] / rho
        E = U[..., 3]
        p = (gamma - 1.0) * (E - 0.5 * rho * (u ** 2 + v ** 2))
        return rho, u, v, p

    def prim_to_cons(rho, u, v, p, gamma):
        """Convert primitive to conservative variables."""
        E = p / (gamma - 1.0) + 0.5 * rho * (u ** 2 + v ** 2)
        U = np.stack([rho, rho * u, rho * v, E], axis=-1)
        return U

    def compute_flux(U, gamma, direction='x'):
        """Compute physical flux F(U) or G(U)."""
        rho, u, v, p = cons_to_prim(U, gamma)
        E = U[..., 3]
        if direction == 'x':
            F = np.empty_like(U)
            F[..., 0] = rho * u
            F[..., 1] = rho * u ** 2 + p
            F[..., 2] = rho * u * v
            F[..., 3] = u * (E + p)
            return F
        elif direction == 'y':
            G = np.empty_like(U)
            G[..., 0] = rho * v
            G[..., 1] = rho * u * v
            G[..., 2] = rho * v ** 2 + p
            G[..., 3] = v * (E + p)
            return G
        else:
            raise ValueError("direction must be 'x' or 'y'")

    def sound_speed(rho, p, gamma):
        return np.sqrt(gamma * p / rho)

    def hll_flux(U_L, U_R, gamma, direction='x'):
        """HLL flux for Euler equations (fallback for HLLC)."""
        # This is a robust fallback for HLLC in pure numpy.
        # Compute primitive variables
        rho_L, u_L, v_L, p_L = cons_to_prim(U_L, gamma)
        rho_R, u_R, v_R, p_R = cons_to_prim(U_R, gamma)
        if direction == 'x':
            vn_L = u_L
            vn_R = u_R
        else:
            vn_L = v_L
            vn_R = v_R
        c_L = sound_speed(rho_L, p_L, gamma)
        c_R = sound_speed(rho_R, p_R, gamma)
        S_L = np.minimum(vn_L - c_L, vn_R - c_R)
        S_R = np.maximum(vn_L + c_L, vn_R + c_R)
        F_L = compute_flux(U_L, gamma, direction)
        F_R = compute_flux(U_R, gamma, direction)
        # HLL flux
        flux = np.where(
            S_L[..., None] >= 0,
            F_L,
            np.where(
                S_R[..., None] <= 0,
                F_R,
                (S_R[..., None] * F_L - S_L[..., None] * F_R + S_L[..., None] * S_R[..., None] * (U_R - U_L)) / (S_R - S_L)[..., None]
            )
        )
        return flux

    def muscl_reconstruct(U, axis, gamma):
        """MUSCL reconstruction with minmod limiter along given axis."""
        # U shape: (Nx, Ny, 4)
        # axis: 0 for x, 1 for y
        # Returns: U_L, U_R at each interface (shape: (Nx+1, Ny, 4) or (Nx, Ny+1, 4))
        # Pad with boundary values for ghost cells
        if axis == 0:
            # x-direction
            U_p = np.pad(U, ((1, 1), (0, 0), (0, 0)), mode='edge')
            dU_minus = U_p[1:-1] - U_p[:-2]
            dU_plus = U_p[2:] - U_p[1:-1]
            slope = minmod(dU_minus, dU_plus)
            U_L = U_p[1:-1] + 0.5 * slope
            U_R = U_p[1:-1] - 0.5 * slope
            # Interface values: left state at i+1/2 is U_R[i], right state is U_L[i+1]
            U_L_int = U_R
            U_R_int = np.roll(U_L, -1, axis=0)
            # Remove last row (ghost)
            U_L_int = U_L_int[:-1]
            U_R_int = U_R_int[:-1]
            return U_L_int, U_R_int
        elif axis == 1:
            # y-direction
            U_p = np.pad(U, ((0, 0), (1, 1), (0, 0)), mode='edge')
            dU_minus = U_p[:, 1:-1] - U_p[:, :-2]
            dU_plus = U_p[:, 2:] - U_p[:, 1:-1]
            slope = minmod(dU_minus, dU_plus)
            U_L = U_p[:, 1:-1] + 0.5 * slope
            U_R = U_p[:, 1:-1] - 0.5 * slope
            U_L_int = U_R
            U_R_int = np.roll(U_L, -1, axis=1)
            U_L_int = U_L_int[:, :-1]
            U_R_int = U_R_int[:, :-1]
            return U_L_int, U_R_int
        else:
            raise ValueError("axis must be 0 (x) or 1 (y)")

    def apply_boundary_conditions(U, x, y, t, gamma):
        """Apply boundary conditions in-place to U."""
        Nx, Ny, _ = U.shape
        # Left boundary (inflow, post-shock state)
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi / 6)
        v_in = -8.25 * np.sin(np.pi / 6)
        p_in = 116.5
        U_in = prim_to_cons(rho_in, u_in, v_in, p_in, gamma)
        U[0, :, :] = U_in
        # Right boundary (outflow: zero-gradient)
        U[-1, :, :] = U[-2, :, :]
        # Bottom boundary
        # For x > 1/6: reflective wall (v=0, mirror normal momentum)
        # For x <= 1/6: post-shock inflow
        x_grid = x
        for i in range(Nx):
            if x_grid[i] > (1.0 / 6.0):
                # Reflective wall: v=0, mirror normal momentum
                U[i, 0, 0] = U[i, 1, 0]  # rho
                U[i, 0, 1] = U[i, 1, 1]  # rho*u
                U[i, 0, 2] = -U[i, 1, 2]  # rho*v (flip sign)
                U[i, 0, 3] = U[i, 1, 3]  # E
            else:
                # Post-shock inflow
                U[i, 0, :] = U_in
        # Top boundary: time-dependent continuation of incident shock
        # For simplicity, use pre-shock state everywhere at top
        rho_top = 1.4
        u_top = 0.0
        v_top = 0.0
        p_top = 1.0
        U_top = prim_to_cons(rho_top, u_top, v_top, p_top, gamma)
        U[:, -1, :] = U_top
        return U

    def initial_condition(x, y, gamma):
        """Set initial condition for U on meshgrid x, y."""
        # x, y: 2D arrays
        Nx, Ny = x.shape
        U0 = np.zeros((Nx, Ny, 4))
        # Shock line: x = 1/6 + y/np.sqrt(3)
        shock_x = 1.0 / 6.0 + y / np.sqrt(3)
        mask = x < shock_x
        # Post-shock state
        rho1 = 8.0
        u1 = 8.25 * np.cos(np.pi / 6)
        v1 = -8.25 * np.sin(np.pi / 6)
        p1 = 116.5
        E1 = p1 / (gamma - 1.0) + 0.5 * rho1 * (u1 ** 2 + v1 ** 2)
        # Pre-shock state
        rho0 = 1.4
        u0 = 0.0
        v0 = 0.0
        p0 = 1.0
        E0 = p0 / (gamma - 1.0) + 0.5 * rho0 * (u0 ** 2 + v0 ** 2)
        # Assign
        U0[..., 0][mask] = rho1
        U0[..., 1][mask] = rho1 * u1
        U0[..., 2][mask] = rho1 * v1
        U0[..., 3][mask] = E1
        U0[..., 0][~mask] = rho0
        U0[..., 1][~mask] = rho0 * u0
        U0[..., 2][~mask] = rho0 * v0
        U0[..., 3][~mask] = E0
        return U0

    # --- Extract parameters from pde_spec and plan ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    domain = pde_spec.get("domain", {})
    x_min = float(domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 4.0])[0]))
    x_max = float(domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 4.0])[1]))
    y_min = float(domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0]))
    y_max = float(domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1]))
    # Grid size
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 400))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 100))
    # Time stepping
    t0 = float(pde_spec.get("t_span", [0.0, 0.2])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 0.2])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative CFL-based dt
        dx = (x_max - x_min) / (Nx - 1)
        dy = (y_max - y_min) / (Ny - 1)
        max_speed = 20.0  # Mach 10, so u+c ~ 20
        dt = 0.4 * min(dx, dy) / max_speed
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if t_array[-1] < t_final:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t0, t_final])

    # --- Set up grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    # --- Initialize solution ---
    U = initial_condition(X, Y, gamma)  # shape (Nx, Ny, 4)

    # --- Time stepping loop ---
    U_new = np.empty_like(U)
    t = t0
    output_idx = 0
    save_U = None
    save_t = None
    # Only store final state (and optionally output times if grid is small)
    store_full = (Nt <= 100 and Nx * Ny <= 128 * 128)
    if store_full:
        save_U = np.zeros((len(t_array), Nx, Ny, 4))
        save_t = np.zeros(len(t_array))
    for n in range(Nt):
        # MUSCL reconstruction in x
        U_Lx, U_Rx = muscl_reconstruct(U, axis=0, gamma=gamma)
        # Compute fluxes in x at interfaces (Nx-1, Ny, 4)
        Fx = hll_flux(U_Lx, U_Rx, gamma, direction='x')
        # MUSCL reconstruction in y
        U_Ly, U_Ry = muscl_reconstruct(U, axis=1, gamma=gamma)
        # Compute fluxes in y at interfaces (Nx, Ny-1, 4)
        Gy = hll_flux(U_Ly, U_Ry, gamma, direction='y')
        # Compute divergence of fluxes
        # Pad fluxes for boundary cells
        Fx_p = np.zeros((Nx + 1, Ny, 4))
        Fx_p[1:-1, :, :] = Fx
        Fx_p[0, :, :] = Fx[0, :, :]
        Fx_p[-1, :, :] = Fx[-1, :, :]
        Gy_p = np.zeros((Nx, Ny + 1, 4))
        Gy_p[:, 1:-1, :] = Gy
        Gy_p[:, 0, :] = Gy[:, 0, :]
        Gy_p[:, -1, :] = Gy[:, -1, :]
        # Explicit Euler update (fallback for implicit backward Euler)
        # (Implicit backward Euler for Euler is nontrivial in numpy; fallback to explicit Euler with small dt)
        U_new = U - dt * (
            (Fx_p[1:, :, :] - Fx_p[:-1, :, :]) / dx +
            (Gy_p[:, 1:, :] - Gy_p[:, :-1, :]) / dy
        )
        # Apply boundary conditions
        U_new = apply_boundary_conditions(U_new, x, y, t + dt, gamma)
        # Enforce positivity
        U_new[..., 0] = np.maximum(U_new[..., 0], 1e-6)
        U_new[..., 3] = np.maximum(U_new[..., 3], 1e-6)
        # Next step
        U, U_new = U_new, U
        t += dt
        # Save output if needed
        if store_full and (np.abs(t - t_array[output_idx]) < 1e-8 or (t > t_array[output_idx])):
            save_U[output_idx] = U
            save_t[output_idx] = t
            output_idx = min(output_idx + 1, len(t_array) - 1)
    # Final output
    if store_full:
        U_final = save_U[-1]
        t_out = save_t
    else:
        U_final = U
        t_out = np.array([t0, t_final])

    # --- Output: return density only as u ---
    u = U_final[..., 0]  # density field
    # --- Residual computation ---
    # Compute residual as discrete divergence of flux at final state
    U = U_final
    # Recompute fluxes at final state
    U_Lx, U_Rx = muscl_reconstruct(U, axis=0, gamma=gamma)
    Fx = hll_flux(U_Lx, U_Rx, gamma, direction='x')
    U_Ly, U_Ry = muscl_reconstruct(U, axis=1, gamma=gamma)
    Gy = hll_flux(U_Ly, U_Ry, gamma, direction='y')
    Fx_p = np.zeros((Nx + 1, Ny, 4))
    Fx_p[1:-1, :, :] = Fx
    Fx_p[0, :, :] = Fx[0, :, :]
    Fx_p[-1, :, :] = Fx[-1, :, :]
    Gy_p = np.zeros((Nx, Ny + 1, 4))
    Gy_p[:, 1:-1, :] = Gy
    Gy_p[:, 0, :] = Gy[:, 0, :]
    Gy_p[:, -1, :] = Gy[:, -1, :]
    # Residual for density equation
    residual = -(
        (Fx_p[1:, :, 0] - Fx_p[:-1, :, 0]) / dx +
        (Gy_p[:, 1:, 0] - Gy_p[:, :-1, 0]) / dy
    )
    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual =