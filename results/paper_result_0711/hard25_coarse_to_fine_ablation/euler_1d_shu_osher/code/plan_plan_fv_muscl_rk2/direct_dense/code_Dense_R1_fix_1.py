import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod slope limiter."""
        return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a), np.abs(b))

    def cons_to_prim(U, gamma):
        """Convert conservative variables to primitive: U = [rho, mom, E] -> [rho, u, p]"""
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1.0) * (E - 0.5 * rho * u ** 2)
        return np.array([rho, u, p])

    def prim_to_cons(V, gamma):
        """Convert primitive variables to conservative: V = [rho, u, p] -> [rho, rho*u, E]"""
        rho = V[0]
        u = V[1]
        p = V[2]
        E = p / (gamma - 1.0) + 0.5 * rho * u ** 2
        return np.array([rho, rho * u, E])

    def flux(U, gamma):
        """Compute Euler flux F(U) for each cell."""
        # U shape: (3, N)
        rho = U[0]
        mom = U[1]
        E = U[2]
        u = mom / rho
        p = (gamma - 1.0) * (E - 0.5 * rho * u ** 2)
        F1 = mom
        F2 = mom * u + p
        F3 = u * (E + p)
        return np.array([F1, F2, F3])

    def sound_speed(U, gamma):
        """Compute sound speed for each cell."""
        rho = U[0]
        mom = U[1]
        E = U[2]
        u = mom / rho
        p = (gamma - 1.0) * (E - 0.5 * rho * u ** 2)
        c = np.sqrt(np.abs(gamma * p / rho))
        return c

    def rusanov_flux(U_L, U_R, gamma):
        """Rusanov (local Lax-Friedrichs) flux for Euler equations."""
        # U_L, U_R: (3, N_interfaces)
        F_L = flux(U_L, gamma)
        F_R = flux(U_R, gamma)
        c_L = sound_speed(U_L, gamma)
        c_R = sound_speed(U_R, gamma)
        u_L = U_L[1] / U_L[0]
        u_R = U_R[1] / U_R[0]
        smax = np.maximum(np.abs(u_L) + c_L, np.abs(u_R) + c_R)
        return 0.5 * (F_L + F_R) - 0.5 * smax * (U_R - U_L)

    def muscl_reconstruct(U, gamma, limiter='minmod'):
        """
        MUSCL reconstruction with slope limiter.
        Returns left/right states at interfaces.
        U shape: (3, N_with_ghost)
        Returns:
            U_L_int, U_R_int: (3, N_interfaces)
            U_L_int: left state at interface i+1/2 (from cell i)
            U_R_int: right state at interface i+1/2 (from cell i+1)
            Both have shape (3, N_interfaces = N_with_ghost-1)
        """
        N = U.shape[1]
        # Work in primitive variables for limiting
        V = np.zeros_like(U)
        for i in range(N):
            V[:, i] = cons_to_prim(U[:, i], gamma)
        # Slopes in primitive variables
        dV = V[:, 1:] - V[:, :-1]  # (3, N-1)
        # Slope left/right for each cell
        dV_L = np.zeros_like(V)
        dV_R = np.zeros_like(V)
        dV_L[:, 1:] = dV
        dV_R[:, :-1] = dV
        if limiter == 'minmod':
            slope = minmod(dV_L, dV_R)
        else:
            slope = 0.5 * (dV_L + dV_R)
        # Reconstruct left/right states at cell interfaces
        # For interface i+1/2:
        #   left state: V_R[:, i] = V[:, i] + 0.5*slope[:, i]
        #   right state: V_L[:, i+1] = V[:, i+1] - 0.5*slope[:, i+1]
        V_L_int = V[:, :-1] + 0.5 * slope[:, :-1]  # left state at i+1/2
        V_R_int = V[:, 1:] - 0.5 * slope[:, 1:]    # right state at i+1/2
        # Convert back to conservative variables
        U_L_int = np.zeros_like(V_L_int)
        U_R_int = np.zeros_like(V_R_int)
        for i in range(V_L_int.shape[1]):
            U_L_int[:, i] = prim_to_cons(V_L_int[:, i], gamma)
            U_R_int[:, i] = prim_to_cons(V_R_int[:, i], gamma)
        return U_L_int, U_R_int

    # --- Problem parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-5.0, 5.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    Nx = int(Nx) if Nx is not None else 300
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)  # cell centers

    # Time parameters
    t0, t1 = 0.0, 1.8
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 0.003
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1

    # --- Initial condition ---
    U = np.zeros((3, Nx))
    # Piecewise initial condition
    rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
    u = np.where(x < -4, 2.629369, 0.0)
    p = np.where(x < -4, 10.333333, 1.0)
    E = p / (gamma - 1.0) + 0.5 * rho * u ** 2
    U[0, :] = rho
    U[1, :] = rho * u
    U[2, :] = E

    # --- Allocate ghost cells for FV (2 ghost cells for MUSCL) ---
    ng = 2
    Ntot = Nx + 2 * ng
    U_g = np.zeros((3, Ntot))

    def fill_ghost(U, U_g):
        # U: (3, Nx), U_g: (3, Ntot)
        U_g[:, ng:-ng] = U
        # Outflow BC: copy edge values into ghost cells
        U_g[:, :ng] = U[:, 0:1]
        U_g[:, -ng:] = U[:, -1:]
        return U_g

    # --- Time stepping (RK2 TVD) ---
    t = t0
    U_cur = U.copy()
    for n in range(Nt):
        # Fill ghost cells
        U_g = fill_ghost(U_cur, U_g)
        # MUSCL reconstruction at interfaces
        # U_g: (3, Nx+2*ng)
        # Number of interfaces: Ntot-1 = Nx+2*ng-1
        # We want to update only the physical cells: indices ng to ng+Nx-1
        # The fluxes needed: at interfaces ng-1 to ng+Nx (inclusive)
        # So, get all interfaces, then use fluxes at [ng-1:ng+Nx]
        U_L_int, U_R_int = muscl_reconstruct(U_g, gamma, limiter='minmod')  # (3, Ntot-1)
        fluxes = rusanov_flux(U_L_int, U_R_int, gamma)  # (3, Ntot-1)
        # FV update for physical cells: i = 0..Nx-1, which are U_g[:, ng:ng+Nx]
        # These are bounded by interfaces at ng-1 (left) and ng+Nx-1 (right)
        # So fluxes at indices ng-1 to ng+Nx-1 (inclusive), i.e. fluxes[:, ng-1:ng+Nx]
        dU = -(dt / dx) * (fluxes[:, ng:ng+Nx] - fluxes[:, ng-1:ng+Nx-1])
        U1 = U_cur + dU
        # Stage 2
        U1_g = fill_ghost(U1, U_g)
        U_L_int2, U_R_int2 = muscl_reconstruct(U1_g, gamma, limiter='minmod')
        fluxes2 = rusanov_flux(U_L_int2, U_R_int2, gamma)
        dU2 = -(dt / dx) * (fluxes2[:, ng:ng+Nx] - fluxes2[:, ng-1:ng+Nx-1])
        U2 = 0.5 * (U_cur + U1 + dU2)
        # Enforce positivity (avoid negative density/pressure)
        U2[0] = np.maximum(U2[0], 1e-8)
        prim = cons_to_prim(U2, gamma)
        prim[2] = np.maximum(prim[2], 1e-8)
        U2 = prim_to_cons(prim, gamma)
        U_cur = U2
        t += dt

    # --- Final output ---
    u_final = U_cur.copy()
    # Compute primitive variables for output
    rho = u_final[0]
    u = u_final[1] / rho
    E = u_final[2]
    p = (gamma - 1.0) * (E - 0.5 * rho * u ** 2)
    # Output as (rho, u, p) stacked
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)

    # --- Residual computation ---
    # Compute residual as discrete FV residual at final state
    U_g = fill_ghost(u_final, U_g)
    U_L_int, U_R_int = muscl_reconstruct(U_g, gamma, limiter='minmod')
    fluxes = rusanov_flux(U_L_int, U_R_int, gamma)
    # Residual for physical cells: (3, Nx)
    residual = -(fluxes[:, ng:ng+Nx] - fluxes[:, ng-1:ng+Nx-1]) / dx
    # For output, residual in primitive variables
    res_rho = residual[0]
    res_u = (residual[1] - u * residual[0]) / rho
    res_p = (gamma - 1.0) * (residual[2] - u * residual[1] + 0.5 * u ** 2 * residual[0])
    residual_out = np.stack([res_rho, res_u, res_p], axis=-1)  # shape (Nx, 3)

    # --- Output formatting ---
    u_out = np.asarray(u_out, dtype=float)
    residual_out = np.asarray(residual_out, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_out = np.nan_to_num(residual_out, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_out.shape == u_out.shape

    coords = {"x": x}
    t_array = np.array([t1])
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual_out
    }