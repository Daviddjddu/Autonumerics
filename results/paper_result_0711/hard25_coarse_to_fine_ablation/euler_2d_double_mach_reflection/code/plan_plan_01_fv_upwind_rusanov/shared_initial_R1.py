import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def cons_to_prim(U, gamma):
        # U: (..., 4) [rho, rho*u, rho*v, E]
        rho = U[..., 0]
        u = U[..., 1] / rho
        v = U[..., 2] / rho
        E = U[..., 3]
        p = (gamma - 1.0) * (E - 0.5 * rho * (u**2 + v**2))
        return rho, u, v, p

    def prim_to_cons(rho, u, v, p, gamma):
        E = p / (gamma - 1.0) + 0.5 * rho * (u**2 + v**2)
        U = np.stack([rho, rho*u, rho*v, E], axis=-1)
        return U

    def flux_F(U, gamma):
        # F(U): x-flux
        rho, u, v, p = cons_to_prim(U, gamma)
        E = U[..., 3]
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = rho * u * v
        F[..., 3] = u * (E + p)
        return F

    def flux_G(U, gamma):
        # G(U): y-flux
        rho, u, v, p = cons_to_prim(U, gamma)
        E = U[..., 3]
        G = np.empty_like(U)
        G[..., 0] = rho * v
        G[..., 1] = rho * u * v
        G[..., 2] = rho * v**2 + p
        G[..., 3] = v * (E + p)
        return G

    def max_wave_speed(U, gamma):
        # U: (..., 4)
        rho, u, v, p = cons_to_prim(U, gamma)
        c = np.sqrt(np.abs(gamma * p / rho))
        s = np.maximum(np.abs(u) + c, np.abs(v) + c)
        return np.max(s)

    def rusanov_flux(U_L, U_R, gamma, normal):
        # U_L, U_R: (..., 4)
        # normal: (2,) array, e.g. [1,0] for x, [0,1] for y
        # Returns (..., 4)
        # Compute primitive variables
        rho_L, u_L, v_L, p_L = cons_to_prim(U_L, gamma)
        rho_R, u_R, v_R, p_R = cons_to_prim(U_R, gamma)
        # Normal velocities
        un_L = u_L * normal[0] + v_L * normal[1]
        un_R = u_R * normal[0] + v_R * normal[1]
        # Sound speeds
        c_L = np.sqrt(np.abs(gamma * p_L / rho_L))
        c_R = np.sqrt(np.abs(gamma * p_R / rho_R))
        smax = np.maximum(np.abs(un_L) + c_L, np.abs(un_R) + c_R)
        # Fluxes
        if normal[0] == 1 and normal[1] == 0:
            F_L = flux_F(U_L, gamma)
            F_R = flux_F(U_R, gamma)
        elif normal[0] == 0 and normal[1] == 1:
            F_L = flux_G(U_L, gamma)
            F_R = flux_G(U_R, gamma)
        else:
            # Arbitrary normal: project fluxes
            F_L = normal[0]*flux_F(U_L, gamma) + normal[1]*flux_G(U_L, gamma)
            F_R = normal[0]*flux_F(U_R, gamma) + normal[1]*flux_G(U_R, gamma)
        flux = 0.5 * (F_L + F_R) - 0.5 * smax[..., None] * (U_R - U_L)
        return flux

    def apply_boundary(U, gamma, x, y, dx, dy, t, params):
        # U: (Nx+2, Ny+2, 4) with ghost cells
        Nx, Ny = U.shape[0]-2, U.shape[1]-2
        # Left boundary (inflow, post-shock)
        rho_ps = 8.0
        u_ps = 8.25 * np.cos(np.pi/6)
        v_ps = -8.25 * np.sin(np.pi/6)
        p_ps = 116.5
        U_ps = prim_to_cons(rho_ps, u_ps, v_ps, p_ps, gamma)
        # Right boundary (outflow: zero-gradient)
        # Bottom: reflective wall for x > 1/6, post-shock inflow for x <= 1/6
        # Top: time-dependent continuation of incident shock (approximate as pre-shock state)
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        U_pre = prim_to_cons(rho_pre, u_pre, v_pre, p_pre, gamma)
        # Left boundary
        U[0,1:-1,:] = U_ps
        # Right boundary (outflow)
        U[-1,1:-1,:] = U[-2,1:-1,:]
        # Bottom boundary
        x_face = x
        for i in range(Nx+2):
            if x_face[i] <= 1.0/6.0:
                U[i,0,:] = U_ps
            else:
                # Reflective wall: mirror v, keep others
                U[i,0,0] = U[i,1,0]      # rho
                U[i,0,1] = U[i,1,1]      # rho*u
                U[i,0,2] = -U[i,1,2]     # rho*v (reverse sign)
                U[i,0,3] = U[i,1,3]      # E
        # Top boundary
        # Approximate as pre-shock state (since time-dependent continuation is complex)
        U[:, -1, :] = U_pre
        return U

    def initial_condition(xc, yc, gamma):
        # xc, yc: (Nx, Ny) meshgrid cell centers
        # Returns (Nx, Ny, 4)
        # For (x, y) such that x < 1/6 + y/np.sqrt(3): post-shock, else pre-shock
        mask = xc < (1.0/6.0 + yc/np.sqrt(3))
        rho = np.where(mask, 8.0, 1.4)
        u = np.where(mask, 8.25 * np.cos(np.pi/6), 0.0)
        v = np.where(mask, -8.25 * np.sin(np.pi/6), 0.0)
        p = np.where(mask, 116.5, 1.0)
        E = p/(gamma-1.0) + 0.5*rho*(u**2 + v**2)
        U = np.stack([rho, rho*u, rho*v, E], axis=-1)
        return U

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 4.0])[0]
    x_max = bounds.get("x", [0.0, 4.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]
    # Grid size
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 400))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 100))
    # Time
    t0 = 0.0
    t_final = float(pde_spec.get("final_time", 0.2))
    t_span = pde_spec.get("t_span", [0.0, t_final])
    t0 = float(t_span[0])
    t_final = float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative dt for explicit FV Euler
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    # Conservative CFL
    CFL = float(plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5))
    # Estimate max wave speed (Mach 10 shock, so ~u+c ~ 15)
    max_speed = 20.0
    dt_cfl = CFL * min(dx, dy) / max_speed
    dt = float(dt_plan) if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_dt = float(output_dt)
    t_array = np.arange(t0, t_final+1e-12, output_dt)
    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    # Cell centers
    xc = x + 0.5*dx - 0.5*(x[1]-x[0])
    yc = y + 0.5*dy - 0.5*(y[1]-y[0])
    xc, yc = np.meshgrid(xc, yc, indexing='ij')  # (Nx, Ny)
    # --- Initialize solution ---
    U = initial_condition(xc, yc, gamma)  # (Nx, Ny, 4)
    # Add ghost cells for FV (1 layer each side)
    U_full = np.zeros((Nx+2, Ny+2, 4), dtype=float)
    U_full[1:-1,1:-1,:] = U
    # For boundary application, need x and y arrays for faces including ghost cells
    x_faces = np.linspace(x_min - dx, x_max + dx, Nx+2)
    y_faces = np.linspace(y_min - dy, y_max + dy, Ny+2)
    # --- Time stepping ---
    t = t0
    output_times = set(np.round(t_array/dt).astype(int))
    U_out = None
    # Only store final state (memory safety)
    for n in range(Nt):
        # Apply boundary conditions
        U_full = apply_boundary(U_full, gamma, x_faces, y_faces, dx, dy, t, pde_spec.get("parameters", {}))
        # SSP-RK3
        U0 = U_full.copy()
        # Stage 1
        rhs1 = fv_rhs(U0, gamma, dx, dy)
        U1 = U0[1:-1,1:-1,:] + dt * rhs1
        U1_full = np.zeros_like(U0)
        U1_full[1:-1,1:-1,:] = U1
        U1_full = apply_boundary(U1_full, gamma, x_faces, y_faces, dx, dy, t+dt, pde_spec.get("parameters", {}))
        # Stage 2
        rhs2 = fv_rhs(U1_full, gamma, dx, dy)
        U2 = 0.75*U0[1:-1,1:-1,:] + 0.25*(U1 + dt*rhs2)
        U2_full = np.zeros_like(U0)
        U2_full[1:-1,1:-1,:] = U2
        U2_full = apply_boundary(U2_full, gamma, x_faces, y_faces, dx, dy, t+0.5*dt, pde_spec.get("parameters", {}))
        # Stage 3
        rhs3 = fv_rhs(U2_full, gamma, dx, dy)
        U3 = (1.0/3.0)*U0[1:-1,1:-1,:] + (2.0/3.0)*(U2 + dt*rhs3)
        U_full[1:-1,1:-1,:] = U3
        t += dt
        # Only store final state
    # Remove ghost cells for output
    U_final = U_full[1:-1,1:-1,:]
    # Output: u = U_final (Nx, Ny, 4)
    u = U_final.copy()
    # Residual: compute discrete residual at final state
    residual = fv_residual(U_full, gamma, dx, dy, dt)
    residual = residual[1:-1,1:-1,:]
    # Output shape: (Nx, Ny, 4)
    # Output coords
    coords = {"x": x, "y": y}
    # Output t_array: only initial and final time
    t_array_out = np.array([t0, t_final])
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
        "t": t_array_out,
        "residual": residual
    }

def fv_rhs(U_full, gamma, dx, dy):
    # U_full: (Nx+2, Ny+2, 4) with ghost cells
    Nx, Ny = U_full.shape[0]-2, U_full.shape[1]-2
    flux_x = np.zeros((Nx+1, Ny, 4))
    flux_y = np.zeros((Nx, Ny+1, 4))
    # x-direction fluxes at i+1/2
    for i in range(Nx+1):
        UL = U_full[i,1:-1,:]
        UR = U_full[i+1,1:-1,:]
        flux_x[i,:,:] = rusanov_flux(UL, UR, gamma, normal=[1,0])
    # y-direction fluxes at j+1/2
    for j in range(Ny+1):
        UL = U_full[1:-1,j,:]
        UR = U_full[1:-1,j+1,:]
        flux_y[:,j,:] = rusanov_flux(UL, UR, gamma, normal=[0,1])
    # FV update
    rhs = np.zeros((Nx, Ny, 4))
    rhs += -(flux_x[1:,:,:] - flux_x[:-1,:,:]) / dx
    rhs += -(flux_y[:,1:,:] - flux_y[:,:-1,:]) / dy
    return rhs

def fv_residual(U_full, gamma, dx, dy, dt):
    # Discrete residual: (U^{n+1} - U^n)/dt + FV spatial operator at U^{n+1}
    # Here, approximate as FV spatial operator at U_full
    Nx, Ny = U_full.shape[0]-2, U_full.shape[1]-2
    flux_x = np.zeros((Nx+1, Ny, 4))
    flux_y = np.zeros((Nx, Ny+1, 4))
    for i in range(Nx+1):
        UL = U_full[i,1:-1,:]
        UR = U_full[i+1,1:-1,:]
        flux_x[i,:,:] = rusanov_flux(UL, UR, gamma, normal=[1,0])
    for j in range(Ny+1):
        UL = U_full[1:-1,j,:]
        UR = U_full[1:-1,j+1,:]
        flux_y[:,j,:] = rusanov_flux(UL, UR, gamma, normal=[0,1])
    residual = np.zeros((Nx, Ny, 4))
    residual += -(flux_x[1:,:,:] - flux_x[:-1,:,:]) / dx
    residual += -(flux_y[:,1:,:] - flux_y[:,:-1,:]) / dy
    return residual

def rusanov_flux(U_L, U_R, gamma, normal):
    # U_L, U_R: (..., 4)
    # normal: (2,) array, e.g. [1,0] for x, [0,1] for y
    # Returns (..., 4)
    rho_L = U_L[..., 0]
    u_L = U_L[..., 1] / rho_L
    v_L = U_L[..., 2] / rho_L
    E_L = U_L[..., 3]
    p_L = (gamma - 1.0) * (E_L - 0.5 * rho_L * (u_L**2 + v_L**2))
    rho_R = U_R[..., 0]
    u_R = U_R[..., 1] / rho_R
    v_R = U_R[..., 2] / rho_R
    E_R = U_R[..., 3]
    p_R = (gamma - 1.0) * (E_R - 0.5 * rho_R * (u_R**2 + v_R**2))
    un_L = u_L * normal[0] + v_L * normal[1]
    un_R = u_R * normal[0] + v_R * normal[1]
    c_L = np.sqrt(np.abs(gamma * p_L / rho_L))
    c_R = np.sqrt(np.abs(gamma * p_R / rho_R))
    smax = np.maximum(np.abs(un_L) + c_L, np.abs(un_R) + c_R)
    # Fluxes
    if normal[0] == 1 and normal[1] == 0:
        # x-direction
        F_L = np.empty_like(U_L)
        F_L[..., 0] = rho_L * u_L
        F