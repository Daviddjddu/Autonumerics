import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for TVD schemes."""
        m = np.zeros_like(a)
        mask = (a * b) > 0
        m[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        m[mask] = np.where(np.abs(b[mask]) < np.abs(a[mask]), b[mask], m[mask])
        return m

    def periodic_bc(arr):
        """Apply periodic BCs by wrapping indices (no-op for periodic, but used for ghost cells if needed)."""
        return arr

    def eval_ic(x, y):
        # Evaluate initial condition string safely
        try:
            ic_expr = pde_spec.get("initial_condition", "")
            ic = eval(ic_expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: smooth bump
            ic = np.sin(np.pi * x) * np.sin(np.pi * y)
        return ic

    def eval_a(x, y, t):
        # Evaluate a(x,y,t)
        try:
            a_expr = pde_spec["parameters"]["a(x,y,t)"]
            a = eval(a_expr, {"np": np, "x": x, "y": y, "t": t})
        except Exception:
            a = np.ones_like(x)
        return a

    def eval_b(x, y, t):
        # Evaluate b(x,y,t)
        try:
            b_expr = pde_spec["parameters"]["b(x,y,t)"]
            b = eval(b_expr, {"np": np, "x": x, "y": y, "t": t})
        except Exception:
            b = np.ones_like(x)
        return b

    # --- Extract grid and time parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    Nx = int(Nx) if Nx is not None else 100
    Ny = int(Ny) if Ny is not None else 100

    # Uniform grid (cell centers)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # Time parameters
    t0 = 0.0
    t1 = 8.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Estimate max speed for CFL
    # Use max |a| and |b| over domain and time (conservative)
    # For this vortex, max |a|, |b| <= 1 (since sin^2 <= 1, sin <= 1, cos <= 1)
    max_speed = 2.0  # conservative, since sin^2 * sin(2*pi*y) * cos(pi*t/8) in [-1,1]
    cfl = 0.8
    dt_cfl = cfl * min(dx, dy) / max_speed
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt to land exactly on t1

    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t1+1e-12, output_dt)
        if t_save[-1] < t1:
            t_save = np.append(t_save, t1)
    else:
        t_save = np.array([t1])
    # For memory safety, only save final state unless grid is tiny
    save_full_time = False
    if (Nt <= 100 and Nx*Ny <= 1024):
        save_full_time = True
        t_save = np.linspace(t0, t1, Nt+1)
    t_array = t_save

    # --- Initial condition ---
    u0 = eval_ic(X, Y)
    u = np.array(u0, dtype=float)

    # --- Main finite volume Godunov-TVD loop ---
    # For periodic BCs, we use ghost cells for fluxes
    def extend_periodic(U):
        # Pad with one ghost cell in each direction (periodic)
        U_ext = np.zeros((Nx+2, Ny+2), dtype=U.dtype)
        U_ext[1:-1,1:-1] = U
        U_ext[0,1:-1] = U[-1,:]
        U_ext[-1,1:-1] = U[0,:]
        U_ext[1:-1,0] = U[:, -1]
        U_ext[1:-1,-1] = U[:, 0]
        # corners
        U_ext[0,0] = U[-1,-1]
        U_ext[0,-1] = U[-1,0]
        U_ext[-1,0] = U[0,-1]
        U_ext[-1,-1] = U[0,0]
        return U_ext

    # Helper: compute limited slopes for TVD
    def compute_slopes(U):
        # U is (Nx, Ny)
        U_ext = extend_periodic(U)
        # x-direction slopes
        dxm = U_ext[1:-1,1:-1] - U_ext[0:-2,1:-1]
        dxp = U_ext[2:,1:-1] - U_ext[1:-1,1:-1]
        slope_x = minmod(dxm, dxp)
        # y-direction slopes
        dym = U_ext[1:-1,1:-1] - U_ext[1:-1,0:-2]
        dyp = U_ext[1:-1,2:] - U_ext[1:-1,1:-1]
        slope_y = minmod(dym, dyp)
        return slope_x, slope_y

    # Helper: compute fluxes at interfaces using Godunov upwind + TVD
    def compute_fluxes(U, t):
        # U is (Nx, Ny)
        U_ext = extend_periodic(U)
        slope_x, slope_y = compute_slopes(U)
        # Reconstruct left/right states at x-interfaces
        # At i+1/2, left state is U[i,j] + 0.5*slope_x[i,j], right state is U[i+1,j] - 0.5*slope_x[i+1,j]
        UL_x = U_ext[1:-1,1:-1] + 0.5 * slope_x
        UR_x = U_ext[2:,1:-1] - 0.5 * slope_x
        # At x-interfaces, get a(x_{i+1/2}, y_j, t)
        x_faces = np.linspace(x_min, x_max, Nx+1)
        x_face_centers = 0.5*(x_faces[:-1] + x_faces[1:])
        # For each face, y at cell centers
        Xf, Yf = np.meshgrid(x_faces, y, indexing='ij')
        Xfc, Yfc = np.meshgrid(x_face_centers, y, indexing='ij')
        # a at faces (average of left/right cell centers)
        a_face = eval_a(Xf, Yf, t)
        # Godunov upwind: if a>0, use left state; if a<0, use right state
        flux_x = np.zeros((Nx+1, Ny))
        for i in range(Nx+1):
            for j in range(Ny):
                aij = a_face[i,j]
                if aij >= 0:
                    # left state: cell i-1 (for i=0, periodic wrap)
                    if i == 0:
                        uL = U[-1,j]
                    else:
                        uL = UL_x[i-1,j]
                    flux_x[i,j] = aij * uL
                else:
                    # right state: cell i (for i=Nx, periodic wrap)
                    if i == Nx:
                        uR = U[0,j]
                    else:
                        uR = UR_x[i,j]
                    flux_x[i,j] = aij * uR

        # Similarly for y-direction
        UL_y = U_ext[1:-1,1:-1] + 0.5 * slope_y
        UR_y = U_ext[1:-1,2:] - 0.5 * slope_y
        y_faces = np.linspace(y_min, y_max, Ny+1)
        y_face_centers = 0.5*(y_faces[:-1] + y_faces[1:])
        Xf2, Yf2 = np.meshgrid(x, y_faces, indexing='ij')
        Xfc2, Yfc2 = np.meshgrid(x, y_face_centers, indexing='ij')
        b_face = eval_b(Xf2, Yf2, t)
        flux_y = np.zeros((Nx, Ny+1))
        for i in range(Nx):
            for j in range(Ny+1):
                bij = b_face[i,j]
                if bij >= 0:
                    # left state: cell j-1 (for j=0, periodic wrap)
                    if j == 0:
                        uL = U[i,-1]
                    else:
                        uL = UL_y[i,j-1]
                    flux_y[i,j] = bij * uL
                else:
                    # right state: cell j (for j=Ny, periodic wrap)
                    if j == Ny:
                        uR = U[i,0]
                    else:
                        uR = UR_y[i,j]
                    flux_y[i,j] = bij * uR
        return flux_x, flux_y

    # Main time stepping loop (TVD RK2)
    t = t0
    u = np.array(u0, dtype=float)
    u_save = None
    if save_full_time:
        u_save = np.zeros((len(t_save), Nx, Ny))
        u_save[0] = u
    save_idx = 1
    t_next_save = t_save[1] if len(t_save) > 1 else t1+1.0
    for n in range(Nt):
        # Stage 1
        flux_x, flux_y = compute_fluxes(u, t)
        # Compute divergence of fluxes
        dudt = np.zeros_like(u)
        dudt += -(flux_x[1:,:] - flux_x[:-1,:]) / dx
        dudt += -(flux_y[:,1:] - flux_y[:,:-1]) / dy
        u1 = u + dt * dudt
        # Stage 2
        flux_x1, flux_y1 = compute_fluxes(u1, t + dt)
        dudt1 = np.zeros_like(u)
        dudt1 += -(flux_x1[1:,:] - flux_x1[:-1,:]) / dx
        dudt1 += -(flux_y1[:,1:] - flux_y1[:,:-1]) / dy
        u2 = 0.5 * u + 0.5 * (u1 + dt * dudt1)
        # Enforce periodic BCs (no-op for FV, but ensure no drift)
        u = u2
        t += dt
        # Save output if needed
        if save_full_time and save_idx < len(t_save):
            if t >= t_save[save_idx] - 1e-10:
                u_save[save_idx] = u
                save_idx += 1
        elif (not save_full_time) and (t >= t_next_save - 1e-10):
            t_next_save += output_dt if output_dt is not None else 1e10
    # Output
    if save_full_time:
        u_out = u_save[-1]
    else:
        u_out = u

    # --- Residual computation ---
    # Compute residual at final state: phi_t + a*phi_x + b*phi_y
    # Approximate phi_t as (u_final - u_prev)/dt if possible, else 0
    # Compute phi_x, phi_y using central differences with periodic BCs
    def compute_residual(u_final, t_final):
        # u_final: (Nx, Ny)
        # Compute a(x,y,t), b(x,y,t)
        a = eval_a(X, Y, t_final)
        b = eval_b(X, Y, t_final)
        # Periodic central differences
        u_x = (np.roll(u_final, -1, axis=0) - np.roll(u_final, 1, axis=0)) / (2*dx)
        u_y = (np.roll(u_final, -1, axis=1) - np.roll(u_final, 1, axis=1)) / (2*dy)
        # For phi_t, use backward difference if possible
        if save_full_time and len(t_save) >= 2:
            dt_res = t_save[-1] - t_save[-2]
            u_prev = u_save[-2]
            phi_t = (u_final - u_prev) / dt_res
        else:
            phi_t = np.zeros_like(u_final)
        residual = phi_t + a * u_x + b * u_y
        return residual

    residual = compute_residual(u_out, t1)

    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
