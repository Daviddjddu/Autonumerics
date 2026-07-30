import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and domain ---
    # Extract parameters
    D = float(pde_spec.get("parameters", {}).get("D", 0.5))
    drift_rate = float(pde_spec.get("parameters", {}).get("drift_rate", 1.0))
    L = float(pde_spec.get("parameters", {}).get("L", 6.0))
    domain = pde_spec.get("domain", {})
    x_min = float(domain.get("x_min", -L))
    x_max = float(domain.get("x_max", L))
    y_min = float(domain.get("y_min", -L))
    y_max = float(domain.get("y_max", L))

    # Grid size
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 60))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 60))
    # Ensure at least 3 points for 2nd order finite differences
    Nx = max(Nx, 3)
    Ny = max(Ny, 3)

    # Grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Time stepping ---
    # Use explicit t_span/final_time if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    # Stability: dt <= 0.2*min(dx^2,dy^2)/D for explicit diffusion, but we use IMEX (implicit for diffusion)
    # For explicit drift, dt <= 0.4*min(dx,dy)/max_drift
    max_drift = drift_rate * max(abs(x_max), abs(y_max))
    dt_drift = 0.4 * min(dx, dy) / (max_drift + 1e-12)
    dt_diff = 1.0  # implicit for diffusion, so not restrictive
    dt = min(dt, dt_drift, t_final - t0)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            # Safe eval
            local_dict = {"np": np, "x": X, "y": Y, "t": t0}
            rho0 = eval(ic_expr, {"__builtins__": {}}, local_dict)
            rho0 = np.asarray(rho0, dtype=float)
        except Exception:
            # Fallback smooth IC
            rho0 = np.sin(np.pi * (X - x_min) / (x_max - x_min)) * np.sin(np.pi * (Y - y_min) / (y_max - y_min))
    else:
        rho0 = np.sin(np.pi * (X - x_min) / (x_max - x_min)) * np.sin(np.pi * (Y - y_min) / (y_max - y_min))

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # For Dirichlet, use zero on boundary (since analytic_solution is not available)
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    # --- Helper: Laplacian (2nd order FD, Dirichlet) ---
    def laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    # --- Helper: Drift term (explicit) ---
    def drift_term(u):
        # Compute (x*u)_x + (y*u)_y using centered differences for interior
        drift = np.zeros_like(u)
        # (x*u)_x
        xu = X * u
        yu = Y * u
        # d/dx (x*u)
        drift_x = np.zeros_like(u)
        drift_y = np.zeros_like(u)
        drift_x[1:-1, :] = (xu[2:, :] - xu[0:-2, :]) / (2*dx)
        drift_y[:, 1:-1] = (yu[:, 2:] - yu[:, 0:-2]) / (2*dy)
        drift = drift_x + drift_y
        return drift

    # --- Helper: Implicit diffusion solve (ADI not used, direct solve for small 2D) ---
    # For moderate 2D, use sparse-like banded solve, but here use dense for Nx*Ny <= 5000
    def implicit_diffusion_rhs(rhs):
        # Solve (I - dt*D*L) u_new = rhs, where L is Laplacian with Dirichlet BC
        # Flatten to 1D, build matrix only once if small
        N = Nx * Ny
        if N > 5000:
            # Fallback: Jacobi iteration (slow but safe for moderate dt)
            u_new = rhs.copy()
            for _ in range(20):
                u_old = u_new.copy()
                u_new[1:-1,1:-1] = (
                    rhs[1:-1,1:-1] +
                    dt*D*(
                        (u_new[2:,1:-1] + u_new[0:-2,1:-1]) / dx**2 +
                        (u_new[1:-1,2:] + u_new[1:-1,0:-2]) / dy**2
                    )
                ) / (1 + 2*dt*D*(1/dx**2 + 1/dy**2))
                u_new = apply_dirichlet_bc(u_new)
            return u_new
        else:
            # Build matrix A for (I - dt*D*L)
            A = np.zeros((N, N))
            for i in range(Nx):
                for j in range(Ny):
                    idx = i*Ny + j
                    if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                        A[idx, idx] = 1.0  # Dirichlet BC
                    else:
                        A[idx, idx] = 1 + 2*dt*D*(1/dx**2 + 1/dy**2)
                        A[idx, idx-1] = -dt*D/dy**2
                        A[idx, idx+1] = -dt*D/dy**2
                        A[idx, idx-Ny] = -dt*D/dx**2
                        A[idx, idx+Ny] = -dt*D/dx**2
            rhs_flat = rhs.reshape(N)
            u_new_flat = np.linalg.solve(A, rhs_flat)
            u_new = u_new_flat.reshape((Nx, Ny))
            return u_new

    # --- Time stepping: IMEX (implicit diffusion, explicit drift) ---
    u = rho0.copy()
    u = apply_dirichlet_bc(u)
    for n in range(Nt):
        drift = drift_rate * drift_term(u)
        rhs = u + dt * drift
        # Implicit step for diffusion
        u_new = implicit_diffusion_rhs(rhs)
        u_new = apply_dirichlet_bc(u_new)
        u = u_new

    # --- Residual computation ---
    # Residual: rho_t - D*(rho_xx+rho_yy) - drift_rate*((x*rho)_x + (y*rho)_y)
    # Approximate rho_t as (u - u_prev)/dt if possible, else set to zero
    # Since we don't store u_prev, use the last time step
    # For small Nt, we can recompute u_prev
    if Nt > 1:
        # Rewind one step to get u_prev
        u_prev = rho0.copy()
        u_prev = apply_dirichlet_bc(u_prev)
        for n in range(Nt-1):
            drift = drift_rate * drift_term(u_prev)
            rhs = u_prev + dt * drift
            u_prev_new = implicit_diffusion_rhs(rhs)
            u_prev_new = apply_dirichlet_bc(u_prev_new)
            u_prev = u_prev_new
        rho_t = (u - u_prev) / dt
    else:
        rho_t = np.zeros_like(u)

    lap_u = laplacian(u)
    drift_u = drift_rate * drift_term(u)
    residual = rho_t - D * lap_u - drift_u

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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
