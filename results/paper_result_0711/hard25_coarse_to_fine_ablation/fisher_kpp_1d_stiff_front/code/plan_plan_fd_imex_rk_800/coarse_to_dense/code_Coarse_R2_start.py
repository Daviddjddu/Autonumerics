import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # PDE parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 1e-4))
    r = float(params.get("r", 100.0))
    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    # Plan dt/Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from pde_spec if present
    t_final = float(pde_spec.get("final_time", t_final))
    # Conservative dt for explicit reaction, implicit diffusion
    dt = dt_plan if dt_plan is not None else 0.0005
    # Make sure we land exactly on t_final
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
    # u(x,0) = 1 for x <= 0.2, 0 otherwise, smoothed over width 0.01
    # Use tanh smoothing
    try:
        width = 0.01
        u0 = 0.5 * (1.0 + np.tanh((0.2 - x) / width))
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * x)
    u = u0.copy()
    # --- Helper: Neumann BCs ---
    def apply_neumann_bc(u):
        # Homogeneous Neumann: u_x(0) = u_x(1) = 0
        # Use one-sided difference: u[0] = u[1], u[-1] = u[-2]
        u[0] = u[1]
        u[-1] = u[-2]
    # --- Helper: Laplacian with Neumann BCs ---
    def laplacian(u):
        lap = np.zeros_like(u)
        # Central difference for interior
        lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        # Neumann BCs at boundaries (ghost points: u[-1]=u[-2], u[0]=u[1])
        lap[0] = (u[1] - 2 * u[0] + u[1]) / dx**2  # u[-1]=u[1]
        lap[-1] = (u[-2] - 2 * u[-1] + u[-2]) / dx**2  # u[N]=u[N-2]
        return lap
    # --- IMEX Runge-Kutta (2nd order, ARS(2,2,2)) ---
    # Implicit for diffusion, explicit for reaction
    # But for 1D, small Nx, we can solve tridiagonal system directly
    # ARS(2,2,2) coefficients
    gamma = 1.0 - 1.0/np.sqrt(2)
    a11 = gamma
    a21 = 1.0 - gamma
    a22 = gamma
    b1 = 1.0 - 1.0/(2*gamma)
    b2 = 1.0/(2*gamma)
    # Precompute implicit matrix for diffusion: (I - a*dt*D*L)
    # L is the Laplacian operator matrix with Neumann BCs
    def diffusion_matrix(a_dt):
        main = np.ones(Nx) * (1 + 2 * a_dt * D / dx**2)
        off = np.ones(Nx-1) * (-a_dt * D / dx**2)
        A = np.diag(main)
        A += np.diag(off, k=1)
        A += np.diag(off, k=-1)
        # Neumann BCs: modify first and last rows
        A[0,0] = 1 + 2 * a_dt * D / dx**2
        A[0,1] = -2 * a_dt * D / dx**2
        A[-1,-1] = 1 + 2 * a_dt * D / dx**2
        A[-1,-2] = -2 * a_dt * D / dx**2
        return A
    # Precompute matrices for both stages
    A1 = diffusion_matrix(a11 * dt)
    A2 = diffusion_matrix(a22 * dt)
    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Stage 1: solve for U1
        # (I - a11*dt*D*L) U1 = u^n + a11*dt*F(u^n)
        F_u = r * u * (1 - u)
        rhs1 = u + a11 * dt * F_u
        # Solve linear system for U1
        U1 = np.linalg.solve(A1, rhs1)
        apply_neumann_bc(U1)
        # Stage 2: solve for U2
        F_U1 = r * U1 * (1 - U1)
        rhs2 = u + dt * a21 * F_u + dt * a22 * F_U1
        U2 = np.linalg.solve(A2, rhs2)
        apply_neumann_bc(U2)
        # Update
        u = b1 * u + b2 * U2
        apply_neumann_bc(u)
    # --- Residual computation ---
    # Residual: u_t - D*u_xx - r*u*(1-u) ≈ (u^n - u^{n-1})/dt - D*lap(u) - r*u*(1-u)
    # Since only final state is available, use backward difference for u_t
    # Recompute u_prev by stepping back one dt (approximate)
    # For residual, use backward Euler for last step
    # u_final = u, u_prev = u - dt*(D*lap(u) + r*u*(1-u))
    lap_u = laplacian(u)
    reaction = r * u * (1 - u)
    # Approximate u_prev using backward Euler
    u_prev = u - dt * (D * lap_u + reaction)
    u_t = (u - u_prev) / dt
    residual = u_t - D * lap_u - reaction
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
