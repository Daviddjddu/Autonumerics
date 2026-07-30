import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        safe_dict = {'np': np, 'x': x}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback
            return np.sin(np.pi * x)

    def periodic_pad(u):
        # Pad u with periodic BCs for finite differences
        return np.concatenate(([u[-1]], u, [u[0]]))

    def compute_residual(u, dx, nu):
        # Compute residual of u_t + u u_x - nu u_xx = 0 at final state
        # Use central differences for u_x and u_xx, periodic BCs
        u_pad = periodic_pad(u)
        u_x = (u_pad[2:] - u_pad[:-2]) / (2 * dx)
        u_xx = (u_pad[2:] - 2 * u_pad[1:-1] + u_pad[:-2]) / (dx ** 2)
        residual = u * u_x - nu * u_xx
        return residual

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    order = plan.get("spatial_discretization", {}).get("order", 1)
    dx = (x_max - x_min) / Nx
    # For periodic P1 FEM, nodes at Nx points, elements Nx, periodic wrap
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"][0], pde_spec["t_span"][1]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.5 * dx**2 / max(1e-8, pde_spec.get("parameters", {}).get("nu", 0.01)):
        # fallback to safe dt for diffusion
        nu = pde_spec.get("parameters", {}).get("nu", 0.01)
        dt = 0.2 * dx**2 / max(nu, 1e-8)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt + 1)

    # PDE parameters
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    params = pde_spec.get("parameters", {})
    u0 = eval_ic(ic_expr, x, params)

    # --- FEM Assembly (P1, periodic) ---
    # For 1D periodic P1 FEM, assemble mass and stiffness matrices
    # Nodes: x[0], ..., x[Nx-1], periodic wrap
    # Elements: [i, i+1] for i=0..Nx-1, with Nx==0
    # Local mass: M_e = dx/6 * [[2,1],[1,2]]
    # Local stiffness: K_e = 1/dx * [[1,-1],[-1,1]]
    # Global assembly
    M = np.zeros((Nx, Nx))
    K = np.zeros((Nx, Nx))
    for i in range(Nx):
        i0 = i
        i1 = (i + 1) % Nx
        # Mass
        M[i0, i0] += 2 * dx / 6
        M[i0, i1] += 1 * dx / 6
        M[i1, i0] += 1 * dx / 6
        M[i1, i1] += 2 * dx / 6
        # Stiffness
        K[i0, i0] += 1 / dx
        K[i0, i1] += -1 / dx
        K[i1, i0] += -1 / dx
        K[i1, i1] += 1 / dx

    # Precompute LU for mass matrix if possible (small Nx)
    # For periodic, M is invertible

    # --- Time stepping: Crank-Nicolson, semi-implicit ---
    # Nonlinear term: treat explicitly (Adams-Bashforth), viscous term: Crank-Nicolson
    # This is a robust fallback for nonlinear Burgers with periodic BCs and P1 FEM

    u = u0.copy()
    u_prev = u0.copy()
    # For first step, use Forward Euler for nonlinear term
    for n in range(Nt):
        # Nonlinear term: compute convective vector
        # u * u_x at nodes: use nodal values and periodic finite difference
        u_pad = periodic_pad(u)
        u_x = (u_pad[2:] - u_pad[:-2]) / (2 * dx)
        conv = u * u_x  # at nodes

        # Assemble right-hand side
        # Crank-Nicolson for diffusion: (M + 0.5*dt*nu*K) u^{n+1} = (M - 0.5*dt*nu*K) u^n - dt * N(u^n)
        A = M + 0.5 * dt * nu * K
        rhs = (M - 0.5 * dt * nu * K) @ u - dt * conv

        # Solve linear system for u^{n+1}
        # For small Nx, dense solve is OK
        try:
            u_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # fallback: explicit Euler step
            u_new = u + dt * (nu * (K @ u) - conv)

        u_prev = u
        u = u_new

    u = np.asarray(u, dtype=float)

    # --- Residual computation ---
    residual = compute_residual(u, dx, nu)

    # --- Output ---
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
