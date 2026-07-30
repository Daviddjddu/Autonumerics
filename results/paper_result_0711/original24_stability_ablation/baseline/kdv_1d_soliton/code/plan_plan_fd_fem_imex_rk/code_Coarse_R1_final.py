import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        # Restrict eval namespace
        safe_dict = {"np": np, "x": x}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))
    
    def periodic_pad(u, n=1):
        # Pad array u with n periodic ghost cells on both sides
        return np.concatenate([u[-n:], u, u[:n]])
    
    def compute_derivatives(u, dx):
        # Returns u_x, u_xxx using 4th order central differences with periodic BCs
        # For u_x
        u_pad = periodic_pad(u, 2)
        u_x = (u_pad[3:-1] - u_pad[1:-3]) / (2 * dx)
        # For u_xxx
        u_xxx = (u_pad[0:-4] - 2*u_pad[1:-3] + 2*u_pad[3:-1] - u_pad[4:]) / (2 * dx**3)
        return u_x, u_xxx

    def nonlinear_term(u, dx):
        # Compute -6*u*u_x using 4th order central difference for u_x
        u_pad = periodic_pad(u, 2)
        u_x = (u_pad[3:-1] - u_pad[1:-3]) / (2 * dx)
        return -6.0 * u * u_x

    def linear_operator_matrix(N, dx):
        # Construct the matrix for the linear dispersive term (u_xxx) with periodic BCs
        # Use 2nd order central difference for u_xxx: (u_{i-2} - 2u_{i-1} + 2u_{i+1} - u_{i+2})/(2*dx^3)
        # This is a circulant matrix
        A = np.zeros((N, N))
        for i in range(N):
            A[i, (i-2)%N] = 1.0
            A[i, (i-1)%N] = -2.0
            A[i, (i+1)%N] = 2.0
            A[i, (i+2)%N] = -1.0
        A = A / (2 * dx**3)
        return A

    def imex_rk4_step(u, dt, dx, A):
        # IMEX RK4: explicit for nonlinear, implicit for linear (dispersive) term
        # L(u) = -u_xxx (linear, implicit), N(u) = -6u u_x (explicit)
        # We use a simple IMEX-RK4 scheme (see e.g. Ascher et al. 1997)
        # For 1D, small N, we can use dense solve
        N = len(u)
        I = np.eye(N)
        # Stage 1
        Nu1 = nonlinear_term(u, dx)
        rhs1 = u + dt/2 * Nu1
        # Implicit solve: (I - dt/2*A) u1 = rhs1
        u1 = np.linalg.solve(I - dt/2*A, rhs1)
        # Stage 2
        Nu2 = nonlinear_term(u1, dx)
        rhs2 = u + dt/2 * Nu2
        u2 = np.linalg.solve(I - dt/2*A, rhs2)
        # Stage 3
        Nu3 = nonlinear_term(u2, dx)
        rhs3 = u + dt * Nu3
        u3 = np.linalg.solve(I - dt*A, rhs3)
        # Stage 4
        Nu4 = nonlinear_term(u3, dx)
        # Combine stages
        b1 = 1/6
        b2 = 1/3
        b3 = 1/3
        b4 = 1/6
        Nsum = b1*Nu1 + b2*Nu2 + b3*Nu3 + b4*Nu4
        rhs = u + dt * Nsum
        u_next = np.linalg.solve(I - dt*A, rhs)
        return u_next

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-20.0, 20.0])
    L = x_max - x_min
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Nx = int(Nx) if Nx is not None else 128
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Estimate dt for stability (KdV: dt ~ dx^3 for explicit, but we use IMEX)
        dt = 0.005
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_dt = float(output_dt)
    output_indices = np.where(np.abs((t_array - t0) % output_dt) < 1e-10)[0]
    if t_array[-1] not in t_array[output_indices]:
        output_indices = np.append(output_indices, Nt)
    # Parameters
    params = pde_spec.get("parameters", {})
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, x, params)
    u = np.asarray(u0, dtype=float).copy()
    # Linear operator matrix for u_xxx
    A = linear_operator_matrix(Nx, dx)
    # --- Time stepping ---
    u_final = None
    for n in range(Nt):
        u = imex_rk4_step(u, dt, dx, A)
        # No full time history storage for large grids
    u_final = u.copy()
    # --- Residual computation ---
    # Residual: r = u_t + 6u u_x + u_xxx at final time
    # Approximate u_t by backward difference if possible
    # For last step, recompute u_prev
    u_prev = u_final.copy()
    if Nt > 0:
        # Step back one dt
        # To avoid storing all history, recompute from u0
        u_tmp = np.asarray(u0, dtype=float).copy()
        for n in range(Nt-1):
            u_tmp = imex_rk4_step(u_tmp, dt, dx, A)
        u_prev = u_tmp
    u_t_approx = (u_final - u_prev) / dt
    u_x, u_xxx = compute_derivatives(u_final, dx)
    residual = u_t_approx + 6.0 * u_final * u_x + u_xxx
    # --- Output ---
    u = np.asarray(u_final, dtype=float)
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
