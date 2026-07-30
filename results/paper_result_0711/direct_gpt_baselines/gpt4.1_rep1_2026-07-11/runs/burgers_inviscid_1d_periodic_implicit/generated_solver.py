import numpy as np

def solve_pde(pde_spec, plan):
    # Extract domain and problem parameters
    x_min = pde_spec["domain"]["bounds"]["x"][0]
    x_max = pde_spec["domain"]["bounds"]["x"][1]
    t0 = pde_spec["t_span"][0]
    tf = pde_spec["t_span"][1]
    L = x_max - x_min

    # Discretization parameters (chosen for stability and accuracy)
    Nx = 256  # spatial points
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid

    dt = 0.001  # time step (implicit, so can be larger than explicit)
    Nt = int(np.ceil((tf - t0) / dt))
    dt = (tf - t0) / Nt  # adjust dt to hit tf exactly
    t = np.linspace(t0, tf, Nt + 1)

    # Initial condition
    u = np.sin(x)
    u_hist = [u.copy()]

    # Helper: periodic first derivative using central difference
    def dudx(u):
        return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

    # Helper: residual for Burgers equation at each point
    def residual(u, u_prev):
        return (u - u_prev) / dt + u * dudx(u)

    # Newton-Raphson for implicit time stepping
    def step(u_prev):
        u_new = u_prev.copy()
        max_iter = 20
        tol = 1e-10
        for it in range(max_iter):
            f = (u_new - u_prev) / dt + u_new * dudx(u_new)
            # Jacobian: J = I/dt + diag(dudx(u_new)) + diag(u_new) * D
            # where D is the central difference matrix
            D = (np.roll(np.eye(Nx), -1, axis=1) - np.roll(np.eye(Nx), 1, axis=1)) / (2 * dx)
            J = np.eye(Nx) / dt + np.diag(dudx(u_new)) + np.diag(u_new) @ D
            # Solve J * delta = -f
            try:
                delta = np.linalg.solve(J, -f)
            except np.linalg.LinAlgError:
                # fallback: use pseudo-inverse if singular
                delta = np.linalg.pinv(J) @ -f
            u_new += delta
            if np.linalg.norm(delta, np.inf) < tol:
                break
        return u_new

    # Time stepping loop
    for n in range(Nt):
        u = step(u)
        u_hist.append(u.copy())

    u_hist = np.array(u_hist)  # shape (Nt+1, Nx)

    # Compute residual at final time
    res = residual(u_hist[-1], u_hist[-2])

    # Prepare output
    result = {
        "u": u_hist,
        "coords": {"x": x, "t": t},
        "residual": res
    }
    return result
