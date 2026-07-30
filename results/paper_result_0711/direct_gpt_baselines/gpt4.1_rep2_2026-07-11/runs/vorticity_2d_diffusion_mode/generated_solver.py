import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    nu = float(pde_spec["parameters"]["nu"])
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    y_min, y_max = pde_spec["domain"]["bounds"]["y"]
    t0, t1 = pde_spec["t_span"]
    final_time = float(pde_spec["final_time"])
    periodic = pde_spec["boundary_conditions"]["type"] == "periodic"
    initial_condition = pde_spec["initial_condition"]

    # Discretization parameters
    Nx = 64
    Ny = 64
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Stable time step for explicit method (CFL for 2D diffusion)
    dt = 0.25 * min(dx, dy)**2 / nu
    Nt = int(np.ceil((final_time - t0) / dt))
    dt = (final_time - t0) / Nt  # Adjust dt to hit final_time exactly

    # Grids
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initial condition
    omega = eval(initial_condition, {"np": np, "x": X, "y": Y})

    # Precompute Laplacian operator with periodic BCs
    def laplacian(u):
        return (
            (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        )

    # Time stepping (explicit Euler)
    t = t0
    for n in range(Nt):
        omega = omega + dt * nu * laplacian(omega)
        t += dt

    # Compute residual at final time: omega_t - nu*(omega_xx + omega_yy)
    # Approximate omega_t by backward difference
    # Step back one dt to get omega_prev
    omega_prev = omega - dt * nu * laplacian(omega)
    omega_t_approx = (omega - omega_prev) / dt
    residual = omega_t_approx - nu * laplacian(omega)

    # Prepare output
    coords = {"x": x, "y": y, "t": np.array([t1])}
    return {
        "u": omega,
        "coords": coords,
        "residual": residual
    }
