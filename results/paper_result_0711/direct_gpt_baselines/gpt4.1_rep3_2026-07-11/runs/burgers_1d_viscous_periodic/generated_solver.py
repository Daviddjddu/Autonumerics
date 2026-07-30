import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    nu = float(pde_spec["parameters"]["nu"])
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    t0, tf = pde_spec["t_span"]
    final_time = float(pde_spec["final_time"])
    initial_condition = pde_spec["initial_condition"]
    bc_type = pde_spec["boundary_conditions"]["type"]

    # Discretization parameters (chosen for stability and accuracy)
    Nx = 201  # spatial points
    Nt = 2000  # time steps
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    dt = (tf - t0) / Nt

    # CFL condition for Burgers: dt <= dx / max|u|, and for diffusion: dt <= dx^2/(2*nu)
    # For initial u, max|u| = 1, so dt <= dx/1 and dt <= dx^2/(2*nu)
    max_u = 1.0
    dt_adv = dx / max_u
    dt_diff = dx**2 / (2*nu)
    dt_stable = min(dt, dt_adv, dt_diff)
    Nt = int(np.ceil((tf - t0) / dt_stable))
    dt = (tf - t0) / Nt

    # Initial condition
    u = eval(initial_condition, {"np": np, "x": x})

    # Storage for solution
    u_hist = np.zeros((Nt+1, Nx))
    u_hist[0] = u.copy()
    t_hist = np.linspace(t0, tf, Nt+1)

    # Helper for periodic BCs
    def periodic(arr):
        return np.concatenate(([arr[-1]], arr, [arr[0]]))

    # Time stepping: use explicit upwind for convection, central for diffusion (Godunov + FTCS)
    for n in range(Nt):
        u_pad = periodic(u)
        u_x = (u_pad[2:] - u_pad[:-2]) / (2*dx)
        u_xx = (u_pad[2:] - 2*u_pad[1:-1] + u_pad[:-2]) / dx**2
        # Explicit Euler step
        u_new = u - dt * u * u_x + dt * nu * u_xx
        u = u_new
        u_hist[n+1] = u

    # Final solution
    u_final = u_hist[-1]
    coords = {"x": x, "t": t_hist}

    # Compute residual at final time: r = u_t + u u_x - nu u_xx
    # Approximate u_t by backward difference
    u_t = (u_hist[-1] - u_hist[-2]) / dt
    u_pad = periodic(u_final)
    u_x = (u_pad[2:] - u_pad[:-2]) / (2*dx)
    u_xx = (u_pad[2:] - 2*u_pad[1:-1] + u_pad[:-2]) / dx**2
    residual = u_t + u_final * u_x - nu * u_xx

    return {
        "u": u_final,
        "coords": coords,
        "residual": residual
    }
