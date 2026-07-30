import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    alpha = float(pde_spec["parameters"]["alpha"])
    x0, x1 = pde_spec["domain"]["bounds"]["x"]
    t0, t1 = pde_spec["t_span"]
    final_time = float(pde_spec["final_time"])
    # Discretization parameters (chosen for stability and accuracy)
    Nx = 101  # number of spatial points
    Nt = 401  # number of time steps
    x = np.linspace(x0, x1, Nx)
    dx = x[1] - x[0]
    t = np.linspace(t0, t1, Nt)
    dt = t[1] - t[0]
    # Stability check for explicit method: dt <= dx^2/(2*alpha)
    if dt > dx**2/(2*alpha):
        dt = 0.9 * dx**2/(2*alpha)
        Nt = int(np.ceil((t1-t0)/dt)) + 1
        t = np.linspace(t0, t1, Nt)
        dt = t[1] - t[0]
    # Initial condition
    u = np.cos(np.pi * x)
    U = np.zeros((Nt, Nx))
    U[0, :] = u
    # Precompute coefficient
    r = alpha * dt / dx**2
    # Time stepping (explicit Euler, with Neumann BCs)
    for n in range(0, Nt-1):
        u = U[n, :].copy()
        u_new = u.copy()
        # Interior points
        u_new[1:-1] = u[1:-1] + r * (u[2:] - 2*u[1:-1] + u[:-2])
        # Neumann BCs: u_x(0)=0 => (u[1]-u[0])/dx = 0 => u[0]=u[1]
        u_new[0] = u[0] + r * (u[1] - 2*u[0] + u[1])  # u[-1] replaced by u[1]
        u_new[-1] = u[-1] + r * (u[-2] - 2*u[-1] + u[-2])  # u[Nx] replaced by u[-2]
        U[n+1, :] = u_new
    # Compute residual at final time
    u_final = U[-1, :]
    # Second spatial derivative (central difference, Neumann BCs)
    u_xx = np.zeros_like(u_final)
    u_xx[1:-1] = (u_final[2:] - 2*u_final[1:-1] + u_final[:-2]) / dx**2
    u_xx[0] = (u_final[1] - 2*u_final[0] + u_final[1]) / dx**2
    u_xx[-1] = (u_final[-2] - 2*u_final[-1] + u_final[-2]) / dx**2
    # Time derivative (backward difference at final time)
    u_t = (u_final - U[-2, :]) / dt
    residual = u_t - alpha * u_xx
    # Output
    result = {
        "u": U,
        "coords": {"x": x, "t": t},
        "residual": residual
    }
    return result
