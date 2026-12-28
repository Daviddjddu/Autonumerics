"""Spectral references for the three problems without an exact solution; each is checked against a second resolution."""
import json, numpy as np
from scipy.integrate import solve_ivp
def burgers(N, tol):
    x = np.arange(N)/N; k = 2*np.pi*np.fft.rfftfreq(N, 1/N); m = k <= k.max()*2/3
    s = solve_ivp(lambda t, u: np.fft.irfft(m*(-.5j*k*np.fft.rfft(u*u))-.01*k**2*np.fft.rfft(u), N), (0, .2), np.sin(2*np.pi*x), method="Radau", rtol=tol, atol=tol); return s.y[:, -1]
def ch(N, tol, sign=-1.):
    """u_t = -(eps^2 u_xxxx) + sign*(u^3-u)_xx; sign=-1 is the equation as stated, +1 the standard Cahn-Hilliard equation."""
    x = np.arange(N)/N; k = 2*np.pi*np.fft.rfftfreq(N, 1/N); F = np.fft.rfft(np.eye(N), axis=0)
    D2 = np.fft.irfft(-(k**2)[:, None]*F, N, axis=0); D4 = np.fft.irfft((k**4)[:, None]*F, N, axis=0)
    s = solve_ivp(lambda t, u: -1e-4*(D4@u)+sign*(D2@(u**3-u)), (0, .1), .1*np.cos(2*np.pi*x), method="Radau", jac=lambda t, u: -1e-4*D4+sign*D2*(3*u*u-1)[None, :], rtol=tol, atol=tol); return s.y[:, -1]
def gs(N, n):
    x = (np.arange(N)+.5)/N; X, Y = np.meshgrid(x, x, indexing="ij"); out = (abs(X-.5) > .05) | (abs(Y-.5) > .05)
    u = np.where(out, 1., .5); v = np.where(out, 0, .25); k = 2*np.pi*np.fft.fftfreq(N, 1/N); K = k[:, None]**2+k[None, :N//2+1]**2; dt = 1/n
    eu, ev = np.exp(-2e-5*K*dt/2), np.exp(-1e-5*K*dt/2); h = lambda a, e: np.fft.irfft2(np.fft.rfft2(a)*e, s=(N, N)); f = lambda u, v: (-u*v*v+.04*(1-u), u*v*v-.1*v)
    for _ in range(n):
        u, v = h(u, eu), h(v, ev); a = f(u, v); b = f(u+dt/2*a[0], v+dt/2*a[1]); c = f(u+dt/2*b[0], v+dt/2*b[1]); d = f(u+dt*c[0], v+dt*c[1])
        u = u+dt/6*(a[0]+2*b[0]+2*c[0]+d[0]); v = v+dt/6*(a[1]+2*b[1]+2*c[1]+d[1]); u, v = h(u, eu), h(v, ev)
    return x, u, v
def build(f):
    rel = lambda a, b: float(np.linalg.norm(a-b)/np.linalg.norm(b))
    b1, b2 = burgers(256, 1e-9), burgers(384, 1e-10); c1, c2 = ch(192, 1e-9), ch(256, 1e-10); g1, g2 = gs(500, 100), gs(1000, 200)
    chk = {"burgers": rel(b1[::2], b2[::3]), "ch": rel(c1[::3], c2[::4]), "gs_u": rel(g1[1], g2[1].reshape(500, 2, 500, 2).mean((1, 3))), "gs_v": rel(g1[2], g2[2].reshape(500, 2, 500, 2).mean((1, 3)))}
    print("reference self-check", chk); np.savez(f, burgers=b2, ch=c2, gs_x=g2[0], gs_u=g2[1], gs_v=g2[2]); f.with_suffix(".json").write_text(json.dumps(chk))
