"""Score the replayed outputs of the 24 main-benchmark problems against exact or independently computed references.

Exact solutions are written here by hand from the problem statements; the archived expression evaluator is not used.
Viscous Burgers, Cahn-Hilliard (as stated) and Gray-Scott use spectral references with a two-resolution self-check.
Metric: discrete relative L2 error on the returned grid at the final time, over all fields of the system.
"""
import csv, itertools, json, sys
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parent; R = W / "runs/rescore_20261230"; pi, S, C, E = np.pi, np.sin, np.cos, np.exp
s2 = .5 + .5 * E(-2.)
EX = {  # fields -> function of coordinates at the final time
 "advection_2d_periodic_sin": lambda x, y: {"u": S(2*pi*(x-.15))*S(2*pi*(y-.1))},
 "allen_cahn_1d_stationary_tanh": lambda x: {"u": np.tanh(x/(2**.5*.05))},
 "biharmonic_2d_dirichlet_sin_sin": lambda x, y: {"u": S(pi*x)*S(pi*y)},
 "convection_diffusion_2d_periodic_mode": lambda x, y: {"u": E(-.01*8*pi**2*.5)*S(2*pi*(x-.2))*C(2*pi*(y-.05))},
 "euler_1d_linear_acoustics": lambda x: {"p": S(x)*C(2.), "u": -C(x)*S(2.)},
 "fokker_planck_2d_ou_gaussian": lambda x, y: {"u": E(-(x*x+y*y)/(2*s2))/(2*pi*s2)},
 "heat_1d_neumann_cosine": lambda x: {"u": E(-.02*pi**2)*C(pi*x)},
 "heat_2d_dirichlet_sin_sin": lambda x, y: {"u": E(-.02*pi**2)*S(pi*x)*S(pi*y)},
 "helmholtz_2d_dirichlet_sin_sin": lambda x, y: {"u": S(pi*x)*S(pi*y)},
 "helmholtz_5d_dirichlet_prod_sin": lambda *x: {"u": np.prod([S(pi*z) for z in x], axis=0)},
 "kdv_1d_soliton": lambda x: {"u": .5/np.cosh(.5*(x-1))**2},
 "laplace_2d_dirichlet_harmonic": lambda x, y: {"u": np.sinh(pi*y)*S(pi*x)/np.sinh(pi)},
 "maxwell_3d_plane_wave_periodic": lambda x, y, z: {"E": np.stack([0*x, S(x-1), 0*x]), "B": np.stack([0*x, 0*x, S(x-1)])},
 "navier_stokes_2d_taylor_green": lambda x, y: {"u": S(x)*C(y)*E(-.02), "v": -C(x)*S(y)*E(-.02)},
 "poisson_2d_dirichlet_sin_sin": lambda x, y: {"u": S(pi*x)*S(pi*y)},
 "reaction_diffusion_2d_linear_dirichlet": lambda x, y: {"u": E((1-.1*pi**2)*.2)*S(pi*x)*S(pi*y)},
 "schrodinger_1d_free_periodic_mode": lambda x: {"u": E(1j*(x-.5))},
 "shallow_water_1d_linearized": lambda x: {"eta": S(x)*C(2.), "u": -C(x)*S(2.)},
 "vorticity_2d_diffusion_mode": lambda x, y: {"u": E(-.05*8*pi**2*.5)*S(2*pi*x)*S(2*pi*y)},
 "wave_1d_dirichlet_sine": lambda x: {"u": C(5*pi)*S(pi*x)},
}
def inviscid(x):
    u = S(x)
    for _ in range(200): u = u-(u-S(x-.3*u))/(1+.3*C(x-.3*u))
    return {"u": u}
EX["burgers_inviscid_1d_periodic_implicit"] = inviscid
def trig(u, x):
    n = len(u); c = np.fft.rfft(u)/n; w = np.full(len(c), 2.); w[0] = 1; w[-1] = 1 if n % 2 == 0 else 2
    return np.real(np.exp(2j*pi*np.multiply.outer(x, np.arange(len(c))))@(w*c))
def references():
    sys.path.insert(0, str(W)); f = R/"references.npz"
    if not f.exists():
        import rescore_references as r; r.build(f)
    z = np.load(f)
    from scipy.interpolate import RegularGridInterpolator as I
    EX["burgers_1d_viscous_periodic"] = lambda x: {"u": trig(z["burgers"], x)}
    EX["cahn_hilliard_1d_periodic"] = lambda x: {"u": trig(z["ch"], x)}
    g = z["gs_x"]; p = np.r_[g[-1]-1, g, g[0]+1]; iu, iv = (I((p, p), np.pad(z[k], 1, mode="wrap")) for k in ("gs_u", "gs_v"))
    EX["gray_scott_2d_periodic"] = lambda x, y: {"u": iu(np.stack([x % 1, y % 1], -1)), "v": iv(np.stack([x % 1, y % 1], -1))}
ALIAS = {"u": ("u", "rho", "omega", "w", "phi", "psi", "c"), "eta": ("eta", "h"), "E": ("E",), "B": ("B",)}
def score(q, z):
    d = 5 if "5d" in q else 3 if "3d" in q else 2 if "2d" in q else 1
    names = [f"x{i+1}" for i in range(5)] if d == 5 else list("xyz"[:d])
    c = {k[7:]: z[k] for k in z.files if k.startswith("coords.")}
    ax = []
    for n in names:
        a = c.get(n, z[n] if n in z.files else None)
        if a is None: return None, f"no coordinate {n}: {list(z.files)}"
        ax.append(a if a.ndim == 1 else np.unique(np.round(a, 12)))
    n = tuple(map(len, ax)); G = np.meshgrid(*ax, indexing="ij"); ex = EX[q](*G); keys = list(ex)
    F = {k: z[k] for k in z.files if not k.startswith("coords.") and k not in ("t", *names)}
    F = {(k.split(".", 1)[1] if k.startswith("u.") else k): v for k, v in F.items()}
    nt = len(np.ravel(z["t"])) if "t" in z.files else 0
    def final(a, target):  # reduce a possible time axis to the last entry; no other freedom
        a = np.squeeze(a) if a.ndim > len(target) and 1 in a.shape else a
        if a.shape == target: return a
        if a.ndim == len(target)+1:
            for i in range(a.ndim):
                if a.shape[:i]+a.shape[i+1:] == target and (i in (0, 1, a.ndim-1)): return np.take(a, -1, axis=i)
        return None
    full = [np.asarray(ex[k]) for k in keys]
    if d == 3:  # E and B, components first
        got = [final(F[k], (3,)+n) if k in F else None for k in keys]
        if any(g is None for g in got) and "u" in F and 6 in F["u"].shape:
            a = F["u"]; i = a.shape.index(6); a = np.moveaxis(a, i, 0); a = final(a, (6,)+n); got = [a[:3], a[3:]] if a is not None else got
        if any(g is None for g in got):
            pick = {k: [F.get(k+s) if F.get(k+s) is not None else F.get(k.lower()+s) for s in "xyz"] for k in keys}
            got = [np.stack([final(v, n) if v is not None else np.zeros(n) for v in pick[k]]) if any(v is not None for v in pick[k]) else None for k in keys]
    else:
        got = [None]*len(keys)
        if len(keys) > 1 and "u" in F:
            for m in (len(keys), len(keys)+1):  # stacked system, possibly with an extra field (pressure)
                if final(F["u"], (m,)+n) is not None: got = list(final(F["u"], (m,)+n)[:len(keys)])
        if any(g is None for g in got):
            got = [next((final(F[a], n) for a in ALIAS.get(k, (k,)) if a in F and final(F[a], n) is not None), None) for k in keys]
    if any(g is None for g in got) and "u" in F and len(keys) > 1:  # stacked system in another axis order: time first, components last
        a = F["u"]
        if d == 3 and a.shape[-5:] == (2, 3)+n: got = list(a.reshape(-1, 2, 3, *n)[-1])
        elif d < 3 and a.shape[-1] in (len(keys), len(keys)+1) and a.shape[-1-d:-1] == n and a.ndim <= d+2:
            a = a if a.ndim == d+1 else a[-1]; got = [a[..., i] for i in range(len(keys))]
    part = [k for k, g in zip(keys, got) if g is None]
    if part and len(part) < len(keys):  # archived scorer compared only the returned fields; keep that rule and mark it
        full = [f for f, g in zip(full, got) if g is not None]; keys = [k for k, g in zip(keys, got) if g is not None]; got = [g for g in got if g is not None]
    miss = [k for k, g in zip(keys, got) if g is None]
    if miss: return None, f"field {miss} not found: " + str({k: v.shape for k, v in F.items()})
    num = sum(np.sum(np.abs(g-e)**2) for g, e in zip(got, full)); den = sum(np.sum(np.abs(e)**2) for e in full)
    each = {k: float(np.linalg.norm(np.ravel(g-e))/max(np.linalg.norm(np.ravel(e)), 1e-300)) for k, g, e in zip(keys, got, full)}
    err = float(np.sqrt(num/den)); return (err if np.isfinite(err) else float("inf")), json.dumps(each)+(f" missing {part}" if part else "")
if __name__ == "__main__":
    references(); rows = []
    for f in sorted([*(R/"outputs").glob("*.npz"), *(R/"outputs").glob("*.err")]):
        p = f.stem.split("__"); q = p[1]; plan = p[2] if len(p) > 2 else ""
        if f.suffix == ".err": rows.append((p[0], q, plan, "", "not run: "+f.read_text().strip().splitlines()[-1][:160])); continue
        try: e, note = score(q, np.load(f))
        except Exception as x: e, note = None, "scorer: "+repr(x)[:150]
        rows.append((p[0], q, plan, "" if e is None else f"{e:.6e}", note))
    with (R/"scores.csv").open("w", newline="") as h: csv.writer(h).writerows([("system", "problem", "plan", "rel_l2", "note"), *rows])
    print(len(rows), "rows;", sum(r[3] == "" for r in rows), "without score")
