"""
Core model for: A Risk-Sensitive Prescriptive Analytics Framework for Supplier Identity Disclosure and Sourcing Concentration under Product Recall Risk
(manufacturer F, branded supplier B, unbranded backup U; hidden effort; CVaR).

Equations are numbered to correspond to the associated research manuscript.
Implementation notes:
  * The manufacturer's risk-adjusted payoff uses the exact two-point CVaR
    (Lemma 1), including the positive-part treatment of D^F.
  * The recall-state cash expression accounts for the additional non-positive term
    that can arise when effort is capped and I > I_min (see cash_R below).
  * Effort cost is treated as non-cash by default; `effort_cash=True` evaluates
    the alternative cash-expense treatment.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, replace, asdict

INF = float("inf")


@dataclass(frozen=True)
class P:
    Gamma: float = 0.03
    mu0: float = 0.40
    mu1: float = 0.30
    nu0: float = 0.30
    nu1: float = 0.10
    eta0: float = 0.10
    eta1: float = 0.20
    kappa: float = 1.5
    n: float = 0.01
    zeta0: float = 0.08
    zeta_low: float = 0.02
    ebar: float = 1.0
    chi: float = 1.5
    psi: float = 4.0
    PhiB: float = 0.0
    Kbar: float = INF

    @property
    def xi(self):
        return (self.zeta0 - self.zeta_low) / self.ebar

    @property
    def b(self):  # eq. (23b)
        return (1.0 / self.psi - self.zeta0) / self.xi

    def mu(self, tau):  return self.mu0 + tau * self.mu1
    def nu(self, tau):  return self.nu0 + tau * self.nu1
    def eta(self, tau): return self.eta0 + tau * self.eta1
    def G(self, tau):   return self.mu(tau) + self.nu(tau) + self.eta(tau)
    @property
    def dG(self):       return self.mu1 + self.nu1 + self.eta1

    def with_(self, **kw):
        return replace(self, **kw)

    def valid(self):
        """Parameter restrictions of the model (Table 2, A4, A6)."""
        ok = (self.zeta0 > self.zeta_low > 0 and self.psi >= 1 and self.psi * self.zeta0 <= 1
              and self.kappa > 0 and self.chi > 0 and self.ebar > 0 and self.n >= 0
              and self.PhiB >= 0 and self.mu1 >= 0)
        for t in (0, 1):
            ok = ok and self.mu(t) >= 0 and self.nu(t) > 0 and self.eta(t) >= 0 and self.G(t) > 0
        return bool(ok)


# ---------------------------------------------------------------- risk measure
def zeta(p: P, e):
    return p.zeta0 - p.xi * np.asarray(e, dtype=float)


def cvar2(XG, XR, z, psi):
    """Exact lower-tail CVaR_alpha (alpha=1/psi) of a two-point payoff: Lemma 1, eq. (12)."""
    D = XG - XR
    qp = np.minimum(1.0, psi * z)
    qm = np.maximum(0.0, 1.0 - psi * (1.0 - z))
    return XG - qp * np.maximum(D, 0.0) + qm * np.maximum(-D, 0.0)


def cvar_ru(XG, XR, z, psi):
    """Independent check: Rockafellar-Uryasev maximisation over the two kinks."""
    f = lambda c: c - psi * ((1 - z) * max(c - XG, 0.0) + z * max(c - XR, 0.0))
    return max(f(XG), f(XR))


# ---------------------------------------------------------------- chain (first best)
def D_tau(p: P, w, tau):                       # eq. (5)
    return p.G(tau) * w + 0.5 * p.kappa * w ** 2


def eC_star(p, w, tau):                        # eq. (13)
    return p.psi * p.xi * D_tau(p, w, tau) / p.chi


def eC(p, w, tau):
    return np.minimum(eC_star(p, w, tau), p.ebar)


def PhiC(p, w, e, tau):                        # eq. (7)
    return (-p.Gamma * w + p.mu(tau) * w - p.n * tau
            - p.psi * zeta(p, e) * D_tau(p, w, tau) - 0.5 * p.chi * np.asarray(e) ** 2)


def V(p, w, tau):                              # reduced value V_tau(omega)
    return PhiC(p, w, eC(p, w, tau), tau)


def Vprime(p, w, tau):                         # eq. (14)
    return p.mu(tau) - p.Gamma - p.psi * zeta(p, eC(p, w, tau)) * (p.G(tau) + p.kappa * w)


def omega_c(p, tau):                           # cap threshold: D_tau(omega_c) = chi*ebar/(psi*xi)
    G, k = p.G(tau), p.kappa
    target = p.chi * p.ebar / (p.psi * p.xi)
    return (-G + np.sqrt(G * G + 2 * k * target)) / k


def omega_cap(p, tau):                         # eq. (18)
    return ((p.mu(tau) - p.Gamma) / (p.psi * p.zeta_low) - p.G(tau)) / p.kappa


def first_best(p: P, tau, N=20001):
    """Global maximiser of V_tau on [0,1]: dense grid + golden-section refinement."""
    from scipy.optimize import minimize_scalar
    w = np.linspace(0, 1, N)
    v = V(p, w, tau)
    i = int(np.argmax(v))
    best_w, best_v = w[i], v[i]
    lo, hi = w[max(i - 1, 0)], w[min(i + 1, N - 1)]
    if hi > lo:
        r = minimize_scalar(lambda x: -V(p, x, tau), bounds=(lo, hi), method="bounded",
                            options={"xatol": 1e-12})
        if -r.fun >= best_v:
            best_w, best_v = float(r.x), float(-r.fun)
    for cand in (0.0, 1.0):
        if V(p, cand, tau) > best_v:
            best_w, best_v = cand, float(V(p, cand, tau))
    return float(best_w), float(eC(p, best_w, tau)), float(best_v)


def first_best_both(p: P):
    """Returns dict with tau-specific optima, W_tau (before n) and value of disclosure."""
    out = {}
    for t in (0, 1):
        w, e, v = first_best(p, t)
        out[t] = dict(omega=w, e=e, V=v, W=v + p.n * t)
    out["Delta0"] = out[1]["W"] - out[0]["W"]
    out["tau_star"] = 1 if out[1]["V"] > out[0]["V"] else 0
    return out


def local_maximisers(p, tau, N=40001):
    w = np.linspace(0, 1, N)
    d = Vprime(p, w, tau)
    res = []
    if d[0] < 0: res.append(0.0)
    s = np.sign(d)
    for i in range(N - 1):
        if s[i] > 0 and s[i + 1] <= 0:
            res.append(float(w[i] - d[i] * (w[i + 1] - w[i]) / (d[i + 1] - d[i])) if d[i + 1] != d[i] else float(w[i]))
    if d[-1] > 0: res.append(1.0)
    return res


# ---------------------------------------------------------------- second best
def q_cost(p, e):                              # eq. (23b)
    return 0.5 * p.chi * e ** 2 + p.chi * p.b * e


def Xi(p, w, tau):                             # Lemma 4(iii)
    return p.Kbar + p.PhiB + p.eta(tau) * w


def cash_R(p, w, tau, I, e, PhiB_total):
    """Exact recall-state cash of B (non-cash effort cost):  Phi_B + eta*w - (1-psi*zeta)*I*w + chi e^2/2."""
    return PhiB_total + p.eta(tau) * w - (1 - p.psi * zeta(p, e)) * I * w + 0.5 * p.chi * e ** 2


def rent_required(p, w, tau, I, e, effort_cash=False):
    """Minimal rent R_B >= 0 compatible with limited liability (Lemma 4)."""
    L = (1 - p.psi * zeta(p, e)) * I * w - Xi(p, w, tau)
    if not effort_cash:
        L = L - 0.5 * p.chi * e ** 2
    return np.maximum(0.0, L)


def F_value(p, w, tau, I, effort_cash=False):
    """Manufacturer's exact risk-adjusted payoff for incentive intensity I, with (IR)/(LL) binding."""
    eta = p.eta(tau)
    I = np.asarray(I, dtype=float)
    e = np.minimum(p.psi * p.xi * I * w / p.chi, p.ebar)
    z = zeta(p, e)
    R = rent_required(p, w, tau, I, e, effort_cash)
    PhiB_tot = p.PhiB + R
    XG_C = -p.Gamma * w + p.mu(tau) * w - p.n * tau
    XG_B = PhiB_tot + p.psi * z * I * w + 0.5 * p.chi * e ** 2      # since D^B = I w >= 0
    XG_F = XG_C - XG_B
    DF = D_tau(p, w, tau) - I * w
    PhiF = cvar2(XG_F, XG_F - DF, z, p.psi)
    return PhiF, e, R, DF


def I_set(p, w, tau, cls):
    eta, nu = p.eta(tau), p.nu(tau)
    if cls == "wholesale":
        return np.array([eta])
    D = D_tau(p, w, tau)
    top = (eta + nu) if cls == "liability" else max(1.5 * D / max(w, 1e-9), eta + nu) + 1.0
    base = np.linspace(eta, top, 6001)
    extra = [eta, top]
    if cls == "full":
        extra += [D / max(w, 1e-9), p.chi * p.ebar / (p.psi * p.xi * max(w, 1e-9))]
        extra = [x for x in extra if eta <= x <= top]
    return np.unique(np.concatenate([base, extra]))


def second_best_at(p, w, tau, cls="full", effort_cash=False):
    """Manufacturer's second-best value for a committed plan (w,tau) and a contract class.
    cls in {'wholesale','liability','full'}; only the incentive intensity I matters (Remark on
    redundancy of (w,Y) and of (s,h))."""
    if w <= 1e-12:
        return dict(W=-p.n * tau, e=0.0, I=p.eta(tau), R=0.0, DF=0.0, h=0.0, s=0.0)
    Is = I_set(p, w, tau, cls)
    PhiF, e, R, DF = F_value(p, w, tau, Is, effort_cash)
    k = int(np.argmax(PhiF))
    I = float(Is[k])
    eta, nu = p.eta(tau), p.nu(tau)
    # one admissible (s,h) realising I within the class
    if cls == "wholesale": s, h = 0.0, 0.0
    elif cls == "liability": s, h = (I - eta) / nu, 0.0
    else: s, h = 0.0, I - eta
    return dict(W=float(PhiF[k]), e=float(e[k]), I=I, R=float(R[k]), DF=float(DF[k]), h=h, s=s)


def second_best_plan(p, tau, cls="full", effort_cash=False, N=801):
    from scipy.optimize import minimize_scalar
    ws = np.linspace(0, 1, N)
    vals = np.array([second_best_at(p, w, tau, cls, effort_cash)["W"] for w in ws])
    i = int(np.argmax(vals))
    bw = ws[i]
    lo, hi = ws[max(i - 1, 0)], ws[min(i + 1, N - 1)]
    if hi > lo:
        r = minimize_scalar(lambda x: -second_best_at(p, x, tau, cls, effort_cash)["W"],
                            bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
        if -r.fun > vals[i]:
            bw = float(r.x)
    out = second_best_at(p, bw, tau, cls, effort_cash)
    out["omega"] = float(bw)
    return out


def e_SB_closed_form(p, w, tau):
    """Closed form (24) of Lemma 5 for the full contract class."""
    eta = p.eta(tau)
    elo = min(p.psi * p.xi * eta * w / p.chi, p.ebar)
    ec = float(eC(p, w, tau)); ecs = float(eC_star(p, w, tau))
    Xi_ = Xi(p, w, tau)
    if np.isinf(Xi_):
        et = ecs
    else:
        eLL = -p.b + np.sqrt(p.b ** 2 + 2 * Xi_ / p.chi)
        et = ecs if ecs <= eLL else max(eLL, 0.5 * (ecs - p.b))
    return float(min(max(et, elo), ec))


def Kmin(p, w, tau):                           # eq. (25)
    return float(q_cost(p, eC(p, w, tau)) - p.PhiB - p.eta(tau) * w)


def h_first_best(p, w, tau, s=0.0):            # eq. (26)
    return p.mu(tau) + (1 - s) * p.nu(tau) + 0.5 * p.kappa * w
