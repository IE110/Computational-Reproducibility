"""Numerical experiments behind Tables 3-7 and Figures 1-7 (all return pandas DataFrames)."""
import numpy as np, pandas as pd
from model import *

BASE = P()
RNG_SEED = 20261124
N_DRAWS = 6000


# ------------------------------------------------------------------ Table 4 / Fig 1
def table4(p=BASE, Kbar=0.10):
    fb = first_best_both(p)
    ps = p.with_(Kbar=Kbar)
    sb = {t: second_best_plan(ps, t, "full") for t in (0, 1)}
    rows = {}
    for t in (0, 1):
        w, e = fb[t]["omega"], fb[t]["e"]
        z = float(zeta(p, e)); D = float(D_tau(p, w, t))
        L = (p.nu(t) + p.eta(t)) * w + 0.5 * p.kappa * w ** 2           # direct loss given recall
        rows[t] = dict(omega=w, e=e, zeta=z, D=D, L=L, prem=p.mu(t) * w,
                       tail=p.psi * z * D, V=fb[t]["V"], omega_sb=sb[t]["omega"], e_sb=sb[t]["e"],
                       W_sb=sb[t]["W"], h_fb=h_first_best(p, w, t), h_sb=sb[t]["h"],
                       Kmin=Kmin(p, w, t), repl_cost=0.5 * p.kappa * w ** 2, repl_marg=p.kappa * w)
    labels = [("omega", "Sourcing share ω^C"), ("e", "Quality effort e^C"),
              ("zeta", "Recall probability ζ(e^C)"), ("D", "Recall payoff gap D_τ(ω^C)"),
              ("L", "Direct loss given recall L_τ(ω^C)"), ("prem", "Premium income μ_τ ω^C"),
              ("tail", "Tail-adjusted loss ψ ζ D"), ("repl_cost", "Emergency replacement cost κω²/2"),
              ("V", "Chain value V* (first best)"), ("omega_sb", "Share ω^SB (K=0.10)"),
              ("e_sb", "Effort e^SB (K=0.10)"), ("W_sb", "Manufacturer value W^SB (K=0.10)"),
              ("h_fb", "Bonus h (first best, s=0)"), ("h_sb", "Bonus h (second best, K=0.10)"),
              ("Kmin", "K_min (first best)")]
    df = pd.DataFrame([[lab, rows[0][k], rows[1][k], rows[1][k] / rows[0][k] if rows[0][k] else np.nan]
                       for k, lab in labels], columns=["Outcome", "No disclosure", "Disclosure", "Ratio"])
    return df, rows, fb


def fig1_data(p=BASE):
    w = np.linspace(0, 1, 501)
    a = pd.DataFrame(dict(omega=w, V_tau0=V(p, w, 0), V_tau1=V(p, w, 1)))
    pb = p.with_(psi=4.84, mu0=0.468, kappa=1.93, zeta_low=0.0117, chi=1.36)
    b = pd.DataFrame(dict(omega=w, V_tau1=V(pb, w, 1)))
    lm = local_maximisers(pb, 1)
    return a, b, lm, pb


# ------------------------------------------------------------------ Fig 2
def regime(p):
    fb = first_best_both(p)
    w0, w1 = fb[0]["omega"], fb[1]["omega"]
    if fb["tau_star"] == 1 and w1 > 1e-9: return 2, w1
    if w0 > 1e-9: return 1, w0
    return 0, 0.0


def fig2_map(p=BASE, psis=None, mus=None):
    psis = np.linspace(2, 8, 49) if psis is None else psis
    mus = np.linspace(0.0, 0.6, 49) if mus is None else mus
    R = np.zeros((len(mus), len(psis))); S = np.zeros_like(R)
    for i, m in enumerate(mus):
        for j, ps in enumerate(psis):
            q = p.with_(psi=float(ps), mu1=float(m))
            if not q.valid():
                R[i, j] = np.nan; S[i, j] = np.nan; continue
            R[i, j], S[i, j] = regime(q)
    return psis, mus, R, S


def fig2_delta(p=BASE, psis=(3, 4, 5), mus=None):
    mus = np.linspace(0, 0.6, 121) if mus is None else mus
    rows = []
    for ps in psis:
        for m in mus:
            q = p.with_(psi=float(ps), mu1=float(m))
            rows.append(dict(psi=ps, mu1=m, Delta0=first_best_both(q)["Delta0"], n=p.n))
    return pd.DataFrame(rows)


def thresholds(p=BASE):
    """Numerical thresholds quoted in Sections 5.3 and 5.4."""
    from scipy.optimize import brentq
    out = {}
    f = lambda m, ps: first_best_both(p.with_(psi=ps, mu1=m))["Delta0"] - p.n
    for ps in (3, 4, 5):
        out[f"mu1_req_psi{ps}"] = brentq(f, 0.0, 0.6, args=(ps,), xtol=1e-6)
    # psi at which disclosure stops being optimal / branded sourcing stops (mu1=0.30)
    def tau_gap(ps):
        fb = first_best_both(p.with_(psi=ps)); return fb[1]["V"] - fb[0]["V"]
    out["psi_disclosure_stops"] = brentq(tau_gap, 4.0, 6.0, xtol=1e-6)
    def w0(ps): return first_best_both(p.with_(psi=ps))[0]["V"] - 1e-9
    out["psi_anon_stops"] = brentq(w0, 5.0, 6.5, xtol=1e-7)
    r = (p.mu0 - p.Gamma) / p.G(0)                    # solve mu1/(mu1+nu1+eta1) = (mu0-Gamma)/G0
    out["mu1_crossing"] = r * (p.nu1 + p.eta1) / (1 - r)
    return out


# ------------------------------------------------------------------ Fig 3
def fig3_sweep(p=BASE, mus=None):
    mus = np.linspace(0, 0.6, 121) if mus is None else mus
    rows = []
    for m in mus:
        q = p.with_(mu1=float(m))
        fb = first_best_both(q)
        # forced anonymity
        a = fb[0]; row = dict(mu1=m)
        t = fb["tau_star"]; o = fb[t]
        for tag, d, tt in (("anon", a, 0), ("opt", o, t)):
            w, e = d["omega"], d["e"]
            row.update({f"omega_{tag}": w, f"e_{tag}": e, f"zeta_{tag}": float(zeta(q, e)),
                        f"D_{tag}": float(D_tau(q, w, tt)),
                        f"tail_{tag}": float(q.psi * zeta(q, e) * D_tau(q, w, tt)),
                        f"V_{tag}": d["V"]})
        row["tau_star"] = t
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Fig 4
def fig4_grid(p=BASE, nus=None, etas=None):
    nus = np.linspace(-0.25, 0.45, 36) if nus is None else nus
    etas = np.linspace(-0.05, 0.9, 39) if etas is None else etas
    NV = np.full((len(etas), len(nus)), np.nan); SH = np.full_like(NV, np.nan)
    for i, h in enumerate(etas):
        for j, v in enumerate(nus):
            q = p.with_(nu1=float(v), eta1=float(h))
            if not q.valid(): continue
            fb = first_best_both(q)
            NV[i, j] = fb["Delta0"] - q.n
            SH[i, j] = fb[1]["omega"] if fb["tau_star"] == 1 else np.nan
    return nus, etas, NV, SH


# ------------------------------------------------------------------ Fig 5
def fig5_data(p=BASE):
    mus = np.linspace(0, 0.6, 61)
    a = []
    for m in mus:
        q = p.with_(mu1=float(m)); fb = first_best_both(q)
        a.append(dict(mu1=m, h_C_disclosure=h_first_best(q, fb[1]["omega"], 1),
                      h_C_no_disclosure=h_first_best(q, fb[0]["omega"], 0)))
    a = pd.DataFrame(a)
    # (b) effort first best vs wholesale only, as a function of the premium mu1 (disclosed plan, re-optimised)
    b = []
    for m in mus:
        q = p.with_(mu1=float(m)); fb = first_best_both(q)
        w = fb[1]["omega"]; eta = q.eta(1)
        b.append(dict(mu1=m, omega=w, e_first_best=fb[1]["e"],
                      e_wholesale=min(q.psi * q.xi * eta * w / q.chi, q.ebar),
                      gap=fb[1]["e"] - min(q.psi * q.xi * eta * w / q.chi, q.ebar)))
    b = pd.DataFrame(b)
    # (c) K_min vs eta1: plan fixed at the base-case disclosed plan, and re-optimised
    fb0 = first_best_both(p); w_fixed = fb0[1]["omega"]
    etas = np.linspace(-0.05, 0.45, 51); c = []
    for h in etas:
        q = p.with_(eta1=float(h)); fb = first_best_both(q)
        w_re = fb[1]["omega"]
        c.append(dict(eta1=h, Kmin_fixed_plan=Kmin(q, w_fixed, 1), Kmin_reoptimised=Kmin(q, w_re, 1),
                      omega_reoptimised=w_re))
    c = pd.DataFrame(c)
    return a, b, c


# ------------------------------------------------------------------ Fig 6
def fig6_data(p=BASE, Ks=None):
    Ks = np.concatenate([np.linspace(0, 1.0, 21), [1.5, 2.0]]) if Ks is None else Ks
    rows = []
    for K in Ks:
        q = p.with_(Kbar=float(K))
        row = dict(Kbar=K)
        for cls in ("wholesale", "liability", "full"):
            r0 = second_best_plan(q, 0, cls); r1 = second_best_plan(q, 1, cls)
            row.update({f"W0_{cls}": r0["W"], f"W1_{cls}": r1["W"], f"Delta_{cls}": r1["W"] - r0["W"],
                        f"omega1_{cls}": r1["omega"], f"e1_{cls}": r1["e"]})
        rows.append(row)
    df = pd.DataFrame(rows)
    fb = first_best_both(p)
    df["omega1_FB"] = fb[1]["omega"]; df["e1_FB"] = fb[1]["e"]; df["V1_FB"] = fb[1]["V"]; df["Delta_FB"] = fb["Delta0"] - p.n
    return df


# ------------------------------------------------------------------ Fig 7 / Section 5.7
RANGES = {  # every randomised parameter with its exact sampling range (uniform)
    "psi": (2.0, 10.0), "mu0": (0.2, 0.6), "mu1": (0.05, 0.5), "nu0": (0.15, 0.45), "nu1": (-0.1, 0.4),
    "eta0": (0.05, 0.2), "eta1": (-0.05, 0.4), "kappa": (0.6, 2.5), "chi": (0.6, 2.0), "n": (0.0, 0.05),
    "Gamma": (0.0, 0.08), "zeta0": (0.04, 0.10), "zeta_low": (0.005, 0.03)}


def draw_params(N=N_DRAWS, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N):
        d = {k: float(rng.uniform(*v)) for k, v in RANGES.items()}
        out.append(d)
    return out


def robustness(N=N_DRAWS, seed=RNG_SEED):
    draws = draw_params(N, seed)
    rows = []
    for i, d in enumerate(draws):
        p = P(**d)
        r = dict(id=i, **d)
        r["drawn"] = 1
        r["valid"] = int(p.valid() and d["zeta_low"] < d["zeta0"])
        if not r["valid"]:
            rows.append(r); continue
        fb = first_best_both(p)
        r["dG"] = p.dG
        r["Delta0"] = fb["Delta0"]; r["disclose"] = int(fb["tau_star"] == 1)
        r["omega0"], r["omega1"] = fb[0]["omega"], fb[1]["omega"]
        r["e0"], r["e1"] = fb[0]["e"], fb[1]["e"]
        r["zeta_e0"], r["zeta_e1"] = float(zeta(p, fb[0]["e"])), float(zeta(p, fb[1]["e"]))
        r["D0"], r["D1"] = float(D_tau(p, fb[0]["omega"], 0)), float(D_tau(p, fb[1]["omega"], 1))
        r["premium0"], r["premium1"] = p.mu(0) * fb[0]["omega"], p.mu(1) * fb[1]["omega"]
        r["zbar"] = p.mu1 / (p.psi * p.dG) if p.dG > 0 else np.nan
        r["dG_pos"] = int(p.dG > 0)
        r["compl_cond"] = int(p.dG > 0 and p.zeta0 <= r["zbar"])
        r["both_B"] = int(fb[0]["omega"] > 1e-9 and fb[1]["omega"] > 1e-9)
        if p.dG > 0:                                   # Proposition 2(iii) is evaluated only for dG > 0
            lhs = (p.mu(1) - p.Gamma) / (p.zeta0 * p.G(1)) >= (p.mu(0) - p.Gamma) / (p.zeta0 * p.G(0)) - 1e-12
            rhs = p.mu1 / p.dG >= (p.mu0 - p.Gamma) / p.G(0) - 1e-12
            r["prop2iii_equiv"] = int(lhs == rhs); r["widens"] = int(lhs)
        tol = 1e-6
        r["ord_omega"] = int(r["omega1"] >= r["omega0"] - tol); r["ord_e"] = int(r["e1"] >= r["e0"] - tol)
        r["ord_zeta"] = int(r["zeta_e1"] <= r["zeta_e0"] + tol); r["ord_D"] = int(r["D1"] >= r["D0"] - tol)
        r["ord_all"] = int(r["ord_omega"] and r["ord_e"] and r["ord_zeta"] and r["ord_D"])
        rows.append(r)
    return pd.DataFrame(rows)


def robustness_summary(df):
    v = df[df.valid == 1]
    s = {"drawn": int(len(df)), "valid": int(len(v)), "discarded_invalid": int(len(df) - len(v))}
    s["disclose_share"] = float(v.disclose.mean())
    c = v[(v.compl_cond == 1) & (v.both_B == 1)]
    nc = v[(v.compl_cond == 0) & (v.both_B == 1) & (v.dG_pos == 1)]
    s["n_compl_bothB"] = int(len(c)); s["n_viol_bothB"] = int(len(nc))
    for k in ("ord_omega", "ord_e", "ord_zeta", "ord_D", "ord_all"):
        s[f"{k}_compl"] = float(c[k].mean()) if len(c) else np.nan
        s[f"{k}_viol"] = float(nc[k].mean()) if len(nc) else np.nan
    d = v[v.dG_pos == 1]
    s["n_dGpos"] = int(len(d)); s["prop2iii_equiv_share"] = float(d.prop2iii_equiv.mean())
    s["widens_share"] = float(d.widens.mean())
    s["n_not_both_B"] = int(len(v[v.both_B == 0]))
    return s


def sensitivity(p=BASE, pct=0.20):
    base = first_best_both(p)["Delta0"] - p.n
    rows = []
    for k in ("psi", "mu1", "mu0", "kappa", "nu1", "eta1", "chi", "zeta0", "zeta_low", "n", "Gamma"):
        x = getattr(p, k)
        r = {"param": k, "base": x}
        for tag, f in (("up", 1 + pct), ("down", 1 - pct)):
            q = p.with_(**{k: x * f})
            r[tag] = (first_best_both(q)["Delta0"] - q.n - base) if q.valid() else np.nan
        rows.append(r)
    df = pd.DataFrame(rows); df["swing"] = df[["up", "down"]].abs().max(axis=1)
    return base, df.sort_values("swing", ascending=False)


# ------------------------------------------------------------------ effort-cost variants
def variant_cash_effort(p=BASE, Kbar=0.10):
    """Evaluate the alternative in which effort cost is a cash expense in both states."""
    ps = p.with_(Kbar=Kbar); out = []
    for ec in (False, True):
        for t in (0, 1):
            r = second_best_plan(ps, t, "full", effort_cash=ec)
            out.append(dict(effort_cash=ec, tau=t, omega=r["omega"], e=r["e"], W=r["W"], h=r["h"], I=r["I"]))
    df = pd.DataFrame(out)
    return df


def negative_gap_case():
    """Evaluate a contract with D^F < 0 using the exact manufacturer CVaR (cf. Lemma 1 and eq. (9))."""
    p = BASE; w, tau, s, h = 0.5, 0, 0.0, 2.0
    I = s * p.nu(0) + p.eta(0) + h
    e = p.psi * p.xi * I * w / p.chi; z = float(zeta(p, e))
    DF = (p.mu(0) - h + (1 - s) * p.nu(0)) * w + 0.5 * p.kappa * w * w
    ordered_domain_formula = -p.psi * z * DF
    exact = float(cvar2(0.0, -DF, z, p.psi))
    return dict(I=I, e=e, zeta=z, psi_zeta=p.psi * z, DF=DF,
                ordered_domain_formula=ordered_domain_formula, exact_cvar=exact,
                overstatement=ordered_domain_formula - exact)


def cash_formula_check(p=BASE, Kbar=0.10):
    """Check recall-state cash when effort is capped and I > I_min."""
    q = p.with_(zeta_low=0.02); tau = 1; w = 0.6
    ebar = q.ebar; Imin = q.chi * ebar / (q.psi * q.xi * w)
    rows = []
    for I in (Imin, Imin + 0.2, Imin + 0.5):
        e = min(q.psi * q.xi * I * w / q.chi, ebar)
        PhiB_tot = 0.1
        exact = cash_R(q, w, tau, I, e, PhiB_tot)
        eq23 = PhiB_tot + q.eta(tau) * w - q_cost(q, e)
        extra = -(1 - q.psi * zeta(q, ebar)) * (I - Imin) * w
        rows.append(dict(I=I, I_minus_Imin=I - Imin, cash_exact=float(exact), eq23=float(eq23),
                         difference=float(exact - eq23), predicted_extra=float(extra)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Tables 5-7
def table5(p=BASE, caps=(0.0, 0.10, INF)):
    """Table 5: second-best values by contract class and limited-liability cap."""
    rows = []
    for K in caps:
        q = p.with_(Kbar=float(K))
        for cls, lab in (("wholesale", "wholesale only"), ("liability", "liability sharing"), ("full", "full contract")):
            r0 = second_best_plan(q, 0, cls); r1 = second_best_plan(q, 1, cls)
            rows.append({"Cap K": "inf" if np.isinf(K) else K, "Contract class": lab,
                         "W0_SB": r0["W"], "W1_SB": r1["W"], "Delta_SB": r1["W"] - r0["W"],
                         "omega1_SB": r1["omega"], "e1_SB": r1["e"]})
    return pd.DataFrame(rows)


def table6():
    """Table 6: uniform sampling ranges of the randomised parameters."""
    return pd.DataFrame([{"parameter": k, "low": v[0], "high": v[1]} for k, v in RANGES.items()])


def table7(df):
    """Table 7: overlapping test subsets and sample counts for the random draws."""
    v = df[df.valid == 1]
    pos = v.dG_pos == 1
    both = v.both_B == 1
    comp = v.compl_cond == 1
    rows = [("All draws (drawn / valid)", f"{len(df)}/{len(v)}"),
            ("dG > 0", int(pos.sum())),
            ("dG <= 0", int((~pos).sum())),
            ("Both plans source from B", int(both.sum())),
            ("  complementarity holds (dG > 0, zeta0 <= zeta_bar*psi)", int((both & pos & comp).sum())),
            ("  complementarity violated (dG > 0, zeta0 > zeta_bar*psi)", int((both & pos & ~comp).sum())),
            ("  dG <= 0", int((both & ~pos).sum())),
            ("Not both plans source from B", int((~both).sum())),
            ("  of which dG <= 0", int((~both & ~pos).sum()))]
    return pd.DataFrame(rows, columns=["Subset of the draws", "N"])
