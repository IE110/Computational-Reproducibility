"""Independent numerical verification of the analytical results. Run from the repository root with: python code/verification.py"""
import json, numpy as np, os
from model import *
import experiments as X

rng = np.random.default_rng(7)
out = {}


def rand_p(**kw):
    while True:
        d = {k: float(rng.uniform(*v)) for k, v in X.RANGES.items()}
        d.update(kw); p = P(**d)
        if p.valid(): return p


# Lemma 1: closed form (12) versus Rockafellar-Uryasev maximisation
err = 0
for _ in range(20000):
    psi = rng.uniform(1, 10); z = rng.uniform(0, 1 / psi); XG, XR = rng.uniform(-2, 2, 2)
    err = max(err, abs(float(cvar2(XG, XR, z, psi)) - cvar_ru(XG, XR, z, psi)))
out["lemma1_max_abs_error"] = err

# Lemma 2: Phi_F + Phi_B = Phi_C - (psi*zeta - theta)(D^F)^-, also for D^F < 0
err = 0; neg = 0
for _ in range(5000):
    p = rand_p(); tau = int(rng.integers(0, 2)); w = rng.uniform(0.05, 1)
    I = rng.uniform(p.eta(tau), p.eta(tau) + 3); e = min(p.psi * p.xi * I * w / p.chi, p.ebar)
    z = float(zeta(p, e)); A = rng.uniform(-1, 3)
    XG_B = A; XR_B = A - I * w
    XG_F = -A - p.Gamma * w + p.mu(tau) * w - p.n * tau
    DF = float(D_tau(p, w, tau) - I * w); XR_F = XG_F - DF
    PhiB = float(cvar2(XG_B, XR_B, z, p.psi)) - 0.5 * p.chi * e ** 2
    PhiF = float(cvar2(XG_F, XR_F, z, p.psi))
    PC = float(PhiC(p, w, e, tau))
    theta = max(0, 1 - p.psi * (1 - z))
    rhs = PC - (p.psi * z - theta) * max(-DF, 0)
    err = max(err, abs(PhiF + PhiB - rhs)); neg += DF < 0
out["lemma2_max_abs_error"] = err; out["lemma2_cases_with_DF_negative"] = int(neg)

# Lemma 3: envelope derivative (14) versus finite differences
err = 0
for _ in range(2000):
    p = rand_p(); tau = int(rng.integers(0, 2)); w = rng.uniform(0.02, 0.98); h = 1e-6
    fd = (V(p, w + h, tau) - V(p, w - h, tau)) / (2 * h)
    err = max(err, abs(fd - Vprime(p, w, tau)))
out["lemma3_max_abs_error_Vprime"] = err

# Proposition 1: at most two local maximisers, candidates in {0,1,r1,omega_cap}
mx = 0; bim = 0
for _ in range(3000):
    p = rand_p(); tau = int(rng.integers(0, 2)); lm = local_maximisers(p, tau, N=8001)
    mx = max(mx, len(lm)); bim += len(lm) == 2
out["prop1_max_number_of_local_maximisers"] = mx; out["prop1_draws_with_two_local_maximisers"] = int(bim)

# Lemma 4: exact recall-state cash (23a) and its reduction to (23)
err = 0; err_extra = 0
for _ in range(5000):
    p = rand_p(Kbar=0.2); tau = int(rng.integers(0, 2)); w = rng.uniform(0.05, 1); eta = p.eta(tau)
    I = rng.uniform(eta, eta + 4); e = min(p.psi * p.xi * I * w / p.chi, p.ebar)
    A = rng.uniform(-1, 3); z = float(zeta(p, e)); PhiB = A - p.psi * z * I * w - 0.5 * p.chi * e ** 2
    cash = A - (I - eta) * w                        # cash = A - h w - s nu w
    err = max(err, abs(cash - cash_R(p, w, tau, I, e, PhiB)))
    Imin = p.chi * p.ebar / (p.psi * p.xi * w)
    if e < p.ebar or abs(I - Imin) < 1e-12:
        err_extra = max(err_extra, abs(cash - (PhiB + eta * w - q_cost(p, e))))
    else:
        extra = -(1 - p.psi * float(zeta(p, p.ebar))) * (I - Imin) * w
        err_extra = max(err_extra, abs(cash - (PhiB + eta * w - q_cost(p, e) + extra)))
out["lemma4_cash_identity_max_abs_error"] = err; out["lemma4_eq23_with_cap_term_max_abs_error"] = err_extra

# Lemma 5: closed form (24) versus brute force over I (full contract class, including D^F<0 contracts)
err = 0; n = 0
for _ in range(400):
    p = rand_p(Kbar=float(rng.choice([0.0, 0.05, 0.1, 0.3, 1.0, INF]))); tau = int(rng.integers(0, 2)); w = rng.uniform(0.1, 1)
    r = second_best_at(p, w, tau, "full"); ec = e_SB_closed_form(p, w, tau)
    err = max(err, abs(r["e"] - ec)); n += 1
out["lemma5_max_abs_effort_difference"] = err; out["lemma5_cases"] = n

# Proposition 4(i) and (iii)
p = X.BASE; fb = first_best_both(p); w0, w1 = fb[0]["omega"], fb[1]["omega"]
out["prop4i_bonus_diff"] = h_first_best(p, w1, 1) - h_first_best(p, w0, 0)
out["prop4i_stake_plus_plan"] = p.mu1 + (1 - 0) * p.nu1 + p.kappa * (w1 - w0) / 2
eW1 = min(p.psi * p.xi * p.eta(1) * w1 / p.chi, p.ebar)
out["prop4iii_gap_numeric"] = fb[1]["e"] - eW1
out["prop4iii_gap_formula"] = p.psi * p.xi / p.chi * ((p.mu(1) + p.nu(1)) * w1 + 0.5 * p.kappa * w1 ** 2)
data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
os.makedirs(data_dir, exist_ok=True)
with open(os.path.join(data_dir, "verification.json"), "w", encoding="utf-8") as result_file:
    json.dump(out, result_file, indent=1)

for k, v in out.items():
    print(f"{k:55s} {v}")
