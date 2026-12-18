"""Build Figures 1-7, the numerical-data workbooks behind the figures and tables, and summary.json."""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from model import *
import experiments as X

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures"); DAT = os.path.join(ROOT, "data")
os.makedirs(FIG, exist_ok=True); os.makedirs(DAT, exist_ok=True)

NAVY, GREY, ORANGE, TEAL, RED = "#1f4e79", "#666666", "#d1602f", "#2a9d8f", "#b22222"


def set_style():
    plt.rcParams.update({"font.family": ["DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "grid.linewidth": 0.6, "font.size": 9,
                         "axes.titlesize": 10, "axes.titleweight": "bold", "mathtext.default": "regular", "mathtext.fontset": "custom", "mathtext.rm": "DejaVu Sans",
                         "mathtext.it": "DejaVu Sans:italic", "mathtext.bf": "DejaVu Sans:bold",
                         "axes.unicode_minus": False})


TXT = {
    'omega_lab': 'ω (share sourced from branded supplier)',
    'a1': '(a) First-best value',
    'b1': '(b) Two local maximisers',
    'c1': '(c) Ratio disclosure / no disclosure',
    'nod': 'no disclosure (τ=0)',
    'dis': 'disclosure (τ=1)',
    'lowc': 'low concentration',
    'highc': 'high concentration',
    'r_zeta': 'recall\nprobability',
    'r_D': 'payoff gap\nD',
    'r_tail': 'tail-adj.\nloss',
    'r_prem': 'premium\nincome',
    'r_w': 'sourcing\nshare',
    'r_e': 'quality\neffort',
    'ratio_lab': 'ratio (log scale)',
    'a2': '(a) First-best regimes',
    'b2': '(b) Value of disclosure',
    'psi_lab': 'tail weight ψ',
    'mu1_lab': 'disclosure premium μ₁',
    'reg0': 'no branded sourcing',
    'reg1': 'branded, anonymous',
    'reg2': 'branded, disclosed',
    'delta0': 'value of disclosure Δ₀',
    'fixedcost': 'fixed cost n',
    'forced': 'forced anonymity',
    'optimal': 'optimal disclosure',
    's_share': '(a) share ω',
    's_eff': '(b) effort e',
    's_zeta': '(c) recall probability ζ',
    's_D': '(d) payoff gap D',
    's_tail': '(e) tail-adjusted loss ψζD',
    's_V': '(f) chain value',
    'nu1_lab': 'additional verifiable loss ν₁',
    'eta1_lab': 'additional private loss η₁',
    'a4': '(a) Net value of disclosure Δ₀−n',
    'b4': '(b) Optimal share when disclosing',
    'base': 'base case',
    'a5': '(a) First-best bonus h (s=0)',
    'b5': '(b) Effort: first best vs wholesale only',
    'c5': '(c) Limited-liability requirement',
    'h_dis': 'with disclosure',
    'h_nod': 'without disclosure',
    'e_fb': 'first best',
    'e_wh': 'wholesale only',
    'k_fix': 'plan fixed',
    'k_re': 'plan re-optimised',
    'bonus': 'bonus h',
    'effort': 'effort e',
    'a6': "(a) Manufacturer's value (disclosure)",
    'b6': '(b) Value of disclosure',
    'c6': '(c) Second-best share and effort',
    'wh': 'wholesale only',
    'li': 'liability sharing',
    'fu': 'full contract',
    'fb': 'first best',
    'K_lab': 'limited-liability cap $\\bar{K}$',
    'share': 'share ω',
    'eff': 'effort e',
    'a7': '(a) Distribution of Δ₀',
    'b7': '(b) One-at-a-time sensitivity (±20%)',
    'c7': '(c) Predicted ordering holds',
    'median_n': 'median n',
    'count': 'number of draws',
    'chg': 'change in net value',
    'cond': 'condition holds',
    'nocond': 'condition violated',
    'ord_om': 'share',
    'ord_e': 'effort',
    'ord_z': 'frequency',
    'ord_D': 'severity',
    'ord_all': 'all four',
    'pct': 'share of draws',
    'up': '+20%',
    'down': '−20%',
}


def L(k):
    return TXT[k]


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def xl(path, sheets, readme):
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        pd.DataFrame({"sheet": list(readme.keys()), "description": list(readme.values())}).to_excel(
            w, sheet_name="README", index=False)
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
        for ws in w.book.worksheets:
            sample_rows = min(ws.max_row, 60)
            for col_idx in range(1, ws.max_column + 1):
                values = (ws.cell(row=r, column=col_idx).value for r in range(1, sample_rows + 1))
                width = max((len(str(value)) if value is not None else 0 for value in values), default=0) + 2
                ws.column_dimensions[ws.cell(row=1, column=col_idx).column_letter].width = min(48, max(12, width))


def run():
    p = X.BASE
    D = {}   # data frames for Excel
    # ---------------------------------------------------------------- compute once
    t4, rows3, fb = X.table4(p)
    a1, b1, lm, pb = X.fig1_data(p)
    ps, mus, R, S = X.fig2_map(p)
    d2 = X.fig2_delta(p)
    th = X.thresholds(p)
    d3 = X.fig3_sweep(p)
    nus, etas, NV, SH = X.fig4_grid(p)
    a5, b5, c5 = X.fig5_data(p)
    d6 = X.fig6_data(p)
    rob = X.robustness()
    rs = X.robustness_summary(rob)
    base_net, sens = X.sensitivity(p)
    var_cash = X.variant_cash_effort(p)
    neg = X.negative_gap_case(); cchk = X.cash_formula_check()
    t5 = X.table5(p); t6 = X.table6(); t7 = X.table7(rob)

    # ---------------------------------------------------------------- figures
    set_style()
    # Fig 1
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(a1.omega, a1.V_tau0, "--", c=GREY, lw=1.8, label=L("nod"))
    ax[0].plot(a1.omega, a1.V_tau1, c=NAVY, lw=2, label=L("dis"))
    for t in (0, 1): ax[0].plot(fb[t]["omega"], fb[t]["V"], "o", c=ORANGE, zorder=5)
    ax[0].axhline(0, c="k", lw=.6); ax[0].set_xlabel(L("omega_lab")); ax[0].set_ylabel(r"$V_\tau(\omega)$")
    ax[0].set_title(L("a1")); ax[0].legend(frameon=False, loc="lower left")
    ax[1].plot(b1.omega, b1.V_tau1, c=NAVY, lw=2)
    ax[1].axhline(0, c="k", lw=.6)
    for x, lab in zip(lm, (L("lowc"), L("highc"))):
        ax[1].plot(x, V(pb, x, 1), "o", c=ORANGE, zorder=5)
        ax[1].annotate(lab, (x, V(pb, x, 1)), textcoords="offset points",
                       xytext=(-8, 10) if x < 0.9 else (-58, -18), fontsize=8)
    ax[1].set_xlabel("ω"); ax[1].set_ylabel(r"$V_1(\omega)$"); ax[1].set_title(L("b1"))
    labs = ["r_zeta", "r_D", "r_tail", "r_prem", "r_w", "r_e"]
    r3 = rows3
    vals = [r3[1]["zeta"] / r3[0]["zeta"], r3[1]["D"] / r3[0]["D"], r3[1]["tail"] / r3[0]["tail"],
            r3[1]["prem"] / r3[0]["prem"], r3[1]["omega"] / r3[0]["omega"], r3[1]["e"] / r3[0]["e"]]
    cols = [TEAL] + [NAVY] * 5
    ax[2].bar(range(6), vals, color=cols, width=.65); ax[2].set_yscale("log")
    ax[2].axhline(1, c="k", lw=.7)
    for i, v in enumerate(vals): ax[2].text(i, v * (1.08 if v > 1 else .85), f"{v:.2f}", ha="center", fontsize=8)
    ax[2].set_xticks(range(6)); ax[2].set_xticklabels([L(k) for k in labs], fontsize=7)
    ax[2].set_ylim(.5, 12); ax[2].set_yticks([.5, 1, 2, 5, 10]); ax[2].set_yticklabels(["0.5", "1", "2", "5", "10"])
    ax[2].set_ylabel(L("ratio_lab")); ax[2].set_title(L("c1")); ax[2].grid(axis="x", alpha=0)
    fig.tight_layout(); save(fig, "fig1")
    # Fig 2
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    cm = ListedColormap(["#e5e5e5", "#a8c4de", "#1f4e79"])
    ax[0].pcolormesh(ps, mus, R, cmap=cm, vmin=0, vmax=2, shading="nearest")
    cs = ax[0].contour(ps, mus, np.where(R == 0, np.nan, S), levels=[.2, .4, .6, .8, .99], colors="white", linewidths=.8)
    ax[0].clabel(cs, fmt="%.1f", fontsize=6)
    ax[0].axvline((p.mu0 - p.Gamma) / (p.zeta0 * p.G(0)), c="k", ls="--", lw=1)
    mm = np.linspace(mus[0], mus[-1], 200)
    psib1 = (p.mu0 + mm - p.Gamma) / (p.zeta0 * (p.G(0) + mm + p.nu1 + p.eta1))
    ax[0].plot(psib1, mm, c="k", ls="-.", lw=1)
    ax[0].set_xlim(ps[0], ps[-1]); ax[0].set_ylim(mus[0], mus[-1])
    ax[0].set_xlabel(L("psi_lab")); ax[0].set_ylabel(L("mu1_lab")); ax[0].set_title(L("a2")); ax[0].grid(False)
    ax[0].legend(handles=[Patch(color="#e5e5e5", label=L("reg0")), Patch(color="#a8c4de", label=L("reg1")),
                          Patch(color="#1f4e79", label=L("reg2"))], frameon=True, fontsize=7, loc="upper right")
    for ps_, c, ls in ((3, TEAL, "-"), (4, NAVY, "-"), (5, ORANGE, "-")):
        d = d2[d2.psi == ps_]; ax[1].plot(d.mu1, d.Delta0, c=c, label=f"ψ={ps_}")
    ax[1].axhline(p.n, c="k", ls=":", lw=1, label=L("fixedcost"))
    ax[1].set_xlabel(L("mu1_lab")); ax[1].set_ylabel(L("delta0")); ax[1].set_title(L("b2")); ax[1].legend(frameon=False)
    ax[1].set_ylim(-0.005, 0.2)
    fig.tight_layout(); save(fig, "fig2")
    # Fig 3
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.2)); axs = axs.ravel()
    spec = [("omega", "s_share"), ("e", "s_eff"), ("zeta", "s_zeta"), ("D", "s_D"), ("tail", "s_tail"), ("V", "s_V")]
    thr = th["mu1_req_psi4"]
    for ax_, (k, tk) in zip(axs, spec):
        ax_.plot(d3.mu1, d3[f"{k}_anon"], "--", c=GREY, lw=1.6, label=L("forced"))
        ax_.plot(d3.mu1, d3[f"{k}_opt"], c=NAVY, lw=2, label=L("optimal"))
        ax_.axvspan(thr, d3.mu1.max(), color=NAVY, alpha=.06)
        ax_.set_title(L(tk)); ax_.set_xlabel(L("mu1_lab"))
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); save(fig, "fig3")
    # Fig 4
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    c0 = ax[0].contourf(nus, etas, NV, levels=20, cmap="Blues")
    ax[0].contour(nus, etas, NV, levels=[0], colors="k", linewidths=1.5)
    ax[0].plot(p.nu1, p.eta1, "*", c=ORANGE, ms=13); plt.colorbar(c0, ax=ax[0], shrink=.85)
    ax[0].set_xlabel(L("nu1_lab")); ax[0].set_ylabel(L("eta1_lab")); ax[0].set_title(L("a4")); ax[0].grid(False)
    c1 = ax[1].contourf(nus, etas, SH, levels=np.linspace(.4, 1, 13), cmap="viridis")
    ax[1].contour(nus, etas, NV, levels=[0], colors="k", linewidths=1.5)
    ax[1].plot(p.nu1, p.eta1, "*", c=ORANGE, ms=13); plt.colorbar(c1, ax=ax[1], shrink=.85)
    ax[1].set_xlabel(L("nu1_lab")); ax[1].set_ylabel(L("eta1_lab")); ax[1].set_title(L("b4")); ax[1].grid(False)
    fig.tight_layout(); save(fig, "fig4")
    # Fig 5
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].plot(a5.mu1, a5.h_C_disclosure, c=NAVY, lw=2, label=L("h_dis"))
    ax[0].plot(a5.mu1, a5.h_C_no_disclosure, "--", c=GREY, lw=1.8, label=L("h_nod"))
    ax[0].set_xlabel(L("mu1_lab")); ax[0].set_ylabel(L("bonus")); ax[0].set_title(L("a5")); ax[0].legend(frameon=False)
    ax[1].plot(b5.mu1, b5.e_first_best, c=NAVY, lw=2, label=L("e_fb"))
    ax[1].plot(b5.mu1, b5.e_wholesale, "--", c=ORANGE, lw=1.8, label=L("e_wh"))
    ax[1].fill_between(b5.mu1, b5.e_wholesale, b5.e_first_best, color=NAVY, alpha=.12)
    ax[1].set_xlabel(L("mu1_lab")); ax[1].set_ylabel(L("effort")); ax[1].set_title(L("b5")); ax[1].legend(frameon=False)
    ax[2].plot(c5.eta1, c5.Kmin_fixed_plan, c=NAVY, lw=2, label=L("k_fix"))
    ax[2].plot(c5.eta1, c5.Kmin_reoptimised, "--", c=ORANGE, lw=1.8, label=L("k_re"))
    ax[2].set_xlabel(L("eta1_lab")); ax[2].set_ylabel(r"$\bar{K}_{min}$"); ax[2].set_title(L("c5")); ax[2].legend(frameon=False)
    fig.tight_layout(); save(fig, "fig5")
    # Fig 6
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for cls, c, ls in (("wholesale", GREY, "-"), ("liability", TEAL, "-"), ("full", NAVY, "-")):
        key = {"wholesale": "wh", "liability": "li", "full": "fu"}[cls]
        ax[0].plot(d6.Kbar, d6[f"W1_{cls}"], c=c, lw=2, label=L(key))
        ax[0].plot(d6.Kbar, d6[f"W0_{cls}"], c=c, lw=1, ls="--")
        ax[1].plot(d6.Kbar, d6[f"Delta_{cls}"], c=c, lw=2, label=L(key))
    ax[1].plot(d6.Kbar, d6.Delta_FB, c="k", ls=":", lw=1.2, label=L("fb"))
    ax[0].set_xlabel(L("K_lab")); ax[0].set_ylabel("W$^{SB}$"); ax[0].set_title(L("a6")); ax[0].legend(frameon=False, fontsize=7)
    ax[1].set_xlabel(L("K_lab")); ax[1].set_ylabel(L("delta0")); ax[1].set_title(L("b6")); ax[1].legend(frameon=False, fontsize=7)
    ax[2].plot(d6.Kbar, d6.omega1_full, c=NAVY, lw=2, label=L("share")); ax[2].plot(d6.Kbar, d6.e1_full, c=ORANGE, lw=2, label=L("eff"))
    ax[2].axhline(d6.omega1_FB.iloc[0], c=NAVY, ls=":", lw=1); ax[2].axhline(d6.e1_FB.iloc[0], c=ORANGE, ls=":", lw=1)
    ax[2].set_xlabel(L("K_lab")); ax[2].set_title(L("c6")); ax[2].legend(frameon=False, fontsize=7)
    fig.tight_layout(); save(fig, "fig6")
    # Fig 7
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    v = rob[rob.valid == 1]
    ax[0].hist(v.Delta0, bins=60, color=NAVY, alpha=.85)
    ax[0].axvline(v.n.median(), c=ORANGE, ls=":", lw=1.8, label=L("median_n"))
    ax[0].set_xlabel(L("delta0")); ax[0].set_ylabel(L("count")); ax[0].set_title(L("a7")); ax[0].legend(frameon=False)
    sd = sens.sort_values("swing")
    yy = np.arange(len(sd))
    ax[1].barh(yy - .18, sd.up, height=.34, color=NAVY, label=L("up")); ax[1].barh(yy + .18, sd.down, height=.34, color=ORANGE, label=L("down"))
    ax[1].set_yticks(yy); ax[1].set_yticklabels(sd.param); ax[1].axvline(0, c="k", lw=.6)
    ax[1].set_xlabel(L("chg")); ax[1].set_title(L("b7")); ax[1].legend(frameon=False, fontsize=7)
    keys = ["ord_omega", "ord_e", "ord_zeta", "ord_D", "ord_all"]; lk = ["ord_om", "ord_e", "ord_z", "ord_D", "ord_all"]
    xs = np.arange(5)
    ax[2].bar(xs - .2, [rs[f"{k}_compl"] * 100 for k in keys], width=.38, color=NAVY, label=L("cond"))
    ax[2].bar(xs + .2, [rs[f"{k}_viol"] * 100 for k in keys], width=.38, color=ORANGE, label=L("nocond"))
    ax[2].set_xticks(xs); ax[2].set_xticklabels([L(k) for k in lk], fontsize=8); ax[2].set_ylim(0, 110)
    ax[2].set_ylabel(L("pct") + " (%)"); ax[2].set_title(L("c7")); ax[2].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout(); save(fig, "fig7")

    # ---------------------------------------------------------------- Excel (raw data of the charts)
    xl(f"{DAT}/Fig1_data.xlsx", {
        "1a_V_curves": a1, "1b_bimodal": b1.assign(note=""),
        "1b_local_maximisers": pd.DataFrame({"omega": lm}),
        "1b_parameters": pd.DataFrame([asdict(pb)]),
        "1c_ratios": t4[t4.Outcome.isin(["Recall probability ζ(e^C)", "Recall payoff gap D_τ(ω^C)", "Tail-adjusted loss ψ ζ D",
                                         "Premium income μ_τ ω^C", "Sourcing share ω^C", "Quality effort e^C"])]},
       {"1a_V_curves": "V_tau(omega) for tau=0 and tau=1 (base case), Fig. 1(a)",
        "1b_bimodal": "V_1(omega) for the bimodal parameter set, Fig. 1(b)",
        "1b_local_maximisers": "Local maximisers of V_1 (parameter set of Fig. 1(b))",
        "1b_parameters": "Parameter set used in Fig. 1(b)", "1c_ratios": "Outcomes at the optimal plans and their ratios, Fig. 1(c)"})
    reg = pd.DataFrame([dict(psi=ps[j], mu1=mus[i], regime=R[i, j], optimal_share=S[i, j])
                        for i in range(len(mus)) for j in range(len(ps))])
    xl(f"{DAT}/Fig2_data.xlsx", {
        "2a_regime_map": reg, "2a_bounds": pd.DataFrame({"mu1": np.linspace(mus[0], mus[-1], 200),
            "psi_bar1": (p.mu0 + np.linspace(mus[0], mus[-1], 200) - p.Gamma) / (p.zeta0 * (p.G(0) + np.linspace(mus[0], mus[-1], 200) + p.nu1 + p.eta1)),
            "psi_bar0": (p.mu0 - p.Gamma) / (p.zeta0 * p.G(0))}),
        "2b_value_of_disclosure": d2, "thresholds": pd.DataFrame([th])},
       {"2a_regime_map": "regime: 0 no branded sourcing, 1 branded anonymous, 2 branded with disclosure; optimal share of the chosen plan",
        "2a_bounds": "Viability bounds psi_bar0 and psi_bar1(mu1) of Proposition 2(iii)",
        "2b_value_of_disclosure": "Delta0 versus mu1 for psi=3,4,5; n is the fixed cost", "thresholds": "Numerical thresholds quoted in Section 5.3"})
    xl(f"{DAT}/Fig3_data.xlsx", {"3_sweep_mu1": d3}, {"3_sweep_mu1": "Forced-anonymity (anon) and optimal-disclosure (opt) outcomes versus mu1; tau_star = optimal disclosure decision"})
    f4 = pd.DataFrame([dict(nu1=nus[j], eta1=etas[i], net_value=NV[i, j], share_if_disclosed=SH[i, j])
                       for i in range(len(etas)) for j in range(len(nus))])
    xl(f"{DAT}/Fig4_data.xlsx", {"4_grid": f4}, {"4_grid": "Net value of disclosure (Delta0 - n) and optimal share when disclosure is chosen, on the (nu1, eta1) grid; blank = infeasible parameters or no disclosure"})
    xl(f"{DAT}/Fig5_data.xlsx", {"5a_bonus": a5, "5b_effort": b5, "5c_Kmin": c5},
       {"5a_bonus": "First-best bonus (s=0) vs mu1", "5b_effort": "First-best effort vs wholesale-only effort", "5c_Kmin": "K_min vs eta1 with plan fixed / re-optimised"})
    xl(f"{DAT}/Fig6_data.xlsx", {"6_limited_liability": d6}, {"6_limited_liability": "Manufacturer's second-best values W0/W1 by contract class, value of disclosure Delta, share/effort under the full contract, and first-best references"})
    sdist = rob[["id", "valid", "Delta0", "disclose", "n"]].copy()
    xl(f"{DAT}/Fig7_data.xlsx", {"7a_draws": rob, "7a_distribution": sdist, "7b_sensitivity": sens,
                                 "7c_summary": pd.DataFrame([rs]), "ranges": pd.DataFrame([{"parameter": k, "low": v[0], "high": v[1]} for k, v in X.RANGES.items()])},
       {"7a_draws": "All 6000 random parameter vectors with outcomes (seed 20261124)", "7a_distribution": "Delta0 per draw",
        "7b_sensitivity": "One-at-a-time +/-20% change of the net value of disclosure", "7c_summary": "Counts and shares quoted in Section 5.7",
        "ranges": "Uniform sampling ranges of the randomised parameters"})
    xl(f"{DAT}/Tables_data.xlsx", {"Table3_base_parameters": pd.DataFrame([asdict(p)]), "Table4_consequences": t4,
                                  "Table5_contract_classes": t5, "Table6_sampling_ranges": t6, "Table7_subset_counts": t7,
                                  "Variant_cash_effort": var_cash, "CVaR_negative_gap_case": pd.DataFrame([neg]),
                                  "Recall_cash_check": cchk},
       {"Table3_base_parameters": "Base parameters (Table 3)",
        "Table4_consequences": "Economic consequences of disclosure at the optimal plan, base case (Table 4)",
        "Table5_contract_classes": "Second-best values by contract class and limited-liability cap (Table 5)",
        "Table6_sampling_ranges": "Uniform sampling ranges of the randomised parameters (Table 6)",
        "Table7_subset_counts": "Overlapping test subsets and sample counts for the random draws (Table 7)",
        "Variant_cash_effort": "Second-best outcomes when effort cost is treated as a cash expense (Section 5.6)",
        "CVaR_negative_gap_case": "Contract with a negative manufacturer payoff difference, evaluated using the exact CVaR",
        "Recall_cash_check": "Recall-state cash for capped effort with I > I_min (Lemma 4)"})
    out = dict(table4=t4.to_dict("records"), table5=t5.to_dict("records"), table7=t7.to_dict("records"), thresholds=th, robustness=rs, sens_base=base_net,
               sens=sens.to_dict("records"), negative_gap_case=neg, cash_check=cchk.to_dict("records"),
               variant=var_cash.to_dict("records"), d6=d6.to_dict("records"))
    with open(f"{DAT}/summary.json", "w", encoding="utf-8") as summary_file:
        json.dump(out, summary_file, indent=1, default=float)
    return out


if __name__ == "__main__":
    run()
    print("done")
