"""Helpers for att_and_heterogeneity.ipynb: data set-up, estimators and figures.

The notebook keeps the reasoning and the results; this module keeps the housekeeping.
Call `setup()` first: it chooses the estimation settings, which pipeline/config.py reads
when it is first imported.
"""

import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
config = M = HonestForest = None  # set by setup()

BALANCE = {
    "pre_rate_60": "Reviews/day, 60 days before (log)",
    "pre_trend": "Review trend before the sale",
    "pct_pos_60": "% positive reviews",
    "age_days": "Age (log days)",
    "regular_usd": "Regular price (log $)",
    "days_since_discount": "Days since last discount (log)",
    "disc_starts_365": "Discounts in the past year",
    "share_days_disc_365": "Share of past year on discount",
    "prev_discounted": "Discounted in the previous sale",
    "pub_prev_share": "Publisher's share of games discounted last sale",
}
PROFILE_CHARS = {
    "pre_rate_60": "reviews/day before the sale",
    "pre_trend": "review trend before",
    "pct_pos_60": "% positive",
    "age_days": "age (days)",
    "regular_usd": "regular price ($)",
    "disc_starts_365": "discounts in past year",
    "prev_discounted": "discounted last sale",
    "cut": "discount depth (%)",
}


# ------------------------------------------------------------------ set-up
def setup(quick=True):
    """QUICK: one gradient-boosting learner and one cross-fitting repetition (minutes).
    Otherwise the paper's settings (LASSO + random forest + boosting, three repetitions)."""
    global config, M, HonestForest
    if quick:
        os.environ["LEARNER"] = "boost"
        os.environ["CF_REPEATS"] = "1"
    sys.path.insert(0, str(ROOT / "pipeline"))
    warnings.filterwarnings("ignore")
    import config as _config
    import dml_core as _M
    from hetero import HonestForest as _HF

    config, M, HonestForest = _config, _M, _HF
    pd.set_option("display.precision", 3)
    pd.set_option("display.width", 140)
    plt.rcParams.update(
        {"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False}
    )
    print(
        f"Learner: {config.LEARNER}, cross-fitting repetitions: {config.CF_REPEATS}, "
        f"folds: {config.FOLDS}"
    )


def pct(x):
    """A log-point effect x is a (exp(x) - 1) * 100 % change in reviews."""
    return (np.exp(x) - 1) * 100


# ------------------------------------------------------------------ 1-2. data, raw comparison
def describe(df):
    print(
        f"{len(df):,} game-events from {df['app_id'].nunique():,} games across "
        f"{df['sale'].nunique()} sales; {df['discounted'].mean():.0%} discounted"
    )
    return (
        df.groupby("discounted")["y_during"]
        .describe()[["count", "mean", "std"]]
        .rename(index={False: "full price", True: "discounted"})
    )


def raw_difference(df):
    d = df["discounted"]
    return df.loc[d, "y_during"].mean() - df.loc[~d, "y_during"].mean()


def balance_table(df):
    """Standardized mean differences: how unlike the two groups are before the sale."""
    rows = []
    for c, lab in BALANCE.items():
        v = pd.to_numeric(df[c], errors="coerce").astype(float)
        if c in M.LOG_FEATURES:
            v = np.log1p(v.clip(lower=0))
        a, b = v[df["discounted"]], v[~df["discounted"]]
        rows.append(
            {
                "characteristic": lab,
                "discounted": a.mean(),
                "full price": b.mean(),
                "std. difference": (a.mean() - b.mean())
                / np.sqrt((a.var() + b.var()) / 2),
            }
        )
    return pd.DataFrame(rows).set_index("characteristic")


# ------------------------------------------------------------------ 3. OLS
def cluster_ols(y, X, groups):
    """OLS coefficients with standard errors clustered by `groups`.

    y: outcome (n,); X: design matrix (n, k) including the intercept column;
    groups: cluster label for each row (here the game, app_id).
    """
    XtX_inv = np.linalg.pinv(X.T @ X)  # (X'X)^-1; pinv tolerates collinear columns
    b = XtX_inv @ X.T @ y  # coefficients: (X'X)^-1 X'y
    u = y - X @ b  # residuals
    # each game's score S_g = sum of X_i * u_i over its rows
    s = pd.DataFrame(X * u[:, None]).groupby(np.asarray(groups)).sum().to_numpy()
    # sandwich (X'X)^-1 (sum_g S_g S_g') (X'X)^-1: rows within a game may be correlated
    V = XtX_inv @ (s.T @ s) @ XtX_inv
    G, n, k = len(np.unique(groups)), len(y), X.shape[1]
    V *= G / (G - 1) * (n - 1) / (n - k)  # small-sample correction (CR1)
    return b, np.sqrt(np.diag(V))


def ols_with_controls(df):
    """y = a + tau D + X'b + e, with clustered and conventional standard errors."""
    X = M.features(df)  # the same standardized controls the ML estimators use
    D = df["discounted"].to_numpy(float)
    Y = df["y_during"].to_numpy(float)
    design = np.column_stack([np.ones(len(df)), D, X])
    b, se = cluster_ols(Y, design, df["app_id"].to_numpy())
    resid = Y - design @ b
    sigma2 = resid @ resid / (len(Y) - design.shape[1])
    conv = np.sqrt(np.diag(sigma2 * np.linalg.pinv(design.T @ design)))
    return SimpleNamespace(tau=b[1], se=se[1], conventional_se=conv[1])


# ------------------------------------------------------------------ 4. doubly robust ATT
def doubly_robust(df):
    """Cross-fitted AIPW. Returns estimates {"ATT"/"ATE"/"ATU": (est, se)}, each
    game-event's doubly robust score, and its out-of-fold propensity score e(X)."""
    res, phi, e = M.aipw(df, ["y_during"])
    return SimpleNamespace(
        est=res["y_during"],
        phi=phi["y_during"],
        e=e,
        D=df["discounted"].to_numpy(float),
    )


def plot_overlap(e, D):
    """Propensity scores of the two groups, each histogram scaled to area 1."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bins = np.linspace(0, 1, 41)
    ax.hist(e[D == 1], bins=bins, alpha=0.6, label="discounted", density=True)
    ax.hist(e[D == 0], bins=bins, alpha=0.6, label="full price", density=True)
    ax.set_xlabel("estimated propensity to discount, e(X)")
    ax.set_ylabel("density")
    ax.set_title("Overlap: how predictable the discount decision is")
    ax.legend()
    plt.tight_layout()
    plt.show()
    print(f"Share of game-events with e(X) > 0.9: {(e > 0.9).mean():.0%}")


def estimates_table(naive, ols, dr):
    saved = pd.read_csv(ROOT / "results" / "main" / "main_estimates.csv")
    saved = saved[saved["result"] == "Reviews, during the sale"].set_index("estimand")
    t = pd.DataFrame(
        [
            ("Raw difference in means", naive, np.nan),
            ("OLS with controls", ols.tau, ols.se),
            ("Doubly robust ATT (this notebook)", *dr.est["ATT"]),
            ("Doubly robust ATE (this notebook)", *dr.est["ATE"]),
            ("Doubly robust ATU (this notebook)", *dr.est["ATU"]),
            (
                "Doubly robust ATT (paper settings, saved)",
                saved.loc["ATT", "estimate"],
                saved.loc["ATT", "se"],
            ),
        ],
        columns=["estimator", "estimate", "se"],
    ).set_index("estimator")
    lo, hi = t["estimate"] - 1.96 * t["se"], t["estimate"] + 1.96 * t["se"]
    t["% change in reviews"] = pct(t["estimate"])
    t["95% CI (log)"] = [
        "" if np.isnan(a) else f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(lo, hi)
    ]
    t["95% CI (% change)"] = [
        "" if np.isnan(a) else f"[{pct(a):+.1f}%, {pct(b):+.1f}%]"
        for a, b in zip(lo, hi)
    ]
    return t


def plot_estimates(table, naive):
    fig, ax = plt.subplots(figsize=(7, 3))
    t = table.dropna(subset=["se"]).iloc[::-1]
    ax.errorbar(t["estimate"], range(len(t)), xerr=1.96 * t["se"], fmt="o", capsize=4)
    ax.axvline(naive, color="grey", ls=":", label=f"raw difference ({naive:+.2f})")
    ax.set_yticks(range(len(t)), t.index)
    ax.set_xlabel("effect on log reviews during the sale (95% CI)")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.show()


def propensity_profile(df, e):
    """Game-events by probability of discounting: their share of OLS weight e(1-e) and
    their discount history."""
    groups = pd.cut(
        pd.Series(e),
        [0, 0.3, 0.7, 0.9, 1.0001],
        labels=["under 0.3", "0.3-0.7 (either way)", "0.7-0.9", "over 0.9 (habitual)"],
    )
    g = groups.values

    def by(col, how="mean"):
        return getattr(
            pd.to_numeric(df[col], errors="coerce").groupby(g, observed=True), how
        )()

    w = e * (1 - e)
    prof = pd.DataFrame(
        {
            "game-events": groups.value_counts().sort_index(),
            "share of OLS weight": pd.Series(w).groupby(groups, observed=True).sum()
            / w.sum(),
            "actually discounted": df["discounted"].groupby(g, observed=True).mean(),
            "discounts in past year": by("disc_starts_365"),
            "share of year on discount": by("share_days_disc_365"),
            "discounted last sale": by("prev_discounted"),
            "days since last discount (median)": by("days_since_discount", "median"),
            "publisher share discounted last sale": by("pub_prev_share"),
        }
    )
    prof["share of game-events"] = prof["game-events"] / prof["game-events"].sum()
    return prof.T.round(2)


# ------------------------------------------------------------------ 5-6. heterogeneity
def busy_sample(df):
    """Busier games (>= config.BUSY_MIN reviews a day at baseline) with their doubly
    robust scores, features and folds."""
    busy = (
        df[df["base_rate"] >= config.BUSY_MIN]
        .dropna(subset=["r_net"])
        .reset_index(drop=True)
    )
    res, phi, e = M.aipw(busy, ["y_during"])
    X, names = M.features(busy, names=True)
    b = SimpleNamespace(
        df=busy,
        res=res["y_during"],
        phi=phi["y_during"],
        e=e,
        X=X,
        names=names,
        D=busy["discounted"].to_numpy(float),
        Y=busy["y_during"].to_numpy(float),
        G=busy["app_id"].to_numpy(),
    )
    print(
        f"Busier games: {len(busy):,} game-events, {busy['app_id'].nunique():,} games, "
        f"{busy['discounted'].mean():.0%} discounted"
    )
    print(
        f"Average effect here (ATE from the scores): {b.phi.mean():+.3f}; "
        f"ATT {b.res['ATT'][0]:+.3f} ({b.res['ATT'][1]:.3f})"
    )
    return b


def predict_effects(b, n_trees=200):
    """Out-of-fold effect predictions from an honest forest on the doubly robust scores
    and from OLS with treatment interactions (same game-level folds)."""
    folds = M.game_folds(b.G, config.SEED)
    forest, ols = np.zeros(len(b.Y)), np.zeros(len(b.Y))
    importance = np.zeros(b.X.shape[1])
    p = b.X.shape[1]
    for k in range(config.FOLDS):
        tr, te = folds != k, folds == k
        f = HonestForest(n_trees=n_trees, seed=k).fit(b.X[tr], b.phi[tr], b.G[tr])
        forest[te] = f.predict(b.X[te])
        importance += f.importance_ / config.FOLDS
        Z = np.column_stack(
            [np.ones(tr.sum()), b.D[tr], b.X[tr], b.D[tr, None] * b.X[tr]]
        )
        coef, *_ = np.linalg.lstsq(Z, b.Y[tr], rcond=None)
        ols[te] = coef[1] + b.X[te] @ coef[2 + p :]
    cates = {"Causal forest": forest, "OLS with interactions": ols}
    spread = (
        pd.DataFrame({"causal forest": forest, "OLS with interactions": ols})
        .describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
        .T
    )
    return cates, importance, spread


def plot_effect_comparison(cates):
    forest, ols = cates["Causal forest"], cates["OLS with interactions"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    lo, hi = np.percentile(np.r_[forest, ols], [1, 99])
    bins = np.linspace(lo, hi, 50)
    axes[0].hist(ols, bins=bins, alpha=0.6, label="OLS with interactions")
    axes[0].hist(forest, bins=bins, alpha=0.6, label="causal forest")
    axes[0].set_xlabel("predicted effect for each game-event (out of fold)")
    axes[0].set_title("How much the effects are predicted to vary")
    axes[0].legend(fontsize=8)
    axes[1].scatter(ols, forest, s=3, alpha=0.25)
    axes[1].set_xlim(lo, hi)
    axes[1].set_xlabel("OLS prediction")
    axes[1].set_ylabel("causal forest prediction")
    r = np.corrcoef(ols, forest)[0, 1]
    rho = stats.spearmanr(ols, forest).statistic
    axes[1].set_title(f"Do they agree?  corr {r:.2f}, rank corr {rho:.2f}")
    plt.tight_layout()
    plt.show()
    print(
        f"Correlation between the two methods' predictions: {r:.2f} (rank correlation {rho:.2f})"
    )


def gates(S, phi, groups, q=5):
    """Actual average effect (mean held-out score) in each fifth of predicted effect,
    with game-clustered SEs, and the top-minus-bottom difference."""
    bins = pd.qcut(pd.Series(S).rank(method="first"), q, labels=False).to_numpy()
    out = []
    for k in range(q):
        m = bins == k
        est = phi[m].mean()
        se = (
            np.sqrt((pd.Series(phi[m] - est).groupby(groups[m]).sum() ** 2).sum())
            / m.sum()
        )
        out.append({"fifth": k + 1, "predicted": S[m].mean(), "actual": est, "se": se})
    top, bot = bins == q - 1, bins == 0
    d = phi[top].mean() - phi[bot].mean()
    s_t = pd.Series(phi[top] - phi[top].mean()).groupby(groups[top]).sum() / top.sum()
    s_b = pd.Series(phi[bot] - phi[bot].mean()).groupby(groups[bot]).sum() / bot.sum()
    return pd.DataFrame(out), d, float(np.sqrt((s_t**2).sum() + (s_b**2).sum()))


def blp(S, phi, groups):
    """Slope of the held-out scores on the centered predictions (1 = calibrated)."""
    b, se = cluster_ols(phi, np.column_stack([np.ones(len(S)), S - S.mean()]), groups)
    return b[1], se[1]


def compare_methods(b, cates):
    summary, gt = [], {}
    for name, S in cates.items():
        g, d, d_se = gates(S, b.phi, b.G)
        slope, slope_se = blp(S, b.phi, b.G)
        gt[name] = g
        summary.append(
            {
                "method": name,
                "spread of predictions (SD)": S.std(),
                "BLP slope (1 = calibrated, 0 = noise)": slope,
                "slope SE": slope_se,
                "p (slope > 0)": stats.norm.sf(slope / slope_se),
                "actual top-fifth minus bottom-fifth effect": d,
                "difference SE": d_se,
            }
        )
    return pd.DataFrame(summary).set_index("method"), gt


def plot_gates(gt, mean_effect):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (name, g) in zip(axes, gt.items()):
        ax.bar(
            g["fifth"],
            g["actual"],
            yerr=1.96 * g["se"],
            capsize=4,
            alpha=0.75,
            label="actual (held-out scores)",
        )
        ax.plot(
            g["fifth"], g["predicted"], "ko--", ms=4, label="predicted by the method"
        )
        ax.axhline(mean_effect, color="grey", ls=":", lw=1)
        ax.set_title(name)
        ax.set_xlabel("fifth of predicted effect (1 = lowest)")
    axes[0].set_ylabel("effect on log reviews during the sale")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.show()
    return pd.concat(
        {k: v.set_index("fifth")[["predicted", "actual", "se"]] for k, v in gt.items()},
        axis=1,
    )


def drivers(b, importance, top=15):
    """OLS interaction coefficients (per SD, clustered SEs) next to forest importance.
    Sale indicators and missing-value flags are left out for readability."""
    p = b.X.shape[1]
    Z = np.column_stack([np.ones(len(b.Y)), b.D, b.X, b.D[:, None] * b.X])
    coef, se = cluster_ols(b.Y, Z, b.G)
    t = pd.DataFrame(
        {
            "feature": b.names,
            "forest importance": importance,
            "OLS interaction (per SD)": coef[2 + p :],
            "OLS SE": se[2 + p :],
        }
    )
    t["OLS t"] = t["OLS interaction (per SD)"] / t["OLS SE"]
    t = t[~t["feature"].str.startswith("ev_") & ~t["feature"].str.endswith("_missing")]
    return (
        t.sort_values("forest importance", ascending=False)
        .set_index("feature")
        .head(top)
    )


def top_bottom_profile(b, cates):
    """Average characteristics of the fifths predicted to gain most and least."""
    rows = {}
    for name, S in cates.items():
        q = pd.qcut(pd.Series(S).rank(method="first"), 5, labels=False).to_numpy()
        for lab, m in [("top fifth", q == 4), ("bottom fifth", q == 0)]:
            rows[(name, lab)] = {
                v: pd.to_numeric(b.df.loc[m, c], errors="coerce").mean()
                for c, v in PROFILE_CHARS.items()
            }
            rows[(name, lab)]["propensity to discount"] = b.e[m].mean()
    return pd.DataFrame(rows).round(2)


def headline(dr, summary):
    att, att_se = dr.est["ATT"]
    f, o = summary.loc["Causal forest"], summary.loc["OLS with interactions"]
    print(
        f"Main finding: ATT {att:+.3f} ({att_se:.3f}) on log reviews during the sale, "
        f"about {pct(att):.0f}% more reviews for games that discount."
    )
    for name, s in [("Causal forest", f), ("OLS interactions", o)]:
        print(
            f"{name}: prediction SD {s.iloc[0]:.3f}, BLP slope {s.iloc[1]:.2f} ({s.iloc[2]:.2f}), "
            f"top-bottom {s.iloc[4]:+.3f} ({s.iloc[5]:.3f})"
        )
