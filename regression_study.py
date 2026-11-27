"""
Regression study: OLS, robust standard errors, ridge and lasso on simulated correlated, heteroskedastic data.
All data in this file is SIMULATED.
Run:  python regression_study.py
Writes results.json and one figure (fig_regression.png).
"""
import json
import numpy as np
from scipy.stats import chi2
from sklearn.linear_model import RidgeCV, LassoCV
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(2026)
OUT = {}

# ------------------------------------------------------------------ simulated data: correlated predictors, noise that depends on the first one
p, nobs = 11, 500
rho = 0.7
corr = rho ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
Lc = np.linalg.cholesky(corr)
beta_true = np.zeros(p); beta_true[:3] = [1.0, 0.5, -0.3]

def make_data(n_, g):
    X = g.standard_normal((n_, p)) @ Lc.T
    sd = 0.5 * (1 + np.abs(X[:, 0]))               # heteroskedastic noise tied to factor 1
    y = X @ beta_true + sd * g.standard_normal(n_)
    return X, y

def ols_fit(X, y):
    Xd = np.column_stack([np.ones(len(y)), X])
    XtXi = np.linalg.inv(Xd.T @ Xd)
    b = XtXi @ Xd.T @ y
    e = y - Xd @ b
    n_, k = Xd.shape
    s2 = e @ e / (n_ - k)
    se_classic = np.sqrt(s2 * np.diag(XtXi))
    h = np.einsum("ij,jk,ik->i", Xd, XtXi, Xd)
    meat = Xd.T @ (Xd * (e**2 / (1 - h) ** 2)[:, None])
    se_hc3 = np.sqrt(np.diag(XtXi @ meat @ XtXi))
    return b, se_classic, se_hc3, e, Xd

# one dataset to show diagnostics
X, y = make_data(nobs, rng)
b, se_c, se_r, e, Xd = ols_fit(X, y)
def vif_of(X):
    out = []
    for j in range(X.shape[1]):
        others = np.column_stack([np.ones(len(X)), np.delete(X, j, axis=1)])
        coef = np.linalg.lstsq(others, X[:, j], rcond=None)[0]
        resid = X[:, j] - others @ coef
        r2_j = 1 - (resid @ resid) / ((X[:, j] - X[:, j].mean()) @ (X[:, j] - X[:, j].mean()))
        out.append(float(1 / (1 - r2_j)))
    return out
vif = vif_of(X)
# Breusch-Pagan: regress e^2 on X, LM = n * R^2
e2 = e**2
g_ = np.linalg.lstsq(Xd, e2, rcond=None)[0]
fitted = Xd @ g_
r2 = 1 - ((e2 - fitted) ** 2).sum() / ((e2 - e2.mean()) ** 2).sum()
lm = nobs * r2
OUT["diagnostics"] = {"vif": vif, "breusch_pagan_LM": float(lm), "bp_p_value": float(1 - chi2.cdf(lm, p)),
                      "beta1_hat": float(b[1]), "se_classic_beta1": float(se_c[1]), "se_hc3_beta1": float(se_r[1])}

# repeated simulation: estimator comparison and confidence interval coverage
reps = 300
mse_beta = {"ols": [], "ridge": [], "lasso": []}
pred_mse = {"ols": [], "ridge": [], "lasso": []}
sel_true, sel_false = [], []
cover_c, cover_r = [], []
Xtest, ytest = make_data(5000, np.random.default_rng(99))
for _ in range(reps):
    X, y = make_data(nobs, rng)
    b, se_c, se_r, _, _ = ols_fit(X, y)
    for lo, se in ((cover_c, se_c), (cover_r, se_r)):
        lo.append(abs(b[1] - beta_true[0]) <= 1.96 * se[1])   # coverage for factor 1
    bo = b[1:]
    rg = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(X, y)
    ls = LassoCV(cv=5, alphas=60, random_state=0, max_iter=20000).fit(X, y)
    for name, coef, ic in (("ols", bo, b[0]), ("ridge", rg.coef_, rg.intercept_), ("lasso", ls.coef_, ls.intercept_)):
        mse_beta[name].append(float(np.mean((coef - beta_true) ** 2)))
        pred_mse[name].append(float(np.mean((Xtest @ coef + ic - ytest) ** 2)))
    nz = np.abs(ls.coef_) > 1e-8
    sel_true.append(float(nz[:3].mean())); sel_false.append(float(nz[3:].mean()))

OUT["regression"] = {
    "reps": reps, "n": nobs, "p": p,
    "coef_mse": {k: float(np.mean(v)) for k, v in mse_beta.items()},
    "test_mse": {k: float(np.mean(v)) for k, v in pred_mse.items()},
    "lasso_true_selected": float(np.mean(sel_true)), "lasso_false_selected": float(np.mean(sel_false)),
    "coverage_classical_se": float(np.mean(cover_c)), "coverage_hc3_se": float(np.mean(cover_r)),
}

fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
names = ["ols", "ridge", "lasso"]
axs[0].bar(names, [OUT["regression"]["coef_mse"][k] for k in names]); axs[0].set_title("Coefficient MSE")
axs[1].bar(names, [OUT["regression"]["test_mse"][k] for k in names]); axs[1].set_title("Out-of-sample prediction MSE")
for a in axs: a.grid(True, axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig("fig_regression.png", dpi=170); plt.close(fig)

json.dump(OUT, open("results.json", "w"), indent=1)
print(json.dumps(OUT, indent=1))
