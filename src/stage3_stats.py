"""Statistics for stage 3 (same models as notebook 13), usable for any set of decoder accuracies."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from stage2 import partial_spearman

FORMULA = {"SMR": "y ~ SMR * d", "IMC": "y ~ IMC * d + SNR * d"}


def centred_codes(decoders):
    k = len(decoders)
    return dict(zip(decoders, np.arange(k) - (k - 1) / 2))


def to_long(d, decoders):
    L = d.melt(id_vars=["SUJ_ID", "n_test", "smr_v3", "fix_imcoh_within", "fix_snr_within"],
               value_vars=decoders, var_name="decoder", value_name="acc")
    k = np.round(L["acc"] / 100 * L["n_test"])
    L["y"] = np.log((k + 0.5) / (L["n_test"] - k + 0.5))
    L["d"] = L["decoder"].map(centred_codes(decoders))
    z = lambda v: (v - v.mean()) / v.std()
    L["SMR"], L["IMC"], L["SNR"] = z(L["smr_v3"]), z(L["fix_imcoh_within"]), z(L["fix_snr_within"])
    return L


def interaction(d, marker, decoders):
    L = to_long(d, decoders)
    fit = smf.mixedlm(FORMULA[marker], L, groups=L["SUJ_ID"]).fit(reml=True)
    term = f"{marker}:d"
    lo, hi = fit.conf_int().loc[term]
    return {"beta3": fit.params[term], "ci_low": lo, "ci_high": hi, "p": fit.pvalues[term],
            "beta1": fit.params[marker], "N": L["SUJ_ID"].nunique()}


def lrt(d, marker, decoders):
    L = to_long(d, decoders)
    L["dec"] = pd.Categorical(L["decoder"], decoders)
    extra = " + SNR * C(dec)" if marker == "IMC" else ""
    full = smf.mixedlm(f"y ~ {marker} * C(dec){extra}", L, groups=L["SUJ_ID"]).fit(reml=False)
    null = smf.mixedlm(f"y ~ {marker} + C(dec){extra}", L, groups=L["SUJ_ID"]).fit(reml=False)
    chi2 = 2 * (full.llf - null.llf)
    return chi2, stats.chi2.sf(chi2, len(decoders) - 1)


def corr(d, marker, target):
    if marker == "SMR":
        return stats.spearmanr(d["smr_v3"], d[target])[0]
    return partial_spearman(d["fix_imcoh_within"], d[target], d["fix_snr_within"])[0]


def corr_table(d, targets, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    boot = [rng.integers(0, len(d), len(d)) for _ in range(n_boot)]
    rows = []
    for marker in ("SMR", "ImCoh"):
        for t in targets:
            b = [corr(d.iloc[i], marker, t) for i in boot]
            rows.append({"marker": marker, "decoder": t, "r": corr(d, marker, t),
                         "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5)})
    return pd.DataFrame(rows)


def mrr(r1, r2, r12, n):
    """Meng, Rosenthal & Rubin (1992): compare r(x, y1) with r(x, y2), given r(y1, y2)."""
    z1, z2 = np.arctanh(r1), np.arctanh(r2)
    rbar2 = (r1 ** 2 + r2 ** 2) / 2
    f = min((1 - r12) / (2 * (1 - rbar2)), 1)
    h = (1 - f * rbar2) / (1 - rbar2)
    z = (z1 - z2) * np.sqrt((n - 3) / (2 * (1 - r12) * h))
    return z, 2 * stats.norm.sf(abs(z))
