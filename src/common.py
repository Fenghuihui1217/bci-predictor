"""Paths and helpers shared across the notebooks."""
from pathlib import Path

import mne
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
ROOT = PROJ / "data" / "BCI Database"
SIG = ROOT / "Signals"
RES = PROJ / "results"
FIG = PROJ / "figures"

# small Laplacian: centre minus the mean of its 4 nearest neighbours
LAPLACIAN = {
    "C3": ["FC3", "C1", "C5", "CP3"],
    "Cz": ["FCz", "C1", "C2", "CPz"],
    "C4": ["FC4", "C2", "C6", "CP4"],
}
CHANS = sorted(set(LAPLACIAN) | {n for v in LAPLACIAN.values() for n in v})

# subjects flagged in Dreyer et al. (2023) for possible neurophysiological issues
FLAGGED = ["A4", "A9", "A17", "A29", "A41", "B78", "B79"]
CHANCE = 58.7


def load_perf():
    """Online accuracy per subject, averaged over runs 3-6."""
    perf = pd.read_csv(ROOT / "Perfomances.csv", sep=None, engine="python",
                       encoding="latin-1", header=2, decimal=",")
    perf = perf[perf["SUJ_ID"].astype(str).str.match(r"^[ABC]\d+$")].copy()
    runs = [f"Perf_RUN_{i}" for i in range(3, 7)]
    perf[runs] = perf[runs].apply(pd.to_numeric, errors="coerce")
    perf["mean_perf"] = perf[runs].mean(axis=1)
    return perf[["SUJ_ID"] + runs + ["mean_perf"]].reset_index(drop=True)


def find_file(subj, kind="OE_baseline"):
    hits = list(SIG.glob(f"*/{subj}/{subj}_{kind}.gdf"))
    return hits[0] if hits else None


def epochs_array(x, sf, epoch_s=2.0):
    """(ch, t) -> (epochs, ch, samples); non-overlapping, remainder dropped."""
    n = int(epoch_s * sf)
    n_ep = x.shape[-1] // n
    return x[..., : n_ep * n].reshape(x.shape[0], n_ep, n).transpose(1, 0, 2)


def band_power(x, sf, lo, hi):
    psd, _ = mne.time_frequency.psd_array_welch(x, sf, fmin=lo, fmax=hi,
                                                n_fft=min(x.shape[-1], int(sf)))
    return psd.mean(axis=-1)


def robust_z(v, axis=0):
    med = np.median(v, axis=axis, keepdims=True)
    mad = np.median(np.abs(v - med), axis=axis, keepdims=True) * 1.4826
    return (v - med) / np.where(mad > 0, mad, 1e-12)


def aperiodic_fit(freqs, logp):
    """Straight line in log-log space, refit on the points below the median
    residual so that peaks don't pull the fit up. Returns log10 power."""
    lf = np.log10(freqs)
    coef = np.polyfit(lf, logp, 1)
    resid = logp - np.polyval(coef, lf)
    keep = resid <= np.median(resid)
    return np.polyval(np.polyfit(lf[keep], logp[keep], 1), lf)
