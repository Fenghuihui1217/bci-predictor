"""Stage 2: preprocessing, epoching and connectivity helpers (used by 07 and 08)."""
import itertools

import mne
import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import trapezoid
from scipy.signal.windows import dpss
from scipy.special import hyp2f1

from common import RES, aperiodic_fit

BAND = (9, 14)
LEFT = ["FC5", "FC3", "C5", "C3", "CP5", "CP3"]
RIGHT = ["FC4", "FC6", "C4", "C6", "CP4", "CP6"]
WITHIN = [("FC3", "CP3"), ("FC3", "CP5"), ("FC5", "CP3"), ("FC5", "CP5"),
          ("FC4", "CP4"), ("FC4", "CP6"), ("FC6", "CP4"), ("FC6", "CP6")]
ACROSS = list(itertools.product(LEFT, RIGHT))
CLUSTER = LEFT + RIGHT
REJECT_Z, MIN_EPOCHS = 4.0, 20
PRE_CUE = (-1.0, 0.0)      # 07/08: 1 s before the arrow, includes the beep at t = 2 s
FIXATION = (-2.0, -1.0)    # 09: 2 to 1 s before the arrow, cross only, before the beep
MONTAGE = mne.channels.make_standard_montage("standard_1005")


def load_bads():
    qc3 = pd.read_csv(RES / "cleaning_qc_v3.csv")
    return {r.SUJ_ID: [b for b in str(r.bad_channels).split(",") if b and b != "nan"]
            for r in qc3.itertuples()}


def prep(f, bads):
    """1-40 Hz, interpolate v3 bad channels, CSD."""
    raw = mne.io.read_raw_gdf(f, preload=True)
    types = {c: ("eog" if "EOG" in c.upper() else "emg")
             for c in raw.ch_names if "EOG" in c.upper() or "EMG" in c.upper()}
    raw.set_channel_types(types)
    raw.set_montage(MONTAGE, on_missing="ignore")
    raw.filter(1.0, 40.0, picks="eeg")
    raw.info["bads"] = [b for b in bads if b in raw.ch_names]
    if raw.info["bads"]:
        raw.interpolate_bads(reset_bads=True)
    raw.pick("eeg")
    return mne.preprocessing.compute_current_source_density(raw)


def reject(X, chs, names):
    """keep epochs where no cluster channel has robust z(p2p) > REJECT_Z"""
    idx = [names.index(c) for c in chs]
    p2p = np.ptp(X[:, idx, :], axis=2)
    med = np.median(p2p, axis=0)
    mad = np.median(np.abs(p2p - med), axis=0) * 1.4826
    z = (p2p - med) / np.where(mad > 0, mad, 1e-12)
    return (z <= REJECT_Z).all(axis=1)


def rest_epochs(folder, subj, bads):
    raw = prep(folder / f"{subj}_OE_baseline.gdf", bads)
    sf, names = raw.info["sfreq"], raw.ch_names
    n = int(2 * sf)
    data = raw.get_data()
    X = data[:, : data.shape[1] // n * n].reshape(len(names), -1, n).transpose(1, 0, 2)
    return X[reject(X, CLUSTER, names)], sf, names


def precue_epochs(folder, subj, bads, names, window=PRE_CUE):
    segs = []
    for run in ["R1", "R2"]:
        f = folder / f"{subj}_{run}_acquisition.gdf"
        if not f.exists():
            continue
        raw = prep(f, bads)
        ev, ev_id = mne.events_from_annotations(raw)
        cue_ids = [v for k, v in ev_id.items() if k.strip() in ("769", "770")]
        if not cue_ids:
            continue
        ep = mne.Epochs(raw, ev, event_id={str(i): i for i in cue_ids}, tmin=window[0],
                        tmax=window[1] - 1 / raw.info["sfreq"], baseline=None, preload=True)
        segs.append(ep.get_data())
    if not segs:
        return None
    X = np.concatenate(segs)
    return X[reject(X, CLUSTER, names)]


def mean_pairs(M, names, pairs):
    return float(np.mean([M[names.index(a), names.index(b)] for a, b in pairs]))


def snr_db(X, sf, names):
    """mu peak above 1/f at C3/C4 (dB), averaged"""
    psd, f = mne.time_frequency.psd_array_welch(X[:, [names.index("C3"), names.index("C4")], :], sf,
                                                fmin=2, fmax=35, n_fft=X.shape[-1])
    vals = []
    for p in psd.mean(axis=0):
        lp = np.log10(p)
        flat = lp - aperiodic_fit(f, lp)
        vals.append(10 * flat[(f >= 8) & (f <= 14)].max())
    return float(np.mean(vals))


def snr_per_channel(X, sf, names, chans):
    """mu peak above 1/f (dB) for each channel in chans, same method as snr_db"""
    psd, f = mne.time_frequency.psd_array_welch(X[:, [names.index(c) for c in chans], :], sf,
                                                fmin=2, fmax=35, n_fft=X.shape[-1])
    out = {}
    for c, p in zip(chans, psd.mean(axis=0)):
        lp = np.log10(p)
        flat = lp - aperiodic_fit(f, lp)
        out[c] = 10 * flat[(f >= 8) & (f <= 14)].max()
    return out


# ---- multitaper coherency (own implementation, so epochs can be shuffled cheaply)

def tapered_fft(X, sf, band=BAND, nw=4.0):
    """(ep, ch, t) -> (ep, ch, taper, freq) in band. DPSS, low-bias tapers only (as in MNE)."""
    n_t = X.shape[-1]
    tapers, ratios = dpss(n_t, nw, int(2 * nw) - 1, return_ratios=True)
    tapers = tapers[ratios > 0.9]
    freqs = np.fft.rfftfreq(n_t, 1 / sf)
    sel = (freqs >= band[0]) & (freqs <= band[1])
    F = np.fft.rfft(X[:, :, None, :] * tapers[None, None], axis=-1)[..., sel]
    return F, freqs[sel]


def coherency(F, perm=None):
    """Complex coherency (ch, ch, freq). perm (ch, ep): epoch order per channel, for surrogates."""
    if perm is not None:
        F = F[perm.T, np.arange(F.shape[1])]
    S = np.einsum("eckf,edkf->cdf", F, F.conj()) / (F.shape[0] * F.shape[2])
    p = np.real(np.einsum("ccf->cf", S))
    return S / np.sqrt(p[:, None, :] * p[None, :, :])


def abs_imcoh(C):
    """|mean over band of Im(coherency)|, same order of operations as 07"""
    return np.abs(C.imag.mean(axis=-1))


# ---- statistics

def isotonic(x, y):
    """Increasing isotonic regression (pool adjacent violators). Returns fitted y in input order."""
    order = np.argsort(x, kind="stable")
    vals, wts = [], []
    for v in np.asarray(y, float)[order]:
        vals.append(v); wts.append(1.0)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            wts[-2] = w
            vals.pop(); wts.pop()
    fit_sorted = np.repeat(vals, np.asarray(wts, int))
    out = np.empty(len(fit_sorted))
    out[order] = fit_sorted
    return out


def rank_corr_rows(S, y):
    """Spearman correlation of each row of S with y (ties ignored), vectorised."""
    rs = np.argsort(np.argsort(S, axis=1), axis=1).astype(float)
    ry = stats.rankdata(y)
    rs -= rs.mean(axis=1, keepdims=True)
    ry = ry - ry.mean()
    return (rs @ ry) / np.sqrt((rs ** 2).sum(axis=1) * (ry ** 2).sum())


def partial_spearman(x, y, Z, degree=1):
    """Spearman partial correlation of x and y given covariates Z (1-D or 2-D).
    Everything is ranked; degree=2 also regresses out the squared (centred) covariate ranks,
    i.e. a non-linear control."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    Z = np.asarray(Z, float).reshape(len(rx), -1)
    rz = np.column_stack([stats.rankdata(z) for z in Z.T])
    rz = rz - rz.mean(axis=0)
    Z = np.column_stack([rz ** d for d in range(1, degree + 1)])
    D = np.column_stack([np.ones(len(rx)), Z])
    ex = rx - D @ np.linalg.lstsq(D, rx, rcond=None)[0]
    ey = ry - D @ np.linalg.lstsq(D, ry, rcond=None)[0]
    r = np.corrcoef(ex, ey)[0, 1]
    df = len(x) - 2 - Z.shape[1]
    t = r * np.sqrt(df / (1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), df)


def _loglik_r(r, rho, n):
    """log density of sample r given rho (Hotelling), dropping terms without rho"""
    return ((n - 1) / 2) * np.log1p(-rho ** 2) - (n - 1.5) * np.log1p(-rho * r) \
        + np.log(hyp2f1(0.5, 0.5, n - 0.5, (1 + rho * r) / 2))


def bf10(r, n, prior="beta", kappa=1.0, mu=0.25, sd=0.10, positive=False):
    """Bayes factor for rho != 0 vs rho = 0.
    prior='beta': stretched beta on (-1, 1), kappa = 1 is uniform (Jeffreys / Ly et al. 2016 default)
    prior='normal': N(mu, sd) truncated to (-1, 1)
    positive=True: one-sided, rho > 0"""
    rho = np.linspace(-0.9995, 0.9995, 8001)
    if prior == "beta":
        w = (1 - rho ** 2) ** (1 / kappa - 1)
    else:
        w = stats.norm.pdf(rho, mu, sd)
    if positive:
        w = np.where(rho > 0, w, 0.0)
    w = w / trapezoid(w, rho)
    return trapezoid(w * np.exp(_loglik_r(r, rho, n) - _loglik_r(r, 0.0, n)), rho)
