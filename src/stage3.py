"""Stage 3: loading MI runs, trials, and the original online (OpenViBE) decoder."""
import re

import mne
import numpy as np
from scipy.signal import butter, sosfilt

from common import SIG

RUN_FILE = {"R1": "R1_acquisition", "R2": "R2_acquisition",
            **{f"R{i}": f"R{i}_onlineT" for i in range(3, 7)}}
NON_EEG = ("EOG", "EMG", "EVENT")
FB_DUR = 3.75          # feedback 4.25-8 s, used if code 800 is missing


def subject_dir(subj):
    return next(SIG.glob(f"*/{subj}"), None)


def load_run(subj, run):
    """Return X (27, T) in microvolts, sf, EEG channel names (file order), events [(t, code)]."""
    folder = subject_dir(subj)
    f = folder / f"{subj}_{RUN_FILE[run]}.gdf" if folder else None
    if f is None or not f.exists():
        return None
    raw = mne.io.read_raw_gdf(f, preload=True, verbose="error")
    eeg = [c for c in raw.ch_names if not any(k in c.upper() for k in NON_EEG)]
    X = raw.get_data(picks=eeg) * 1e6            # OpenViBE works in µV
    ev, ev_id = mne.events_from_annotations(raw, verbose="error")
    code = {v: k.strip() for k, v in ev_id.items()}
    sf = raw.info["sfreq"]
    events = [(s / sf, code[c]) for s, _, c in ev]
    return X, sf, eeg, events


def trials(events):
    """One entry per cue: (cue time, label 0=left/1=right, feedback start, feedback end)."""
    out = []
    for i, (t, c) in enumerate(events):
        if c not in ("769", "770"):
            continue
        later = events[i + 1:]
        fb = next((u for u, k in later if k == "781"), None)
        if fb is None:
            continue
        end = next((u for u, k in later if k == "800" and u > fb), fb + FB_DUR)
        out.append((t, int(c == "770"), fb, end))
    return out


# ---- the decoder actually used online

def _numbers(text):
    return [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", text)]


def read_online_decoder(subj):
    """Band (lo, hi), CSP matrix (6, 27), LDA [(w_left, b_left), (w_right, b_right)] or None."""
    d = subject_dir(subj)
    try:
        band_xml = (d / f"frequency-band-selected_{subj}.xml").read_text()
        csp_xml = (d / f"csp-spatial-filter_{subj}.xml").read_text()
        clf_xml = (d / f"classifier_{subj}.xml").read_text()
    except FileNotFoundError:
        return None
    vals = re.findall(r"<SettingValue>([^<]*)</SettingValue>", band_xml)
    band = (float(vals[3]), float(vals[4]))
    W = np.array(_numbers(re.search(r"<SettingValue>([^<]*)</SettingValue>", csp_xml).group(1))).reshape(6, -1)
    if subj.startswith("B"):
        # Group B saved CSP was trained with the second amplifier first (F4...P3, Fz...C6),
        # unlike the channel order in the GDF files; put it back in file order.
        order = list(range(11, 27)) + list(range(11))
        W_file = np.zeros_like(W)
        W_file[:, order] = W
        W = W_file
    ws = [np.array(_numbers(w)) for w in re.findall(r"<Weights>([^<]*)</Weights>", clf_xml)]
    bs = [float(b) for b in re.findall(r"<Bias>([^<]*)</Bias>", clf_xml)]
    return band, W, list(zip(ws, bs))


def online_output(X, sf, band, W, lda):
    """Replay the online chain: causal 5th-order Butterworth -> CSP -> 1 s epochs every 1/16 s
    -> mean of squares -> log(1 + x) -> LDA. Returns epoch end times and the amplitude the
    Graz visualization box receives (7-online.xml links "Hyperplane distance" to it):
    (|d_right| - |d_left|) / (|d_left| + |d_right|), d_k = w_k . F + b_k."""
    sos = butter(5, band, btype="bandpass", fs=sf, output="sos")
    Y = W @ sosfilt(sos, X, axis=1)
    n, step = int(sf), int(round(sf / 16))
    c = np.concatenate([np.zeros((Y.shape[0], 1)), np.cumsum(Y ** 2, axis=1)], axis=1)
    ends = np.arange(n, Y.shape[1] + 1, step)
    F = np.log1p((c[:, ends] - c[:, ends - n]) / n)            # (6, epochs)
    v = np.array([w @ F + b for w, b in lda])                   # (2, epochs)
    a = np.abs(v)
    return ends / sf, (a[1] - a[0]) / (a[0] + a[1])


def trial_accuracy(times, out, trial_list):
    """OpenViBE-style: sum the output over epochs ending in the feedback period; sign = class."""
    hits = []
    for _, label, fb, end in trial_list:
        m = (times >= fb) & (times <= end)
        if m.any():
            hits.append((out[m].sum() > 0) == bool(label))
    return np.mean(hits) if hits else np.nan, len(hits)


# ---- retraining the online decoder from R1-R2, as OV_Scenarios 5-train-CSP / 6-classifier-trainer do

EPOCH = (0.5, 4.0)      # OpenViBE training epochs: from 0.5 s after the arrow, 4 s long


def cue_epochs(X, sf, events, band, start=EPOCH[0], dur=EPOCH[1]):
    """Causal 5th-order Butterworth over the whole run (as online), then one epoch per arrow.
    Returns (trials, channels, samples) and labels (0 = left, 1 = right)."""
    Xf = sosfilt(butter(5, band, btype="bandpass", fs=sf, output="sos"), X, axis=1)
    n = int(round(dur * sf))
    E, y = [], []
    for cue, label, _, _ in trials(events):
        a = int(round((cue + start) * sf))
        if a + n <= Xf.shape[1]:
            E.append(Xf[:, a:a + n])
            y.append(label)
    return np.array(E), np.array(y)


def train_csp(E, y, n_pairs=3):
    """CSP with trace-normalised trial covariances (Blankertz et al. 2008), as OpenViBE.
    Rows are unit-norm filters: the n_pairs most 'left' then the n_pairs most 'right'."""
    from scipy.linalg import eigh
    C = [np.mean([x @ x.T / np.trace(x @ x.T) for x in E[y == k]], axis=0) for k in (0, 1)]
    _, vec = eigh(C[0], C[0] + C[1])
    W = vec[:, list(range(n_pairs)) + list(range(vec.shape[1] - n_pairs, vec.shape[1]))].T
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def window_features(E, W, sf):
    """log(1 + mean of squares) in 1 s windows every 1/16 s inside each epoch.
    Returns (trials, windows, filters)."""
    Y = np.einsum("fc,tcs->tfs", W, E)
    n, step = int(sf), int(round(sf / 16))
    starts = range(0, Y.shape[2] - n + 1, step)
    return np.stack([np.log1p((Y[:, :, s:s + n] ** 2).mean(axis=2)) for s in starts], axis=1)


def train_lda_ov(F, y):
    """OpenViBE's native two-class LDA: one discriminant per class, w_k = S^-1 mu_k,
    b_k = -mu_k.w_k / 2 + log(prior_k), where S is the covariance of all training vectors
    (not the within-class covariance). F: (trials, windows, features)."""
    X = F.reshape(-1, F.shape[-1])
    lab = np.repeat(y, F.shape[1])
    S_inv = np.linalg.inv(np.cov(X.T))
    out = []
    for k in (0, 1):
        mu = X[lab == k].mean(axis=0)
        w = S_inv @ mu
        out.append((w, -0.5 * mu @ w + np.log(np.mean(lab == k))))
    return out


def lateralisation(X, sf, eeg, events, band=(8, 13), start=EPOCH[0], dur=EPOCH[1]):
    """Per-trial log power at C3 and C4 (small Laplacian) during imagery.
    Returns (trials, 2) array [C3, C4] and labels."""
    from common import LAPLACIAN
    idx = {c: i for i, c in enumerate(eeg)}
    Xf = mne.filter.filter_data(X, sf, *band, verbose="error")
    lap = np.array([Xf[idx[c]] - Xf[[idx[n] for n in LAPLACIAN[c]]].mean(axis=0) for c in ("C3", "C4")])
    n = int(round(dur * sf))
    P, y = [], []
    for cue, label, _, _ in trials(events):
        a = int(round((cue + start) * sf))
        if a + n <= lap.shape[1]:
            P.append(np.log10((lap[:, a:a + n] ** 2).mean(axis=1)))
            y.append(label)
    return np.array(P), np.array(y)


# ---- the four stage-3 decoders (trained on R1-R2, tested on R3-R6)

BAND3 = (8, 30)
ALL_RUNS = ["R1", "R2", "R3", "R4", "R5", "R6"]


def decoder_epochs(subj, band=BAND3, start=EPOCH[0], dur=EPOCH[1]):
    """Every run band-passed with a zero-phase 4th-order Butterworth (as MOABB), then one epoch
    0.5-4.5 s after each arrow. Returns X (trials, 27, samples), y, run per trial, sf, channel names."""
    Xs, ys, rs = [], [], []
    for run in ALL_RUNS:
        r = load_run(subj, run)
        if r is None:
            continue
        X, sf, eeg, events = r
        Xf = mne.filter.filter_data(X, sf, *band, method="iir", verbose="error")
        n = int(round(dur * sf))
        for cue, label, _, _ in trials(events):
            a = int(round((cue + start) * sf))
            if a + n <= Xf.shape[1]:
                Xs.append(Xf[:, a:a + n]); ys.append(label); rs.append(run)
    return np.array(Xs), np.array(ys), np.array(rs), sf, eeg


from sklearn.base import BaseEstimator, TransformerMixin


class LaplacianLogPower(BaseEstimator, TransformerMixin):
    """Decoder 1 features: log variance of small-Laplacian C3 and C4."""

    def __init__(self, names=None):
        self.names = names

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        from common import LAPLACIAN
        idx = {c: i for i, c in enumerate(self.names)}
        lap = [X[:, idx[c]] - X[:, [idx[n] for n in LAPLACIAN[c]]].mean(axis=1) for c in ("C3", "C4")]
        return np.column_stack([np.log(np.var(s, axis=1)) for s in lap])


class CSPLogVar(BaseEstimator, TransformerMixin):
    """Decoder 2 features: 3 pairs of CSP filters (same CSP as the online system), log variance."""

    def __init__(self, n_pairs=3):
        self.n_pairs = n_pairs

    def fit(self, X, y):
        self.W_ = train_csp(X, np.asarray(y), self.n_pairs)
        return self

    def transform(self, X):
        return np.log(np.var(np.einsum("fc,tcs->tfs", self.W_, X), axis=2))


# FUCONE pieces, following the authors' Scripts/fc_pipeline.py and AllDataset_2class-rl.py
# (github.com/mccorsi/fucone): Ledoit-Wolf covariance, instantaneous coherence (pyriemann
# Coherences, default window/overlap, mean over frequencies), ImCoh from mne-connectivity
# multitaper on 1 s sub-windows every 0.5 s, nearestPD, tangent space + elastic-net
# logistic regression, stacked with an elastic-net logistic regression.

def _imcoh_subtrials(x, sf, band, delta=1.0, ratio=0.5):
    from mne_connectivity import spectral_connectivity_epochs
    step = ratio * delta
    n = int(x.shape[1] / sf * (1 / (step + delta) + 1 / delta))     # same count as the authors' code
    w = int(delta * sf)
    starts = [s for s in (int(sf * i * step) for i in range(n)) if s + w <= x.shape[1]]
    sub = np.array([x[:, s:s + w] for s in starts])
    con = spectral_connectivity_epochs(sub, method="imcoh", mode="multitaper", sfreq=sf,
                                       fmin=band[0], fmax=band[1], faverage=True,
                                       mt_adaptive=False, n_jobs=1, verbose=False)
    c = con.get_data(output="dense")[:, :, 0]
    return c + c.T - np.diag(np.diag(c)) + np.eye(len(c))


def fc_matrices(X, sf, band=BAND3):
    """The three FUCONE feature spaces for every trial: {method: (trials, ch, ch)}."""
    from sklearn.covariance import ledoit_wolf
    from pyriemann.estimation import Coherences
    cov = np.array([ledoit_wolf(x.T)[0] for x in X])
    inst = Coherences(coh="instantaneous", fmin=band[0], fmax=band[1], fs=sf).fit_transform(X)
    imc = np.array([_imcoh_subtrials(x, sf, band) for x in X])
    return {"cov": cov, "instantaneous": inst.mean(axis=-1), "imcoh": imc}


def _is_pd(B):
    try:
        np.linalg.cholesky(B)
        return True
    except np.linalg.LinAlgError:
        return False


def nearest_pd(A, reg=1e-6):
    """Nearest positive-definite matrix (Higham 1988), as in the authors' nearestPD."""
    B = (A + A.T) / 2
    _, s, V = np.linalg.svd(B)
    H = V.T @ np.diag(s) @ V
    A3 = ((B + H) / 2 + ((B + H) / 2).T) / 2
    if not _is_pd(A3):
        spacing = np.spacing(np.linalg.norm(A))
        k = 1
        while not _is_pd(A3):
            A3 += np.eye(len(A)) * (-np.min(np.real(np.linalg.eigvals(A3))) * k ** 2 + spacing)
            k += 1
    v, w = np.linalg.eigh(A3)
    if v.min() / v.max() < reg:
        A3 = w @ np.diag(v + reg) @ w.T
    return A3


class EnsureSPD(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([nearest_pd(m) for m in X])


class PickFC(BaseEstimator, TransformerMixin):
    """Input is trial indices; returns that trial's precomputed matrix (the authors' GetDataMemory)."""

    def __init__(self, fc=None, method="cov"):
        self.fc = fc
        self.method = method

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self.fc[self.method][np.asarray(X).ravel().astype(int)]


MAX_ITER = 10000      # the authors' code uses the sklearn default of 100, which does not converge on this data (see docs/stage3_plan.md)


def _elastic_net(max_iter=MAX_ITER):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(l1_ratio=0.15, C=1.0, intercept_scaling=1000.0, solver="saga",
                              max_iter=max_iter)


def make_decoders(names, fc, max_iter=MAX_ITER):
    """Decoders 1-4 plus the exploratory ImCoh-only decoder. 'laplacian' and 'csp' take epochs;
    the others take trial indices. max_iter=100 reproduces the authors' setting."""
    from pyriemann.tangentspace import TangentSpace
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.ensemble import StackingClassifier
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline

    def branch(m):
        return Pipeline([("pick", PickFC(fc, m)), ("spd", EnsureSPD()),
                         ("ts", TangentSpace(metric="riemann")), ("lr", _elastic_net(max_iter))])

    return {
        "laplacian": Pipeline([("lap", LaplacianLogPower(names)), ("lda", LDA())]),
        "csp": Pipeline([("csp", CSPLogVar()), ("lda", LDA())]),
        "riemann": branch("cov"),
        "fucone": StackingClassifier(
            estimators=[(m, branch(m)) for m in ("cov", "imcoh", "instantaneous")],
            final_estimator=_elastic_net(max_iter), stack_method="predict_proba", n_jobs=1,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)),
        "imcoh_only": branch("imcoh"),
    }


DECODERS = ["laplacian", "csp", "riemann", "fucone"]


def fc_cached(subj, X, sf, band=BAND3):
    """fc_matrices with a per-subject cache in results/fc_cache (the ImCoh part is slow)."""
    from common import RES
    f = RES / "fc_cache" / f"{subj}_{band[0]}-{band[1]}.npz"
    if f.exists():
        z = np.load(f)
        if len(z["cov"]) == len(X):
            return {k: z[k] for k in z.files}
    fc = fc_matrices(X, sf, band)
    f.parent.mkdir(exist_ok=True)
    np.savez_compressed(f, **fc)
    return fc


# ---- matched-condition trends: the feedback decoder vs decoders the user never saw (notebook 15)

def matched_trends(subj, train_runs=("R1", "R2"), test_runs=("R3", "R4", "R5", "R6")):
    """Per-run accuracy of three decoders scored exactly like the online system: online band,
    causal 5th-order Butterworth over the whole run, 1 s windows every 1/16 s, outputs summed
    over the feedback period. Returns a list of dicts or None."""
    from sklearn.covariance import ledoit_wolf
    from sklearn.linear_model import LogisticRegression
    from pyriemann.tangentspace import TangentSpace
    from common import LAPLACIAN

    dec = read_online_decoder(subj)
    if dec is None:
        return None
    band, W, lda = dec
    runs = {r: load_run(subj, r) for r in tuple(train_runs) + tuple(test_runs)}
    if any(v is None for v in runs.values()):
        return None
    X0, sf, names, _ = runs[train_runs[0]]
    idx = {c: i for i, c in enumerate(names)}
    L = np.zeros((2, len(names)))
    for k, c in enumerate(("C3", "C4")):
        L[k, idx[c]] = 1.0
        L[k, [idx[m] for m in LAPLACIAN[c]]] = -0.25
    sos = butter(5, band, btype="bandpass", fs=sf, output="sos")
    n, step = int(sf), int(round(sf / 16))

    def graz(F, model):
        v = np.array([w @ F + b for w, b in model])
        a = np.abs(v)
        return (a[1] - a[0]) / (a[0] + a[1])

    # training windows: 0.5-4.5 s after each arrow, 1 s every 1/16 s
    lap_tr, cov_tr, y_tr = [], [], []
    for r in train_runs:
        X, _, _, events = runs[r]
        Xf = sosfilt(sos, X, axis=1)
        for cue, label, _, _ in trials(events):
            a = int(round((cue + EPOCH[0]) * sf))
            if a + int(EPOCH[1] * sf) > Xf.shape[1]:
                continue
            wins = [Xf[:, s:s + n] for s in range(a, a + int(EPOCH[1] * sf) - n + 1, step)]
            lap_tr.append([np.log1p(((L @ w) ** 2).mean(axis=1)) for w in wins])
            cov_tr += [ledoit_wolf(w.T)[0] for w in wins]
            y_tr += [label] * len(wins)
    y_trial = np.array([y_tr[i] for i in np.cumsum([0] + [len(t) for t in lap_tr[:-1]])])
    lap_lda = train_lda_ov(np.array(lap_tr), y_trial)
    ts = TangentSpace(metric="riemann").fit(np.array(cov_tr))
    lr = LogisticRegression(max_iter=1000).fit(ts.transform(np.array(cov_tr)), np.array(y_tr))

    rows = []
    for r in test_runs:
        X, _, _, events = runs[r]
        tr = trials(events)
        t, out = online_output(X, sf, band, W, lda)
        rows.append({"run": r, "decoder": "feedback_csp", "acc": 100 * trial_accuracy(t, out, tr)[0], "n_trials": len(tr)})

        Xf = sosfilt(sos, X, axis=1)
        Y = L @ Xf
        c = np.concatenate([np.zeros((2, 1)), np.cumsum(Y ** 2, axis=1)], axis=1)
        ends = np.arange(n, Y.shape[1] + 1, step)
        F = np.log1p((c[:, ends] - c[:, ends - n]) / n)
        rows.append({"run": r, "decoder": "laplacian", "acc": 100 * trial_accuracy(ends / sf, graz(F, lap_lda), tr)[0],
                     "n_trials": len(tr)})

        te = ends[np.any([(ends / sf >= fb) & (ends / sf <= end) for _, _, fb, end in tr], axis=0)]
        covs = np.array([ledoit_wolf(Xf[:, e - n:e].T)[0] for e in te])
        p = lr.predict_proba(ts.transform(covs))
        rows.append({"run": r, "decoder": "riemann", "acc": 100 * trial_accuracy(te / sf, p[:, 1] - p[:, 0], tr)[0],
                     "n_trials": len(tr)})
    return rows
