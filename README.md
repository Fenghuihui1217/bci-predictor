# Predicting BCI performance from resting-state EEG

Can a few minutes of resting EEG, recorded **before** a user ever touches a brain–computer interface, tell us how well they will control it?

This project re-examines the classic *sensorimotor-rhythm (SMR) predictor* of Blankertz et al. (2010) on an independent, larger and more recent dataset (Dreyer et al., 2023; 87 participants, left- vs right-hand motor imagery), with a strong focus on data quality and analytic robustness.

> **Status:** Stage 1 (replication + robustness) complete. Stage 2 (connectivity vs. signal-to-noise debate) in progress.

## Key results

| Analysis | N | Pearson r [95% CI] |
| --- | --- | --- |
| No cleaning | 87 | 0.35 [0.12, 0.54] |
| First cleaning rules | 76 | 0.54 [0.37, 0.69] |
| **Revised cleaning (final)** | **87** | **0.53 [0.36, 0.68]** |
| Blankertz et al. (2010), reference | 80 | 0.53 |

- **The SMR predictor replicates**: resting μ-peak strength explains ~28% of between-subject variance in online BCI accuracy.
- **Cleaning matters, exclusions don't**: on the same 76 participants, r rises from 0.40 (raw) to 0.53 (cleaned). A handful of short transient artefacts were enough to dominate the averaged spectrum and create spurious "peaks".
- **Robust to analytic choices**: across a 72-specification multiverse (amplitude threshold, recording length, μ band, aperiodic fit, peak definition), r ranged from 0.48 to 0.54 (median 0.51), all p < 0.05. The only influential choice was recording length (3 min: 0.53 vs. 2 min: 0.49).
- **β peaks add no independent information**: adding the β peak to the μ peak raises explained variance only from 28.3% to 28.7%.

![Final result](figures/fig3_smr_v3.png)
![Specification curve](figures/fig4_specification_curve.png)

## Data-quality story (what went wrong, and how it was fixed)

1. **Spurious peaks from transient artefacts.** Without cleaning, some spectra showed a regular "lobe" pattern with notches at 16 and 32 Hz — the signature of brief (~60 ms) pulse artefacts, not brain activity. Removing as few as 2% of epochs restored a normal spectrum.
2. **Over-exclusion by the first cleaning rules.** 11 participants were excluded because almost every epoch exceeded 150 µV. Quality checks showed this was mostly **50 Hz line noise** (the four most affected participants had 36–38 dB line-noise peaks vs. a median of 12 dB) and **single noisy electrodes**, neither of which affects the analysed Laplacian 2–35 Hz signal. The rules were revised on data-quality grounds (1–40 Hz band-pass for amplitude checks, epoch rejection on Laplacian signals, persistent-channel rule), and all 87 participants were retained.
3. **Transparency.** Rules were fixed before each run; the revision was driven by quality-control evidence, not by the outcome. All versions are reported above.

## Pipeline

| Notebook | What it does |
| --- | --- |
| `01_first_look` | Load one participant, inspect channels and resting spectra |
| `02_smr_predictor` | First pass: SMR predictor for all 87 participants (no cleaning) |
| `03_cleaning` | Pre-specified cleaning rules (bad channels, bad epochs) |
| `04_qc_deep_dive` | Why were participants excluded? Why did values change? |
| `05_cleaning_v3` | Revised cleaning; 50 Hz line-noise check; three-version comparison |
| `06_robustness` | 72-specification multiverse analysis; μ vs. β peaks |

**SMR predictor (as implemented here):** small Laplacian at C3, Cz, C4 → Welch spectrum (2–35 Hz) of eyes-open resting EEG → 1/f (aperiodic) fit → height of the largest peak in the μ band above the 1/f background (dB), averaged across the three sites.

## Reproduce

1. Download the dataset (27.5 GB) from Zenodo: <https://zenodo.org/records/8089820>, unzip into `data/` so that `data/BCI Database/Signals/...` exists.
2. Create the environment:
   ```bash
   conda create -n bci python=3.11 -y && conda activate bci
   pip install -r requirements.txt
   ```
3. Run the notebooks in order (`notebooks/01` → `06`). Results are written to `results/`, figures to `figures/`.

## Limitations

- Single-session data: predicts first-day performance, not learning over sessions.
- Performance is the dataset's online trial-wise accuracy, which also depends on the feedback design.
- Aperiodic fitting is a simplified version of the original Blankertz method (specparam gives near-identical results).
- Only spectral features of resting EEG are considered so far.

## Next steps

- **Connectivity vs. SNR:** test whether sensorimotor connectivity (Vidaurre et al., 2020) adds predictive power beyond μ-rhythm SNR, as recently disputed (Kapralov et al., Nikulin group).
- **Unexplained high performers:** some participants with weak μ peaks still reach 80–98% accuracy.
- **Independent validation** on the longitudinal Stieger et al. (2021) dataset.

## References

- Blankertz, B. et al. (2010). Neurophysiological predictor of SMR-based BCI performance. *NeuroImage*, 51(4).
- Dreyer, P., Roc, A., Pillette, L., Rimbert, S. & Lotte, F. (2023). A large EEG database with users' profile information for motor imagery brain-computer interface research. *Scientific Data*, 10, 580.
- Vidaurre, C. et al. (2020). Sensorimotor functional connectivity: a neurophysiological factor related to BCI performance. *Frontiers in Neuroscience*, 14.
- Stieger, J. R., Engel, S. A. & He, B. (2021). Continuous sensorimotor rhythm based brain computer interface learning in a large population. *Scientific Data*, 8, 98.

---
*Author: Xinhui Feng — M2 IASD, Université Paris Dauphine – PSL.*
