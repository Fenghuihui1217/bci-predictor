# Predicting BCI performance from EEG

Some people control a motor imagery brain-computer interface (BCI) well from the first session, others stay near chance. This project asks what in the EEG predicts this, and whether the answer depends on the decoder that reads the signal.

All analyses use one public dataset (Dreyer et al., 2023): 87 people, 27 EEG channels, left vs right hand motor imagery, one session. Each person did two calibration runs without real feedback (R1-R2) and four online runs with feedback from a CSP + LDA decoder (R3-R6). Performance is the mean online accuracy of R3-R6 unless said otherwise.

![Pipeline](figures/pipeline.png)

The project has three stages.

1. Does the resting SMR predictor of Blankertz et al. (2010) replicate on a new, larger dataset?
2. Does sensorimotor connectivity predict performance beyond signal-to-noise ratio (SNR)? Vidaurre et al. (2020) and Kapralov et al. (2024) disagree on this.
3. Does the predictive value of these markers depend on the decoder, from a local one (Laplacian C3/C4) to a global one (FUCONE, Corsi et al. 2022)?

Short answer: the SMR predictor replicates (r = 0.53). Connectivity during the fixation period still predicts performance after controlling for SNR, but the evidence is moderate and limited to one period and one type of connection. Neither marker depends on the decoder in the way we predicted.

## Stage 1: SMR predictor

Small Laplacian at C3, Cz and C4, Welch spectrum of 3 min eyes-open rest, height of the mu peak above the 1/f background in dB, averaged over the three sites.

- Without cleaning, r = 0.35 (N = 87). A few short artefacts were enough to create fake peaks in the averaged spectrum.
- With cleaning rules fixed before looking at r, r = 0.53 [0.36, 0.68] (N = 87), the same as Blankertz et al. (2010).
- The first version of the cleaning rules excluded 11 people. Checking them showed the cause was 50 Hz line noise and single noisy electrodes, which do not touch the analysed signal. The rules were changed for this data-quality reason and nobody had to be excluded (notebooks 04 and 05). All versions are reported.
- Over 72 combinations of reasonable analysis choices, r stays between 0.48 and 0.54.
- Adding the beta peak gives almost nothing (explained variance 28.3% to 28.7%).

![SMR predictor](figures/fig3_smr_v3.png)
![Specification curve](figures/fig4_specification_curve.png)

## Stage 2: connectivity vs SNR

|ImCoh| in 9-14 Hz between FC and CP electrodes of the same hemisphere, and between the two hemispheres, after CSD. Two periods: eyes-open rest, and the fixation period of each trial (2 to 1 s before the arrow, before the beep). Partial correlation with performance, controlling for SNR measured on the same electrodes. Main sample N = 80 (the 7 people flagged in the dataset paper are left out).

- Fixation, within hemisphere: partial rho = 0.29, p = 0.010. Bayes factor 3.8 (default prior), 7.5 (one-sided), 19.7 (prior from the Vidaurre effect size).
- Rest, within hemisphere: partial rho = 0.21, p = 0.06, BF between 0.8 and 4.2 depending on the prior. Not enough evidence either way.
- Across hemispheres: no effect after controlling for SNR; for fixation the data favour no effect.
- Controlling SNR and the number of epochs non-linearly gives 0.34 for fixation.
- |ImCoh| is biased above zero. In the first version (notebook 08), subtracting a per-person bias floor estimated from surrogate data changed the partial correlations by less than 0.02.
- In simulations where connectivity depends only on SNR, the correlation with performance stays below the observed one for fixation (p = 0.014 linear, 0.026 monotone).

The first version (notebooks 07 and 08) had three problems, found after reading the papers more carefully: it included the 7 flagged people, the pre-cue window contained the beep, and SNR was measured at C3/C4 instead of at the electrodes used for connectivity. Notebook 09 fixes this. Notebooks 07 and 08 are kept so the change can be seen.

![Stage 2](figures/stage2_corrected_summary.png)

## Stage 3: markers and decoders

The plan was written and committed before running anything ([docs/stage3_plan.md](docs/stage3_plan.md), English translation in [docs/stage3_plan_en.md](docs/stage3_plan_en.md)). The timestamps of the commits show what was decided before which result.

Before training new decoders, I replayed the saved online decoder of each person and compared it with the recorded online scores. This only worked after two fixes that are not in the dataset description: for group B the saved CSP filters use a different channel order (second amplifier first), and the online score is the LDA hyperplane distance (|d_right| - |d_left|) / (|d_left| + |d_right|) summed over the feedback period. After that the replayed and recorded accuracies agree closely (80 people, rho = 0.99, median difference per run 0). Notebook 11 also checks the channel labels and that retraining on R1-R2 gives back the saved decoder (68 of 80 exactly).

Four decoders, trained on R1-R2 (80 trials) and tested on R3-R6 (160 trials), 8-30 Hz:

1. Laplacian: log variance of small-Laplacian C3 and C4, LDA. Mean accuracy 64.9%.
2. CSP: 3 pairs of filters, LDA. 68.5%.
3. Riemann: tangent space of the covariance, elastic-net logistic regression. 70.0%.
4. FUCONE: covariance, instantaneous coherence and ImCoh stacked, following the authors' code. 69.3%.

Test: logit(accuracy) ~ marker x decoder rank, random intercept per person. H1 predicted that SMR gets weaker from decoder 1 to 4, H2 that fixation ImCoh gets stronger.

- SMR predicts all four about equally: r = 0.58, 0.50, 0.54, 0.52. H1: b3 = 0.010 [-0.021, 0.041], Holm p = 0.53.
- Fixation ImCoh: partial r = 0.11 for the Laplacian, 0.29, 0.27, 0.24 for the other three. There is no trend across the four (H2: b3 = 0.026 [-0.011, 0.063], Holm p = 0.34). The difference is only between the Laplacian and the rest (uncorrected p = 0.02).
- With each person's online band (Laplacian, CSP and Riemann only) the result is the same. With 10-fold cross-validation over all runs the ImCoh trend reaches p = 0.04 (Holm), so the ImCoh part is not fully stable.
- With the authors' setting (max_iter = 100) the elastic net did not converge on this data. The main analysis uses max_iter = 10000; this was decided after seeing accuracies but before looking at any marker.
- A decoder using only ImCoh is close to chance (54.3%). ImCoh measured over many trials works as a marker of the person, but the single-trial estimate is too noisy to classify left vs right.

Exploratory, decided after seeing the data (notebook 15): the online score goes up from R3 to R6 while the offline decoders went down. With time window, band and scoring matched, all three decoders go up slightly and the feedback decoder is only a little steeper (+0.58 points per run more), not significant (Wilcoxon p = 0.26, steeper in 36 of 67 people).

![Stage 3](figures/stage3_marker_by_decoder.png)

## What this does not show

- It is one session of one dataset. The fixation ImCoh effect needs an independent sample.
- Everything is offline. It says what information decoders can use, not how people would learn with different feedback.
- People learned with CSP feedback, which may favour the CSP decoder.
- 27 electrodes, and "local to global" is a rough ranking, not a measured quantity.
- The CSP, Riemann and FUCONE accuracies correlate 0.91-0.96, so they rank people almost the same way. This leaves little room for a marker x decoder interaction to show up.

## Repository

```
notebooks/   01-15, run in order
src/         common.py (paths, data loading), plotstyle.py, stage2.py, stage3.py, stage3_stats.py,
             make_pipeline_figure.py
results/     csv output of every notebook
figures/     all figures
docs/        stage 3 plan (Chinese original and English translation)
```

Notebooks:

- 01 first look at one person
- 02 SMR predictor without cleaning
- 03 cleaning rules v2
- 04 quality check of excluded people and large changes
- 05 cleaning rules v3, final stage 1 result
- 06 72-version robustness, mu vs beta
- 07 connectivity vs SNR, first version
- 08 Bayes factors, surrogate data, SNR-only simulations
- 09 stage 2 corrected (main stage 2 result)
- 10 replay of the online decoder
- 11 channel label check, retraining the online decoder
- 12 accuracy of the four decoders
- 13 main stage 3 tests
- 14 stage 3 robustness
- 15 matched trends of feedback vs non-feedback decoders (exploratory)

## How to run

1. Download the dataset from Zenodo (about 28 GB): <https://zenodo.org/records/8089820>. Unzip it into `data/` so that `data/BCI Database/Signals/...` exists.
2. Create the environment (Python 3.11):
   ```bash
   conda create -n bci python=3.11 -y
   conda activate bci
   pip install -r requirements.txt
   ```
3. Start Jupyter from the `notebooks/` folder and run the notebooks in order. Each notebook reads the csv files written by the earlier ones, so a single notebook can also be rerun on its own if `results/` is there.

Most notebooks take a few minutes. 07, 08, 09 and 11 take 10-15 minutes each. 12 takes 30-60 minutes and 14 about an hour; both save after each person and continue where they stopped. Notebook 12 caches connectivity matrices in `results/fc_cache/` (about 200 MB, not in git).

`python src/make_pipeline_figure.py` redraws the pipeline figure.

## References

- Blankertz, B. et al. (2010). Neurophysiological predictor of SMR-based BCI performance. NeuroImage, 51(4), 1303-1309.
- Corsi, M.-C. et al. (2022). Functional connectivity ensemble method to enhance BCI performance (FUCONE). IEEE Transactions on Biomedical Engineering, 69(9), 2826-2838.
- Dreyer, P., Roc, A., Pillette, L., Rimbert, S. & Lotte, F. (2023). A large EEG database with users' profile information for motor imagery brain-computer interface research. Scientific Data, 10, 580.
- Kapralov, N. et al. (2024). Sensorimotor brain-computer interface performance depends on signal-to-noise ratio but not connectivity of the mu rhythm in a multiverse analysis of longitudinal data. Journal of Neural Engineering, 21, 056027.
- Ly, A., Verhagen, J. & Wagenmakers, E.-J. (2016). Harold Jeffreys's default Bayes factor hypothesis tests. Journal of Mathematical Psychology, 72, 19-32.
- Vidaurre, C. et al. (2020). Sensorimotor functional connectivity: a neurophysiological factor related to BCI performance. Frontiers in Neuroscience, 14, 575081.

Xinhui Feng, M2 IASD, Université Paris Dauphine - PSL
