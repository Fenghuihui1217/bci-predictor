# Stage 3 analysis plan: markers and decoders

This is an English translation of `stage3_plan.md`, which I wrote in Chinese. The Chinese file is the one with the timestamps: each part was committed before the analysis it describes was run (see `git log -- docs/stage3_plan.md`). Nothing was changed in the translation except the language. Notebook numbers are as they were at the time of writing; the addenda explain when they shifted.

Fixed on 2026-11-28, before running any stage 3 analysis.

## Background and question

Stage 3 asks: does the brain feature that decides whether someone can use a BCI well depend on whether the decoder reads the signal locally or globally?

- Stage 1: the resting SMR predictor replicated Blankertz 2010 on 87 people, r = 0.53, stable over 72 analysis versions.
- Stage 2 (main sample N = 80): within-hemisphere ImCoh during fixation still predicts performance after controlling for SNR of the matching electrodes, partial correlation 0.29 (p = 0.010, one-sided BF about 7.5). Evidence for rest is not enough; across-hemisphere during fixation supports no effect.
- Vidaurre 2020 (CSP feedback) found that connectivity predicts beyond SNR; Kapralov 2024 (C3/C4 Laplacian feedback) did not. Kapralov gives the way the feedback signal was computed as one possible reason for the difference. This dataset used CSP, and the result is close to Vidaurre.
- FUCONE (Corsi et al. 2022) reports that connectivity features reliably improve accuracy for the "least responsive" participants, but these participants were picked by the accuracy of another classifier, so regression to the mean is a risk.
- MANET (Corsi, ANR, 2026-2028) sees poor BCI use as the joint result of the person and the machine.

This stage is an offline analysis. It answers whether the information can be used by different decoders, not how people would learn under a different online feedback.

## Hypotheses and predictions

The four decoders are numbered 1-4 from local to global.

- H1: the relation between the SMR predictor and accuracy gets weaker from decoder 1 to 4.
- H2: the relation between within-hemisphere fixation ImCoh and accuracy gets stronger from decoder 1 to 4.

Low performers are defined in advance by resting markers, independent of the accuracy of any decoder. Both trends holding, neither holding, or only one holding are all reported as they are, without forcing them into one story.

## Data and sample

Dreyer et al. (2023), 87 people, 27 channels, 512 Hz, left earlobe reference. Main sample N = 80 (without A4, A9, A17, A29, A41, B78, B79), N = 87 as a check. Each person has R1-R2 calibration (sham feedback) and R3-R6 online (real feedback), 40 trials per run. A59 is missing R5 and R6.

Trial: 0 s cross (786), 2 s beep (33282), 3 s arrow (769/770, lasts 1.25 s), 4.25 s feedback starts (781), 8 s end (800).

## Four decoders

1. Laplacian C3/C4: log power of small-Laplacian C3 and C4, 2 features, LDA.
2. CSP: 27 channels, 3 pairs of spatial filters, 6 log-variance features, LDA.
3. Riemannian covariance: tangent-space projection of the 27-channel covariance matrix, elastic net.
4. FUCONE: covariance + instantaneous coherence + ImCoh, each classified in tangent space, then stacked; elastic-net ensemble.

- Time window: 0.5-4.5 s after the arrow, same as the original OpenViBE training window.
- Band: 8-30 Hz for everyone in the main analysis; each person's online band goes into the robustness analysis.
- Decoder 4 uses the public code and hyperparameters of the FUCONE authors (alpha = 1, rho = 0.15); the code version is recorded.
- Replication check: first recompute R3-R6 accuracy with the saved online band, CSP and classifier, and compare with the recorded scores. Only go on if Spearman rho of the per-person mean >= 0.95 and the median per-run difference <= 2.5 percentage points.

## Training, testing and accuracy

Train on R1-R2 (80 trials), test on R3-R6 (160 trials). One decision per trial from the whole 4 s window. Accuracy is transformed as logit((k + 0.5)/(n + 1)). Robustness: all 6 runs together, stratified 10-fold cross-validation.

## Markers

- SMR predictor: smr_v3 (results/smr_predictor_v3.csv).
- Within-hemisphere connectivity during fixation: fix_imcoh_within (results/stage2_corrected.csv); the model also includes the SNR of the matching electrodes.
- Continuous values go into the statistics; three groups are only used for plots.

## Statistical tests

Two main tests, Holm correction:

logit(acc_ij) = b0 + b1*M_i + b2*d_j + b3*M_i*d_j + u_i + e_ij

M is the standardised marker, d the centred decoder number (-1.5, -0.5, 0.5, 1.5), u a random intercept per person. H1 predicts b3 < 0, H2 predicts b3 > 0 (the H2 model also has SNR and SNR x d). Report b3, 95% CI and two-sided p.

Descriptive: 8 Spearman correlations with bootstrap CI; mean accuracy of each decoder.

Secondary (uncorrected): likelihood-ratio test with decoder as a category (3 df); Steiger test for the correlations of neighbouring decoders.

Robustness: N = 87; each person's online band; cross-validation over all runs.

## Known pitfalls and what we do about them

- Ceiling effect: logit transform; report how many people are close to 100%.
- Uneven overfitting: training and test split by run; regularisation in every decoder.
- Assumed order: add an overall test that does not assume an order.
- Regression to the mean: define low performers by resting markers.
- Advantage of the online decoder: participants learned under CSP feedback, so decoder 2 needs extra care.
- Shared electrodes: the SMR predictor and decoder 1 both use C3/C4; mention this in the discussion.

## Limitations

Offline analysis; the fixation effect itself needs independent replication; 27 electrodes; "how global" is a qualitative ranking; one dataset, paradigm and experiment.

## Steps

1. notebook 10: replay the online decoder.
2. notebook 11: accuracy of the four decoders -> results/stage3_decoder_accuracy.csv.
3. notebook 12: main tests and the other analyses -> results/stage3_tests.csv, figures/stage3_marker_by_decoder.png.
4. Commit this file to the repository; the timestamp shows the plan came before the results.
5. Do not change this plan after the results; any analysis added later is reported separately as exploratory.

## Addendum (2026-11-28, before running the stage 3 decoders)

- Replaying in notebook 10 turned up two details that are not in the data description: the saved CSP of group B was trained with the second amplifier's channels first and has to be put back in GDF order; the online score uses the LDA hyperplane distance (|d_right| - |d_left|) / (|d_left| + |d_right|). After fixing both, rho = 0.99 and the median per-run difference is 0, so the check passes.
- New notebook 11 (checks): a contralateral check of the channel labels, and whether retraining on R1-R2 gives back the saved CSP and LDA (CSP with trace-normalised covariances, LDA with the covariance of all training vectors). The planned notebooks 11 and 12 become 12 and 13.
- Result of notebook 11: the label check passes (median lateralisation A / B 0.108 / 0.106, all 21 people in group B positive). Retraining on R1-R2 gives back the saved decoder exactly for 68/80 people; A2, A7, A43 differ only by numerical precision; the online decoders of A9 and A23 were trained on R1 only; A17 and A41 have the electrode order problem named in the dataset paper; A11, A16, A27, A50, A54 for unknown reasons.
- New robustness analysis (fixed before running the decoders): redo the main tests without A9, A23, A11, A16, A27, A50, A54 (the 7 people whose online decoder does not match retraining on the public data).
- Decoder details: decoder 3 is the covariance branch of FUCONE (Ledoit-Wolf covariance -> nearestPD -> Riemannian tangent space -> elastic-net logistic regression, l1_ratio = 0.15, C = 1, saga); decoder 4 follows the authors' code (github.com/mccorsi/fucone, Scripts/fc_pipeline.py and AllDataset_2class-rl.py), three branches stacked, 5 folds, predict_proba. Band 8-30 Hz for all (the authors used 8-35 Hz). saga convergence warnings are the same as in the authors' code; no extra tuning, the number of warnings is recorded.

## Addendum (2026-11-29, after seeing the accuracies of the four decoders, before looking at any marker vs accuracy relation)

After the first run of notebook 12: with the authors' setting (saga, max_iter = 100), FUCONE gives a convergence warning in every fit, and Riemann in 22% of fits. Decided:

- Convergence fix: the elastic-net logistic regression of Riemann and FUCONE uses max_iter = 10000, everything else unchanged, and both are retrained. Whether accuracy goes up or down, the main analysis uses the converged version; results with the authors' setting (max_iter = 100) go into the report for comparison. Any remaining warnings are recorded.
- Extra decoder (exploratory): a decoder that uses only ImCoh, i.e. the ImCoh branch of FUCONE on its own (ImCoh -> nearestPD -> tangent space -> elastic net, max_iter = 10000). Purpose: separate "can connectivity information be used by a decoder" from the covariance information. It was added after seeing the accuracies of the four decoders, so it is only exploratory and is not part of the H1/H2 main tests or trend tests.

## Addendum (2026-11-29, after the main tests in notebook 13, before running the robustness analysis in notebook 14)

- Result of notebook 13: neither main test is significant (Holm p = 0.53 and 0.34). In the secondary analyses, the categorical interaction for ImCoh (p = 0.027) and Laplacian vs CSP (p = 0.020) are significant, uncorrected.
- Each person's online band: 46 of 80 people have an online band narrower than 4 Hz, the narrowest 0.5 Hz, below the frequency resolution of FUCONE's instantaneous coherence (4 Hz) and ImCoh (1 Hz) estimates. So this robustness analysis uses decoders 1-3 only, with d = -1, 0, 1 for the trend test; FUCONE is left out. This is a technical limit, not a choice made after seeing results.
- Cross-validation over all runs: all four decoders, all 6 runs together (240 trials), stratified 10 folds, random_state = 0; connectivity matrices from the 8-30 Hz cache.
- Both redo the main tests, the 8 correlations and the secondary analyses of notebook 13, reported next to the main analysis. No other analyses are added; the 2 x 2 split "coverage x filtering" only goes into future directions.
- Observation: of the 5 unexplained people in notebook 11, A16, A27, A50 and A54 all have a saved band of 0.5 Hz width (the 4 narrowest of all), which suggests their online decoder may have been trained with a band different from the saved file.

## Addendum: trends of the feedback vs non-feedback decoders (2026-11-29, exploratory, fixed before running notebook 15)

Where it came from: while going through all results, I saw that the online score goes up from R3 to R6 on average (+0.8/run), while offline decoders trained on the same R1-R2 go down on average (Riemann -1.2/run). The two differ in time window, band and scoring, so they cannot be compared directly. This lead came from looking at the data, so the whole analysis is exploratory.

Question: with the same time window, band, scoring and training data, does the decoder that gave feedback to the participant have a different R3-R6 accuracy trend from decoders that did not?

Conditions (identical for the three decoders):
- Band: each person's online band; 5th-order causal Butterworth applied to the whole run (as in the online system).
- Training: R1-R2, trials 0.5-4.5 s after the arrow, cut into 1 s windows every 1/16 s (as in OpenViBE training).
- Testing: for each R3-R6 trial, all 1 s windows ending inside the feedback period (781 to 800), one output in [-1, 1] per window, summed, sign gives the decision (as in online scoring).

Decoders:
- Feedback decoder: the saved online CSP + LDA (the one that drove the feedback), output (|d_right| - |d_left|) / (|d_left| + |d_right|).
- Laplacian (no feedback): small Laplacian C3, C4, log(1 + mean square), OpenViBE-style LDA, same output.
- Riemann (no feedback): Ledoit-Wolf covariance per window -> tangent space -> logistic regression (L2, lbfgs), output P(right) - P(left). There are many windows, so no elastic-net saga.
- FUCONE does not work with narrow bands, so it is left out.

Sample: people in the main sample with an online decoder and all 6 runs, without those whose online decoder does not match retraining (A11, A16, A23, A27, A50, A54); A59 is missing R5 and R6 and is left out.

Main measure: per person and decoder, the linear slope of accuracy over R3-R6 (percentage points per run). Main comparison: slope(feedback) - [slope(Laplacian) + slope(Riemann)] / 2, two-sided Wilcoxon signed-rank test. Also the share of people with a positive difference with a binomial test (baseline 50%), and effect size dz.

Decision: if the main comparison has p < 0.05 and a positive difference, write "the feedback decoder still has the better trend under matched conditions"; otherwise write "the difference does not hold under matched conditions". Either way it goes into the report, as an exploratory result that does not change the main conclusion of stage 3.

Secondary (descriptive, no tests): each non-feedback decoder against the feedback decoder; Spearman correlation of the difference with resting SMR; mean difference in SMR tertiles.
Check: per-run accuracy of the feedback decoder should equal the replay in notebook 10.
