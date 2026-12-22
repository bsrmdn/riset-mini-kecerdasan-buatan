# IEEE Abstract Draft (Post-Experiment)

- **Proposed Title:** *Comparison of Bayesian Network and Multi-Layer Perceptron (PyTorch) for Diabetes Risk Prediction on Imbalanced Health Data: Analysis of Accuracy, Probability Calibration, and Interpretability* *(versi Bahasa Indonesia di proposal: Perbandingan Bayesian Network dan Multi-Layer Perceptron (PyTorch) untuk Prediksi Risiko Diabetes pada Data Kesehatan Tidak Seimbang: Analisis Akurasi, Kalibrasi Probabilitas, dan Interpretabilitas)*
- **Status:** Diperbarui dengan hasil empiris 5 *random seed* (batas panjang wajib IEEE: 150–250 kata).

---

## Abstract

Early population-level screening for diabetes risk from survey data provides a low-cost preventive tool when laboratory tests are unavailable, yet remains difficult under class imbalance and calibration demands. This study compares a Bayesian Network (Hill-Climb search, Bayesian Information Criterion, maximum in-degree 3, BDeu estimation) and a PyTorch Multi-Layer Perceptron (MLP) with post-hoc Temperature Scaling against Naive Bayes and Logistic Regression baselines. Experiments use the 2015 CDC Behavioral Risk Factor Surveillance System dataset from Kaggle (253,680 records, 21 features), formulated as binary screening (15.76% prediabetes or diabetes) across five random seeds with locked 70%/15%/15% stratified splits and train-only preprocessing. The unweighted MLP with Temperature Scaling achieves the strongest discrimination (PR-AUC 0.4588 ± 0.0037, ROC-AUC 0.8263 ± 0.0019, Macro-F1 0.6884 ± 0.0021 at validation-tuned thresholds) and lowest calibration error (Brier 0.1058 ± 0.0004, ECE 0.0049 ± 0.0011), significantly outperforming Logistic Regression (PR-AUC 0.4322, ECE 0.0143; p < 0.002). The Bayesian Network substantially improves over Categorical Naive Bayes, reducing ECE 20.4-fold (0.1208 to 0.0059 ± 0.0011, p < 10⁻⁷) and reaching calibration statistically indistinguishable from the calibrated MLP (p = 0.296) using only an eight-feature Markov Blanket consistent across all seeds, while remaining fastest at inference. Conversely, class-weighted training (pos_weight = 5.35) induces severe prior-shift miscalibration (ECE 0.2331) that single-scalar Temperature Scaling fails to correct (ECE 0.2381). Across all paradigms, roughly 46% of at-risk cases are missed among respondents with milder symptoms, reflecting the partially observable nature of survey-only screening.

## Index Terms

Bayesian networks, diabetes risk prediction, imbalanced classification, multi-layer perceptron, probability calibration.
