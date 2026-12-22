# IEEE Abstract Draft (Pre-Experiment)

- **Proposed Title:** *Comparison of Bayesian Network and Multi-Layer Perceptron (PyTorch) for Diabetes Risk Prediction on Imbalanced Health Data: Analysis of Accuracy, Probability Calibration, and Interpretability* *(versi Bahasa Indonesia di proposal: Perbandingan Bayesian Network dan Multi-Layer Perceptron (PyTorch) untuk Prediksi Risiko Diabetes pada Data Kesehatan Tidak Seimbang: Analisis Akurasi, Kalibrasi Probabilitas, dan Interpretabilitas)*
- **Status:** Draf pra-eksperimen tanpa hasil empiris (tambahkan ringkasan angka hasil utama dan kesimpulan setelah eksperimen 5 seed selesai; batas panjang akhir paper IEEE adalah 150–250 kata).

---

## Abstract

Early population-level screening for diabetes risk using behavioral and demographic survey data offers a low-cost preventive alternative when laboratory measurements are unavailable, yet remains challenging under severe class imbalance and reliability requirements. While deep neural networks effectively capture non-linear feature interactions, their predictions are often opaque and overconfident; conversely, probabilistic graphical models provide explicit conditional independence structures and transparent uncertainty estimates. This study investigates a cross-paradigm comparison between a Bayesian Network (learned via Hill-Climb search with the Bayesian Information Criterion, bounded in-degree, and Bayesian/BDeu parameter estimation) and a PyTorch Multi-Layer Perceptron (MLP) enhanced with post-hoc Temperature Scaling, benchmarked against Naive Bayes and Logistic Regression baselines. Experiments are conducted on the Kaggle Diabetes Health Indicators Dataset derived from the 2015 CDC Behavioral Risk Factor Surveillance System (253,680 records, 21 features), formulated as binary screening combining prediabetes and diabetes (15.76% at-risk versus 84.24% non-diabetic) while retaining the full population prior and fitting all preprocessing strictly on training splits. Across five random seeds using locked 70%/15%/15% stratified splits, the evaluation examines discrimination (Macro-F1, PR-AUC, ROC-AUC, and positive-class Recall), probability calibration (Brier Score and Expected Calibration Error), structural interpretability via the learned Directed Acyclic Graph and target Markov Blanket, and false-negative error profiles.

## Index Terms

Bayesian networks, diabetes risk prediction, imbalanced classification, multi-layer perceptron, probability calibration.
