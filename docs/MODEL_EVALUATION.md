# Model evaluation notes

The training script uses a stratified hold-out split and a fixed random seed. The saved metrics include ROC-AUC, a class-wise precision/recall/F1 report and a 2×2 confusion matrix (rows = actual labels, columns = predicted labels; order 0 then 1).

Interpret metrics together:
- ROC-AUC measures ranking across thresholds; it does not select a business threshold.
- Precision answers how many predicted churners were actual churners.
- Recall answers how many actual churners were identified.
- The confusion matrix exposes false positives and false negatives.

The model is an educational baseline. Do not use its output to make consequential customer decisions without representative validation, calibration, fairness review, monitoring and human oversight.
