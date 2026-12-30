# Probability threshold selection

The default classification threshold is not automatically the best operational choice. Lower thresholds generally identify more potential churners (often increasing recall while also increasing false positives); higher thresholds generally reduce alerts but may miss more churners.

Use `notebooks.threshold_analysis.summarize_thresholds` to compare confusion counts, precision and recall across candidate thresholds on held-out data. Select a threshold only after defining the cost of false positives and false negatives with domain stakeholders. Do not tune on the final test set.

Threshold metrics are descriptive and do not establish that a retention action will work.
