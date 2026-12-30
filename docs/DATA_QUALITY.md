# Data Quality Checks

Reliable churn analysis begins with validating the input table before fitting a model. The checks below complement the reusable validation helpers in `notebooks/data_validation.py`.

## Required review

- Confirm the file can be read and contains at least one row and one column.
- Check that required feature and target columns exist; fail clearly when the target is absent.
- Inspect missing values by column and decide whether each should be imputed, excluded, or investigated. Do not silently replace unknown values with zero.
- Confirm the target contains the expected two classes and that both classes are represented in the training split.
- Check duplicate rows and duplicate customer identifiers where an identifier is available.
- Review numeric columns for impossible values, unexpected units, and extreme outliers.
- Inspect categorical levels for inconsistent spelling, whitespace, and unexpected new categories.

## Leakage and splitting

Remove identifiers that only name a customer and features that would only be known after churn occurs. Split data before fitting preprocessing steps; fit imputers, encoders, and scalers on training data only. Use stratification where appropriate and record the random seed.

## Reporting

Record the source, date, row and column counts, target distribution, missingness summary, and any exclusions. A validation failure should stop the pipeline with an actionable message rather than produce a misleading model score.