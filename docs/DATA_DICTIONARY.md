# Dataset field guide

The public sample dataset uses **Exited** as its binary target: 1 means the customer exited and 0 means the customer remained.

The modelling script removes identifier-like fields (RowNumber, CustomerId and Surname) from the feature matrix. Other available fields are used as candidate predictors after categorical encoding. Check the source dataset's documentation before interpreting individual fields or reusing the data.

This project is an educational analysis of a public sample, not a source of current customer records.
