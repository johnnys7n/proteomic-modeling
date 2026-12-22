# Methods

## Quality control

Inspect missingness by protein and sample. Review extreme values against assay records and plate controls. The exploratory screen flags both tails beyond 1.5 interquartile ranges from the quartiles. The historical upper-tail filter flagged 96 of 155 rows. The revised workflow retains flagged values pending documented evidence of assay failure.

Before modeling, tabulate ages and independent mice by study, disease model, treatment, sex and plate. If age is confounded with study or plate, restrict claims to the observed design. When feasible, repeat validation holding out whole studies or batches, keeping mice disjoint across splits. This sensitivity analysis requires the original metadata.

## Exploratory analyses

Pearson correlations use observed pairs from independent mice. Report sample counts, nominal 95% confidence intervals and Benjamini–Hochberg adjusted p-values across tested proteins per panel. Inspect scatterplots and influential observations before interpretation. The historical unequal-variance t-test was Welch's t-test. Cluster comparisons remain exploratory.

For descriptive PCA and K-means, median imputation and standardization use only the protein matrix. Inspect PCA loadings, explained variance, silhouette and adjusted Rand agreement after ten seeded 80% subsamples. These checks hold preprocessing fixed. Use optional UMAP for visualization only. Plot coordinates retain sample IDs.

## Prediction

Use [nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) grouped by mouse. Try five folds down to two, requiring both classes in each classification split and observed values for each training protein. Stop if assignment fails. Stratification is approximate. All candidate pipelines learn column medians and scaling inside the training split. Compare linear, nearest-neighbor, support vector and forest models with optional boosting. Select by inner mean absolute error or balanced accuracy. Compare against a training median or majority class.

Pool outer predictions by sample. The positive class is the older cohort. Confusion matrix rows represent observed classes in ascending order. Average precision summarizes the precision–recall curve. Bootstrap whole mice 500 times for a percentile interval on the primary metric, conditional on the fitted predictions. This excludes uncertainty from retraining. Repeatedly sampled mice contribute more rows to the point estimate.

Report the mean score decrease over five permutations per protein in each outer fold. Positive regression importance means an increase in absolute error in months. Inspect variation across folds and correlations among proteins. Importance describes the fitted predictor and provides no evidence of causation.
