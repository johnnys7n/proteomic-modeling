# Model provenance

The legacy rs_rf_reg_model_1.joblib file is retained for historical reference. Its serialized metadata mentions scikit-learn 1.2.2. It predates the corrected workflow and has no verified assay units. The application defaults to the new synthetic pipeline. Only load trusted joblib files in their training environment.

Store the fitted pipeline, metadata, input version, Git revision, evaluation directory and dependency lock together in approved private storage.
