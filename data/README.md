# Restricted data

The original measurements require authorization and are excluded from this repository. Use approved storage for raw and processed files, exports, predictions and fitted models. Never commit study outputs, including notebook displays. Git ignore rules alone cannot protect private information.

Prepare a table following the [data dictionary](../docs/data_dictionary.md). Verify that sample and mouse IDs have been linked correctly across experiments. The historical ID field may represent a specimen. Do not assume it identifies an independent mouse. Rename treatment to age_months only after verifying the field represents age in months for that dataset.

Keep raw files unchanged. Record the source version, transformations, exclusion reasons and assay protocol with each processed table. Run synthetic checks without downloading any data.
