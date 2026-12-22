# Input data dictionary

Each row represents one plasma sample. Save identifiers as text, including leading zeros. Use exact headers.

| Field | Meaning |
| --- | --- |
| sample_id | Unique nonempty specimen identifier |
| mouse_id | Stable animal identifier across samples, visits and studies |
| age_months | Finite nonnegative chronological age at sampling |
| protein_N | Numeric measurement in the verified assay units, with blanks for missing measurements |

Required proteins and their order are defined by the two age TOML files in the package. These reproduce historical feature sets. Verify the anonymized mapping separately for each panel. Never infer analyte identity from a column number. Keep detection flags, units, plate, assay platform, batch, sex, disease model, genotype, treatment and study as metadata. Extra fields are excluded from prediction.

Resolve technical replicates under the assay protocol before analysis. Check for infinite values, empty samples and proteins, duplicate column names and mismatched units. Record the handling of values below detection limits separately from failed measurements.
