# Research data

Existing corpus snapshots: 民法總則 (General Principles of the Civil Code) and 土地法與都市計畫法 (Land Act and Urban Planning Act).

- raw/: original text snapshots as tracked by this repository.
- data_processed/: {name}.pkl contains passages and {name}_embeddings.pkl contains corresponding vectors.

These files are unchanged from the historical research snapshot. The exact date of the legal texts, preprocessing and embedding revision have not been verified from the artifacts. They are not necessarily current legislation or the complete evaluation dataset.

Load pickle only from trusted sources: deserialization may execute arbitrary code. The source-code MIT license does not establish data redistribution rights. Verify provenance and terms before reusing or redistributing data.
