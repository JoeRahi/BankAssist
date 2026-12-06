# BankAssist Datasets

## BANKING77

- Source: [PolyAI BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data)
- License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
- Training records: 10,003
- Test records: 3,080
- Banking intents: 77

The original training and test CSV files are retained without modification. Only the training split is indexed for intent retrieval. The test split is reserved for offline evaluation.

Reference: Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders*, 2020.

## CFPB Regulatory References

- Publisher: Consumer Financial Protection Bureau (CFPB)
- Source: https://www.consumerfinance.gov/rules-policy/regulations/
- Indexed documents: 15
- Prepared passages: 496
- Chunk size: 200 tokens
- Chunk overlap: 40 tokens

The original HTML documents, extracted text, prepared chunks and source inventory are included for reproducibility. Document preparation metadata and integrity hashes are recorded in `manifests/reference_preparation.json`.

These documents support regulatory retrieval for selected US consumer banking disputes.

CFPB website policy: https://www.consumerfinance.gov/privacy/website-privacy-policy/

## CFPB Consumer Complaints

- Source: https://www.consumerfinance.gov/data-research/consumer-complaints/
- Selected year: 2025
- Processed records: 258,792

The processed dataset covers credit cards, checking or savings accounts, and money transfers or related money services.

Only selected structured fields are retained. Complaint narratives are excluded. This dataset is used exclusively for descriptive analytics and is not indexed or used as regulatory evidence for individual disputes.

## Vector Index

The local ChromaDB index is generated using:

`python -m scripts.build_index`

The index contains 10,003 BANKING77 training examples and 496 CFPB regulatory passages, represented using normalized 384-dimensional MiniLM embeddings.