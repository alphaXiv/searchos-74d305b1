# Fixed public corpus

This reproduction uses the public WideSearch case `ws_en_018`. The ten cached
rows in `ws_en_018_public_sources.csv` are a lossless subset of two U.S.
government sources, captured on 2026-07-20:

- Congressional Budget Office, `Historical Budget Data`, January 2025 vintage:
  revenues, outlays, total deficit/surplus, and net-interest outlays. Values are
  in billions of dollars.
- U.S. Treasury Fiscal Data, `Debt to the Penny`: total public debt outstanding
  on the final reported business day of each fiscal year. Values are dollars.

The CBO and Treasury are U.S. government agencies. This cache contains factual
records and source URLs, not benchmark answers. The WideSearch gold file is used
only after generation by the released official scorer.
