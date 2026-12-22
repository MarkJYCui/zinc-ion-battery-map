# `samples/` Provenance & License Inventory

All literature files in this directory come from **verified peer-reviewed Gold Open Access (CC BY 4.0)** publications retrieved via OpenAlex and direct publisher open-access PDFs. Synthetic electrochemical cycler CSV traces are explicitly marked as synthetic benchmark fixtures.

## Verified Open-Access Literature Assets

| File | Paper | Authors | Venue / Year | DOI / OpenAlex | License |
|---|---|---|---|---|---|
| `sample_zib_paper.pdf` | *Sodium Citrate Electrolyte Additive to Improve Zinc Anode Behavior in Aqueous Zinc-Ion Batteries* | Xin Liu, Liang Yue, Weixu Dong, Yifan Qu, Xianzhong Sun, Lifeng Chen | *Batteries* 2024, 10(3), 97 | [`10.3390/batteries10030097`](https://doi.org/10.3390/batteries10030097) (`W4392662794`) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `test_extraction.json` | Grounded `ExtractionResult` extracted directly from `sample_zib_paper.pdf` (1.0 mM sodium citrate in 2 M ZnSO4; verbatim evidence verified against the PDF; RDKit descriptors & analogues computed deterministically) | Same as above | *Batteries* 2024, 10(3), 97 | [`10.3390/batteries10030097`](https://doi.org/10.3390/batteries10030097) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `test_abstracts.json` | Two verified OA abstracts: (1) Liu et al., *Batteries* 2024 (`10.3390/batteries10030097`, sodium citrate in 2 M ZnSO4); (2) Cao et al., *Molecules* 2024, 29(4), 874 (`10.3390/molecules29040874`, `W4391910403`, glycylglycine in 2 M ZnSO4) | Liu et al. (2024); Cao et al. (2024) | *Batteries* 2024; *Molecules* 2024 | [`10.3390/batteries10030097`](https://doi.org/10.3390/batteries10030097), [`10.3390/molecules29040874`](https://doi.org/10.3390/molecules29040874) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

### Attribution
- Liu, X.; Yue, L.; Dong, W.; Qu, Y.; Sun, X.; Chen, L. *Sodium Citrate Electrolyte Additive to Improve Zinc Anode Behavior in Aqueous Zinc-Ion Batteries*. **Batteries** 2024, 10(3), 97. https://doi.org/10.3390/batteries10030097 (CC BY 4.0; PDF retrieved unmodified from MDPI).
- Cao, B.; Xu, C.; Jiang, B.; Jin, B.; Zhang, J.; Ling, L.; Lu, Y.; Zou, T.; Zhang, T. *Electrolyte Optimization Strategy: Enabling Stable and Eco-Friendly Zinc Adaptive Interfacial Layer in Zinc Ion Batteries*. **Molecules** 2024, 29(4), 874. https://doi.org/10.3390/molecules29040874 (CC BY 4.0).

## Synthetic Electrochemical Cycler Benchmark Traces

| File | Description | Origin |
|---|---|---|
| `benchmark_zn_symmetric_cell.csv` | 6-hour synthetic galvanostatic Zn//Zn symmetric cell cycling trace (`1.0 mA/cm2`, `~35 mV` overpotential) used by the Phase 3 characterization demo | Synthetic benchmark fixture |
| `test_fail_cycler.csv` | 100-hour synthetic galvanostatic Zn//Zn cycling trace with an induced dendrite short-circuit failure for testing failure-aware active-window isolation | Synthetic benchmark fixture |
