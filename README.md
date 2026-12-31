# DeltaNMF: A Two-Stage Neural NMF for Differential Gene Program Discovery
A lightweight Python implementation of (1) single-stage neural NMF and (2) a two-stage case-control NMF that separates baseline (control) programs from case-specific programs, with optional foundation model–informed gene-similarity regularization.

---

## Overview
DeltaNMF is a neural-network reformulation of non-negative matrix factorization (NMF) designed for single-cell transcriptomics. It supports:

- **One-stage (control-only) factorization** to learn a baseline program dictionary
- **Two-stage (case-control) factorization** that learns baseline programs on controls, then learns additional case-specific programs on case cells while keeping baseline programs active
- **Optional gene-similarity regularization** via a precomputed gene–gene similarity matrix derived from transformer gene embeddings (e.g., scGPT or TranscriptFormer)

## Key Features
- **GPU acceleration:** consensus initialization + PyTorch optimization (when CUDA is available)
- **Interpretable gene programs:** returns `W` (genes × programs) and `H` (programs × cells)
- **Foundation-model regularization:** add a Laplacian penalty using precomputed gene–gene similarity (`S_E`) from scGPT or TranscriptFormer embeddings
- **Two-stage case-control modeling:** explicitly separates *shifted usage of shared programs* from *emergence of novel case-specific programs*


## Input
DeltaNMF expects expression matrices in **genes × cells** orientation:

- `X_control` / `X_ntc`: shape `(n_genes, n_control_cells)`
- `X_case` / `X_spec`: shape `(n_genes, n_case_cells)` (two-stage only)
- `gene_names`: list/array of length `n_genes` matching the rows of `X_*`

If you start from an `.h5ad`, `deltanmf/io.py::h5ad_to_npy(...)` will:
- split cells by `adata.obs[condition_key]`
- extract `adata.X` or `adata.layers[layer]`
- convert to dense (if sparse)
- transpose to **genes × cells**

---
## Quickstart: One-Stage (Control-Only)
Edit `example_scripts/run_onestage.py` and set:
- `h5ad_path`
- `out`
- `ntc_key`, `condition_key`
- resource choice (`scgpt` vs `transcriptformer`)
- `K`

Then run:
```bash
python example_scripts/run_onestage.py
```

The example runs full-batch without foundation-model regularization (`USE_FM = False`). The Python API uses minibatches by default. Pass `use_minibatch_ntc=False` for full-batch fitting or adjust `minibatch_size_ntc` (default 40,960).

## Quickstart: Two-Stage (Case-Control)

Edit [`example_scripts/run_twostage.py`](example_scripts/run_twostage.py).

1. Set `h5ad_path` to your input file and `out` to your results folder.
2. Set `condition_key` to the column in `adata.obs` that labels each cell and `ntc_key` to the control label. Leave `case_key=None` to include all other cells, or specify one case label.
3. Choose how many shared programs (`K_stage1`) and case-specific programs (`K_stage2`) to learn.
4. The example uses [scGPT similarity files](#resources-scgpt-and-transcriptformer-gene-similarity) by default. Set `USE_FM = False` to run without them.

Run from the repository root.

```bash
python example_scripts/run_twostage.py
```

Look in `out` for gene weights (`W_combined.csv`) and program usage in control and case cells (`H_stage1.csv` and `H_stage2.csv`).

<details>
<summary>Optional settings for large datasets (minibatches, sparse GPU, hybrid memory)</summary>

Pass these options to `run_twostage_deltanmf`.

- **Stage 1** uses minibatches of 40,960 cells by default. Adjust `stage1_minibatch_size_ntc` or set `stage1_use_minibatch_ntc=False` for full-batch fitting.
- **Stage 2** stores the full case matrix by default. To reduce GPU memory use, choose one option below.

| When | Setting |
| --- | --- |
| The matrix has many zeros and you have CUDA and Triton | `stage2_use_sparse_gpu=True` stores nonzero entries on the GPU. |
| The matrix may exceed GPU memory | `stage2_use_hybrid_memory=True` adjusts batch size or streams batches from CPU memory. |

</details>

## Resources: scGPT and TranscriptFormer Gene Similarity

DeltaNMF’s optional regularization uses a gene–gene similarity matrix `S_E`, aligned to your dataset’s genes via a companion gene-order JSON.

The runner scripts expect:
- `resources/<model>/S_E_relu.npy`
- `resources/<model>/genes_order.json`

### Generate scGPT and TranscriptFormer resources
You can generate scGPT or TranscriptFormer-derived files by running:
- `resources/transcriptformer/create_transformer_similarity_matrix_transcriptformer.py`
- `resources/scgpt/create_transformer_similarity_matrix_scgpt.py`

After generation, place outputs at:

- `resources/{}/S_E_relu.npy`
- `resources/{}/genes_order.json`


## Notes

- **Gene alignment matters:** `S_E` must correspond to the same gene naming convention as `gene_names` (the code aligns and filters genes; mismatches reduce coverage). Use ENSEMBL IDs
- **Memory:** `S_E` is dense and can be large. Use `float32` and store on disk; load only when needed.


## Citation

If you use this code, please cite:

Karpurapu, A., Gersbach, C. A., & Singh, R. (2026). **DeltaNMF: A Two-Stage Neural NMF for Differential Gene Program Discovery**. *bioRxiv*. https://doi.org/10.64898/2026.01.22.701049

```bibtex
@article{karpurapu2026deltanmf,
  title = {DeltaNMF: A Two-Stage Neural NMF for Differential Gene Program Discovery},
  author = {Karpurapu, Anish and Gersbach, Charles A. and Singh, Rohit},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.64898/2026.01.22.701049},
  url = {https://www.biorxiv.org/content/10.64898/2026.01.22.701049v1}
}
```

## License

CC BY NC SA 4.0

This work is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License. To view a copy of this license, visit http://creativecommons.org/licenses/by-nc-sa/4.0/ or send a letter to Creative Commons, PO Box 1866, Mountain View, CA 94042, USA.


## Contact
For questions and issues, please open a GitHub issue or contact the maintainers.

