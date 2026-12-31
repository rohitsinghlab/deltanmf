# DeltaNMF: A Two-Stage Neural NMF for Differential Gene Program Discovery

## Overview

DeltaNMF uses neural nonnegative matrix factorization (NMF) to identify gene programs in single-cell RNA-seq data.

- **One-stage or two-stage fitting.** Learn baseline programs from controls alone, or keep those programs fixed and learn additional case-specific programs.
- **Interpretable outputs.** Gene weights (`W`) describe each program. The usage matrix (`H`) shows how strongly each cell uses each program.
- **GPU acceleration.** PyTorch uses CUDA when available and runs on CPU otherwise.
- **Optional regularization.** Guide the fit with gene similarities from scGPT or TranscriptFormer.

## Installation

```bash
git clone https://github.com/rohitsinghlab/deltanmf.git
cd deltanmf
python -m pip install -r requirements.txt
```

## Input

Run either example from the repository root. Both use the [bundled dataset](resources/test_data.h5ad) (1,000 control and 1,000 case cells) and write results to `resources/out/`. No model downloads are required.

The examples read `adata.X` from an `.h5ad` file. Set `layer` to use a named layer instead. The [loader](deltanmf/io.py) splits cells by condition and transposes the data for DeltaNMF.

If you call the [Python API](deltanmf/api.py) directly, supply nonnegative **genes × cells** matrices and a `gene_names` array matching the row order.

## Quickstart: One-Stage (Control-Only)

```bash
python example_scripts/run_onestage.py
```

For your own data, edit [`run_onestage.py`](example_scripts/run_onestage.py).

1. Set `h5ad_path` and the output folder `out`.
2. Set `condition_key` to the group column in `adata.obs` and `ntc_key` to the control label.
3. Set `K` to the number of control programs to learn (default 30).

Open `W.csv` for gene weights and `H.csv` for program usage in control cells.

## Quickstart: Two-Stage (Case-Control)

```bash
python example_scripts/run_twostage.py
```

For your own data, edit [`run_twostage.py`](example_scripts/run_twostage.py).

1. Set `h5ad_path` and the output folder `out`.
2. Set `condition_key` to the group column in `adata.obs` and `ntc_key` to the control label. Leave `case_key=None` for all other cells or specify one case label.
3. Set `K_stage1` for shared programs (default 30) and `K_stage2` for additional case-specific programs (default 60).

Open `W_combined.csv` for gene weights and `H_stage1.csv` for usage in control cells. `H_stage2.csv` shows how case cells use both shared and case-specific programs.

<details>
<summary>Optional settings for large datasets (minibatches, sparse GPU, hybrid memory)</summary>

Both Python APIs default to minibatches of 40,960 control cells. The one-stage example uses full-batch fitting. Pass the two-stage options to `run_twostage_deltanmf`.

| Goal | Setting |
| --- | --- |
| Enable minibatches in the one-stage example | Set `USE_MINIBATCH_NTC = True` and adjust `MINIBATCH_SIZE_NTC`. |
| Adjust control fitting in the two-stage example | Pass `stage1_minibatch_size_ntc` or set `stage1_use_minibatch_ntc=False` for full-batch fitting. |
| Store a sparse case matrix on the GPU | Pass `stage2_use_sparse_gpu=True`. Requires CUDA and Triton. |
| Fit a case matrix that may exceed GPU memory | Pass `stage2_use_hybrid_memory=True` to adjust batch size or stream batches from CPU memory. |

Stage 2 uses dense storage by default. Enable at most one of the two stage-2 memory options per fit.

</details>

## Foundation Model Resources

Both examples default to `USE_FM = False`. To enable regularization, follow the [resource setup guide](resources/README.md), choose `FM_MODEL = "scgpt"` or `"transcriptformer"`, and set `USE_FM = True` in the example.

## Citation

Please cite DeltaNMF if you use it in your research.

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

DeltaNMF is distributed under the [MIT License](LICENSE).

## Contact

For questions and issues, please open a [GitHub issue](https://github.com/rohitsinghlab/deltanmf/issues) or contact the maintainers.
