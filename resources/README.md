# Foundation Model Resources

The [DeltaNMF quickstarts](../README.md#quickstart-one-stage-control-only) run without these files. To add gene-similarity regularization, choose one model below. Run the commands from the repository root and replace the example paths with your own.

Each converter writes two files in its own directory, `resources/scgpt/` or `resources/transcriptformer/`.

- `S_E_relu.npy` contains the dense gene-by-gene similarity matrix.
- `genes_order.json` lists the gene IDs in matrix order.

If you already have both files, skip to [using the resources](#use-the-resources). Generating a dense matrix can require tens of gigabytes of RAM and disk space.

## scGPT

Install [scGPT](https://github.com/bowang-lab/scGPT#installation) in the environment you use for conversion. Download a [pretrained checkpoint](https://github.com/bowang-lab/scGPT#pretrained-scgpt-model-zoo) containing `vocab.json`, `args.json` and `best_model.pt`.

Supply a CSV with columns `feature_name` (gene symbol) and `feature_id` (Ensembl gene ID). The converter keeps genes with a matching ID.

```bash
python resources/scgpt/create_transformer_similarity_matrix_scgpt.py \
    --model-dir /path/to/scGPT_human \
    --gene-info /path/to/scGPT_gene_info.csv
```

## TranscriptFormer

Use a [TranscriptFormer gene embedding file](https://github.com/czi-ai/transcriptformer#available-protein-embeddings) for your species. For human data, use `homo_sapiens_gene.h5`.

```bash
python resources/transcriptformer/create_transformer_similarity_matrix_transcriptformer.py \
    --embeddings /path/to/homo_sapiens_gene.h5
```

## Use the resources

In either [example script](../example_scripts/), set `USE_FM = True` and choose `FM_MODEL = "scgpt"` or `FM_MODEL = "transcriptformer"`. Use the same gene identifiers in `adata.var_names` and `genes_order.json`. DeltaNMF keeps the genes present in both.

For direct Python calls, pass `use_fm=True` and set `S_E_PATH` and `S_E_GENES_PATH` to the matrix and JSON file, respectively. See the examples for regularization strengths.
