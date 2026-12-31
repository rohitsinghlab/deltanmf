from pathlib import Path
import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deltanmf.api import run_onestage_deltanmf
from deltanmf.io import h5ad_to_npy


def main():
    resources = Path(__file__).resolve().parents[1] / "resources"
    h5ad_path = resources / "test_data.h5ad"
    out = resources / "out"
    USE_FM = False
    FM_MODEL = "scgpt"  # or "transcriptformer"
    USE_MINIBATCH_NTC = False
    MINIBATCH_SIZE_NTC = 40960

    if not h5ad_path.is_file():
        raise FileNotFoundError(f"Missing input file: {h5ad_path}")
    S_E_PATH = S_E_GENES_PATH = None
    if USE_FM:
        S_E_PATH = resources / FM_MODEL / "S_E_relu.npy"
        S_E_GENES_PATH = resources / FM_MODEL / "genes_order.json"
        for path in (S_E_PATH, S_E_GENES_PATH):
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. See resources/README.md for setup.")

    out.mkdir(parents=True, exist_ok=True)

    X_control, _, gene_names, control_barcodes, _ = h5ad_to_npy(
        h5ad_path,
        ntc_key="NTC",
        condition_key="condition",
        case_key=None,
        layer=None,
    )

    res = run_onestage_deltanmf(
        X_control=X_control,
        gene_names=gene_names,
        S_E_PATH=S_E_PATH,
        S_E_GENES_PATH=S_E_GENES_PATH,
        K=30,
        MIN_CELLS=10,
        rel_alpha=(0.05 if USE_FM else 0.0),
        max_iter=10000,
        FM_NONNEG="softplus",
        FM_SOFTPLUS_BETA=5.0,
        lr=0.01,
        use_minibatch_ntc=USE_MINIBATCH_NTC,
        minibatch_size_ntc=MINIBATCH_SIZE_NTC,
        use_fm=USE_FM,
        control_barcodes=control_barcodes,
    )

    np.save(out / "W.npy", res["W"])
    np.save(out / "H.npy", res["H"])
    np.save(out / "gene_names_aligned.npy", res["gene_names_aligned"])
    np.savetxt(out / "gene_names_aligned.tsv", res["gene_names_aligned"], fmt="%s")
    np.save(out / "control_cell_ids.npy", res["control_cell_ids"])
    np.savetxt(out / "control_cell_ids.tsv", res["control_cell_ids"], fmt="%s")

    gene_names_aligned = res["gene_names_aligned"]
    K = res["W"].shape[1]
    program_names = [f"program_{i}" for i in range(K)]

    # H matrix: cells (rows) x programs (columns)
    pd.DataFrame(res["H"].T, index=res["control_cell_ids"], columns=program_names).to_csv(out / "H.csv")

    # W matrix: genes (rows) x programs (columns)
    pd.DataFrame(res["W"], index=gene_names_aligned, columns=program_names).to_csv(out / "W.csv")
    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()