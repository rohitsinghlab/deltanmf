"""Regression tests for the fixed control basis in two-stage fits."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np
import torch

from deltanmf import models, run_twostage_deltanmf


class FixedBasisTest(unittest.TestCase):
    def test_stage_one_weights_are_used_unchanged(self):
        fixed = np.array([[0.0], [0.03], [1.0]], dtype=np.float32)
        raw_w = np.zeros_like(fixed)
        raw_h = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)

        def activate(x):
            return np.logaddexp(0.0, 5 * x) / 5

        x = np.column_stack((fixed, activate(raw_w))) @ activate(raw_h)
        for solver in (
            models.solve_specific_with_fixed_ntc,
            models.solve_specific_with_fixed_ntc_hybrid,
            models.solve_specific_with_fixed_ntc_hybrid_fast,
        ):
            with self.subTest(solver=solver.__name__):
                case, usage, history = solver(
                    x, fixed, 1, None, {}, epochs=1, lr_W_specific=0.0,
                    init_W_specific=raw_w, H_init=raw_h, softplus_beta=5.0,
                )
                np.testing.assert_allclose(history.recon_loss, 0.0, atol=1e-12)
                np.testing.assert_allclose(
                    np.column_stack((fixed, case)) @ usage, x, rtol=1e-6, atol=1e-7
                )


class SparseStorageTest(unittest.TestCase):
    def test_rejects_hybrid_before_fitting(self):
        with self.assertRaisesRegex(ValueError, "stage2_use_hybrid_memory"):
            run_twostage_deltanmf(
                None, None, None, None, None, 1, 1, 1,
                stage2_use_hybrid_memory=True, stage2_use_sparse_gpu=True,
            )

    def test_requires_cuda_before_fitting(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                run_twostage_deltanmf(
                    None, None, None, None, None, 1, 1, 1, stage2_use_sparse_gpu=True,
                )

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.version.cuda and find_spec("triton"),
        "requires CUDA and Triton",
    )
    def test_sparse_matches_dense(self):
        from deltanmf.sparse_columns import SparseColumns

        # Two CSR chunks, an empty cell, a dense cell and a partial final batch.
        rng = np.random.default_rng(1337)
        x = rng.random((513, 8211), dtype=np.float32)
        x[x < 0.95] = 0
        x[:, 0] = 0
        x[:, -1] = 2
        store = SparseColumns(x, torch.device("cuda"))
        order = torch.randperm(x.shape[1], device="cuda")
        np.testing.assert_array_equal(store[:, order].cpu().numpy(), x[:, order.cpu().numpy()])

        kwargs = dict(
            X_specific=x, W_ntc=rng.random((513, 3), dtype=np.float32), k_specific=4,
            S_E=None, hyperparameters={}, epochs=2, batch_size=4000,
            init_W_specific=rng.random((513, 4), dtype=np.float32),
            H_init=rng.random((7, x.shape[1]), dtype=np.float32),
        )
        state = torch.cuda.get_rng_state()
        dense = models.solve_specific_with_fixed_ntc(**kwargs)
        torch.cuda.set_rng_state(state)
        sparse = models.solve_specific_with_fixed_ntc(**kwargs, use_sparse_gpu=True)
        for expected, actual in zip(dense, sparse):
            np.testing.assert_array_equal(np.asarray(expected), np.asarray(actual))
