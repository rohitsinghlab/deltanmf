"""Sparse storage for the CUDA solver's shuffled stage-2 minibatches."""

import numpy as np
import scipy.sparse as sp
import torch
import triton
import triton.language as tl


@triton.jit
def _unpack(ptr, genes, values, order, out, n_genes, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cell = tl.load(order + row)
    # The last masked block can extend past the largest int32 offset.
    start = tl.load(ptr + cell).to(tl.int64)
    end = tl.load(ptr + cell + 1).to(tl.int64)
    for i in range(start, end, BLOCK):
        p = i + tl.arange(0, BLOCK)
        keep = p < end
        g = tl.load(genes + p, mask=keep, other=0)
        v = tl.load(values + p, mask=keep, other=0.)
        tl.store(out + row * n_genes + g, v, mask=keep)


class SparseColumns:
    """Pack a genes-by-cells matrix for the solver's X_tensor[:, idx] reads."""

    def __init__(self, x, device):
        self.m, n = x.shape
        if device.type != "cuda" or x.dtype != np.float32:
            raise ValueError("Sparse columns require a float32 NumPy matrix and a CUDA device.")
        if not n or not self.m:
            raise ValueError("Sparse columns require at least one gene and one cell.")

        # Count once to avoid holding two GPU copies while concatenating chunks.
        nnz = np.count_nonzero(x)
        if nnz >= 2**31:
            raise ValueError("Sparse stage 2 requires fewer than 2**31 nonzeros. Try hybrid memory.")
        self.g = torch.empty(nnz, dtype=torch.int32, device=device)
        self.x = torch.empty(nnz, dtype=torch.float32, device=device)
        ptr = np.zeros(n + 1, dtype=np.int64)
        for i in range(0, n, 8192):
            block = sp.csr_matrix(np.ascontiguousarray(x[:, i:i + 8192].T))
            j = i + block.shape[0]
            ptr[i + 1:j + 1] = ptr[i] + block.indptr[1:].astype(np.int64)
            self.g[ptr[i]:ptr[j]].copy_(torch.from_numpy(block.indices))
            self.x[ptr[i]:ptr[j]].copy_(torch.from_numpy(block.data))

        self.ptr = torch.as_tensor(ptr, dtype=torch.int32, device=device)

    def __getitem__(self, key):
        # The solver passes contiguous slices of a CUDA randperm of the cells.
        rows, idx = key
        if (rows != slice(None) or idx.ndim != 1 or idx.dtype != torch.long
                or idx.device != self.x.device or not idx.is_contiguous()):
            raise ValueError("Expected all genes and a contiguous CUDA vector of cell indices.")
        if idx.numel() * self.m >= 2**31:
            raise ValueError("Sparse batch too large. Reduce stage2_batchsize.")
        out = self.x.new_zeros((idx.numel(), self.m))
        if idx.numel():
            _unpack[(idx.numel(),)](self.ptr, self.g, self.x, idx, out, self.m, BLOCK=256)
        return out.T.contiguous()
