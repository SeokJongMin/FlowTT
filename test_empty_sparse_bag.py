import os
import sys

import torch


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from embedding_kernels.elrec import efficient_tt as elrec
from embedding_kernels.ecorec import tt_emb as ecorec
from embedding_kernels.fbttrec.ttrec.fbtembedding import FBTTEmbeddingBag
from embedding_kernels.flowtt.model import TTEmbeddingBagGF


BATCH_SIZE = 8
EMBEDDING_DIM = 32
NUM_EMBEDDINGS = 1024
TT_RANKS = [32, 32]


def assert_zero_output(name, module, device):
    module.zero_grad(set_to_none=True)
    indices = torch.empty((0,), dtype=torch.long, device=device)
    offsets = torch.zeros((BATCH_SIZE + 1,), dtype=torch.long, device=device)

    output = module(indices, offsets)
    torch.cuda.synchronize(device)

    assert output.shape == (BATCH_SIZE, EMBEDDING_DIM), (
        f"{name}: unexpected output shape {tuple(output.shape)}"
    )
    assert torch.count_nonzero(output).item() == 0, (
        f"{name}: empty input should return all zeros"
    )
    assert output.requires_grad, f"{name}: output should keep a grad path"

    output.sum().backward()
    torch.cuda.synchronize(device)
    print(f"{name}: ok")


def build_flowtt(device):
    module = TTEmbeddingBagGF(
        num_embeddings=NUM_EMBEDDINGS,
        embedding_dim=EMBEDDING_DIM,
        tt_ranks=TT_RANKS,
        learning_rate=1e-2,
        device=device,
    ).to(device)
    max_griddim, intermediate_result_size = module.cuda_kernel.set_l2_limit(device.index)
    intermediate_buffer = torch.zeros(
        (max_griddim, intermediate_result_size),
        dtype=torch.float32,
        device=device,
    )
    save_unique_i12 = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
    lock = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
    atomic_counter = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
    module.set_init_buffer(intermediate_buffer, save_unique_i12, lock, atomic_counter)
    return module


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required to run this smoke test.")

    device = torch.device("cuda:0")

    test_modules = [
        (
            "FlowTT",
            build_flowtt(device),
        ),
        (
            "EcoRec",
            ecorec.TTEmbeddingBag(
                num_embeddings=NUM_EMBEDDINGS,
                embedding_dim=EMBEDDING_DIM,
                tt_ranks=TT_RANKS,
                learning_rate=1e-2,
                enforce_embedding_dim=True,
                device=device,
            ).to(device),
        ),
        (
            "ELRec",
            elrec.Eff_TTEmbedding(
                num_embeddings=NUM_EMBEDDINGS,
                embedding_dim=EMBEDDING_DIM,
                tt_ranks=TT_RANKS,
                learning_rate=1e-2,
                device=device,
            ).to(device),
        ),
        (
            "FBTT",
            FBTTEmbeddingBag(
                num_embeddings=NUM_EMBEDDINGS,
                embedding_dim=EMBEDDING_DIM,
                tt_ranks=TT_RANKS,
                learning_rate=1e-2,
                enforce_embedding_dim=True,
                use_cache=False,
            ).to(device),
        ),
    ]

    for name, module in test_modules:
        assert_zero_output(name, module, device)


if __name__ == "__main__":
    main()
