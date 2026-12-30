import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.cuda import cudart

import dlrm_distributed as dlrm_dist
from dlrm_dataloader import (
    test_criteo_data_and_loaders,
    test_meta_data_and_loaders,
    train_criteo_data_and_loaders,
    train_meta_data_and_loaders,
)
from dlrm_models import EmbeddingBagLayer
from dlrm_utils import list_of_ints, load_kaggle_fea_counts, r0_print

MB = 1024**2


def parse_args():
    parser = argparse.ArgumentParser(description="Embedding-only performance benchmark")
    parser.add_argument(
        "--processed-data-file",
        type=str,
        default="kaggleAdDisplayChallenge_processed.npz",
        help="Processed data file name",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=os.environ.get("DATA_ROOT", "./data"),
        help="Path to the data directory",
    )
    parser.add_argument("--raw-data-file", type=str, default="train.txt", help="Raw data file name")
    parser.add_argument("--day-count-file", "--day_count-file", dest="day_count_file", type=str, default="train_day_count.npz", help="Day count file name")
    parser.add_argument("--fea-count-file", "--fea_count-file", dest="fea_count_file", type=str, default="train_fea_count.npz", help="Feature count file name")
    parser.add_argument("--npzfile", type=str, default="train_day_{0}_reordered.npz", help="NPZ file name")
    parser.add_argument("--max-ind-range", type=int, default=0, help="Maximum index range for embeddings")
    parser.add_argument("--dataset-type", type=str, default="kaggle", choices=["kaggle", "meta", "terabyte", "avazu", "aliccp", "zipf"], help="Dataset type to use")
    parser.add_argument("--memory-map", action="store_true", help="Use memory mapping for data loading")
    parser.add_argument("--iters", type=int, default=10, help="Number of iterations for Meta dataset")
    parser.add_argument("--data-randomize", type=str, default="total", help="Data randomization method")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--learning-rate", type=float, default=1e-2, help="Learning rate for optimizer")
    parser.add_argument("--num-dense-features", type=int, default=13, help="Number of dense features")
    parser.add_argument("--num-sparse-features", type=int, default=26, help="Number of sparse features")
    parser.add_argument("--embedding-dim", type=int, default=32, help="Dimension of embedding vectors")
    parser.add_argument(
        "--embedding-op",
        type=str,
        default="sum",
        choices=["sum", "mean", "max"],
        help="Embedding operation",
    )
    parser.add_argument("--bottom-mlp-sizes", type=str, default="512,256,64", help="Unused in embedding-only benchmark")
    parser.add_argument("--top-mlp-sizes", type=str, default="512,256,1", help="Unused in embedding-only benchmark")
    parser.add_argument(
        "--feature-interaction-op",
        type=str,
        default="cat",
        choices=["dot", "cat"],
        help="Unused in embedding-only benchmark",
    )
    parser.add_argument("--feature-interaction-offset", action="store_true", help="Unused in embedding-only benchmark")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of data loading workers")
    parser.add_argument("--test-num-workers", type=int, default=16, help="Number of test data loading workers")
    parser.add_argument("--local-mini-batch-size", type=int, default=8192, help="Local mini-batch size for all GPUs")
    parser.add_argument("--test-local-mini-batch-size", type=int, default=8192, help="Test local mini-batch size for all GPUs")
    parser.add_argument("--inference-only", action="store_true", help="Inference only mode")
    parser.add_argument("--backend", type=str, default="nccl", help="Distributed backend")
    parser.add_argument("--save-model-bool", action="store_true", help="Unused in embedding-only benchmark")
    parser.add_argument("--load-model-bool", action="store_true", help="Unused in embedding-only benchmark")
    parser.add_argument("--save-path", type=str, default="./model_pt", help="Unused in embedding-only benchmark")
    parser.add_argument(
        "--embedding-type",
        type=str,
        default="pytorch",
        choices=['pytorch', 'elrec', 'ecorec', "fbttrec", "flowtt", "flowtt_no_optim", "flowtt_pt_ws", "flowtt_no_dedup", "flowtt_unique_only"],
        help="Embedding table type",
    )
    parser.add_argument("--pipeline-type", type=str, default="wo", choices=["wo", "bw", "tw"], help="Unused in embedding-only benchmark")
    parser.add_argument("--nvtx", action="store_true", help="Enable NVTX profiling")
    parser.add_argument("--tt-rank", type=str, default="32,32", help="TT rank for TT embeddings")
    parser.add_argument("--num-micro-batches", type=int, default=2, help="Unused in embedding-only benchmark")
    parser.add_argument("--threshold", type=float, default=0.5, help="Unused in embedding-only benchmark")
    parser.add_argument(
        "--optimizer-type",
        type=str,
        default="adagrad",
        choices=["sgd", "adagrad"],
        help="Optimizer type for non-fused parameter updates in training mode",
    )
    parser.add_argument("--loss-type", type=str, default="bce", choices=["bce", "mse"], help="Unused in embedding-only benchmark")
    parser.add_argument("--bce-weights", type=str, default=None, help="Unused in embedding-only benchmark")
    parser.add_argument("--offset-to-length-converter", action="store_true", help="Convert length tensors to offsets before embedding lookup")
    parser.add_argument("--beta", type=float, default=0.01, help="Unused in embedding-only benchmark")
    parser.add_argument("--log-file", type=str, default="log.txt", help="File to log benchmark results")
    parser.add_argument("--warmup-iter", type=int, default=10, help="Number of warmup iterations before timing")
    parser.add_argument("--dataset-multiprocessing", action="store_true", help="Use multiprocessing for dataset loading")
    return parser.parse_args()


def get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for tt_emb_perf.py")
    device = torch.device(f"cuda:{dlrm_dist.local_rank}")
    torch.cuda.set_device(device)
    return device


def load_embedding_cardinalities_and_loader(args, local_emb_list):
    if args.dataset_type == "kaggle":
        fea_path = os.path.join(args.data_path, args.fea_count_file)
        if not os.path.exists(fea_path):
            raise FileNotFoundError(f"Kaggle feature count file not found: {fea_path}. Pass --data-path <kaggle_dir>.")
        embedding_cardinalities = load_kaggle_fea_counts(fea_path)
        if args.inference_only:
            _, data_loader = test_criteo_data_and_loaders(local_emb_list, args)
        else:
            _, data_loader = train_criteo_data_and_loaders(local_emb_list, args)
        return embedding_cardinalities, data_loader
    elif args.dataset_type == "terabyte":
        fea_path = os.path.join(args.data_path, args.fea_count_file)
        if not os.path.exists(fea_path):
            raise FileNotFoundError(f"Terabyte feature count file not found: {fea_path}. Pass --data-path <terabyte_dir>.")
        embedding_cardinalities = load_kaggle_fea_counts(fea_path)
        if args.inference_only:
            _, data_loader = test_criteo_data_and_loaders(local_emb_list, args)
        else:
            _, data_loader = train_criteo_data_and_loaders(local_emb_list, args)
        return embedding_cardinalities, data_loader
    elif args.dataset_type == "meta":
        if args.iters < 0:
            raise ValueError("--iters must be >= 0 for the Meta dataset.")
        indices_path = os.path.join(args.data_path, "num_indices_per_key.pt")
        if os.path.exists(indices_path):
            cardinalities_dict = torch.load(indices_path, map_location="cpu", weights_only=False)
            embedding_cardinalities = [cardinalities_dict[f"f{i}"] for i in range(args.num_sparse_features)]
        else:
            embedding_cardinalities = [40000000] * args.num_sparse_features

        if args.inference_only:
            _, data_loader = test_meta_data_and_loaders(local_emb_list, args)
        else:
            _, data_loader = train_meta_data_and_loaders(local_emb_list, args)
        return embedding_cardinalities, data_loader
    elif args.dataset_type in ("avazu", "aliccp", "zipf"):
        import numpy as np
        import data_preprocess
        npz_path = os.path.join(args.data_path, args.processed_data_file)
        with np.load(npz_path) as data:
            embedding_cardinalities = data["counts"].tolist()
        args.num_sparse_features = len(embedding_cardinalities)
        _, data_loader = data_preprocess.get_realworld_dataloader(
            npz_path=npz_path,
            batch_size=args.local_mini_batch_size,
            max_ind_range=args.max_ind_range,
            local_emb_list=local_emb_list,
            num_workers=args.num_workers,
            is_train=not args.inference_only,
            offset_to_length_converter=args.offset_to_length_converter,
        )
        return embedding_cardinalities, data_loader


def build_keyed_embeddings(
    embedding_cardinalities: Sequence[int],
    embedding_type: str,
    embedding_dim: int,
    embedding_op: str,
    tt_ranks: Sequence[int],
    learning_rate: float,
    device: torch.device,
) -> Tuple[Dict[int, Optional[torch.nn.Module]], Dict[str, torch.Tensor]]:
    keyed_embs: Dict[int, Optional[torch.nn.Module]] = {}
    sample_emb: Optional[torch.nn.Module] = None

    for key, emb_num in enumerate(embedding_cardinalities):
        emb = None
        if emb_num != 0:
            emb = EmbeddingBagLayer.create_embedding_bag(
                embedding_type=embedding_type,
                num_embeddings=emb_num,
                embedding_dim=embedding_dim,
                embedding_op=embedding_op,
                tt_ranks=list(tt_ranks),
                learning_rate=learning_rate,
                device=device,
            )
            if sample_emb is None:
                sample_emb = emb
        keyed_embs[key] = emb

    runtime_buffers: Dict[str, torch.Tensor] = {}
    if sample_emb is not None and hasattr(sample_emb, "cuda_kernel") and hasattr(sample_emb, "set_init_buffer"):
        max_griddim, intermediate_result_size = sample_emb.cuda_kernel.set_l2_limit(device.index)
        runtime_buffers["intermediate_buffer"] = torch.zeros(
            (max_griddim, intermediate_result_size), dtype=torch.float32, device=device
        )
        runtime_buffers["save_unique_I12"] = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
        runtime_buffers["lock"] = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
        runtime_buffers["atomic_counter"] = torch.zeros((max_griddim,), dtype=torch.int32, device=device)

        for emb in keyed_embs.values():
            if emb is not None and hasattr(emb, "set_init_buffer"):
                emb.set_init_buffer(
                    runtime_buffers["intermediate_buffer"],
                    runtime_buffers["save_unique_I12"],
                    runtime_buffers["lock"],
                    runtime_buffers["atomic_counter"],
                )

    return keyed_embs, runtime_buffers


def _move_sparse_indices_to_device(X_cat, device: torch.device) -> List[torch.Tensor]:
    if isinstance(X_cat, list):
        return [tensor.to(device, non_blocking=True) for tensor in X_cat]
    return [X_cat[idx].to(device, non_blocking=True) for idx in range(X_cat.size(0))]


def _lengths_to_offsets(lengths: torch.Tensor) -> torch.Tensor:
    return torch.cat([lengths.new_zeros(1), lengths.cumsum(dim=0)], dim=0)


def _move_sparse_offsets_to_device(lS_ol, device: torch.device, offset_to_length_converter: bool) -> List[torch.Tensor]:
    if lS_ol is None:
        return []

    if isinstance(lS_ol, list):
        moved = [tensor.to(device, non_blocking=True) for tensor in lS_ol]
    else:
        moved = [lS_ol[idx].to(device, non_blocking=True) for idx in range(lS_ol.size(0))]

    if offset_to_length_converter:
        return [_lengths_to_offsets(lengths) for lengths in moved]
    return moved


def prepare_embedding_inputs(batch, device: torch.device, offset_to_length_converter: bool) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    _, lS_ol, X_cat, _ = batch
    sparse_indices = _move_sparse_indices_to_device(X_cat, device)
    sparse_offsets = _move_sparse_offsets_to_device(lS_ol, device, offset_to_length_converter)

    if not sparse_offsets:
        sparse_offsets = [
            torch.arange(indices.numel() + 1, dtype=torch.long, device=device)
            for indices in sparse_indices
        ]

    return sparse_indices, sparse_offsets


def run_embedding_forward(
    keyed_embs: Dict[int, Optional[torch.nn.Module]],
    sparse_indices: Sequence[torch.Tensor],
    sparse_offsets: Sequence[torch.Tensor],
):
    output = None
    for key, emb in keyed_embs.items():
        if emb is None:
            continue
        output = emb(sparse_indices[key], sparse_offsets[key])
    return output


def build_embedding_optimizer(
    keyed_embs: Dict[int, Optional[torch.nn.Module]],
    optimizer_type: str,
    learning_rate: float,
) -> Optional[torch.optim.Optimizer]:
    params: List[torch.nn.Parameter] = []
    for emb in keyed_embs.values():
        if emb is None:
            continue
        params.extend(parameter for parameter in emb.parameters() if parameter.requires_grad)

    if not params:
        return None

    opts = {
        "sgd": torch.optim.SGD,
        "adagrad": torch.optim.Adagrad,
    }
    return opts[optimizer_type](params, lr=learning_rate)


def _get_or_create_backward_grad(
    output: torch.Tensor,
    grad_cache: Dict[Tuple[int, ...], torch.Tensor],
) -> torch.Tensor:
    grad_key = tuple(output.shape)
    grad = grad_cache.get(grad_key)
    if grad is None:
        grad = torch.randn(output.shape, device=output.device, dtype=output.dtype) * 1e-6
        grad_cache[grad_key] = grad
    return grad


def run_embedding_train_step(
    keyed_embs: Dict[int, Optional[torch.nn.Module]],
    sparse_indices: Sequence[torch.Tensor],
    sparse_offsets: Sequence[torch.Tensor],
    optimizer: Optional[torch.optim.Optimizer],
    grad_cache: Dict[Tuple[int, ...], torch.Tensor],
):
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    has_output = False
    for key, emb in keyed_embs.items():
        if emb is None:
            continue
        output = emb(sparse_indices[key], sparse_offsets[key])
        if output is None:
            continue
        output.backward(_get_or_create_backward_grad(output, grad_cache))
        has_output = True

    if optimizer is not None and has_output:
        optimizer.step()


def run_embedding_warmup(
    keyed_embs: Dict[int, Optional[torch.nn.Module]],
    warmup_batch,
    device: torch.device,
    warmup_iter: int,
    offset_to_length_converter: bool,
    inference_only: bool,
    optimizer: Optional[torch.optim.Optimizer],
    grad_cache: Dict[Tuple[int, ...], torch.Tensor],
):
    if warmup_iter <= 0:
        return

    sparse_indices, sparse_offsets = prepare_embedding_inputs(
        warmup_batch,
        device,
        offset_to_length_converter,
    )
    if inference_only:
        with torch.no_grad():
            for _ in range(warmup_iter):
                run_embedding_forward(keyed_embs, sparse_indices, sparse_offsets)
    else:
        for _ in range(warmup_iter):
            run_embedding_train_step(
                keyed_embs=keyed_embs,
                sparse_indices=sparse_indices,
                sparse_offsets=sparse_offsets,
                optimizer=optimizer,
                grad_cache=grad_cache,
            )
    torch.cuda.synchronize(device)


def measure_embedding_forward(
    keyed_embs: Dict[int, Optional[torch.nn.Module]],
    data_loader,
    device: torch.device,
    offset_to_length_converter: bool,
) -> Tuple[float, int]:
    total_ms = 0.0
    measured_iters = 0

    with torch.no_grad():
        for batch in data_loader:
            sparse_indices, sparse_offsets = prepare_embedding_inputs(
                batch,
                device,
                offset_to_length_converter,
            )
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            run_embedding_forward(keyed_embs, sparse_indices, sparse_offsets)
            end_event.record()
            torch.cuda.synchronize(device)
            total_ms += start_event.elapsed_time(end_event)
            measured_iters += 1

    if measured_iters == 0:
        raise RuntimeError("No batches were produced by the dataloader.")

    return total_ms / measured_iters, measured_iters


def measure_embedding_train(
    keyed_embs: Dict[int, Optional[torch.nn.Module]],
    data_loader,
    device: torch.device,
    offset_to_length_converter: bool,
    optimizer: Optional[torch.optim.Optimizer],
    grad_cache: Dict[Tuple[int, ...], torch.Tensor],
    epochs: int,
) -> Tuple[float, int]:
    total_ms = 0.0
    measured_iters = 0

    for _ in range(epochs):
        for batch in data_loader:
            sparse_indices, sparse_offsets = prepare_embedding_inputs(
                batch,
                device,
                offset_to_length_converter,
            )
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            run_embedding_train_step(
                keyed_embs=keyed_embs,
                sparse_indices=sparse_indices,
                sparse_offsets=sparse_offsets,
                optimizer=optimizer,
                grad_cache=grad_cache,
            )
            end_event.record()
            torch.cuda.synchronize(device)
            total_ms += start_event.elapsed_time(end_event)
            measured_iters += 1

    if measured_iters == 0:
        raise RuntimeError("No batches were produced by the dataloader.")

    return total_ms / measured_iters, measured_iters


def main():
    args = parse_args()
    device = get_device()

    local_emb_list = list(range(args.num_sparse_features))
    tt_ranks = list_of_ints(args.tt_rank)

    embedding_cardinalities, data_loader = load_embedding_cardinalities_and_loader(args, local_emb_list)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    keyed_embs, _runtime_buffers = build_keyed_embeddings(
        embedding_cardinalities=embedding_cardinalities,
        embedding_type=args.embedding_type,
        embedding_dim=args.embedding_dim,
        embedding_op=args.embedding_op,
        tt_ranks=tt_ranks,
        learning_rate=args.learning_rate,
        device=device,
    )

    for emb in keyed_embs.values():
        if emb is not None:
            emb.train(not args.inference_only)

    optimizer = None
    if not args.inference_only:
        optimizer = build_embedding_optimizer(
            keyed_embs=keyed_embs,
            optimizer_type=args.optimizer_type,
            learning_rate=args.learning_rate,
        )

    grad_cache: Dict[Tuple[int, ...], torch.Tensor] = {}

    warmup_batch = next(iter(data_loader), None)
    if warmup_batch is None:
        raise RuntimeError("The dataloader is empty, so warmup and timing cannot run.")

    run_embedding_warmup(
        keyed_embs=keyed_embs,
        warmup_batch=warmup_batch,
        device=device,
        warmup_iter=args.warmup_iter,
        offset_to_length_converter=args.offset_to_length_converter,
        inference_only=args.inference_only,
        optimizer=optimizer,
        grad_cache=grad_cache,
    )

    
    cudart().cudaProfilerStart()  # type: ignore
    try:
        if args.inference_only:
            iter_time, measured_iters = measure_embedding_forward(
                keyed_embs=keyed_embs,
                data_loader=data_loader,
                device=device,
                offset_to_length_converter=args.offset_to_length_converter,
            )
        else:
            iter_time, measured_iters = measure_embedding_train(
                keyed_embs=keyed_embs,
                data_loader=data_loader,
                device=device,
                offset_to_length_converter=args.offset_to_length_converter,
                optimizer=optimizer,
                grad_cache=grad_cache,
                epochs=args.epochs,
            )
    finally:
        torch.cuda.synchronize(device)
        cudart().cudaProfilerStop()  # type: ignore

    peak_mem = torch.cuda.max_memory_allocated(device) / MB
    mode = "inference" if args.inference_only else "training"
    metric_name = "FWD time" if args.inference_only else "Train step time"
    status = (
        f"{args.embedding_type}: Mode: {mode}, {metric_name}: {iter_time:.3f} ms, "
        f"Peak Memory: {peak_mem:.3f} MB, "
        f"Warmup Iter: {args.warmup_iter}, "
        f"Measured Iter: {measured_iters}\n"
    )
    r0_print(status.rstrip())
    if dlrm_dist.rank == 0:
        log_dir = os.path.dirname(os.path.abspath(args.log_file))
        os.makedirs(log_dir, exist_ok=True)
        with open(args.log_file, "a") as f:
            f.write(status)


if __name__ == "__main__":
    main()
