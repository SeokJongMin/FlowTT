import argparse
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch

from tt_util import import_kernel_module, suggested_tt_shapes


@dataclass
class CompareResult:
    name: str
    allclose: bool
    max_abs_diff: float
    mean_abs_diff: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare flowtt backward/update against a PyTorch reference."
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--bag-size", type=int, default=10)
    parser.add_argument("--embedding-length", type=int, default=1_000_000)
    parser.add_argument("--vector-dim", type=int, default=32)
    parser.add_argument("--ranks", type=int, nargs=2, default=[32, 32])
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument(
        "--random-lengths",
        action="store_true",
        help="Use random bag lengths in [1, bag_size] instead of a fixed bag_size.",
    )
    return parser.parse_args()


def mixed_3d_radix(indices: torch.Tensor, radices: Sequence[int]) -> Tuple[torch.Tensor, ...]:
    i1 = indices // (radices[1] * radices[2])
    i2 = (indices // radices[2]) % radices[1]
    i3 = indices % radices[2]
    return i1.to(torch.long), i2.to(torch.long), i3.to(torch.long)


def reference_forward(
    indices: torch.Tensor,
    offsets: torch.Tensor,
    tt_cores: Sequence[torch.Tensor],
    p_shape: Sequence[int],
    q_shape: Sequence[int],
    ranks: Sequence[int],
) -> torch.Tensor:
    embedding_dim = q_shape[0] * q_shape[1] * q_shape[2]
    i1, i2, i3 = mixed_3d_radix(indices, p_shape)
    core1 = tt_cores[0][i1]
    core2 = tt_cores[1][i2].view(-1, ranks[0], q_shape[1] * ranks[1])
    core12 = torch.bmm(core1, core2).view(-1, q_shape[0] * q_shape[1], ranks[1])
    core3 = tt_cores[2][i3]
    unique_embeddings = torch.bmm(core12, core3).view(-1, embedding_dim)
    return torch.segment_reduce(unique_embeddings, reduce="sum", offsets=offsets)


def make_lengths(batch_size: int, bag_size: int, device: torch.device, random_lengths: bool) -> torch.Tensor:
    if random_lengths:
        return torch.randint(1, bag_size + 1, (batch_size,), dtype=torch.int64, device=device)
    return torch.full((batch_size,), bag_size, dtype=torch.int64, device=device)


def prepare_kernel_inputs(
    kernel_lib,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    tt_p_shape: torch.Tensor,
) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    i12_unique, i3_unique, reduce_offsets, reduce_unique_indices, sorted_inverse, unique_offsets, flag = (
        kernel_lib.unique_mixed_radix(indices, tt_p_shape)
    )
    batch_indices = kernel_lib.offset_to_batch_indices(offsets, indices)
    sorted_batch_indices = batch_indices[sorted_inverse]
    return (
        [i12_unique, i3_unique],
        unique_offsets,
        flag,
        reduce_offsets,
        reduce_unique_indices,
        sorted_batch_indices,
    )


def compare_tensors(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    atol: float,
    rtol: float,
) -> CompareResult:
    diff = (actual - expected).abs()
    return CompareResult(
        name=name,
        allclose=torch.allclose(actual, expected, atol=atol, rtol=rtol),
        max_abs_diff=diff.max().item(),
        mean_abs_diff=diff.mean().item(),
    )


def print_result(result: CompareResult) -> None:
    print(
        f"{result.name:20s} allclose={result.allclose} "
        f"max_abs_diff={result.max_abs_diff:.6e} "
        f"mean_abs_diff={result.mean_abs_diff:.6e}"
    )


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run this test.")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    vector_dim = args.vector_dim
    ranks = [int(rank) for rank in args.ranks]
    learning_rate = args.learning_rate
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    p_shape = [int(v) for v in suggested_tt_shapes(args.embedding_length, d=3, allow_round_up=True)]
    q_shape = [int(v) for v in suggested_tt_shapes(vector_dim, d=3, allow_round_up=True)]
    if q_shape[0] * q_shape[1] * q_shape[2] != vector_dim:
        raise ValueError(f"vector_dim={vector_dim} does not match q_shape product={q_shape}.")

    print(f"TT embedding shape P: {p_shape}, Q: {q_shape}, Ranks: {ranks}")

    kernel_lib = import_kernel_module([vector_dim] + ranks)
    max_griddim, intermediate_result_size = kernel_lib.set_l2_limit(device.index or 0)

    core1_init = torch.randn((p_shape[0], q_shape[0], ranks[0]), dtype=torch.float32, device=device)
    core2_init = torch.randn(
        (p_shape[1], ranks[0], q_shape[1], ranks[1]),
        dtype=torch.float32,
        device=device,
    )
    core3_init = torch.randn((p_shape[2], ranks[1], q_shape[2]), dtype=torch.float32, device=device)

    ref_cores = [
        core1_init.detach().clone().requires_grad_(True),
        core2_init.detach().clone().requires_grad_(True),
        core3_init.detach().clone().requires_grad_(True),
    ]
    kernel_cores = [
        core1_init.detach().clone().contiguous(),
        core2_init.detach().clone().contiguous(),
        core3_init.detach().clone().contiguous(),
    ]

    lengths = make_lengths(args.batch_size, args.bag_size, device, args.random_lengths)
    offsets = torch.cat((lengths.new_zeros((1,)), lengths.cumsum(0)))
    indices = torch.randint(
        0,
        args.embedding_length,
        (int(lengths.sum().item()),),
        dtype=torch.int64,
        device=device,
    )
    grad_output = torch.randn((args.batch_size, vector_dim), dtype=torch.float32, device=device)

    ref_output = reference_forward(indices, offsets, ref_cores, p_shape, q_shape, ranks)
    ref_output.backward(grad_output)
    ref_grads = [core.grad.detach().clone() for core in ref_cores]
    ref_updated = [
        core.detach() - learning_rate * grad for core, grad in zip(ref_cores, ref_grads)
    ]

    tt_p_shape = torch.tensor(p_shape, dtype=torch.int32, device=device)
    kernel_inputs = prepare_kernel_inputs(kernel_lib, indices, offsets, tt_p_shape)
    i123_unique, unique_offsets, flag, reduce_offsets, reduce_unique_indices, sorted_batch_indices = kernel_inputs

    intermediate_buffer = torch.zeros(
        (max_griddim, intermediate_result_size),
        dtype=torch.float32,
        device=device,
    )
    save_unique_i12 = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
    lock = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
    atomic_counter = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
    kernel_output = torch.zeros((args.batch_size, vector_dim), dtype=torch.float32, device=device)

    kernel_lib.tt_lookup_forward(
        intermediate_buffer,
        p_shape[1],
        kernel_cores,
        i123_unique,
        unique_offsets,
        reduce_offsets,
        reduce_unique_indices,
        sorted_batch_indices,
        save_unique_i12,
        lock,
        atomic_counter,
        kernel_output,
    )
    torch.cuda.synchronize(device)

    for buf in (save_unique_i12, lock, atomic_counter):
        buf.zero_()

    kernel_lib.tt_lookup_backward(
        intermediate_buffer,
        p_shape[1],
        [q_shape[0]*ranks[0], ranks[0]*q_shape[1]*ranks[1], ranks[1]*q_shape[2]],
        kernel_cores,
        i123_unique,
        unique_offsets,
        flag.clone(),
        reduce_offsets,
        reduce_unique_indices,
        sorted_batch_indices,
        save_unique_i12,
        lock,
        atomic_counter,
        grad_output,
        learning_rate,
    )
    torch.cuda.synchronize(device)

    kernel_grads = [
        (initial - updated) / learning_rate
        for initial, updated in zip((core1_init, core2_init, core3_init), kernel_cores)
    ]
    print(f"Sum Kernel grads: {kernel_grads[0].sum().item():.6e}, {kernel_grads[1].sum().item():.6e}, {kernel_grads[2].sum().item():.6e}")
    print(f"Sum Reference grads: {ref_grads[0].sum().item():.6e}, {ref_grads[1].sum().item():.6e}, {ref_grads[2].sum().item():.6e}")
    results = [
        compare_tensors("forward", kernel_output, ref_output.detach(), args.atol, args.rtol),
        compare_tensors("core1 grad", kernel_grads[0], ref_grads[0], args.atol, args.rtol),
        compare_tensors("core2 grad", kernel_grads[1], ref_grads[1], args.atol, args.rtol),
        compare_tensors("core3 grad", kernel_grads[2], ref_grads[2], args.atol, args.rtol),
        compare_tensors("core1 updated", kernel_cores[0], ref_updated[0], args.atol, args.rtol),
        compare_tensors("core2 updated", kernel_cores[1], ref_updated[1], args.atol, args.rtol),
        compare_tensors("core3 updated", kernel_cores[2], ref_updated[2], args.atol, args.rtol),
    ]

    print(f"batch_size={args.batch_size}, bag_size={args.bag_size}, nnz={indices.numel()}")
    for result in results:
        print_result(result)

    failed = [result.name for result in results if not result.allclose]
    if failed:
        raise SystemExit(f"FAILED: {', '.join(failed)}")
    print("PASSED")


if __name__ == "__main__":
    main()
