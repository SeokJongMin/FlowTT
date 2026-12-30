import argparse
import os
import sys
from pathlib import Path

import torch

_PAPER_BENCH_ROOT = str(Path(__file__).resolve().parent.parent)
if _PAPER_BENCH_ROOT not in sys.path:
    sys.path.insert(0, _PAPER_BENCH_ROOT)

from ecorec.models import create_embedding_bag
from ecorec.utils import DurationTimer
from data.dlrm_ds_stats import keyed_dlrm_datasets_load

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=131072)
    parser.add_argument("--feature-num", type=int, default=240)
    parser.add_argument(
        "--model", type=str, choices=["FBTT", "ELRec", "EcoRec", "FlashTT"], default="EcoRec"
    )
    parser.add_argument(
        "--log-file", type=str, default="results.txt"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=os.environ.get("META_DATA_PATH", os.path.join(os.environ.get("DATA_ROOT", "./data"), "ecorec/dlrm_pt/2022/splits")),
        help="Path to Meta 2022 splits directory",
    )
    parser.add_argument(
        "--memory-scope",
        type=str,
        choices=["end2end", "profile"],
        default="end2end",
        help="end2end includes model init + warmup + profile, profile includes profiled loop only",
    )
    parser.add_argument(
        "--memory-debug",
        action="store_true",
        help="log extra GPU memory checkpoints for diagnosis",
    )
    args = parser.parse_args()

    MB = 1024**2

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    sp_dir = args.data_path
    iter_num = 1
    batch_size = args.batch_size
    embedding_dim = 32
    tt_model = args.model
    tt_ranks = [32, 32]
    grads = torch.randn(batch_size, embedding_dim, device=device) * 1e-6

    # keys = [  # largest 28 keys
    #     "f126",
    #     "f732",
    #     "f775",
    #     "f126",
    #     "f226",
    #     "f129",
    #     "f728",
    #     "f61",
    #     "f113",
    #     "f709",
    #     "f726",
    #     "f727",
    #     "f56",
    #     "f715",
    #     "f740",
    #     "f114",
    #     "f753",
    #     "f112",
    #     "f754",
    #     "f451",
    #     "f745",
    #     "f237",
    #     "f83",
    #     "f158",
    #     "f4",
    #     "f204",
    #     "f35",
    #     "f155",
    # ]
    keys = [f"f{i}" for i in range(args.feature_num)]
    #print("Datasets load started...")
    datasets = keyed_dlrm_datasets_load(
        batch_size=batch_size,
        keys=keys,
        sp_dir=sp_dir,
        iter_num=1,
        device=device,
    )
    #print("Datasets loaded.")
    key_num_embeddings = datasets.num_indices
    torch.cuda.synchronize(device)
    pre_model_allocated_mb = torch.cuda.memory_allocated(device) / MB
    if args.memory_scope == "end2end":
        torch.cuda.reset_peak_memory_stats(device)

    emb_list = []
    sample_key = "f0"
    flashtt_workspace_mb = 0.0
    flashtt_max_griddim = None
    flashtt_intermediate_result_size = None
    for key in keys:
        emb_list.append([key, (create_embedding_bag(tt_model,key_num_embeddings[key],embedding_dim,tt_ranks,0.001,device,) if key_num_embeddings[key] != 0 else None)])
        if key_num_embeddings[key] != 0:
            sample_key = key
    keyed_embs = dict(emb_list)
    if tt_model == "FlashTT":
        max_griddim, intermediate_result_size = keyed_embs[sample_key].cuda_kernel.set_l2_limit(device.index)
        flashtt_max_griddim = max_griddim
        flashtt_intermediate_result_size = intermediate_result_size
        intermediate_buffer = torch.zeros((max_griddim, intermediate_result_size), dtype=torch.float32, device=device)
        save_unique_I12 = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
        lock = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
        atomic_counter = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
        flashtt_workspace_bytes = (
            intermediate_buffer.numel() * intermediate_buffer.element_size()
            + save_unique_I12.numel() * save_unique_I12.element_size()
            + lock.numel() * lock.element_size()
            + atomic_counter.numel() * atomic_counter.element_size()
        )
        flashtt_workspace_mb = flashtt_workspace_bytes / MB
        for key in keys:
            if keyed_embs[key] is not None:
                keyed_embs[key].set_init_buffer(intermediate_buffer, save_unique_I12, lock, atomic_counter)

    torch.cuda.synchronize(device)
    post_model_allocated_mb = torch.cuda.memory_allocated(device) / MB
    
    iters = 20

    for i in range(iters):
        for kjt in datasets:
            for key, emb in keyed_embs.items():
                if emb is not None:
                    inds = kjt[key].values().to(device)
                    ofs = kjt[key].offsets().to(device)
                    output = emb(inds, ofs)

                    output.backward(grads)

    torch.cuda.synchronize(device)
    post_warmup_allocated_mb = torch.cuda.memory_allocated(device) / MB
    if args.memory_scope == "profile":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    
    fwd_timers = []
    torch.cuda.cudart().cudaProfilerStart() 
    with DurationTimer() as timer:
        for i in range(iters):
            for kjt in datasets:
                for j, (key, emb) in enumerate(keyed_embs.items()):
                    if emb is not None:
                        with DurationTimer(is_sync=False) as fwd_timer:
                            cur_inds = kjt[key].values().to(device)
                            cur_ofs = kjt[key].offsets().to(device)
                            torch.cuda.nvtx.range_push("embedding_fwd")
                            output = emb(cur_inds, cur_ofs)
                            torch.cuda.nvtx.range_pop()
                            #torch.cuda.nvtx.range_push("embedding_bwd")
                            output.backward(grads)
                            #torch.cuda.nvtx.range_pop()
                        fwd_timers.append(fwd_timer)

    fwd_time = sum(fwd_timer.sync().get_duration() for fwd_timer in fwd_timers) / iters
    torch.cuda.synchronize(device)
    torch.cuda.cudart().cudaProfilerStop()
    total_time = timer.get_duration() / iters
    peak_mem = torch.cuda.max_memory_allocated(device) / MB
    peak_reserved_mem = torch.cuda.max_memory_reserved(device) / MB
    current_allocated_mem = torch.cuda.memory_allocated(device) / MB
    status = "{}: FWD time: {:.3f} ms, Total time: {:.3f} ms, Peak Memory: {:.3f} MB\n".format(tt_model, fwd_time, total_time, peak_mem)
    print(status, end="")

    debug_status = ""
    if args.memory_debug:
        debug_parts = [
            "scope={}".format(args.memory_scope),
            "pre_model_alloc={:.3f} MB".format(pre_model_allocated_mb),
            "post_model_alloc={:.3f} MB".format(post_model_allocated_mb),
            "post_warmup_alloc={:.3f} MB".format(post_warmup_allocated_mb),
            "peak_reserved={:.3f} MB".format(peak_reserved_mem),
            "current_alloc={:.3f} MB".format(current_allocated_mem),
        ]
        if tt_model == "FlashTT":
            debug_parts.extend(
                [
                    "workspace={:.3f} MB".format(flashtt_workspace_mb),
                    "max_griddim={}".format(flashtt_max_griddim),
                    "intermediate_result_size={}".format(flashtt_intermediate_result_size),
                ]
            )
        debug_status = "{}: Memory Detail: {}\n".format(tt_model, ", ".join(debug_parts))
        print(debug_status, end="")

    #if torch.distributed.get_rank() == 0:
    with open(args.log_file, "a") as f:
        f.write(status)
        if debug_status:
            f.write(debug_status)