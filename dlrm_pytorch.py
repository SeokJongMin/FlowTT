import os
from dataclasses import dataclass
import torch
from torch import nn
from torch import optim
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import argparse
from tqdm import tqdm
from dlrm_models import DLRM, MLPInitParameters, EmbeddingInitParameters, FeatureInteractionInitParameters
import dlrm_distributed as dlrm_dist
from dlrm_utils import sklearn_score, r0_print, \
    list_of_ints, list_of_floats, load_kaggle_fea_counts, load_terabyte_fea_counts, get_global_emb_list_per_rank, \
    save_model, load_model, input_data_slice_and_to_device, make_batch_size
from dlrm_dataloader import (test_criteo_data_and_loaders, train_criteo_data_and_loaders,
                             test_meta_data_and_loaders, train_meta_data_and_loaders)
from torch.cuda import cudart

MB = 1024**2


@dataclass
class MeasurementResult:
    duration_ms: float
    baseline_allocated_mb: float
    peak_allocated_mb: float
    peak_reserved_mb: float


def sync_workers(device):
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    if dist.is_initialized():
        dist.barrier()


def start_measurement(device):
    sync_workers(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline_allocated_mb = torch.cuda.memory_allocated(device) / MB
    cudart().cudaProfilerStart()  # type: ignore
    return baseline_allocated_mb


def finish_measurement(device, duration_ms, baseline_allocated_mb):
    sync_workers(device)
    cudart().cudaProfilerStop()  # type: ignore
    peak_allocated_mb = torch.cuda.max_memory_allocated(device) / MB
    peak_reserved_mb = torch.cuda.max_memory_reserved(device) / MB
    return MeasurementResult(
        duration_ms=duration_ms,
        baseline_allocated_mb=baseline_allocated_mb,
        peak_allocated_mb=peak_allocated_mb,
        peak_reserved_mb=peak_reserved_mb,
    )


# ==================================================================
# 학습 함수 (Train Function)
# ==================================================================
def build_warmup_inputs(model, args, device, world_size, rank):
    effective_world_size = world_size if world_size > 0 else 1
    global_batch_size = args.local_mini_batch_size * effective_world_size
    global_batch_size_split = make_batch_size(global_batch_size, effective_world_size)
    local_batch_size = global_batch_size_split[rank]
    embedding_config = model.module_dict["embedding_layers"].config
    embedding_config.global_batch_size = global_batch_size
    embedding_config.global_batch_size_split = global_batch_size_split
    if model.pipeline_type == "bw":
        assert global_batch_size % args.num_micro_batches == 0, (
            "Warmup global batch size must be divisible by num_micro_batches."
        )
        local_micro_batch_size = global_batch_size // args.num_micro_batches
        embedding_config.local_micro_batch_size_split = make_batch_size(
            local_micro_batch_size, effective_world_size
        )
    local_sparse_numbers = model.module_dict["embedding_layers"].config.local_sparse_numbers

    warmup_x_int = torch.rand((local_batch_size, args.num_dense_features), device=device)
    warmup_lS_i = [
        torch.zeros((global_batch_size,), dtype=torch.long, device=device)
        for _ in local_sparse_numbers
    ]
    warmup_offsets = [
        torch.arange(global_batch_size + 1, dtype=torch.long, device=device)
        for _ in local_sparse_numbers
    ]
    if warmup_offsets:
        warmup_lS_o = torch.stack(warmup_offsets)
    else:
        warmup_lS_o = torch.zeros((0, global_batch_size + 1), dtype=torch.long, device=device)
    return warmup_x_int, warmup_lS_i, warmup_lS_o


def dlrm_train(model, train_loader, args):
    """
    각 GPU에서 실행될 학습 프로세스
    rank: 현재 GPU의 ID (0, 1, 2, ...)
    world_size: 총 GPU 수
    """ 

    epochs = args.epochs
    learning_rate = args.learning_rate
    save_path = args.save_path
    model_load = args.load_model_bool
    model_save = args.save_model_bool
    pipeline_type = args.pipeline_type
    num_micro_batches = args.num_micro_batches
    offset_to_length_converter = args.offset_to_length_converter
    threshold = args.threshold
    embedding_type = args.embedding_type
    optimizer_type = args.optimizer_type
    loss_type = args.loss_type
    bce_weights = list_of_floats(args.bce_weights) if args.bce_weights else None

    dp_model_dict = {}
    mp_model_dict = {}
    rank = dlrm_dist.rank
    world_size = dlrm_dist.world_size
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    for module_key, module_value in model.module_dict.items():
        if (module_key != 'embedding_layers') and (module_key != "feature_interaction"):
            dp_model_dict[module_key] = module_value
        elif module_key == 'embedding_layers':
            for emb_module_key, emb_module_value in model.module_dict['embedding_layers'].module_dict.items():
                if emb_module_key in [f"emb_{i}" for i in range(args.num_sparse_features)]:
                    mp_model_dict[emb_module_key] = emb_module_value
                else:
                    dp_model_dict[emb_module_key] = emb_module_value

    opts = {"sgd": optim.SGD, "adagrad": optim.Adagrad}
    optimizer = opts[optimizer_type]([{'params': dp_module_value.parameters(), "name": dp_module_key} for dp_module_key, dp_module_value in dp_model_dict.items()] +
                                   [{'params': mp_module_value.parameters(), "name": mp_module_key} for mp_module_key, mp_module_value in mp_model_dict.items()], lr=learning_rate)
    
    criterion = nn.BCELoss(weight=bce_weights,reduction='mean') if loss_type == "bce" else nn.MSELoss(reduction='mean')
    best_avg_auc = 0
    best_avg_loss = 10000
    last_epoch = 1
    if model_load and "top_mlp.pt" in os.listdir(os.path.join(save_path, f"{embedding_type}")):
        best_avg_auc, best_avg_loss, last_epoch = load_model(save_path, model, optimizer, map_location=f"cuda:{rank}", embedding_type=embedding_type)
    # 손실 함수 및 옵티마이저 정의
    total_init = True
    
    total_time = 0
    total_iter = 0
    baseline_allocated_mb = 0.0
    
    for epoch in range(last_epoch, last_epoch+epochs):
        avg_loss = 0
        avg_auc = 0
        avg_f1 = 0
        avg_precision = 0
        avg_recall = 0
        # DistributedSampler는 매 에포크마다 데이터를 다르게 섞기 위해 set_epoch 호출이 필요
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        init_start = True
        train_iter = tqdm(train_loader, desc=f"Training (Epoch [{epoch}/{last_epoch+epochs-1}])", unit="batch") if rank == 0 else train_loader
        for X_int, lS_ol, X_cat, T in train_iter:
            if total_init:
                total_init = False
                model.switch_nvtx_cond(False)
                warmup_X_int, warmup_X_cat, warmup_lS_o = build_warmup_inputs(model, args, device, world_size, rank)
                with torch.no_grad():
                    for _ in range(args.warmup_iter):
                        _ = model(warmup_X_int, warmup_X_cat, lS_o=warmup_lS_o)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                if dist.is_initialized():
                    dist.barrier()
                model.switch_nvtx_cond(args.nvtx)
                baseline_allocated_mb = start_measurement(device)
            if init_start:
                init_start = False
                start_event.record()
            X_int, X_cat, lS_ol, T = input_data_slice_and_to_device(X_int, X_cat, lS_ol, T, model, device, world_size, pipeline_type, num_micro_batches)
            # Forward pass           
            outputs = model(X_int, X_cat, lS_l=lS_ol)  if offset_to_length_converter else model(X_int, X_cat, lS_o=lS_ol)
            
            loss = criterion(outputs, T)
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            T_cpu = T.detach().cpu().numpy()
            outputs_cpu = outputs.detach().cpu().numpy()
            avg_loss += loss.item()
            auc, precision, recall, f1 = sklearn_score(T_cpu, outputs_cpu, threshold=threshold)
            avg_auc += auc
            avg_precision += precision
            avg_recall += recall
            avg_f1 += f1
            
        
        len_dataloader = len(train_loader)
        end_event.record()
        torch.cuda.synchronize()
        total_time += start_event.elapsed_time(end_event)

        total_iter += len_dataloader
        avg_precision /= len_dataloader
        avg_recall /= len_dataloader
        avg_f1 /= len_dataloader
        avg_loss /= len_dataloader
        avg_auc /= len_dataloader
        if (best_avg_auc < avg_auc) and (best_avg_loss > avg_loss) and model_save:
            best_avg_auc = avg_auc
            best_avg_loss = avg_loss
            save_model(save_path, dp_model_dict, mp_model_dict, optimizer, last_epoch, best_avg_auc, best_avg_loss, embedding_type=embedding_type)
        if rank == 0:
            print(f"\nEpoch [{epoch}/{last_epoch+epochs-1}], Loss: {avg_loss:.4f}, AUC: {avg_auc:.4f}, Precision: {avg_precision:.4f}, Recall: {avg_recall:.4f}, F1: {avg_f1:.4f}")
    
    return finish_measurement(device, total_time / total_iter, baseline_allocated_mb)
# ==================================================================
# 추론 함수 (Inference Function)
# ==================================================================
def dlrm_inference(model, test_loader, args):
    save_path = args.save_path
    model_load = args.load_model_bool
    pipeline_type = args.pipeline_type
    num_micro_batches = args.num_micro_batches
    offset_to_length_converter = args.offset_to_length_converter
    threshold = args.threshold
    embedding_type = args.embedding_type
    loss_type = args.loss_type
    bce_weights = list_of_floats(args.bce_weights) if args.bce_weights else None

    """학습된 모델로 단일 샘플 추론"""
    rank = dlrm_dist.rank
    world_size = dlrm_dist.world_size
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    
    if model_load and (len(os.listdir(save_path))>0):
        best_auc, best_loss, last_epoch = load_model(save_path, model, optimizer=None, map_location=device, embedding_type=embedding_type)
    model.eval()  # 모델을 평가 모드로 설정
    criterion = nn.BCELoss(weight=bce_weights,reduction='mean') if loss_type == "bce" else nn.MSELoss(reduction='mean')
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    init_start = True
    avg_loss = 0
    avg_auc = 0
    avg_f1 = 0
    avg_precision = 0
    avg_recall = 0
    baseline_allocated_mb = 0.0
    test_iter = tqdm(test_loader, desc="Testing", unit="batch") if rank == 0 else test_loader
    with torch.no_grad():
        for X_int, lS_ol, X_cat, T in test_iter:
            # 데이터를 현재 GPU로 이동
            if init_start:
                init_start = False
                model.switch_nvtx_cond(False)
                warmup_X_int, warmup_X_cat, warmup_lS_o = build_warmup_inputs(model, args, device, world_size, rank)
                with torch.no_grad():
                    for _ in range(args.warmup_iter):
                        _ = model(warmup_X_int, warmup_X_cat, lS_o=warmup_lS_o)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                if dist.is_initialized():
                    dist.barrier()
                model.switch_nvtx_cond(args.nvtx)
                baseline_allocated_mb = start_measurement(device)
                start_event.record()
            X_int, X_cat, lS_ol, T = input_data_slice_and_to_device(X_int, X_cat, lS_ol, T, model, device, world_size, pipeline_type, num_micro_batches)
            # Forward pass
            outputs = model(X_int, X_cat, lS_l=lS_ol)  if offset_to_length_converter else model(X_int, X_cat, lS_o=lS_ol)
            loss = criterion(outputs, T)
            T_cpu = T.cpu().numpy()
            outputs_cpu = outputs.cpu().numpy()
            avg_loss += loss.item()
            auc, precision, recall, f1 = sklearn_score(T_cpu, outputs_cpu, threshold=threshold)
            avg_auc += auc
            avg_precision += precision
            avg_recall += recall
            avg_f1 += f1
    end_event.record()
    torch.cuda.synchronize()
    total_time = start_event.elapsed_time(end_event)
    len_dataloader = len(test_loader)
    total_iter = len_dataloader
    avg_precision /= len_dataloader
    avg_recall /= len_dataloader
    avg_f1 /= len_dataloader
    avg_loss /= len_dataloader
    avg_auc /= len_dataloader
    if rank == 0:
        print(f"\n--- Inference ---")
        print(f"Loss: {avg_loss:.4f}, AUC: {avg_auc:.4f}, Precision: {avg_precision:.4f}, Recall: {avg_recall:.4f}, F1: {avg_f1:.4f}")

    return finish_measurement(device, total_time / total_iter, baseline_allocated_mb)


# ==================================================================
# 메인 실행 블록
# ==================================================================
if __name__ == '__main__':
    # --- 하이퍼파라미터 설정 ---
    # --- 모델 및 데이터셋 생성 ---
    # 실제 DDP 학습은 train 함수 내에서 이루어지므로, 여기서는 추론을 위해 미리 생성
    

    parser = argparse.ArgumentParser(description='Process some integers.')

    parser.add_argument('--processed-data-file', type=str, default='kaggleAdDisplayChallenge_processed.npz', help='Processed data file name')
    parser.add_argument('--data-path', type=str, default='/data/sjm/ecorec/datasets/kaggle', help='Path to the data directory')
    parser.add_argument('--raw-data-file', type=str, default='train.txt', help='Raw data file name')
    parser.add_argument('--day-count-file', type=str, default='train_day_count.npz', help='Day count file name')
    parser.add_argument('--fea-count-file', type=str, default='train_fea_count.npz', help='Feature count file name')
    parser.add_argument('--npzfile', type=str, default="train_day_{0}_reordered.npz", help='NPZ file name')
    parser.add_argument('--max-ind-range', type=int, default=0, help='Maximum index range for embeddings')
    parser.add_argument('--dataset-type', type=str, default='kaggle', choices=['kaggle', 'meta', 'terabyte', 'avazu', 'aliccp'], help='Dataset type to use')
    parser.add_argument('--memory-map', action='store_true', help='Use memory mapping for data loading')
    parser.add_argument('--iters', type=int, default=10, help='Number of iterations for Meta dataset')
    parser.add_argument('--data-randomize', type=str, default='total', help='Data randomization method')
    parser.add_argument('--epochs', type=int, default=1, help='Number of training epochs')
    parser.add_argument('--learning-rate', type=float, default=1e-2, help='  Learning rate for optimizer')
    parser.add_argument('--num-dense-features', type=int, default=13, help=' number of dense features')
    parser.add_argument('--num-sparse-features', type=int, default=26, help=' number of sparse features')
    parser.add_argument('--embedding-dim', type=int, default=16, help='Dimension of embedding vectors')
    parser.add_argument('--embedding-op', type=str, default='sum', choices=['sum', 'mean', 'max'], help='Embedding operation')
    parser.add_argument('--bottom-mlp-sizes', type=str, default="512,256,64", help='Sizes of bottom MLP layers')
    parser.add_argument('--top-mlp-sizes', type=str, default="512,256,1", help='Sizes of top MLP layers')
    parser.add_argument('--feature-interaction-op', type=str, default='cat', choices=['dot', 'cat'], help='Feature interaction operation')
    parser.add_argument('--feature-interaction-offset', action='store_true', help='Use offset in feature interaction')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--test-num-workers', type=int, default=16, help='Number of test data loading workers')
    parser.add_argument('--local-mini-batch-size', type=int, default=8192, help='Local mini-batch size for all GPUs')
    parser.add_argument('--test-local-mini-batch-size', type=int, default=8192, help='Test Local mini-batch size for all GPUs')
    parser.add_argument('--inference-only', action='store_true', help='Inference only mode')
    parser.add_argument('--backend', type=str, default="nccl", help='Distributed backend')
    parser.add_argument('--save-model-bool', action='store_true', help='Save model after training')
    parser.add_argument('--load-model-bool', action='store_true', help='Load model before training')
    parser.add_argument('--save-path', type=str, default="/home/sjm/custom_dlrm/model_pt", help='Path to save and load the model')
    parser.add_argument('--embedding-type', type=str, default="pytorch", choices=['pytorch', 'elrec', 'ecorec', "fbttrec", "flowtt", "flowtt_no_optim", "flowtt_pt_ws", "flowtt_no_dedup", "flowtt_unique_only"], help='Embedding table type')
    parser.add_argument('--pipeline-type', type=str, default='wo', choices=['wo', 'bw', 'tw'], help='Pipeline stage')
    parser.add_argument('--nvtx', action='store_true', help='Enable NVTX profiling')
    parser.add_argument('--tt-rank', type=str, default='32,32', help='TT rank for TT embeddings')
    parser.add_argument('--num-micro-batches', type=int, default=2, help='Number of micro-batches')
    parser.add_argument('--threshold', type=float, default=0.5, help='Threshold for classification metrics')
    parser.add_argument('--optimizer-type', type=str, default='adagrad', choices=['sgd', 'adagrad'], help='Optimizer type')
    parser.add_argument('--loss-type', type=str, default='bce', choices=['bce', 'mse'], help='Loss function type')
    parser.add_argument('--bce-weights', type=str, default=None, help='Weights for BCE loss as comma-separated values')
    parser.add_argument('--offset-to-length-converter', action='store_true', help='Use offset to length converter')
    parser.add_argument('--beta', type=float, default=0.01, help='beta parameter for MixedEMB_WOPipeline')
    parser.add_argument('--log-file', type=str, default="log.txt", help='File to log training information')
    parser.add_argument('--warmup-iter', type=int, default=100, help='Number of warmup iterations before timing')
    parser.add_argument('--dataset-multiprocessing', action='store_true', help='Use multiprocessing for dataset loading')
    args = parser.parse_args()
    
    world_size = dlrm_dist.world_size
    rank = dlrm_dist.rank
    
    

    num_dense_features = args.num_dense_features
    num_sparse_features = args.num_sparse_features

    embedding_dim = args.embedding_dim
    embedding_op = args.embedding_op
    bottom_mlp_sizes = [int(args.num_dense_features)]+list_of_ints(args.bottom_mlp_sizes)+[int(args.embedding_dim)]
    top_mlp_sizes = list_of_ints(args.top_mlp_sizes)
    feature_interaction_op = args.feature_interaction_op
    
    if args.dataset_type == 'kaggle' or args.dataset_type == 'terabyte':
        embedding_cardinalities = load_kaggle_fea_counts(os.path.join(args.data_path, args.fea_count_file))  
    elif args.dataset_type == 'meta':
        # Provide some dummy or load actual cardinalities
        # In test.sh, the models use 788, etc. Meta datasets have up to 788 tables.
        # It's better to load real cardinalities here from indices_stats.pt if available
        indices_path = os.path.join(args.data_path, "num_indices_per_key.pt")
        if os.path.exists(indices_path):
            cardinalities_dict = torch.load(indices_path, map_location='cpu')
            embedding_cardinalities = [cardinalities_dict[f"f{i}"] for i in range(num_sparse_features)]
        else:
            embedding_cardinalities = [40000000] * num_sparse_features # Default fallback
    elif args.dataset_type in ['avazu', 'aliccp']:
        npz_file = os.path.join(args.data_path, args.processed_data_file)
        if os.path.exists(npz_file):
            import numpy as np
            with np.load(npz_file) as data:
                embedding_cardinalities = data['counts'].tolist()
        else:
            embedding_cardinalities = [40000000] * num_sparse_features 

    feature_interaction_offset = args.feature_interaction_offset
    global_sparse_numbers = get_global_emb_list_per_rank(num_sparse_features, world_size)
    embedding_types = [args.embedding_type for _ in range(num_sparse_features)]
    epochs = args.epochs
    learning_rate = args.learning_rate
    num_micro_batches = args.num_micro_batches
    tt_rank = list_of_ints(args.tt_rank)
    pipeline_type = args.pipeline_type
    loss_type = args.loss_type
    bce_weights = list_of_floats(args.bce_weights) if args.bce_weights else None
    bottom_mlp_param = MLPInitParameters(num_dense_features, bottom_mlp_sizes, sigmoid_layer=-1)
    embedding_layer_param = EmbeddingInitParameters(
        embedding_types=embedding_types,
        global_sparse_numbers=global_sparse_numbers,
        embedding_cardinalities=embedding_cardinalities,
        embedding_dim=embedding_dim,
        pipeline_type=pipeline_type,
        embedding_op=embedding_op,
        load_path=args.save_path,
        tt_ranks=tt_rank,
        learning_rate=learning_rate,
        num_micro_batches=num_micro_batches,
        beta=args.beta
    )

    feature_interaction_param = FeatureInteractionInitParameters(
        num_features=num_sparse_features+1,
        mode=feature_interaction_op,
        offset=feature_interaction_offset
    )
    pipeline_type = args.pipeline_type
    offset = 1 if feature_interaction_offset else 0
    top_mlp_input_dim = bottom_mlp_sizes[-1]
    if feature_interaction_op == 'dot':
        top_mlp_input_dim += ((num_sparse_features + offset + 1) * (num_sparse_features + offset)) // 2
    elif feature_interaction_op == 'cat':
        top_mlp_input_dim += num_sparse_features * embedding_dim
    else:
        raise ValueError(f"Unknown feature interaction operation: {feature_interaction_op}")
    top_mlp_param = MLPInitParameters(top_mlp_input_dim, top_mlp_sizes, sigmoid_layer=len(top_mlp_sizes)-1)
    local_emb_list = global_sparse_numbers[rank]
    if args.embedding_type == "mixed":
        local_emb_list = []
    #local_emb_list = []
     # DLRM 모델 생성
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        r0_print(f"GPUs available: {torch.cuda.device_count()}")
        dlrm_dist.setup(args.backend)

    model = DLRM(
        embedding_init_parameters=embedding_layer_param,
        bottom_mlp_init_parameters=bottom_mlp_param,
        fi_init_parameters=feature_interaction_param,
        top_mlp_init_parameters=top_mlp_param,
        nvtx_cond=args.nvtx,
    )
    if dlrm_dist.dist.is_initialized():
        model.to(dlrm_dist.rank)
        model.module_dict["bottom_mlp"] = DDP(model.module_dict["bottom_mlp"], device_ids=[dlrm_dist.rank])
        model.module_dict["top_mlp"] = DDP(model.module_dict["top_mlp"], device_ids=[dlrm_dist.rank])
        if args.embedding_type == "mixed":
            for keys in model.module_dict['embedding_layers'].module_dict["centroid_emb"].keys():
                model.module_dict['embedding_layers'].module_dict["centroid_emb"][keys] = DDP(model.module_dict['embedding_layers'].module_dict["centroid_emb"][keys], device_ids=[dlrm_dist.rank])

    if args.inference_only:
        r0_print("Starting inference...")
        if args.dataset_type in ('kaggle', 'terabyte'):
            test_data, test_loader = test_criteo_data_and_loaders(local_emb_list, args)
        elif args.dataset_type == 'meta':
            test_data, test_loader = test_meta_data_and_loaders(local_emb_list, args)
        elif args.dataset_type in ['avazu', 'aliccp']:
            import data_preprocess
            npz_path = os.path.join(args.data_path, args.processed_data_file)
            test_data, test_loader = data_preprocess.get_realworld_dataloader(
                npz_path=npz_path,
                batch_size=args.test_local_mini_batch_size * world_size if world_size > 0 else args.test_local_mini_batch_size,
                max_ind_range=args.max_ind_range,
                local_emb_list=local_emb_list,
                num_workers=args.test_num_workers,
                is_train=False,
                offset_to_length_converter=args.offset_to_length_converter
            )
        measurement = dlrm_inference(model, test_loader, args)
        r0_print("inference complete.")
    else:
        r0_print("Starting Training...")
        if args.dataset_type in ('kaggle', 'terabyte'):
            train_data, train_loader = train_criteo_data_and_loaders(local_emb_list, args)
        elif args.dataset_type == 'meta':
            train_data, train_loader = train_meta_data_and_loaders(local_emb_list, args)
        elif args.dataset_type in ['avazu', 'aliccp']:
            import data_preprocess
            npz_path = os.path.join(args.data_path, args.processed_data_file)
            train_data, train_loader = data_preprocess.get_realworld_dataloader(
                npz_path=npz_path,
                batch_size=args.local_mini_batch_size * world_size if world_size > 0 else args.local_mini_batch_size,
                max_ind_range=args.max_ind_range,
                local_emb_list=local_emb_list,
                num_workers=args.num_workers,
                is_train=True,
                offset_to_length_converter=args.offset_to_length_converter
            )
        measurement = dlrm_train(model, train_loader, args)
        r0_print("Training complete.")
    
    
    def reduce_sum(num: float, device):
        num_t = torch.tensor(num, device=device)
        dlrm_dist.dist.all_reduce(num_t, op=dlrm_dist.dist.ReduceOp.SUM)
        return num_t.item()

    def reduce_max(num: float, device):
        num_t = torch.tensor(num, device=device)
        dlrm_dist.dist.all_reduce(num_t, op=dlrm_dist.dist.ReduceOp.MAX)
        return num_t.item()

    peak_delta_mb = measurement.peak_allocated_mb - measurement.baseline_allocated_mb
    print(
        f"Rank: {rank}, Baseline Allocated Memory: {measurement.baseline_allocated_mb:.4f}MB, "
        f"Peak Allocated Memory: {measurement.peak_allocated_mb:.4f}MB, "
        f"Peak Reserved Memory: {measurement.peak_reserved_mb:.4f}MB, "
        f"Peak Delta From Baseline: {peak_delta_mb:.4f}MB, "
        f"Time per Iteration: {measurement.duration_ms:.4f}ms"
    )
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    duration = reduce_sum(measurement.duration_ms, device) / world_size
    peak_allocated_avg = reduce_sum(measurement.peak_allocated_mb, device) / world_size
    peak_allocated_sum = reduce_sum(measurement.peak_allocated_mb, device)
    peak_allocated_max = reduce_max(measurement.peak_allocated_mb, device)
    peak_reserved_max = reduce_max(measurement.peak_reserved_mb, device)
    peak_delta_max = reduce_max(peak_delta_mb, device)
    if rank == 0:
        with open(args.log_file, "w") as f:
            f.write(
                "Worst-Rank Peak Allocated Memory: "
                f"{peak_allocated_max:.4f}MB, Average Peak Allocated Memory: "
                f"{peak_allocated_avg:.4f}MB, Total Peak Allocated Memory: "
                f"{peak_allocated_sum:.4f}MB, Worst-Rank Peak Reserved Memory: "
                f"{peak_reserved_max:.4f}MB, Worst-Rank Peak Delta From Baseline: "
                f"{peak_delta_max:.4f}MB, Time per Iteration: {duration:.4f}ms\n"
            )

    # process sync
    dlrm_dist.dist.barrier()

    dlrm_dist.cleanup()
    
