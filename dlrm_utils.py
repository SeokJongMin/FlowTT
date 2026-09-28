

import os
import gzip
import pickle
from functools import lru_cache
import torch
from torch import distributed as dist
import numpy as np
import argparse
from collections import defaultdict
from torch.cuda import nvtx
from typing import Dict, List, Tuple

rank = int(os.environ.get('RANK', 0))


def suggested_tt_shapes(  # noqa C901
    n: int, d: int = 3, allow_round_up: bool = True
) -> List[int]:
    from itertools import cycle, islice
    # pyre-fixme[21]
    from scipy.stats import entropy
    from sympy.ntheory import factorint
    from sympy.utilities.iterables import multiset_partitions
    def _auto_shape(n: int, d: int = 3) -> List[int]:
        def _to_list(x: Dict[int, int]) -> List[int]:
            res = []
            for k, v in x.items():
                res += [k] * v
            return res
        p = _to_list(factorint(n))
        if len(p) < d:
            p = p + [1] * (d - len(p))
        def _roundrobin(*iterables):
            pending = len(iterables)
            nexts = cycle(iter(it).__next__ for it in iterables)
            while pending:
                try:
                    for next in nexts:
                        yield next()
                except StopIteration:
                    pending -= 1
                    nexts = cycle(islice(nexts, pending))
        def prepr(x: List[int]) -> Tuple:
            x = sorted(np.prod(_) for _ in x)  # type: ignore
            N = len(x)
            xf, xl = x[: N // 2], x[N // 2 :]
            return tuple(_roundrobin(xf, xl))
        raw_factors = multiset_partitions(p, d)
        clean_factors = [prepr(f) for f in raw_factors]  # type: ignore
        factors = list(set(clean_factors))
        # pyre-fixme[16]
        weights = [entropy(f) for f in factors]
        i = np.argmax(weights)
        return list(factors[i])
    
    def _roundup(n: int, k: int) -> int:
        return int(np.ceil(n / 10**k)) * 10**k
    if allow_round_up:
        weights = []
        for i in range(len(str(n))):
            n_i = _roundup(n, i)
            # pyre-fixme[16]
            weights.append(entropy(_auto_shape(n_i, d=d)))
        i = np.argmax(weights)
        factors = _auto_shape(_roundup(n, i), d=d)  # type: ignore
    else:
        factors = _auto_shape(n, d=d)
    return factors


def nvtx_push(msg, cond=True):
    if cond:
        nvtx.range_push(msg)


def nvtx_pop(cond=True):
    if cond:
        nvtx.range_pop()

def input_data_slice_and_to_device(X_int, X_cat, lS_ol, T, model, device, world_size, pipeline_type, num_micro_batches):
    # 데이터를 현재 GPU로 이동
    #T = T.to(device)
    #X_int = X_int.to(device)
    #lS_ol = lS_ol.to(device)
    #X_cat = [X_cat_i.to(device) for X_cat_i in X_cat]

    current_global_batch_size = T.size(0)
    if model.module_dict['embedding_layers'].config.global_batch_size != current_global_batch_size:
        model.module_dict['embedding_layers'].config.global_batch_size = current_global_batch_size
        model.module_dict['embedding_layers'].config.global_batch_size_split = make_batch_size(current_global_batch_size, world_size=world_size)
        if pipeline_type == "bw":
            assert current_global_batch_size % num_micro_batches == 0, "Global batch size must be divisible by num_micro_batches."
            current_local_batch_size = current_global_batch_size // num_micro_batches
            local_micro_batch_size_split = make_batch_size(current_local_batch_size, world_size=world_size)
            model.module_dict['embedding_layers'].config.local_micro_batch_size_split = local_micro_batch_size_split
        # else:
        #     model.module_dict['embedding_layers'].config.global_batch_size_split = current_global_batch_split
    if pipeline_type == "bw":
        current_local_micro_batch_size_split = model.module_dict['embedding_layers'].config.local_micro_batch_size_split * num_micro_batches
        chunked_X_int = X_int.split(current_local_micro_batch_size_split, dim=0)
        chunked_T = T.split(current_local_micro_batch_size_split, dim=0)
        X_int = torch.cat(chunked_X_int[rank::world_size], dim=0)
        T = torch.cat(chunked_T[rank::world_size], dim=0)
    else:
        chunked_X_int = X_int.split(model.module_dict['embedding_layers'].config.global_batch_size_split, dim=0)
        chunked_T = T.split(model.module_dict['embedding_layers'].config.global_batch_size_split, dim=0)
        X_int = chunked_X_int[rank]
        T = chunked_T[rank]
    if isinstance(X_cat, list):
        X_cat = [x.to(device) for x in X_cat]
    else:
        X_cat = X_cat.to(device)
    return X_int.to(device), X_cat, lS_ol.to(device), T.to(device)


def make_micro_batch(lS_i, lS_o, micro_batch_size):
    offset_start = 0
    for micro_batch_size_i in micro_batch_size.cumsum(0):
        offset_end = micro_batch_size_i.item() + offset_start
        micro_batch_lS_i = []
        micro_batch_lS_o = []
        for i, lS_o_i in enumerate(lS_o):
            value_start = lS_o_i[offset_start]
            value_end = lS_o_i[offset_end]
            micro_batch_lS_i.append(lS_i[i][value_start:value_end])
            micro_batch_lS_o.append(lS_o_i[offset_start:offset_end+1] - value_start)
        offset_start = offset_end
        yield micro_batch_lS_i, micro_batch_lS_o

def make_batch_size(global_batch_size, world_size):
        q_global_batch_size = global_batch_size // world_size
        r_global_batch_size = global_batch_size % world_size
        return [q_global_batch_size + (1 if r_global_batch_size > i else 0) for i in range(world_size)]

def sklearn_score(y_true, y_scores, threshold=0.5):
    """score 계산 함수"""
    from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
    y_scores_int = (y_scores >= threshold).astype(int)

    return roc_auc_score(y_true, y_scores), precision_score(y_true, y_scores_int, zero_division=0), recall_score(y_true, y_scores_int), f1_score(y_true, y_scores_int)

def r0_print(*args, **kwargs):
    if rank == 0:
        print(*args, **kwargs)

def list_of_ints(arg):
  try:
    # 쉼표를 기준으로 문자열을 분리하고, 각 항목의 공백을 제거한 뒤 정수로 변환
    return [int(x.strip()) for x in arg.split(',')]
  except ValueError:
    # 정수로 변환하는 과정에서 오류가 발생하면 에러 메시지 출력
    raise argparse.ArgumentTypeError("리스트는 쉼표로 구분된 정수여야 합니다.")

def list_of_floats(arg):
  try:
    # 쉼표를 기준으로 문자열을 분리하고, 각 항목의 공백을 제거한 뒤 부동 소수점으로 변환
    return [float(x.strip()) for x in arg.split(',')]
  except ValueError:
    # 부동 소수점으로 변환하는 과정에서 오류가 발생하면 에러 메시지 출력
    raise argparse.ArgumentTypeError("리스트는 쉼표로 구분된 부동 소수점 숫자여야 합니다.")

def load_kaggle_fea_counts(fea_count_file):
    with np.load(fea_count_file) as data:
        return data["counts"].tolist()  


@lru_cache(maxsize=None)
def _load_terabyte_fea_counts_cached(
    data_path: str,
    fea_count_file: str,
    dict_count_file: str,
):
    dict_count_path = os.path.join(data_path, dict_count_file)
    if os.path.exists(dict_count_path):
        with gzip.open(dict_count_path, "rb") as stream:
            categorical_dicts = pickle.load(stream)
        if not isinstance(categorical_dicts, list):
            raise ValueError(f"Unexpected terabyte dict payload type: {type(categorical_dicts)}")
        return tuple(len(feature_dict) for feature_dict in categorical_dicts)

    return tuple(load_kaggle_fea_counts(os.path.join(data_path, fea_count_file)))


def load_terabyte_fea_counts(
    data_path: str,
    fea_count_file: str = "train_fea_count.npz",
    dict_count_file: str = "cat_l_dict_day_23.pkl.gz",
):
    return list(_load_terabyte_fea_counts_cached(data_path, fea_count_file, dict_count_file))
    
def get_global_emb_list_per_rank(num_sparse_features, world_size):
    all_emb_list = list(range(num_sparse_features))
    if world_size > 0:
        return [all_emb_list[rank::world_size] for rank in range(world_size)]
    else:
        return [all_emb_list]
    
    
def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_model(save_dir, dp_model_dict, mp_model_dict, optimizer, last_epoch, best_avg_auc=0, best_avg_loss=0, embedding_type="pytorch"):
    """모델과 옵티마이저 상태를 지정한 디렉토리에 저장"""
    save_dir = os.path.join(save_dir, f"{embedding_type}")
    os.makedirs(save_dir, exist_ok=True)  # 디렉토리가 없으면 생성
    full_state = optimizer.state_dict()
    # param id -> group name 매핑
    pid2group = {}
    for g in full_state["param_groups"]:
        gname = g.get("name", "unnamed")
        for pid in g["params"]:
            pid2group[pid] = gname

    # 그룹별 state 모으기
    module_keys_list = list(dp_model_dict.keys()) + list(mp_model_dict.keys())
    check_module_keys = [fk in module_keys_list for fk in full_state["state"].keys()]
    grouped_states = {}
    if len(check_module_keys) > 0 and all(check_module_keys):
        for pid, state in full_state["state"].items():
            gname = pid2group.get(pid, "unnamed")
            grouped_states.setdefault(gname, {"state": {}, "param_groups": []})["state"][pid] = state

        # param_groups도 이름별로 나눠 저장
        
        for g in full_state["param_groups"]:
            gname = g.get("name", "unnamed")
            grouped_states[gname]["param_groups"].append(g)
    else:
        for g in full_state["param_groups"]:
            gname = g.get("name", "unnamed")
            grouped_states.setdefault(gname, {"state": full_state["state"], "param_groups": []})["param_groups"].append(g)

    # 그룹별로 저장
    model_state_dicts = {}
    model_state_dicts.update(mp_model_dict)
    if rank == 0:
        model_state_dicts.update(dp_model_dict)
    for gname, gstate in grouped_states.items():
        path = os.path.join(save_dir, f"{gname}.pt")
        if gname in model_state_dicts:
            torch.save({"epoch":last_epoch, "best_avg_auc": best_avg_auc, "best_avg_loss": best_avg_loss, "model_state": model_state_dicts[gname].state_dict(), "optimizer_state": gstate}, path)
            print(f"✅ Saved '{gname}.pt' to {path}")
    if dist.is_initialized() and torch.cuda.is_available():
        dist.barrier()  # 모든 프로세스가 저장을 마칠 때까지 대기

def load_model(load_dir, model, optimizer=None, map_location='cpu', embedding_type="pytorch"):
    load_dir = os.path.join(load_dir, f"{embedding_type}")
    final_opt_state = None
    if optimizer is not None:
        final_opt_state = optimizer.state_dict()
        final_opt_state['state'] = defaultdict(dict) # 비어있는 state로 시작

    best_avg_auc = []
    best_avg_loss = []
    epochs = []
    for key in model.module_dict.keys():
        if key == 'embedding_layers':
            for sub_key in model.module_dict[key].module_dict.keys():
                checkpoint_path = os.path.join(load_dir, f"{sub_key}.pt")
                if not os.path.exists(checkpoint_path):
                    raise FileNotFoundError(f"❌ Checkpoint not found: {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path, map_location=map_location)
                best_avg_auc.append(checkpoint.get("best_avg_auc", 0))
                best_avg_loss.append(checkpoint.get("best_avg_loss", 0))
                epochs.append(checkpoint.get("epoch", 0))
                if optimizer is not None:
                    final_opt_state['state'].update(checkpoint["optimizer_state"]["state"])
                model.module_dict[key].module_dict[sub_key].load_state_dict(checkpoint["model_state"])
        elif key != 'feature_interaction':
            checkpoint_path = os.path.join(load_dir, f"{key}.pt")
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"❌ Checkpoint not found: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=map_location)
            best_avg_auc.append(checkpoint.get("best_avg_auc", 0))
            best_avg_loss.append(checkpoint.get("best_avg_loss", 0))
            epochs.append(checkpoint.get("epoch", 0))
            if optimizer is not None:
                final_opt_state['state'].update(checkpoint["optimizer_state"]["state"])
            model.module_dict[key].load_state_dict(checkpoint["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(final_opt_state)
    best_avg_auc = torch.unique(torch.tensor(best_avg_auc))
    best_avg_loss = torch.unique(torch.tensor(best_avg_loss))
    epochs = torch.unique(torch.tensor(epochs))

    if best_avg_auc.numel() > 1 or best_avg_loss.numel() > 1 or epochs.numel() > 1:
        r0_print(f"⚠️ Warning: Loaded checkpoints have different best AUC or loss values: {best_avg_auc}, {best_avg_loss}, using the maximum values.")
    best_auc = best_avg_auc.item() if best_avg_auc.numel() == 1 else max(best_avg_auc)
    best_loss = best_avg_loss.item() if best_avg_loss.numel() == 1 else max(best_avg_loss)
    last_epoch = epochs.item() if epochs.numel() == 1 else max(epochs)
    r0_print(f"Model loading is complete: Best AUC {best_auc:.4f}, Best Loss {best_loss:.4f}, Last Epoch {last_epoch}")
    if dist.is_initialized() and torch.cuda.is_available():
        dist.barrier()  # 모든 프로세스가 저장을 마칠 때까지 대기
    return best_auc, best_loss, last_epoch
