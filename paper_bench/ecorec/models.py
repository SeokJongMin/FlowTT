import copy
from typing import Dict, List, Optional, cast

import torch
import torch.nn as nn
from torchrec.models.dlrm import DenseArch, OverArch, choose, InteractionArch
from torchrec import KeyedTensor
from .costs.sharding_plan import ShardingCost, ShardingPlan
from .tt_emb import tt_emb
import numpy as np

"""
class InteractionArch(nn.Module):

    def __init__(self, num_sparse_features_list: List[int]) -> None:
        super().__init__()
        self.triu_indices_list: List[torch.Tensor] = [ torch.triu_indices(F + 1, F + 1, offset=1) for F in num_sparse_features_list]

    def forward(
        self, dense_features: torch.Tensor, sparse_features: torch.Tensor
    ) -> torch.Tensor:
        
        #Args:
        #    dense_features (torch.Tensor): an input tensor of size B X D.
        #    sparse_features (torch.Tensor): an input tensor of size B X F X D.

        #Returns:
        #    torch.Tensor: an output tensor of size B X (D + F + F choose 2).
        
        triu_indices = self.triu_indices_list
        if self.F <= 0:
            return dense_features
        (B, D) = dense_features.shape

        combined_values = torch.cat(
            (dense_features.unsqueeze(1), sparse_features), dim=1
        )

        # dense/sparse + sparse/sparse interaction
        # size B X (F + F choose 2)
        interactions = torch.bmm(
            combined_values, torch.transpose(combined_values, 1, 2)
        )
        interactions_flat = interactions[:, triu_indices[0], self.triu_indices[1]]

        return torch.cat((dense_features, interactions_flat), dim=1)
"""

class SimpleInteractionArch(nn.Module):
    """
    This is a simple interaction architecture that only concatenates the dense and sparse features for memory savings.
    """

    def __init__(self):
        super(SimpleInteractionArch, self).__init__()

    def forward(
        self, dense_features: torch.Tensor, sparse_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            dense_features (torch.Tensor): an input tensor of size B X D.
            sparse_features (torch.Tensor): an input tensor of size B X F X D.

        Returns:
            torch.Tensor: an output tensor of size B X (F * D + D).
        """

        return torch.cat(
            [sparse_features.view(sparse_features.size(0), -1), dense_features], dim=1
        )


def create_embedding_bag(name, num_embeddings, embedding_dim, tt_ranks, learning_rate, device):
    if name == "FBTT":
        from ttrec import fbtembedding as fbte
        
        emb = fbte.FBTTEmbeddingBag(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            tt_ranks=tt_ranks,
            enforce_embedding_dim=True,
            learning_rate=learning_rate,
            use_cache=True,
            cache_size=int(0.01 * num_embeddings),
            hashtbl_size=int(0.01 * num_embeddings),
        ).to(device)
    elif name == "ELRec":
        import elrec_ext.Efficient_TT.efficient_tt as elrec
        emb = elrec.Eff_TTEmbedding(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            tt_ranks=tt_ranks,
            learning_rate=learning_rate,
            device=device
        ).to(device)
    elif name == "EcoRec":
        emb = tt_emb.TTEmbeddingBag(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            tt_ranks=tt_ranks,
            enforce_embedding_dim=True,
            learning_rate=learning_rate,
        ).to(device)
    elif name == "FlashTT":
        from .flashtt.model import TTEmbeddingBagGF 
        emb = TTEmbeddingBagGF(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            tt_ranks=tt_ranks,
            learning_rate=learning_rate,
            device=device
        ).to(device)
    elif name == "PyTorch":
        emb = nn.EmbeddingBag(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            mode="sum",
            sparse=True,
            include_last_offset=True,
        ).to(device)
    else:
        raise NotImplementedError

    return emb

def change_merged_idx(orig_idices, tt_core_size, tt_core_offset , merged_tt_core_size):
    merged_idx = torch.zeros_like(orig_idices)
    tmp_mult = 1
    tmp_div = 1
    for i in range(len(tt_core_size)-1, 0, -1):
        merged_idx += ((orig_idices // tmp_div)% tt_core_size[i] + tt_core_offset[i]) * tmp_mult
        tmp_mult *= merged_tt_core_size[i]
        tmp_div *= tt_core_size[i]
        
    merged_idx += ((orig_idices // tmp_div)% tt_core_size[0] + tt_core_offset[0]) * tmp_mult
    return merged_idx

def create_merged_embedding_bag(name, local_keys , keyed_num_embeddings, embedding_dim, tt_ranks, learning_rate, device):
    total_num_embeddings = 0  
    #tt_ranks = [r//2 for r in tt_ranks] # half the rank for each cold core
    empty_tensor_len = KeyedTensor(local_keys, [1]*len(local_keys), torch.zeros(len(local_keys), device=device, dtype=torch.int16), 0)
    num_tt_cores = len(tt_ranks) + 1
    merged_tt_core_size = [0 for _ in range(num_tt_cores)]
    tt_cores_infos = KeyedTensor(local_keys, [num_tt_cores*2+1]*len(local_keys), torch.zeros(len(local_keys)*(num_tt_cores*2+1), device=device, dtype=torch.long), 0)
    cumsum_num_embeddings = KeyedTensor(local_keys, [1]*len(local_keys), torch.zeros(len(local_keys), device=device, dtype=torch.long), 0)
    for key in local_keys:
        len_emb = keyed_num_embeddings[key]
        if len_emb == 0:
            empty_tensor_len[key][0] = 1
            continue
        cumsum_num_embeddings[key][0] = total_num_embeddings
        tt_cores_infos[key][-1] = len_emb
        total_num_embeddings += len_emb

        
            
        suggested_p_shapes = tt_emb.suggested_tt_shapes(len_emb, num_tt_cores)
        for i,sps in enumerate(suggested_p_shapes):
            tt_cores_infos[key][i+num_tt_cores] = merged_tt_core_size[i]
            tt_cores_infos[key][i] = sps
            merged_tt_core_size[i] += sps
        
    num_embeddings = np.prod(np.array(merged_tt_core_size)).item()
    if name == "FBTT":
        from ttrec import fbtembedding as fbte
        
        emb = fbte.FBTTEmbeddingBag(
            tt_p_shapes =merged_tt_core_size,
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            tt_ranks=tt_ranks,
            enforce_embedding_dim=True,
            learning_rate=learning_rate,
            use_cache=False,
            cache_size=int(0.01 * total_num_embeddings),
            hashtbl_size=int(0.01 * total_num_embeddings),
        ).to(device)
    elif name == "ELRec":
        import elrec_ext.Efficient_TT.efficient_tt as elrec
        emb = elrec.Eff_TTEmbedding(
            tt_p_shapes =merged_tt_core_size,
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            tt_ranks=tt_ranks,
            learning_rate=learning_rate,
            device=device
        ).to(device)
    elif name == "EcoRec":
        emb = tt_emb.TTEmbeddingBag(
            tt_p_shapes =merged_tt_core_size,
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            tt_ranks=tt_ranks,
            enforce_embedding_dim=True,
            learning_rate=learning_rate,
        ).to(device)
    elif name == "FlashTT":
        from .flashtt.model import TTEmbeddingBagGF 
        emb = TTEmbeddingBagGF(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            tt_ranks=tt_ranks,
            learning_rate=learning_rate,
            device=device
        ).to(device)
    elif name == "PyTorch":
        
        emb = nn.EmbeddingBag(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            mode="sum",
            sparse=True,
            include_last_offset=True,
        ).to(device)
    else:
        raise NotImplementedError
    reindexing_values = torch.cat([change_merged_idx(torch.arange(tt_cores_infos[key][-1], device=device, dtype=torch.int64), tt_cores_infos[key][:num_tt_cores], tt_cores_infos[key][num_tt_cores:num_tt_cores*2],  merged_tt_core_size) for key in local_keys])
    keyed_reindexing_infos = [reindexing_values, cumsum_num_embeddings, empty_tensor_len,tt_cores_infos] #KeyedTensor(local_keys, tt_cores_infos[:,-1].tolist(), torch.cat(reindexing_values), 0)
    return emb, keyed_reindexing_infos



class Model_Meta(nn.Module):
    def __init__(self):
        super(Model_Meta, self).__init__()

    def forward(self, *args, **kwargs):
        raise RuntimeError(
            "Model_Meta is an abstract class and should not be called directly."
        )


class TTEmbeddingLayer_Meta(Model_Meta):
    def __init__(
        self,
        batch_size: int,  # local batch_size
        keyed_num_embeddings: Dict[str, int],
        embedding_dim: int,
        tt_ranks: List[int],
        learning_rate: float = 0.001,
        keys: Optional[List[str]] = None, # global keys
        tt_work_keys: Optional[
            List[str]
        ] = None,  # decide which keys to use TT, if not given, all keys are used
        tt_emb: str = "EcoRec",  # 'EcoRec', 'FBTT', 'ELRec,
        device: torch.device = torch.device("cpu"),
        # Sharding plan
        sharding_plan: Optional[ShardingPlan] = None,
        sharding_cost: Optional[ShardingCost] = None,
    ):
        super(TTEmbeddingLayer_Meta, self).__init__()

        import torch.distributed as dist

        if dist.is_initialized():
            global_rank = dist.get_rank()
            world_size = dist.get_world_size()
            local_rank = dist.get_rank() % world_size
        else:
            global_rank = 0
            world_size = 1
            local_rank = 0

        self.local_rank = local_rank
        self.global_rank = global_rank
        self.world_size = world_size

        if keys is None:
            keys = list(keyed_num_embeddings.keys())
        else:
            for key in keys:
                assert key in keyed_num_embeddings, f"{key} not in keyed_num_embeddings."

        if sharding_plan is None or sharding_cost is None:
            if world_size != 1:
                raise ValueError(
                    "sharding_plan and sharding_cost must be provided for distributed training."
                )

            sharding_plan = {0: copy.deepcopy(keys)}
            sharding_cost = {0: 0.0}
        else:
            plan_keys = []
            for ks in sharding_plan.values():
                plan_keys.extend(ks)
            plan_keys = set(plan_keys)
            if plan_keys != set(keys):
                raise ValueError("global_keys in sharding_plan and `keys` must be same.")

        self.sharding_plan: ShardingPlan = sharding_plan
        self.sharding_cost: ShardingCost = sharding_cost

        self.global_keys = keys
        self.local_keys = self.sharding_plan[local_rank]

        self.local_batch_size = batch_size
        self.global_batch_size = batch_size * world_size

        self.keyed_num_embeddings = keyed_num_embeddings
        self.tt_work_keys = tt_work_keys if tt_work_keys is not None else keys
        self.learning_rate = learning_rate
        self.embedding_dim = embedding_dim
        self.tt_ranks = tt_ranks
        self.device = device

        self.tt_emb = tt_emb


class TTEmbeddingLayer(nn.Module):
    def __init__(self, tt_embedding_layer_meta: TTEmbeddingLayer_Meta):
        super(TTEmbeddingLayer, self).__init__()
        self.embedding_meta = tt_embedding_layer_meta
        self.make_tt_embedding_layer()

    def make_tt_embedding_layer(self):
        embedding_meta = self.embedding_meta

        global_keys = embedding_meta.global_keys
        batch_size = embedding_meta.local_batch_size
        global_batch_size = embedding_meta.global_batch_size
        keyed_num_embeddings = embedding_meta.keyed_num_embeddings
        tt_work_keys = embedding_meta.tt_work_keys
        embedding_dim = embedding_meta.embedding_dim
        learning_rate = embedding_meta.learning_rate
        tt_ranks = embedding_meta.tt_ranks

        device = embedding_meta.device
        local_rank = embedding_meta.local_rank
        global_rank = embedding_meta.global_rank
        world_size = embedding_meta.world_size
        local_keys = embedding_meta.local_keys

        sharding_plan = embedding_meta.sharding_plan
        sharding_cost = embedding_meta.sharding_cost
        tt_emb = embedding_meta.tt_emb

        self.keyed_embs = {
            key: (
                create_embedding_bag(
                    tt_emb if key in tt_work_keys else "PyTorch",
                    keyed_num_embeddings[key],
                    embedding_dim,
                    tt_ranks,
                    learning_rate,
                    device,
                )
                if keyed_num_embeddings[key] != 0
                else None
            )
            for key in local_keys
        }
        check_custom_kernel_exist  = False
        check_key_idx = 0
        for key in local_keys:
            if (key in tt_work_keys) and (keyed_num_embeddings[key] != 0):
                check_custom_kernel_exist = True
                break
            check_key_idx += 1
        if check_custom_kernel_exist and tt_emb == "FlashTT":
            local_keys_tt = local_keys[check_key_idx]
            max_griddim, intermediate_result_size = self.keyed_embs[local_keys_tt].cuda_kernel.set_l2_limit(device.index)
            intermediate_buffer = torch.zeros((max_griddim, intermediate_result_size), dtype=torch.float32, device=device)
            save_task_count_per_group = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
            guest_queue_per_group = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
            unique_count_per_group = torch.zeros((max_griddim,), dtype=torch.int32, device=device)
            self.register_buffer("intermediate_buffer", intermediate_buffer)
            self.register_buffer("save_task_count_per_group", save_task_count_per_group)
            self.register_buffer("guest_queue_per_group", guest_queue_per_group)
            self.register_buffer("unique_count_per_group", unique_count_per_group)
            for key in local_keys:
                if keyed_num_embeddings[key] != 0:
                    self.keyed_embs[key].set_init_buffer(self.intermediate_buffer, self.save_task_count_per_group, self.guest_queue_per_group, self.unique_count_per_group)

        self.mp_variables = {
            "global_keys": global_keys,
            "local_keys": local_keys,
            "keyed_embs": self.keyed_embs,
            "plan": sharding_plan,
            "embedding_dim": embedding_dim,
            "global_batch_size": global_batch_size,
        }


class MergedTTEmbeddingLayer(nn.Module):
    def __init__(self, tt_embedding_layer_meta: TTEmbeddingLayer_Meta):
        super(MergedTTEmbeddingLayer, self).__init__()
        self.embedding_meta = tt_embedding_layer_meta
        self.make_tt_embedding_layer()

    def make_tt_embedding_layer(self):
        embedding_meta = self.embedding_meta

        global_keys = embedding_meta.global_keys
        batch_size = embedding_meta.local_batch_size
        global_batch_size = embedding_meta.global_batch_size
        keyed_num_embeddings = embedding_meta.keyed_num_embeddings
        tt_work_keys = embedding_meta.tt_work_keys
        embedding_dim = embedding_meta.embedding_dim
        learning_rate = embedding_meta.learning_rate
        tt_ranks = embedding_meta.tt_ranks

        device = embedding_meta.device
        local_rank = embedding_meta.local_rank
        global_rank = embedding_meta.global_rank
        world_size = embedding_meta.world_size
        local_keys = embedding_meta.local_keys

        sharding_plan = embedding_meta.sharding_plan
        sharding_cost = embedding_meta.sharding_cost
        tt_emb = embedding_meta.tt_emb

        self.merged_embs, self.keyed_reindexing_infos = create_merged_embedding_bag(
                tt_emb,
                local_keys,
                keyed_num_embeddings,
                embedding_dim,
                tt_ranks,
                learning_rate,
                device,
            )


        self.mp_variables = {
            "global_keys": global_keys,
            "local_keys": local_keys,
            "merged_embs": self.merged_embs,
            "plan": sharding_plan,
            "embedding_dim": embedding_dim,
            "global_batch_size": global_batch_size,
        }

class MLP_Meta(Model_Meta):
    def __init__(
        self,
        dense_in_features: int,
        dense_arch_layer_sizes: List[int],
        num_sparse_features: int,
        over_arch_layer_sizes: List[int],
        embedding_dim: int,
        device: torch.device,
    ):
        super(MLP_Meta, self).__init__()

        if dense_arch_layer_sizes[-1] != embedding_dim:
            raise ValueError(
                f"dense_arch_layer_sizes[-1]({dense_arch_layer_sizes[-1]}) != embedding_dim({embedding_dim})"
            )

        self.dense_in_features = dense_in_features
        self.dense_arch_layer_sizes = dense_arch_layer_sizes
        self.num_sparse_features = num_sparse_features
        self.over_arch_layer_sizes = over_arch_layer_sizes
        self.embedding_dim = embedding_dim
        self.device = device


class MLP(nn.Module):
    def __init__(self, mlp_meta: MLP_Meta):
        super(MLP, self).__init__()
        self.mlp_meta = mlp_meta
        self.make_mlps()

    def make_mlps(self):
        dense_in_features = self.mlp_meta.dense_in_features
        dense_arch_layer_sizes = self.mlp_meta.dense_arch_layer_sizes
        num_sparse_features = self.mlp_meta.num_sparse_features
        over_arch_layer_sizes = self.mlp_meta.over_arch_layer_sizes
        embedding_dim = self.mlp_meta.embedding_dim
        device = self.mlp_meta.device

        self.dense_arch = DenseArch(
            in_features=dense_in_features,
            layer_sizes=dense_arch_layer_sizes,
            device=device,
        )
        """
        self.inter_arch = InteractionArch(
             num_sparse_features=num_sparse_features,
        )
        """
        self.inter_arch = SimpleInteractionArch()

        self.over_in_features: int = num_sparse_features*embedding_dim+embedding_dim # (1 + num_sparse_features) * num_sparse_features // 2 + embedding_dim
        self.over_arch = OverArch(
            in_features=self.over_in_features,
            layer_sizes=over_arch_layer_sizes,
            device=device,
        )
        self.mlp_variables = {
            "dense_arch": self.dense_arch,
            "inter_arch": self.inter_arch,
            "over_arch": self.over_arch,
        }
"""
from .distributed.ops import all_reduce
from torchrec import KeyedJaggedTensor, KeyedTensor
class MLP_Dist_Autograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, embed_sparse, mlps, dense_batch, rtc):
        
        embed_dense = mlps.dense_arch(dense_batch)
        sparse_emb_values = embed_sparse.values().view(
            -1, len(rtc.global_keys), rtc.embedding_dim
        )
        embed_inter = mlps.inter_arch(
            dense_features=embed_dense,
            sparse_features=sparse_emb_values,
        )  # interaction arch
        logits = mlps.over_arch(embed_inter)  # over arch
        ctx.mlps = mlps
        ctx.embed_sparse = embed_sparse
        return logits

    @staticmethod
    def backward(ctx, grad_output):
        # mlp allreduce
        all_reduce(ctx.mlps.dense_arch.parameters(), reduce_grads=True)
        all_reduce(ctx.mlps.inter_arch.parameters(), reduce_grads=True)
        all_reduce(ctx.mlps.over_arch.parameters(), reduce_grads=True)

        # backward embedding
        sparse_grad_values = ctx.embed_sparse.values().grad
        assert sparse_grad_values is not None
        sparse_keyed_grad = KeyedTensor( # (b x F * d)
            keys=ctx.embed_sparse.keys(),
            length_per_key=ctx.embed_sparse.length_per_key(),
            values=sparse_grad_values,
        )

        return grad_dense_features, grad_sparse_features, None
"""