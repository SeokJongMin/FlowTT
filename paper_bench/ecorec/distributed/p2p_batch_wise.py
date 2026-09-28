from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor
from torchrec import KeyedJaggedTensor, KeyedTensor

from ..costs.sharding_plan import (KeyedCostMatrix, ShardingCost,
                                   ShardingMethod, ShardingPlan, sharding)
from ..models import MLP, TTEmbeddingLayer
from ..utils import iterate_in_micro_batches_to_device, nvtx_pop, nvtx_push, merged_iterate_in_micro_batches_to_device
from .ops import (all_reduce, p2p_embedding_all_to_all, p2p_grad_all_to_all)


@dataclass
class RuntimeContext:
    rank: int
    local_keys: List[str]
    global_keys: List[str]
    global_batch_size: int
    local_batch_size: int
    embedding_dim: int
    plan: ShardingPlan
    nvtx_cond: bool
    comp_stream: torch.cuda.Stream
    comm_stream: torch.cuda.Stream
    device: torch.device
    empty_embedding: Tensor  # an empty tensor with (global_batch_size x embedding_dim)
    loss_func: Callable
    num_micro_batches: int
    
    check_result: bool = False  # whether to check comm. OPs results
    keyed_embedding_list: Optional[List[KeyedTensor]] = None
    tensor_embedding_list: Optional[List[Tensor]] = None
    init_grad: Optional[Tensor] = None
    keyed_reindexing_infos: Optional[Tensor] = None
    p2p_list: Optional[List[int]] = None
    global_keys_len: List[int] = None
    cumsum_plan: Optional[Tensor] = None
    #group_size: int = None
    
def partial_interaction_forward(orig_tensor, new_tensor, micro_batch_size, embedding_dim):
    orig_tensor = orig_tensor.view(micro_batch_size, -1, embedding_dim)
    new_tensor = new_tensor.view(micro_batch_size, -1, embedding_dim)
    cat_tensor = torch.cat([orig_tensor, new_tensor],dim=1)
    return cat_tensor, torch.bmm(cat_tensor, torch.transpose(new_tensor,1,2))

def partial_interaction_backward(orig_grad, new_tensor, micro_batch_size, embedding_dim):
    orig_tensor = orig_tensor.view(micro_batch_size, -1, embedding_dim)
    new_tensor = new_tensor.view(micro_batch_size, -1, embedding_dim)
    cat_tensor = torch.cat([orig_tensor, new_tensor],dim=1)
    return cat_tensor, torch.bmm(cat_tensor, torch.transpose(new_tensor,1,2))

class MergedP2PBatchWisePipelineFunction:
    @staticmethod
    def forward(
        fb: KeyedJaggedTensor,
        merged_embs,
        ctx: RuntimeContext,
    ):
        
        device = ctx.device
        local_keys = ctx.local_keys
        empty_embedding = ctx.empty_embedding
        plan = ctx.plan
        nvtx_cond = ctx.nvtx_cond
        global_batch_size = ctx.global_batch_size
        local_batch_size = ctx.local_batch_size
        embedding_dim = ctx.embedding_dim
        check_result = ctx.check_result
        group_size = dist.get_world_size()#ctx.group_size
        rank = ctx.rank
        keyed_reindexing_infos = ctx.keyed_reindexing_infos
        if ctx.p2p_list is None:
            #ctx.p2p_list = [[(i+rank) % group_size, (group_size+rank-i) % group_size] for i in range(1,group_size+1)] 
            ctx.p2p_list = [(((-1)**((rank//(2-i%2)%2)))*i+rank+group_size) % group_size for i in range(1,group_size+1)] 
        p2p_list = ctx.p2p_list

        if ctx.global_keys_len is None:
            ctx.global_keys_len = [len(plan[gs]) for gs in range(group_size)]
        global_keys_len = ctx.global_keys_len
        local_keys_len = group_size#global_keys_len[rank]
        #comp_stream = ctx.comp_stream
        #comm_stream = ctx.comm_stream
        global_micro_batch_size = global_batch_size // group_size
        assert (
            local_batch_size % group_size == 0
            and global_batch_size % group_size == 0
        ), (
            "global batch size and local batch size should be divisible by group_size. "
            f"But got [{global_batch_size} / {local_batch_size}] % {group_size} != 0"
        )
        
        # for i, group_keys in enumerate(group_key_list_per_rank[rank]):
        output_embedding_list: List[Tensor] = [None for _ in range(group_size)] 
        tensor_embedding_list: List[KeyedTensor] = [None for _ in range(group_size)]
        input_record = {} if check_result else None
        nvtx_push("micro_kjt", nvtx_cond)
        chunked_micro = merged_iterate_in_micro_batches_to_device(fb, group_size,keyed_reindexing_infos, nvtx_cond, device)
        nvtx_pop(nvtx_cond)
        batch_wait = None
        prev_p2p = None
        embeddings = None
        # For debugging, avoid to use comprehension
        for p2p in p2p_list:
            #micro_kjt = micro_kjt_l[p2p]
            #start_ofs = p2p * global_micro_batch_size
            #end_ofs = (p2p + 1) * global_micro_batch_size
            #with torch.cuda.stream(comp_stream):
            #For debugging, avoid to use comprehension
            
           
            
            emb = merged_embs
            start_ofs = p2p * global_micro_batch_size
            end_ofs = (p2p + 1) * global_micro_batch_size
            empty_embedding_ = empty_embedding[start_ofs:end_ofs].clone()
            empty_embedding_.requires_grad = True
            empty_emb_out = empty_embedding_
            indices = torch.cat(chunked_micro["values"][p2p])  # (mB x f)
            #orig_indices = torch.cat(chunked_micro["values"][p2p])  # (mB x f)
            #unique, reverse = torch.unique(orig_indices, return_inverse=True)
            #reindexed_indices = keyed_reindexing_infos[0][unique]  # (mB x f)
            #sorted_indices, sorted_reverse = torch.sort(reindexed_indices, dim=0)
            """
            x_sorted, back_map = torch.sort(indices)
            uniques, sorted_inverse, counts = torch.unique_consecutive(
                x_sorted, return_inverse=True, return_counts=True
            )
            inverse = torch.empty_like(back_map)
            inverse[back_map] = sorted_inverse
            reindexing_uniques = keyed_reindexing_infos[0][uniques]
            """
            lengths = chunked_micro["lengths"][p2p]  # (mB x f)
            offsets = chunked_micro["offsets"][p2p]  # (mB x f)
            nvtx_push("reindexing", nvtx_cond)
            reindexed_indices = indices#keyed_reindexing_infos[0][indices]  # (mB x f)
            nvtx_pop(nvtx_cond)
            
            nvtx_push("fwd", nvtx_cond)
            emb_out = emb(reindexed_indices, lengths=lengths, offsets=offsets)
            #emb_out = emb(indices, lengths=lengths, offsets=offsets, uniques=reindexing_uniques, inverse=inverse, 
            #              unique_counts=counts, back_map=back_map, num_micros=local_keys_len) # (mB x f * d)
            embeddings_tensor = torch.cat([emb_out.view(global_micro_batch_size,-1),empty_emb_out.view(global_micro_batch_size,-1)],dim=1)# (mB x F * d)
            nvtx_pop(nvtx_cond)

            if check_result:
                print("check_result is True")
                assert input_record is not None
                for key in local_keys:
                    if key not in input_record: 
                        input_record[key] = []
                    input_record[key].append(embeddings_tensor) 
            
            nvtx_push("gen key tensor", nvtx_cond)
            #keyed_embeddings = KeyedTensor.from_tensor_list(
            #    list(embeddings_dict.keys()), list(embeddings_dict.values())
            #) # key, (mB x f * d)
            tensor_embedding_list[p2p] = embeddings_tensor
            nvtx_pop(nvtx_cond)
            #comm_stream.wait_stream(comp_stream)
            #with torch.cuda.stream(comm_stream):
            # All to All communication
            nvtx_push("AlltoAll", nvtx_cond)
            if batch_wait is not None:
                for w in batch_wait:
                    w.wait()
                output_embedding_list[prev_p2p] = cast(Tensor, embeddings)
            if p2p != rank:
                embeddings, batch_wait = p2p_embedding_all_to_all(
                    group_size,
                    rank,
                    p2p,
                    embeddings_tensor,
                    global_keys_len
                )  # wait for the batch to be ready
            else:
                output_embedding_list[rank] = cast(Tensor, embeddings_tensor)
            
            prev_p2p = p2p
            
            nvtx_pop(nvtx_cond)
            

        ctx.tensor_embedding_list = tensor_embedding_list

        output_embeddings = torch.cat(output_embedding_list, dim=1)  # (b x F * d)
        
        #print(f"Rank[{rank}]: output_embeddings:{output_embeddings.shape}, global_keys_len:{global_keys_len}")
        return output_embeddings

    @staticmethod
    def backward(grad_values: Tensor, ctx: RuntimeContext):
        global_keys_len = ctx.global_keys_len
        plan = ctx.plan
        nvtx_cond = ctx.nvtx_cond
        group_size = dist.get_world_size()  # ctx.group_size
        rank = ctx.rank
        embedding_dim = ctx.embedding_dim
        #comp_stream = ctx.comp_stream
        #comm_stream = ctx.comm_stream
        tensor_embedding_list = ctx.tensor_embedding_list # List[key, (mB x f * d)]
        # keyed_grads: key, (b x F * d)
        assert ctx.p2p_list is not None
        p2p_list = ctx.p2p_list
        assert tensor_embedding_list is not None
        batch_wait = None
        prev_p2p = None
        if ctx.cumsum_plan is None:
            ctx.cumsum_plan = torch.cumsum(
                torch.tensor([0] + [gkl * embedding_dim for gkl in global_keys_len], dtype=torch.int64, device=ctx.device), dim=0
            )
        cumsum_plan  = ctx.cumsum_plan
        prev_grads = None
        for p2p in p2p_list:
            
            nvtx_push("AlltoAll(bwd)", nvtx_cond)
            if batch_wait is not None:
                for w in batch_wait:
                    w.wait()
                prev_grads = cast(Tensor, out_micro_grads)
            # All to All communication
            if p2p != rank:    
                start_ofs = cumsum_plan[p2p]
                end_ofs = cumsum_plan[p2p+1]
                #with torch.cuda.stream(comm_stream):
                micro_grads_value = grad_values[:,start_ofs:end_ofs].contiguous()
                out_micro_grads, batch_wait = p2p_grad_all_to_all(
                    group_size,
                    rank,
                    p2p,
                    micro_grads_value,
                    global_keys_len
                )
            nvtx_pop(nvtx_cond)
            #comp_stream.wait_stream(comm_stream)
            #with torch.cuda.stream(comp_stream):
            
            if prev_p2p is not None:
                nvtx_push("bwd", nvtx_cond)
                embedding = tensor_embedding_list[prev_p2p]
                embedding.backward(prev_grads)
                nvtx_pop(nvtx_cond)
            else:
                nvtx_push("bwd", nvtx_cond)
                start_ofs = cumsum_plan[rank]
                end_ofs = cumsum_plan[rank+1]
                #with torch.cuda.stream(comm_stream):
                micro_grads_value = grad_values[:,start_ofs:end_ofs].contiguous()
                embedding = tensor_embedding_list[rank]
                embedding.backward(micro_grads_value)
                nvtx_pop(nvtx_cond)
            prev_p2p = p2p


class P2PBatchWisePipelineFunction:
   
    @staticmethod
    def forward(
        fb: KeyedJaggedTensor,
        keyed_embs,
        ctx: RuntimeContext,
    ):
        device = ctx.device
        local_keys = ctx.local_keys
        empty_embedding = ctx.empty_embedding
        plan = ctx.plan
        nvtx_cond = ctx.nvtx_cond
        global_batch_size = ctx.global_batch_size
        local_batch_size = ctx.local_batch_size
        embedding_dim = ctx.embedding_dim
        check_result = ctx.check_result
        group_size = dist.get_world_size()#ctx.group_size
        rank = ctx.rank
        
        if ctx.p2p_list is None:
            ctx.p2p_list = [(((-1)**((rank//(2-i%2)%2)))*i+rank+group_size) % group_size for i in range(1,group_size+1)] 
        p2p_list = ctx.p2p_list
        #comp_stream = ctx.comp_stream
        #comm_stream = ctx.comm_stream
        
        global_micro_batch_size = global_batch_size // group_size
        assert (
            local_batch_size % group_size == 0
            and global_batch_size % group_size == 0
        ), (
            "global batch size and local batch size should be divisible by group_size. "
            f"But got [{global_batch_size} / {local_batch_size}] % {group_size} != 0"
        )

        if (ctx.global_keys_len is None) or (ctx.global_keys is None):
            ctx.global_keys = []
            ctx.global_keys_len = []
            for r in range(group_size):
                ctx.global_keys_len.append(len(plan[r]))
                for key in plan[r]:
                    ctx.global_keys.append(key)
        global_keys = ctx.global_keys
        global_keys_len = ctx.global_keys_len
        # for i, group_keys in enumerate(group_key_list_per_rank[rank]):
        output_embedding_list: List[Tensor] = [None for _ in range(group_size)]
        keyed_embedding_list: List[KeyedTensor] = [None for _ in range(group_size)]
        input_record = {} if check_result else None
        micro_kjt_l = list(iterate_in_micro_batches_to_device(fb, group_size, nvtx_cond, device))
        batch_wait = None
        prev_p2p = None
        embeddings = None
        # For debugging, avoid to use comprehension
        for p2p in p2p_list:
            micro_kjt = micro_kjt_l[p2p]
            start_ofs = p2p * global_micro_batch_size
            end_ofs = (p2p + 1) * global_micro_batch_size
            #with torch.cuda.stream(comp_stream):
            #For debugging, avoid to use comprehension
            embeddings_dict = {}
            nvtx_push("embedding_fwd", nvtx_cond)
            
            for key in local_keys:
                nvtx_push("fwd(key:{})".format(key), nvtx_cond)
                emb = keyed_embs[key]
                if emb is None:
                    empty_embedding_ = empty_embedding[start_ofs:end_ofs].clone()
                    empty_embedding_.requires_grad = True
                    emb_out = empty_embedding_
                else:
                    indices = micro_kjt[key].values()
                    offsets = micro_kjt[key].offsets()
                    emb_out = emb(indices, offsets) # (mB x f * d)
                embeddings_dict[key] = emb_out
                nvtx_pop(nvtx_cond)

            if check_result:
                assert input_record is not None
                for key in local_keys:
                    if key not in input_record: 
                        input_record[key] = []
                    input_record[key].append(embeddings_dict[key]) 

            nvtx_pop(nvtx_cond)
            nvtx_push("gen key tensor", nvtx_cond)
            keyed_embeddings = KeyedTensor.from_tensor_list(
                list(embeddings_dict.keys()), list(embeddings_dict.values())
            ) # key, (mB x f * d)
            keyed_embedding_list[p2p] = keyed_embeddings
            nvtx_pop(nvtx_cond)
            #comm_stream.wait_stream(comp_stream)
            #with torch.cuda.stream(comm_stream):
            # All to All communication
            nvtx_push("AlltoAll", nvtx_cond)
            if batch_wait is not None:
                for w in batch_wait:
                    w.wait()
                output_embedding_list[prev_p2p] = cast(Tensor, embeddings)
            if p2p != rank:
                embeddings, batch_wait = p2p_embedding_all_to_all(
                    group_size,
                    rank,
                    p2p,
                    keyed_embeddings.values(),
                    global_keys_len
                )  # wait for the batch to be ready
            else:
                output_embedding_list[rank] = cast(Tensor, keyed_embeddings.values())
            prev_p2p = p2p
            nvtx_pop(nvtx_cond)

        ctx.keyed_embedding_list = keyed_embedding_list

        output_embeddings = torch.cat(output_embedding_list, dim=1)  # (b x F * d)
        
        out_keyed_embeddings = KeyedTensor(
            keys=global_keys,
            length_per_key=[embedding_dim for _ in range(len(global_keys))],
            values=output_embeddings,
            key_dim=1,
        )
        #print(f"Rank[{rank}]: output_embeddings:{output_embeddings.shape}")
        if check_result:
            for key in local_keys:
                start_ofs = rank * local_batch_size
                end_ofs = (rank + 1) * local_batch_size

                input_embedding = torch.cat(input_record[key], dim=0) # type: ignore
                assert torch.allclose(
                    input_embedding[start_ofs:end_ofs], out_keyed_embeddings[key]
                ), f"key: {key}, mean1: {input_embedding[start_ofs:end_ofs].mean()}, mean2: {out_keyed_embeddings[key].mean()}"

        return out_keyed_embeddings

    @staticmethod

    def backward(keyed_grads: KeyedTensor, ctx: RuntimeContext):
        global_keys_len = ctx.global_keys_len
        plan = ctx.plan
        nvtx_cond = ctx.nvtx_cond
        group_size = dist.get_world_size()  # ctx.group_size
        rank = ctx.rank
        embedding_dim = ctx.embedding_dim
        p2p_list = ctx.p2p_list
        #comp_stream = ctx.comp_stream
        #comm_stream = ctx.comm_stream
        keyed_embedding_list = ctx.keyed_embedding_list # List[key, (mB x f * d)]
        # keyed_grads: key, (b x F * d)
        assert keyed_embedding_list is not None
        batch_wait = None
        prev_p2p = None
        if ctx.cumsum_plan is None:
            ctx.cumsum_plan = torch.cumsum(
                torch.tensor([0] + [gkl * embedding_dim for gkl in global_keys_len], dtype=torch.int64, device=ctx.device), dim=0
            )
        cumsum_plan  = ctx.cumsum_plan
        prev_grads = None
        for p2p in p2p_list:
            
            
            if batch_wait is not None:
                for w in batch_wait:
                    w.wait()
                prev_grads = cast(Tensor, out_micro_grads)
            # All to All communication
            if p2p != rank:
                start_ofs = cumsum_plan[p2p]
                end_ofs = cumsum_plan[p2p+1]
                #with torch.cuda.stream(comm_stream):
                micro_keyed_grads = KeyedTensor(
                    keys=plan[p2p],
                    length_per_key=[embedding_dim for _ in range(len(plan[p2p]))],
                    values=keyed_grads.values()[:,start_ofs:end_ofs].contiguous(),
                )
                nvtx_push("AlltoAll(bwd)", nvtx_cond)
                out_micro_grads, batch_wait = p2p_grad_all_to_all(
                    group_size,
                    rank,
                    p2p,
                    micro_keyed_grads.values(),
                    global_keys_len
                )
                nvtx_pop(nvtx_cond)
            #comp_stream.wait_stream(comm_stream)
            #with torch.cuda.stream(comp_stream):
            
            if prev_p2p is not None:
                nvtx_push("bwd", nvtx_cond)
                embedding = keyed_embedding_list[prev_p2p].values()
                embedding.backward(prev_grads)
                nvtx_pop(nvtx_cond)
            else:
                nvtx_push("bwd", nvtx_cond)
                start_ofs = cumsum_plan[rank]
                end_ofs = cumsum_plan[rank+1]
                #with torch.cuda.stream(comm_stream):
                micro_keyed_grads = KeyedTensor(
                    keys=plan[rank],
                    length_per_key=[embedding_dim for _ in range(len(plan[rank]))],
                    values=keyed_grads.values()[:,start_ofs:end_ofs].contiguous(),
                )
                embedding = keyed_embedding_list[rank].values()
                embedding.backward(cast(Tensor, micro_keyed_grads.values()))
                nvtx_pop(nvtx_cond)
            prev_p2p = p2p
            
        



class P2PBatchWisePipelineEngine:
    @staticmethod
    def generate_plan(
        keyed_cost_matrix: KeyedCostMatrix,
        sharding_method=ShardingMethod.GREED,
    ):
        plan, costs = sharding(keyed_cost_matrix, sharding_method)

        return plan, costs

    
    @staticmethod
    def execute_batch(
        batch: Tuple[KeyedJaggedTensor, Tensor, Tensor],
        embedding_layer,
        mlps: MLP,
        ctx: RuntimeContext,
    ):

        #print("*******************P2PBatchWisePipelineEngine*********************")
        sparse_batch, dense_batch, label = batch

        embed_dense = mlps.dense_arch(dense_batch)
        if ctx.keyed_reindexing_infos is None:
            embed_sparse = P2PBatchWisePipelineFunction.forward(
                sparse_batch, embedding_layer.keyed_embs, ctx
            )  # embedding
            embed_sparse = cast(KeyedTensor, embed_sparse)  # (b x F * d)
            #embed_sparse.values().requires_grad = True
            esv = embed_sparse.values().detach()  # detach to avoid double backward
        else:
            embed_sparse = MergedP2PBatchWisePipelineFunction.forward(
                sparse_batch, embedding_layer.merged_embs, ctx
            )
            embed_sparse = cast(Tensor, embed_sparse)
            esv = embed_sparse.detach() 
            
        
        # esv.requires_grad_(True)
        #embed_sparse.values().detach().requires_grad = True
        #embed_sparse.values().retain_grad()
        sparse_emb_values = esv.view(
            -1, len(ctx.global_keys), ctx.embedding_dim
        )

        embed_inter = mlps.inter_arch(
            dense_features=embed_dense,
            sparse_features=sparse_emb_values,
        )  # interaction arch
        logits = mlps.over_arch(embed_inter)  # over arch

        if ctx.init_grad is not None:
            gradient = ctx.init_grad
        else:
            assert label.shape == logits.shape
            gradient = ctx.loss_func(logits, label)

        # logits.backward(gradient)#, retain_graph=True)
        # #logits.backward(gradient)
        # # mlp allreduce
        # all_reduce(mlps.dense_arch.parameters(), reduce_grads=True)
        # all_reduce(mlps.inter_arch.parameters(), reduce_grads=True)
        # all_reduce(mlps.over_arch.parameters(), reduce_grads=True)

        # # backward embedding
        # sparse_grad_values = esv.grad
        # assert sparse_grad_values is not None
        
        # if ctx.keyed_reindexing_infos is None:
        #     sparse_keyed_grad = KeyedTensor( # (b x F * d)
        #     keys=embed_sparse.keys(),
        #     length_per_key=embed_sparse.length_per_key(),
        #     values=sparse_grad_values,
        #     )
        #     P2PBatchWisePipelineFunction.backward(sparse_keyed_grad, ctx)
        # else:
        #     MergedP2PBatchWisePipelineFunction.backward(sparse_grad_values, ctx)