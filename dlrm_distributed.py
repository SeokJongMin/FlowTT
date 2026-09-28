from threading import local
import torch
from torch.autograd import Function as F
import torch.distributed as dist
import os
from dlrm_utils import nvtx_push, nvtx_pop, make_micro_batch, make_batch_size
from typing import Callable, Dict, List, Optional, Sequence, Tuple, cast
from dataclasses import dataclass



world_size = int(os.environ.get('WORLD_SIZE', 1))
rank = int(os.environ.get('RANK', 0))
local_rank = int(os.environ.get('LOCAL_RANK', 0))

def r0_print(*args, **kwargs):
    if rank == 0:
        print(*args, **kwargs)

def cleanup():
    """프로세스 그룹 정리"""
    if dist.is_initialized():
        dist.destroy_process_group()

def setup(backend='nccl'):
    """분산 학습을 위한 프로세스 그룹 초기화"""
    if not dist.is_initialized():
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend)


def _empty_embedding_bag_output(
    embedding_module: torch.nn.Module,
    offsets: torch.Tensor,
    embedding_dim: int,
) -> torch.Tensor:
    batch_size = max(offsets.numel() - 1, 0)
    template_param = next(embedding_module.parameters(), None)
    dtype = template_param.dtype if template_param is not None else torch.float32
    output = torch.zeros(
        (batch_size, embedding_dim),
        device=offsets.device,
        dtype=dtype,
    )
    if torch.is_grad_enabled() and template_param is not None and template_param.requires_grad:
        output = output + template_param.reshape(-1)[0] * 0
    return output


def _apply_embedding_bag(
    embedding_module: torch.nn.Module,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    embedding_dim: int,
) -> torch.Tensor:
    if indices.numel() == 0:
        return _empty_embedding_bag_output(embedding_module, offsets, embedding_dim)
    return embedding_module(indices, offsets)
        

class AllToAll(F):
    @staticmethod
    def forward(ctx, input_tensor, global_batch_size, global_sparse_length, rank, nvtx_cond=False):
        """
        순전파: all_to_all을 수행합니다.
        input_tensor : (global_batch_size, local_sparse_length, embedding_dim)
        global_batch_size : 각 rank별 batch size 리스트
        global_sparse_length : 각 rank별 sparse feature 개수 리스트
        """
        
        ctx.rank = rank
        ctx.embedding_dim = input_tensor.shape[2]
        ctx.global_sparse_length = global_sparse_length
        ctx.global_batch_size = global_batch_size
        ctx.nvtx_cond = nvtx_cond

        nvtx_push("AllToAll_fwd", nvtx_cond)
        input_tensor_list = [chunked_input_tensor.contiguous() for chunked_input_tensor in input_tensor.split(global_batch_size, dim=0)]
        output_tensor_list = [input_tensor.new_empty((global_batch_size[rank], local_sparse_length, ctx.embedding_dim)) \
                              for local_sparse_length in global_sparse_length]
        dist.all_to_all(output_tensor_list, input_tensor_list)
        output_tensor = torch.cat(output_tensor_list, dim=1)
        nvtx_pop(nvtx_cond)
        
        return output_tensor

    @staticmethod
    def backward(ctx, grad_output_tensor):
        """
        역전파: 순전파와 반대 방향의 all_to_all_single을 수행합니다.
        grad_output_tensor : (local_batch_size, global_sparse_length, embedding_dim)
        global_batch_length : 각 rank별 batch size 리스트
        global_sparse_length : 각 rank별 sparse feature 개수 리스트
        """
        rank = ctx.rank
        embedding_dim = ctx.embedding_dim
        global_sparse_length = ctx.global_sparse_length
        global_batch_size = ctx.global_batch_size
        nvtx_cond = ctx.nvtx_cond

        nvtx_push("AllToAll_bwd", nvtx_cond)
        grad_output_tensor_list = [chunked_grad_output_tensor for chunked_grad_output_tensor in grad_output_tensor.split(global_sparse_length, dim=1)]
        grad_input_tensor_list = [grad_output_tensor.new_empty((local_batch_size, global_sparse_length[rank], embedding_dim)) \
                           for local_batch_size in global_batch_size]
        dist.all_to_all(grad_input_tensor_list, grad_output_tensor_list)
        grad_input_tensor = torch.cat(grad_input_tensor_list, dim=0)
        nvtx_pop(nvtx_cond)

        return grad_input_tensor, None, None, None, None

@dataclass
class WOPipelineConfig:
    local_sparse_numbers: List[int]
    global_sparse_length: List[int]
    rank: int
    embedding_dim: int
    global_batch_size: int
    global_batch_size_split: List[int]

@dataclass
class BatchWisePipelineConfig:
    local_sparse_numbers: List[int]
    global_sparse_length: List[int]
    rank: int
    embedding_dim: int
    world_size: int
    global_batch_size: int
    global_batch_size_split: List[int]
    comp_stream: torch.cuda.Stream
    comm_stream: torch.cuda.Stream
    num_micro_batches: int
    local_micro_batch_size_split: List[int]

@dataclass
class TableWisePipelineConfig:
    local_sparse_numbers: List[int]
    global_sparse_length: List[int]
    rank: int
    embedding_dim: int
    world_size: int
    global_batch_size: int
    global_batch_size_split: List[int]
    comp_stream: torch.cuda.Stream
    comm_stream: torch.cuda.Stream
    num_micro_batches: int
    local_micro_batch_size_split: List[int]

class WOPipeline(F):
    @staticmethod
    def forward(
        ctx,
        embedding_layer_module_dict: torch.nn.ModuleDict,
        lS_i: List[torch.Tensor],
        lS_o: torch.Tensor,
        config: WOPipelineConfig,
        nvtx_cond: bool = True
    ):
        """WO pipeline forward"""
        ctx.global_sparse_length = config.global_sparse_length
        ctx.rank = config.rank
        ctx.nvtx_cond = nvtx_cond
        ctx.global_batch_size_split = config.global_batch_size_split
        ctx.embedding_dim = config.embedding_dim
        V_l = []
        for i, sparse_number in enumerate(config.local_sparse_numbers):
            nvtx_push(f"embedding_fwd", nvtx_cond)
            
            lS_i_i = lS_i[i]
            lS_o_i = lS_o[i]
            EE = embedding_layer_module_dict[f"emb_{sparse_number}"]
            # assert EE is not None, f"Embedding layer for feature {sparse_number} not found in module dict."
            V_l.append(_apply_embedding_bag(EE, lS_i_i, lS_o_i, config.embedding_dim))
            nvtx_pop(nvtx_cond)
        input_tensor = torch.stack(V_l, dim=1) # (global_batch_size, num_sparse_features, embedding_dim)
        ctx.input_tensor = input_tensor
        if dist.is_initialized():
            nvtx_push("AllToAll_fwd", nvtx_cond)
            input_tensor_list = [chunked_input_tensor for chunked_input_tensor in input_tensor.split(config.global_batch_size_split, dim=0)]
            output_tensor_list = [input_tensor.new_empty((config.global_batch_size_split[rank], local_sparse_length, config.embedding_dim)) \
                                for local_sparse_length in config.global_sparse_length]
            dist.all_to_all(output_tensor_list, input_tensor_list)
            output_tensor = torch.cat(output_tensor_list, dim=1)
            nvtx_pop(nvtx_cond)
        else:
            output_tensor = input_tensor
        return  output_tensor
    @staticmethod
    def backward(ctx, grad_output_tensor):
        """WO pipeline backward"""
        global_sparse_length = ctx.global_sparse_length
        rank = ctx.rank
        nvtx_cond = ctx.nvtx_cond
        global_batch_size_split = ctx.global_batch_size_split
        embedding_dim = ctx.embedding_dim
        input_tensor = ctx.input_tensor

        if dist.is_initialized():
            nvtx_push("AllToAll_bwd", nvtx_cond)
            grad_output_tensor_list = [chunked_grad_output_tensor.contiguous() for chunked_grad_output_tensor in grad_output_tensor.split(global_sparse_length, dim=1)]
            grad_input_tensor_list = [grad_output_tensor.new_empty((local_batch_size, global_sparse_length[rank], embedding_dim)) \
                            for local_batch_size in global_batch_size_split]
            dist.all_to_all(grad_input_tensor_list, grad_output_tensor_list)
            grad_input_tensor = torch.cat(grad_input_tensor_list, dim=0)
            nvtx_pop(nvtx_cond)
        else:
            grad_input_tensor = grad_output_tensor
        nvtx_push(f"embedding_bwd", nvtx_cond)
        torch.autograd.backward(tensors=[input_tensor], grad_tensors=[grad_input_tensor], retain_graph=False)
        nvtx_pop(nvtx_cond)
        return None, None, None, None, None

class BatchWisePipeline(F):
    @staticmethod
    def forward(
        ctx,
        embedding_layer_module_dict: torch.nn.ModuleDict,
        lS_i: List[torch.Tensor],
        lS_o: torch.Tensor,
        config: BatchWisePipelineConfig,
        nvtx_cond: bool = True
    ):
        """Batch-wise pipeline forward"""
        ctx.global_sparse_length = config.global_sparse_length
        ctx.comp_stream = config.comp_stream
        ctx.comm_stream = config.comm_stream
        ctx.num_micro_batches = config.num_micro_batches
        ctx.rank = config.rank
        ctx.nvtx_cond = nvtx_cond
        global_micro_batch_size = config.global_batch_size // config.num_micro_batches
        assert config.global_batch_size % config.num_micro_batches == 0, \
            f"global batch size and local batch size should be divisible by num_micro_batches.\nBut got {config.global_batch_size} % {config.num_micro_batches} != 0"
        local_micro_batch_size_split = config.local_micro_batch_size_split
        ctx.local_micro_batch_size_split = local_micro_batch_size_split
        ctx.embedding_dim = config.embedding_dim
        output_tensor_list = []
        input_tensor_list = []
        for mb_num in range(config.num_micro_batches):
            V_l = []
            with torch.cuda.stream(config.comp_stream):
                offset_start = mb_num * global_micro_batch_size
                offset_end = (mb_num+1) * global_micro_batch_size
                for i, lS_o_i in enumerate(lS_o):
                    sparse_number = config.local_sparse_numbers[i]
                    nvtx_push(f"embedding_fwd", nvtx_cond)
                    value_start = lS_o_i[offset_start]
                    value_end = lS_o_i[offset_end]
                    micro_batch_lS_i_i = lS_i[i][value_start:value_end]
                    micro_batch_lS_o_i = lS_o_i[offset_start:offset_end+1] - value_start

                    EE = embedding_layer_module_dict[f"emb_{sparse_number}"]
                    #assert EE is not None, f"Embedding layer for feature {sparse_number} not found in module dict."
                    V_l.append(_apply_embedding_bag(EE, micro_batch_lS_i_i, micro_batch_lS_o_i, config.embedding_dim))
                    nvtx_pop(nvtx_cond)

            config.comm_stream.wait_stream(config.comp_stream)
            with torch.cuda.stream(config.comm_stream):
                nvtx_push("AllToAll_fwd", nvtx_cond)
                micro_input_tensor = torch.stack(V_l, dim=1)  # (global_micro_batch_size, num_sparse_features, embedding_dim)
                input_tensor_list.append(micro_input_tensor)
                micro_input_tensor_list = [chunked_input_tensor for chunked_input_tensor in micro_input_tensor.split(local_micro_batch_size_split, dim=0)]
                micro_output_tensor_list = [micro_input_tensor.new_empty((local_micro_batch_size_split[rank], local_sparse_length, config.embedding_dim)) \
                                    for local_sparse_length in config.global_sparse_length]
                dist.all_to_all(micro_output_tensor_list, micro_input_tensor_list)
                micro_output_tensor = torch.cat(micro_output_tensor_list, dim=1)
                output_tensor_list.append(micro_output_tensor)
                nvtx_pop(nvtx_cond)

        ctx.input_tensor_list = input_tensor_list
        config.comp_stream.wait_stream(config.comm_stream)
        output_tensor = torch.cat(output_tensor_list, dim=0)
        return output_tensor
    @staticmethod
    def backward(ctx, grad_output_tensor):
        """Batch-wise pipeline backward"""
        global_sparse_length = ctx.global_sparse_length
        comp_stream = ctx.comp_stream
        comm_stream = ctx.comm_stream
        num_micro_batches = ctx.num_micro_batches
        rank = ctx.rank
        nvtx_cond = ctx.nvtx_cond
        local_micro_batch_size_split = ctx.local_micro_batch_size_split
        input_tensor_list = ctx.input_tensor_list
        local_micro_batch_size = local_micro_batch_size_split[rank]
        embedding_dim = ctx.embedding_dim
        comm_stream.wait_stream(comp_stream)
        for mb_num in range(num_micro_batches):
            with torch.cuda.stream(comm_stream):
                nvtx_push("AllToAll_bwd", nvtx_cond)
                start = local_micro_batch_size * mb_num
                end = local_micro_batch_size * (mb_num + 1)
                micro_batch_grad_output_tensor = grad_output_tensor[start:end]
                grad_output_tensor_list = [chunked_grad_output_tensor.contiguous() for chunked_grad_output_tensor in micro_batch_grad_output_tensor.split(global_sparse_length, dim=1)]
                grad_input_tensor_list = [micro_batch_grad_output_tensor.new_empty((local_micro_batch_size, global_sparse_length[rank], embedding_dim)) \
                                    for local_micro_batch_size in local_micro_batch_size_split]
                dist.all_to_all(grad_input_tensor_list, grad_output_tensor_list)
                grad_input_tensor = torch.cat(grad_input_tensor_list, dim=0)
                nvtx_pop(nvtx_cond)
            comp_stream.wait_stream(comm_stream)
            with torch.cuda.stream(comp_stream):
                nvtx_push("embedding_bwd", nvtx_cond)
                torch.autograd.backward(tensors=[input_tensor_list[mb_num]], grad_tensors=[grad_input_tensor], retain_graph=False)
                nvtx_pop(nvtx_cond)
        return None, None, None, None, None
    

class TableWisePipeline(F):
    @staticmethod
    def forward(
        ctx,
        embedding_layer_module_dict: torch.nn.ModuleDict,
        lS_i: List[torch.Tensor],
        lS_o: torch.Tensor,
        config: BatchWisePipelineConfig,
        nvtx_cond: bool = True
    ):
        """Batch-wise pipeline forward"""
        ctx.global_sparse_length = config.global_sparse_length
        ctx.comp_stream = config.comp_stream
        ctx.comm_stream = config.comm_stream
        ctx.num_micro_batches = config.num_micro_batches
        ctx.rank = config.rank
        ctx.nvtx_cond = nvtx_cond
        global_micro_batch_size = config.global_batch_size // config.num_micro_batches
        assert config.global_batch_size % config.num_micro_batches == 0, \
            f"global batch size and local batch size should be divisible by num_micro_batches.\nBut got {config.global_batch_size} % {config.num_micro_batches} != 0"
        local_micro_batch_size_split = make_batch_size(global_micro_batch_size, config.world_size)
        ctx.local_micro_batch_size_split = local_micro_batch_size_split
        ctx.embedding_dim = config.embedding_dim
        output_tensor_list = []
        input_tensor_list = []
        for mb_num in range(config.num_micro_batches):
            V_l = []
            with torch.cuda.stream(config.comp_stream):
                offset_start = mb_num * global_micro_batch_size
                offset_end = (mb_num+1) * global_micro_batch_size
                for i, lS_o_i in enumerate(lS_o):
                    sparse_number = config.local_sparse_numbers[i]
                    nvtx_push(f"embedding_fwd", nvtx_cond)
                    value_start = lS_o_i[offset_start]
                    value_end = lS_o_i[offset_end]
                    micro_batch_lS_i_i = lS_i[i][value_start:value_end]
                    micro_batch_lS_o_i = lS_o_i[offset_start:offset_end+1] - value_start
                    
                    EE = embedding_layer_module_dict[f"emb_{sparse_number}"]
                    #assert EE is not None, f"Embedding layer for feature {sparse_number} not found in module dict."
                    V_l.append(_apply_embedding_bag(EE, micro_batch_lS_i_i, micro_batch_lS_o_i, config.embedding_dim))
                    nvtx_pop(nvtx_cond)

            config.comm_stream.wait_stream(config.comp_stream)
            with torch.cuda.stream(config.comm_stream):
                nvtx_push("AllToAll_fwd", nvtx_cond)
                micro_input_tensor = torch.stack(V_l, dim=1)  # (global_micro_batch_size, num_sparse_features, embedding_dim)
                input_tensor_list.append(micro_input_tensor)
                micro_input_tensor_list = [chunked_input_tensor for chunked_input_tensor in micro_input_tensor.split(local_micro_batch_size_split, dim=0)]
                micro_output_tensor_list = [micro_input_tensor.new_empty((local_micro_batch_size_split[rank], local_sparse_length, config.embedding_dim)) \
                                    for local_sparse_length in config.global_sparse_length]
                dist.all_to_all(micro_output_tensor_list, micro_input_tensor_list)
                micro_output_tensor = torch.cat(micro_output_tensor_list, dim=1)
                output_tensor_list.append(micro_output_tensor)
                nvtx_pop(nvtx_cond)

        ctx.input_tensor_list = input_tensor_list
        config.comp_stream.wait_stream(config.comm_stream)
        output_tensor = torch.cat(output_tensor_list, dim=0)
        return output_tensor
    @staticmethod
    def backward(ctx, grad_output_tensor):
        """Batch-wise pipeline backward"""
        global_sparse_length = ctx.global_sparse_length
        comp_stream = ctx.comp_stream
        comm_stream = ctx.comm_stream
        num_micro_batches = ctx.num_micro_batches
        rank = ctx.rank
        nvtx_cond = ctx.nvtx_cond
        local_micro_batch_size_split = ctx.local_micro_batch_size_split
        input_tensor_list = ctx.input_tensor_list
        local_micro_batch_size = local_micro_batch_size_split[rank]
        embedding_dim = ctx.embedding_dim
        comm_stream.wait_stream(comp_stream)
        for mb_num in range(num_micro_batches):
            with torch.cuda.stream(comm_stream):
                nvtx_push("AllToAll_bwd", nvtx_cond)
                start = local_micro_batch_size * mb_num
                end = local_micro_batch_size * (mb_num + 1)
                micro_batch_grad_output_tensor = grad_output_tensor[start:end]
                grad_output_tensor_list = [chunked_grad_output_tensor.contiguous() for chunked_grad_output_tensor in micro_batch_grad_output_tensor.split(global_sparse_length, dim=1)]
                grad_input_tensor_list = [micro_batch_grad_output_tensor.new_empty((local_micro_batch_size, global_sparse_length[rank], embedding_dim)) \
                                    for local_micro_batch_size in local_micro_batch_size_split]
                dist.all_to_all(grad_input_tensor_list, grad_output_tensor_list)
                grad_input_tensor = torch.cat(grad_input_tensor_list, dim=0)
                nvtx_pop(nvtx_cond)
            comp_stream.wait_stream(comm_stream)
            with torch.cuda.stream(comp_stream):
                nvtx_push("embedding_bwd", nvtx_cond)
                torch.autograd.backward(tensors=[input_tensor_list[mb_num]], grad_tensors=[grad_input_tensor], retain_graph=False)
                nvtx_pop(nvtx_cond)
        return None, None, None, None, None
