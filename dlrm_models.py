import torch
import torch.nn as nn
import torch.distributed as dist
import dlrm_distributed as dlrm_dist
from typing import Callable, Dict, List, Optional, Sequence, Tuple, cast
from dlrm_utils import suggested_tt_shapes, r0_print, nvtx_push, nvtx_pop
import numpy as np
from dataclasses import dataclass
import os

@dataclass
class MLPInitParameters:
    input_dim: int
    layer_sizes: List[int]
    sigmoid_layer: int = -1


@dataclass
class EmbeddingInitParameters:
    embedding_types: List[str]
    global_sparse_numbers: List[List[int]]
    embedding_cardinalities: List[int]
    embedding_dim: int
    pipeline_type: str = "wo"
    embedding_op: str = 'sum'
    load_path: Optional[str] = None
    tt_ranks: Optional[List[int]] = None
    learning_rate: Optional[float] = None
    num_micro_batches: Optional[int] = 1
    beta: float = 0.5


@dataclass
class FeatureInteractionInitParameters:
    num_features: int
    mode: str
    offset: bool = False


class MLP(nn.Module):
    def __init__(self, mlp_init_parameters: MLPInitParameters, nvtx_cond: bool = False):
        super(MLP, self).__init__()
        layers = []
        self.nvtx_cond = nvtx_cond
        current_dim = mlp_init_parameters.input_dim
        for i, size in enumerate(mlp_init_parameters.layer_sizes):
            LL = nn.Linear(current_dim, size)
            mean = 0.0  # std_dev = np.sqrt(variance)
            std_dev = np.sqrt(2 / (size + current_dim))  # np.sqrt(1 / size) # np.sqrt(1 / current_dim)
            W = np.random.normal(mean, std_dev, size=(size, current_dim)).astype(np.float32)
            std_dev = np.sqrt(1 / size)  # np.sqrt(2 / (size + 1))
            bt = np.random.normal(mean, std_dev, size=size).astype(np.float32)
            # approach 1
            LL.weight.data = torch.tensor(W, requires_grad=True)
            LL.bias.data = torch.tensor(bt, requires_grad=True)
            layers.append(LL)
            if i != mlp_init_parameters.sigmoid_layer:
                layers.append(nn.ReLU())
            else:
                layers.append(nn.Sigmoid())
            current_dim = size
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        nvtx_push("MLP_fwd", self.nvtx_cond)
        output = self.mlp(x)
        nvtx_pop(self.nvtx_cond)
        return output

class EmbeddingBagLayer(nn.Module):
    @staticmethod
    def create_embedding_bag(embedding_type, num_embeddings, embedding_dim, embedding_op, tt_ranks, learning_rate, device):
        if(num_embeddings == 0):
            emb = nn.EmbeddingBag(
                num_embeddings=1,
                embedding_dim=embedding_dim,
                mode=embedding_op,
                sparse=True,
                include_last_offset=True,
            ).to(device)
        else:
            
            if embedding_type == "fbttrec":
                from embedding_kernels.fbttrec.ttrec import fbtembedding as fbte
                emb = fbte.FBTTEmbeddingBag(
                    num_embeddings=num_embeddings,
                    embedding_dim=embedding_dim,
                    tt_ranks=tt_ranks,
                    enforce_embedding_dim=True,
                    learning_rate=learning_rate,
                    use_cache=False,
                    cache_size=int(0.01 * num_embeddings),
                    hashtbl_size=int(0.01 * num_embeddings),
                ).to(device)
            elif embedding_type == "elrec":
                from embedding_kernels.elrec import efficient_tt as elrec
                emb = elrec.Eff_TTEmbedding(
                    num_embeddings=num_embeddings,
                    embedding_dim=embedding_dim,
                    tt_ranks=tt_ranks,
                    learning_rate=learning_rate,
                    device=device
                ).to(device)
            elif embedding_type == "ecorec":
                from embedding_kernels.ecorec import tt_emb
                emb = tt_emb.TTEmbeddingBag(
                    num_embeddings=num_embeddings,
                    embedding_dim=embedding_dim,
                    tt_ranks=tt_ranks,
                    enforce_embedding_dim=True,
                    learning_rate=learning_rate,
                ).to(device)
            elif embedding_type == "pytorch":
                emb = nn.EmbeddingBag(
                    num_embeddings=num_embeddings,
                    embedding_dim=embedding_dim,
                    mode=embedding_op,
                    sparse=True,
                    include_last_offset=True,
                ).to(device)
                nn.init.xavier_uniform_(emb.weight.data)
            elif embedding_type == "flowtt":
                from embedding_kernels.flowtt.model import TTEmbeddingBagGF
                emb = TTEmbeddingBagGF(
                    num_embeddings=num_embeddings,
                    embedding_dim=embedding_dim,
                    tt_ranks=tt_ranks,
                    learning_rate=learning_rate,
                    device=device,
                ).to(device)
            elif embedding_type == "flowtt_no_optim":
                from embedding_kernels.flowtt_no_optim.model import TTEmbeddingBagGF
                emb = TTEmbeddingBagGF(
                    num_embeddings=num_embeddings,
                    embedding_dim=embedding_dim,
                    tt_ranks=tt_ranks,
                    learning_rate=learning_rate,
                    device=device,
                ).to(device)
            elif embedding_type == "flowtt_pt_ws":
                from embedding_kernels.flowtt_pt_ws.model import TTEmbeddingBagGF
                emb = TTEmbeddingBagGF(
                    num_embeddings=num_embeddings,
                    embedding_dim=embedding_dim,
                    tt_ranks=tt_ranks,
                    learning_rate=learning_rate,
                    device=device,
                ).to(device)
            elif embedding_type == "flowtt_no_dedup":
                from embedding_kernels.flowtt_no_dedup.model import TTEmbeddingBagGF
                emb = TTEmbeddingBagGF(
                    num_embeddings=num_embeddings,
                    embedding_dim=embedding_dim,
                    tt_ranks=tt_ranks,
                    learning_rate=learning_rate,
                    device=device,
                ).to(device)
            elif embedding_type == "flowtt_unique_only":
                from embedding_kernels.flowtt_unique_only.model import TTEmbeddingBagGF
                emb = TTEmbeddingBagGF(
                    num_embeddings=num_embeddings,
                    embedding_dim=embedding_dim,
                    tt_ranks=tt_ranks,
                    learning_rate=learning_rate,
                    device=device,
                ).to(device)
            else:
                raise NotImplementedError
        return emb

    def __init__(self, embedding_init_parameters:EmbeddingInitParameters, nvtx_cond: bool = False):
        super(EmbeddingBagLayer, self).__init__()
        self.module_dict = nn.ModuleDict()
        self.rank = dlrm_dist.local_rank
        self.world_size = dlrm_dist.world_size
        self.device = torch.device(f'cuda:{self.rank}' if torch.cuda.is_available() else 'cpu')
        self.pipeline_type = embedding_init_parameters.pipeline_type
        self.embedding_dim = embedding_init_parameters.embedding_dim
        self.nvtx_cond = nvtx_cond
        if self.pipeline_type == "wo":
            self.config = dlrm_dist.WOPipelineConfig(
                local_sparse_numbers=embedding_init_parameters.global_sparse_numbers[self.rank],
                global_sparse_length=[len(local_sparse_number) for local_sparse_number in embedding_init_parameters.global_sparse_numbers],
                rank=self.rank,
                embedding_dim=self.embedding_dim,
                global_batch_size=0,
                global_batch_size_split=[],
            )
            self.pipeline_engine = dlrm_dist.WOPipeline.apply
        elif self.pipeline_type == "bw":
            self.config = dlrm_dist.BatchWisePipelineConfig(
                local_sparse_numbers=embedding_init_parameters.global_sparse_numbers[self.rank],
                global_sparse_length=[len(local_sparse_number) for local_sparse_number in embedding_init_parameters.global_sparse_numbers],
                rank=self.rank,
                embedding_dim=self.embedding_dim,
                global_batch_size=0,
                global_batch_size_split=[],
                world_size=self.world_size,
                comp_stream=torch.cuda.current_stream(self.device),
                comm_stream=torch.cuda.Stream(self.device),
                num_micro_batches=embedding_init_parameters.num_micro_batches,
                local_micro_batch_size_split=[],
            )
            self.pipeline_engine = dlrm_dist.BatchWisePipeline.apply
        elif self.pipeline_type == "tw":
            self.config = dlrm_dist.TableWisePipelineConfig(
                local_sparse_numbers=embedding_init_parameters.global_sparse_numbers[self.rank],
                global_sparse_length=[len(local_sparse_number) for local_sparse_number in embedding_init_parameters.global_sparse_numbers],
                rank=self.rank,
                embedding_dim=self.embedding_dim,
                world_size=self.world_size,
                global_batch_size=0,
                global_batch_size_split=[],
                comp_stream=torch.cuda.current_stream(self.device),
                comm_stream=torch.cuda.Stream(self.device),
                num_micro_batches=embedding_init_parameters.num_micro_batches,
                local_micro_batch_size_split=[],
            )
            self.pipeline_engine = dlrm_dist.TableWisePipeline.apply
        else:
            raise NotImplementedError
        check_custom_kernel_exist = False
        sample_key = None
        kernel_name = "flowtt"
        for i in embedding_init_parameters.global_sparse_numbers[self.rank]:
            assert embedding_init_parameters.embedding_cardinalities[i] >= 0, f"EMB LEN: {embedding_init_parameters.embedding_cardinalities[i]}, Each embedding table must have at least one entry."
            
            if embedding_init_parameters.embedding_types[i][:len(kernel_name)] == kernel_name and not check_custom_kernel_exist:
                p_shapes = suggested_tt_shapes(embedding_init_parameters.embedding_cardinalities[i], len(embedding_init_parameters.tt_ranks)+1)
                q_shapes = suggested_tt_shapes(embedding_init_parameters.embedding_dim, len(embedding_init_parameters.tt_ranks)+1)
                full_tt_ranks = [1] + embedding_init_parameters.tt_ranks + [1]
                # total_emb_size = sum(p_shapes[i]*q_shapes[i]*full_tt_ranks[i]*full_tt_ranks[i+1] for i in range(len(embedding_init_parameters.tt_ranks)+1))
                # if  total_emb_size >= embedding_init_parameters.embedding_cardinalities[i] * embedding_init_parameters.embedding_dim:
                #     # r0_print(f"Warning: The total size of TT cores ({total_emb_size}) is larger than the size of the original embedding table ({embedding_init_parameters.embedding_cardinalities[i] * embedding_init_parameters.embedding_dim}). Consider reducing tt_ranks or using a different embedding type.")
                #     embedding_init_parameters.embedding_types[i] = "pytorch"
                check_custom_kernel_exist = True
                sample_key = f"emb_{i}"

            self.module_dict[f"emb_{i}"] = EmbeddingBagLayer.create_embedding_bag(
                embedding_type=embedding_init_parameters.embedding_types[i],
                num_embeddings=embedding_init_parameters.embedding_cardinalities[i],
                embedding_dim=embedding_init_parameters.embedding_dim,
                embedding_op=embedding_init_parameters.embedding_op,
                tt_ranks=embedding_init_parameters.tt_ranks,
                learning_rate=embedding_init_parameters.learning_rate,
                device=self.device
            )
        #save_unique_I12, lock, atomic_counter
        if check_custom_kernel_exist:
            max_griddim, intermediate_result_size = self.module_dict[sample_key].cuda_kernel.set_l2_limit(self.device.index)
            intermediate_buffer = torch.zeros((max_griddim, intermediate_result_size), dtype=torch.float32, device=self.device)
            save_unique_I12 = torch.zeros((max_griddim,), dtype=torch.int32, device=self.device)
            lock = torch.zeros((max_griddim,), dtype=torch.int32, device=self.device)
            atomic_counter = torch.zeros((max_griddim,), dtype=torch.int32, device=self.device)
            self.register_buffer("intermediate_buffer", intermediate_buffer)
            self.register_buffer("save_unique_I12", save_unique_I12)
            self.register_buffer("lock", lock)
            self.register_buffer("atomic_counter", atomic_counter)
            for i in embedding_init_parameters.global_sparse_numbers[self.rank]:
                if embedding_init_parameters.embedding_types[i][:len(kernel_name)] == kernel_name and embedding_init_parameters.embedding_cardinalities[i] > 0:
                    self.module_dict[f"emb_{i}"].set_init_buffer(self.intermediate_buffer, self.save_unique_I12, self.lock, self.atomic_counter)
        
    
    
    def forward(self, lS_i, lS_o=None, lS_l=None):
        if lS_o is None:
            lS_o = torch.cat([lS_l.new_zeros((1, lS_l.size(1))), lS_l.cumsum(dim=0)], dim=0)

        nvtx_push("EmbeddingBagLayer_fwd", self.nvtx_cond)
        output_tensor = self.pipeline_engine(self.module_dict, lS_i, lS_o, self.config, self.nvtx_cond)
        nvtx_pop(self.nvtx_cond)
        return output_tensor
        


class FeatureInteraction(nn.Module):
    def __init__(self, fi_init_parameters: FeatureInteractionInitParameters, nvtx_cond: bool = False):
        super(FeatureInteraction, self).__init__()
        self.mode = fi_init_parameters.mode
        self.nvtx_cond = nvtx_cond
        self.register_buffer("upri", torch.triu_indices(fi_init_parameters.num_features, fi_init_parameters.num_features, offset=0 if fi_init_parameters.offset else 1))

    def forward(self, dense_features, sparse_embeddings):
        nvtx_push("FeatureInteraction_fwd", self.nvtx_cond)
        dense_sparse_cat = torch.cat([dense_features.unsqueeze(1), sparse_embeddings], dim=1)
        output = None
        if self.mode == 'dot':
            int_result = torch.bmm(dense_sparse_cat, dense_sparse_cat.transpose(1,2))
            output = torch.cat([dense_features, int_result[:, self.upri[0], self.upri[1]]], dim=1)
        elif self.mode == 'cat':
            output = dense_sparse_cat.view(dense_features.size(0), -1)
        else:
            raise ValueError(f"Unknown interaction mode: {self.mode}")
        nvtx_pop(self.nvtx_cond)
        return output


class DLRM(nn.Module):
    def __init__(self, bottom_mlp_init_parameters: MLPInitParameters,
                    embedding_init_parameters: EmbeddingInitParameters,
                    fi_init_parameters: FeatureInteractionInitParameters,
                    top_mlp_init_parameters: MLPInitParameters,
                    nvtx_cond: bool = False):
        super(DLRM, self).__init__()
        self.pipeline_type = embedding_init_parameters.pipeline_type
        self.num_micro_batches = embedding_init_parameters.num_micro_batches
        # --- Bottom Part ---
        # 연속 피처를 위한 Bottom MLP
        self.nvtx_cond = nvtx_cond
        self.module_dict = nn.ModuleDict()
        self.module_dict['bottom_mlp'] = MLP(bottom_mlp_init_parameters, nvtx_cond=nvtx_cond)
        self.module_dict['embedding_layers'] = EmbeddingBagLayer(embedding_init_parameters, nvtx_cond=nvtx_cond)

        self.module_dict["feature_interaction"] = FeatureInteraction(fi_init_parameters, nvtx_cond=nvtx_cond)
        # 상호작용 후 피처를 처리할 Top MLP
        self.module_dict['top_mlp'] = MLP(top_mlp_init_parameters, nvtx_cond=nvtx_cond)

    def switch_nvtx_cond(self, nvtx_cond: bool):
        for module in self.module_dict.values():
            if hasattr(module, 'nvtx_cond'):
                module.nvtx_cond = nvtx_cond

    def forward(self, dense_x:torch.Tensor, lS_i:List[torch.Tensor], lS_o:torch.Tensor=None, lS_l:torch.Tensor=None):
        # dense_x: (batch_size, num_dense_features)
        # sparse_x: (batch_size, num_sparse_features)
    
        # 1. Bottom MLP와 Embedding 처리
        assert lS_i is not None, "Input indices tensor lS_i cannot be None."
        assert (lS_o is not None) or (lS_l is not None), "Either lS_o or lS_l must be provided."
        nvtx_push("Total_fwd", self.nvtx_cond)
        dense_features = self.module_dict['bottom_mlp'](dense_x)
        sparse_features = self.module_dict['embedding_layers'](lS_i, lS_o, lS_l)
        interacted_features = self.module_dict["feature_interaction"](dense_features, sparse_features)
        logits = self.module_dict['top_mlp'](interacted_features)

        # Sigmoid를 통과시켜 0과 1 사이의 확률값으로 변환
        # BCEWithLogitsLoss를 사용하면 모델 출력에서 sigmoid를 적용할 필요가 없습니다.
        nvtx_pop(self.nvtx_cond)
        return logits.squeeze()