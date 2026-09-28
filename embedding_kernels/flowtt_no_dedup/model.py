
import os
import ctypes
from typing import Dict, List, Optional, Tuple, cast
import numpy as np
import torch
from torch import Tensor, device, nn
from torch.autograd import Function
# from tt_util import suggested_tt_shapes, import_kernel_module
from typing import Dict, List, Tuple
import sys
import importlib
import subprocess
from pathlib import Path
import torch.distributed as dist
from typing import List, Tuple, Dict
from torch.cuda import nvtx
#import flashtt_cuda_kernel_32_32_32
def r0_print(*args, **kwargs):
    """
    PyTorch 분산 환경에서 rank 0인 경우에만 print를 실행하는 함수.
    """
    # 2.1. 분산 환경이 초기화되었는지 확인
    if dist.is_initialized():
        # 2.2. 현재 프로세스의 글로벌 rank를 가져옴
        current_rank = dist.get_rank()
        
        # 2.3. rank가 0일 때만 print 호출
        if current_rank == 0:
            print(*args, **kwargs, flush=True)
    else:
        # 분산 환경이 초기화되지 않은 경우 (단일 GPU/CPU 환경)는 무조건 출력
        print(*args, **kwargs, flush=True)

def _preload_torch_shared_libraries(torch_lib_paths: List[str]) -> None:
    rtld_global = getattr(ctypes, "RTLD_GLOBAL", getattr(os, "RTLD_GLOBAL", 0))
    lib_names = (
        "libc10.so",
        "libc10_cuda.so",
        "libtorch_cpu.so",
        "libtorch_cuda.so",
        "libtorch_python.so",
    )
    for lib_dir in torch_lib_paths:
        for lib_name in lib_names:
            lib_path = os.path.join(lib_dir, lib_name)
            if not os.path.exists(lib_path):
                continue
            try:
                ctypes.CDLL(lib_path, mode=rtld_global)
            except OSError:
                # Some libraries are optional across PyTorch builds. Defer hard failures
                # to the extension import path where the missing dependency is explicit.
                continue


def _configure_torch_runtime() -> None:
    try:
        import torch.utils.cpp_extension
    except ImportError:
        r0_print("Torch not found, skipping LD_LIBRARY_PATH update.")
        return

    torch_lib_paths = list(torch.utils.cpp_extension.library_paths())
    current_entries = [entry for entry in os.environ.get("LD_LIBRARY_PATH", "").split(":") if entry]
    new_entries = [path for path in torch_lib_paths if path not in current_entries]
    if new_entries:
        os.environ["LD_LIBRARY_PATH"] = ":".join(new_entries + current_entries)
        r0_print(f"Updated LD_LIBRARY_PATH for child processes: {':'.join(new_entries)}")

    _preload_torch_shared_libraries(torch_lib_paths)


_configure_torch_runtime()

def build_version(version_name: str, kernel_base_path: str = os.path.dirname(os.path.abspath(__file__))):
    r0_print(f"--- 1. {version_name} 버전 빌드 시작 ---")
    
    build_dir = f"build_{version_name}"
    my_env = os.environ.copy()
    my_env["BUILD_VERSION"] = version_name
    my_env["MKL_THREADING_LAYER"] = "GNU"
    setup_py_path = os.path.join(kernel_base_path, "setup.py")
    build_lib_path = os.path.join(kernel_base_path, build_dir)
    
    command = [
        sys.executable,
        setup_py_path, # "setup.py" 대신 전체 경로 사용
        "build_ext",
        "--build-lib", build_lib_path
    ]
    
    r0_print(f"실행 명령어: {' '.join(command)}")
    r0_print(f"환경 변수: BUILD_VERSION={version_name}")
    r0_print(f"작업 디렉토리(cwd): {kernel_base_path}") # <-- 추가된 로그

    try:
        subprocess.run(
            command, 
            env=my_env, 
            check=True, 
            text=True,
            capture_output=True,
            cwd=kernel_base_path  # ★★★ 핵심 추가 ★★★
                                  # setup.py가 이 디렉토리에서 실행됩니다.
        )
        
        #r0_print(f"--- 2. {version_name} 빌드 성공! (결과: {build_dir}) ---")
        
    except subprocess.CalledProcessError as e:
        # ... (이하 동일) ...
        r0_print(f"--- 2. {version_name} 빌드 실패! ---")
        r0_print("STDOUT:")
        r0_print(e.stdout)
        r0_print("STDERR:")
        r0_print(e.stderr)
    except FileNotFoundError:
        r0_print(f"오류: '{setup_py_path}'를 찾을 수 없습니다.")

def import_kernel_module(version_to_use_list: List[int], kernel_base_path: str = os.path.dirname(os.path.abspath(__file__))):

    version_to_use = '_'.join(map(str, version_to_use_list))
    # r0_print(f"--- 런타임에 vector dimension={version_to_use_list[0]}, ranks={version_to_use_list[1:]} 버전을 로드합니다. ---")
    
    build_dir = f"build_{version_to_use}" 
    build_path = os.path.join(kernel_base_path, build_dir)
    
    # [개선] append보다 insert(0)가 우선순위가 높아 더 안전합니다.
    if build_path not in sys.path:
        sys.path.insert(0, build_path)
        
    kernel_name = kernel_base_path.split('/')[-1]
    module_name_str = f"{kernel_name}_{version_to_use}" 
    
    try:
        # 1. 첫 번째 임포트 시도
        kernel_lib = importlib.import_module(module_name_str)
        #r0_print(f"성공적으로 임포트 (캐시된 모듈): {kernel_lib}") 
        
    except ImportError as e:
        r0_print(f"'{module_name_str}' 모듈을 찾는 데 실패했습니다. 빌드를 시도합니다.")
        r0_print(f"(원인: {e})")
        
        # 2. 빌드
        if torch.distributed.is_initialized():
            my_rank = torch.distributed.get_rank()  #
            if my_rank == 0:
                build_version(version_to_use, kernel_base_path) 
            torch.distributed.barrier()
        else:
            build_version(version_to_use, kernel_base_path)
        
        # 3. ★★★ 핵심 해결책 ★★★
        # 빌드 후 파일 시스템이 변경되었음을 importlib에 알립니다.
        r0_print("빌드 완료. 임포트 캐시를 무효화합니다.")
        importlib.invalidate_caches() 
        
        # 4. 캐시 무효화 후 다시 임포트 시도
        try:
            kernel_lib = importlib.import_module(module_name_str)
            r0_print(f"성공적으로 임포트 (빌드 후): {kernel_lib}")
        except ImportError as e2:
            r0_print(f"빌드 후에도 '{module_name_str}' 모듈 임포트에 실패했습니다.")
            r0_print(f"build_path '{build_path}'에 .so 파일이 정확히 생성되었는지,")
            r0_print(f"setup.py의 'name'이 '{module_name_str}'와 일치하는지 확인하세요.")
            r0_print(f"오류: {e2}")
            raise e2 # 재시도에도 실패하면 에러를 다시 발생시킴
            
    return kernel_lib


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



class TTEmbeddingBag_Function(Function):
    @staticmethod
    def forward(ctx, indices, offsets, lengths, module, *tt_cores):
        # *tt_cores는 오직 Autograd 엔진이 그래프를 연결하도록 유도하는 역할입니다.
        nvtx.range_push("gen uniques indices, offsets and inverse")
        I123, unique_offsets, flag, reduce_offsets, reduce_unique_indices, sorted_batch_indices = module.indices_to_mixed_radix(indices, offsets, lengths)
        ctx.save_for_backward(I123[0], I123[1], unique_offsets, flag, reduce_offsets, reduce_unique_indices, sorted_batch_indices, *tt_cores)
        ctx.intermediate_buffer = module.intermediate_buffer
        ctx.tt_p_shapes_1 = module.tt_p_shapes[1].item()
        ctx.tt_core_dims = module.tt_core_dims
        ctx.save_unique_I12 = module.save_unique_I12
        ctx.lock = module.lock
        ctx.atomic_counter = module.atomic_counter
        ctx.learning_rate = module.learning_rate
        ctx.cuda_kernel = module.cuda_kernel
        
        if offsets is not None:
            batch_len = len(offsets) - 1
        else:
            assert lengths is not None
            batch_len = len(lengths)
            
        out_buffer = indices.new_zeros((batch_len, module.embedding_dim), dtype=torch.float32)
        nvtx.range_pop()
        nvtx.range_push("tt_lookup forward")
        ctx.cuda_kernel.tt_lookup_forward(
            ctx.intermediate_buffer,
            ctx.tt_p_shapes_1,
            list(tt_cores),
            I123,
            unique_offsets,
            reduce_offsets,
            reduce_unique_indices,
            sorted_batch_indices,
            ctx.save_unique_I12,
            ctx.lock,
            ctx.atomic_counter,
            out_buffer
        )
        nvtx.range_pop()
        return out_buffer

    @staticmethod
    def backward(ctx, grad_output):
        nvtx.range_push("tt_lookup backward")
        # [FIX] the CUDA kernel indexes batch_gradient with a fixed row stride (= embedding_dim);
        # autograd hands us a non-contiguous view when the embedding output was torch.cat/stack-ed
        # (DLRM feature interaction), which silently misaligns every gradient row.
        grad_output = grad_output.contiguous()
        saved = ctx.saved_tensors
        I12, I3, unique_offsets, flag, reduce_offsets, reduce_unique_indices, sorted_batch_indices = saved[:7]
        I123 = [I12, I3]
        tt_cores_list = list(saved[7:])
        
        # Fused Optimizer 패턴: C++ Backward 커널에서 module.learning_rate를 받아 
        # In-place로 weight update를 직접 수행하는 것으로 보입니다.
        ctx.cuda_kernel.tt_lookup_backward(
            ctx.intermediate_buffer,
            ctx.tt_p_shapes_1,
            ctx.tt_core_dims,
            tt_cores_list,
            I123,
            unique_offsets,
            flag,
            reduce_offsets,
            reduce_unique_indices,
            sorted_batch_indices,
            ctx.save_unique_I12,
            ctx.lock,
            ctx.atomic_counter,
            grad_output,
            ctx.learning_rate
        )
        
        # PyTorch 엔진으로 반환할 Gradient 튜플 작성
        # forward의 인자: (indices, offsets, lengths, module, *tt_cores)
        # 1. indices, offsets, lengths: 미분 불가이므로 None
        # 2. module: Tensor가 아니므로 None
        # 3. *tt_cores: C++ 커널에서 직접 Update를 수행했으므로 (Fused Optimizer),
        #               PyTorch Optimizer가 이중으로 업데이트하지 않도록 None 반환.
        num_cores = len(tt_cores_list)
        nvtx.range_pop()
        return (None, None, None, None) + (None,) * num_cores


class TTEmbeddingBagGF(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        tt_ranks: List[int],  # [r1, r2], full_tt_ranks = [1, r1, r2, 1]
        tt_p_shapes: Optional[List[int]] = None,
        tt_q_shapes: Optional[List[int]] = None,
        optimizer: str = "SGD",
        learning_rate: float = 0.1,
        eps: float = 1.0e-10,
        sparse: bool = True,
        weight_dist: str = "normal",
        device: torch.device = torch.device("cuda"),
        enforce_embedding_dim: bool = False,
        kernel_parents_path: str = os.path.dirname(os.path.abspath(__file__)),
    ) -> None:
        super(TTEmbeddingBagGF, self).__init__()
        assert torch.cuda.is_available()

        assert num_embeddings > 0
        assert embedding_dim > 0

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.num_tt_core = len(tt_ranks) + 1
        full_tt_ranks = [1] + tt_ranks + [1]
        self.sparse = sparse
        self.eps = eps

        tt_p_shapes = (
            suggested_tt_shapes(num_embeddings, self.num_tt_core)
            if tt_p_shapes is None
            else tt_p_shapes
        )
        tt_q_shapes = (
            suggested_tt_shapes(
                embedding_dim, self.num_tt_core, not enforce_embedding_dim
            )
            if tt_q_shapes is None
            else tt_q_shapes
        )
        assert len(tt_p_shapes) >= 2
        assert len(tt_p_shapes) <= 4
        assert len(tt_ranks) + 1 == len(tt_p_shapes)
        assert len(tt_p_shapes) == len(tt_q_shapes)
        assert len(tt_p_shapes) == len(tt_q_shapes)
        assert all(v > 0 for v in tt_p_shapes)
        assert all(v > 0 for v in tt_q_shapes)
        assert all(v > 0 for v in tt_ranks)
        assert np.prod(np.array(tt_p_shapes)) >= num_embeddings  # type: ignore
        self.cuda_kernel = import_kernel_module([embedding_dim]+ tt_ranks, kernel_parents_path)
        # r0_print("tt_p_shapes: {}".format(tt_p_shapes))
        # r0_print("tt_q_shapes: {}".format(tt_q_shapes))
        # r0_print("tt_ranks: {}".format(full_tt_ranks))
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.weight_dist = weight_dist
        
        # allocate TT cores memory
        self.tt_core_dims = []
        self.tt_cores = torch.nn.ParameterList()
        for i in range(len(full_tt_ranks)-1):
            self.tt_cores.append(
                torch.nn.Parameter(
                    torch.empty(            # transposed tt-cores
                        (tt_p_shapes[i],
                            full_tt_ranks[i],
                            tt_q_shapes[i],
                            full_tt_ranks[i+1]
                        ),
                        dtype=torch.float32
                    )
                )
            )
            self.tt_core_dims.append(full_tt_ranks[i]*full_tt_ranks[i+1]*tt_q_shapes[i])
        tt_p_shapes_t = torch.tensor(tt_p_shapes, dtype=torch.int32)
        tt_p_shapes_div = []
        for i in range(1,len(tt_p_shapes)+1):
            tt_p_shapes_div.append(torch.prod(tt_p_shapes_t[i:]).item())
        # self.register_buffer("tt_core_dims", torch.tensor(tt_core_dims))
        self.register_buffer("fliped_tt_p_shapes", torch.flip(torch.tensor(tt_p_shapes), dims=[0]))
        self.register_buffer("tt_q_shapes", torch.tensor(tt_q_shapes))
        self.register_buffer("tt_ranks", torch.tensor(full_tt_ranks))
        self.register_buffer("tt_p_shapes_div", torch.tensor(tt_p_shapes_div).view(-1,1))
        self.register_buffer("tt_p_shapes", tt_p_shapes_t)
        self.register_buffer("out_buffer", torch.tensor([]))  # for caching output buffer
        self.register_buffer("batch_indices", torch.tensor([]))  # for caching output buffer
        # self.register_buffer("intermediate_buffer", intermediate_buffer)
        # self.register_buffer("save_unique_I12", save_unique_I12)
        # self.register_buffer("lock", lock)
        # self.register_buffer("atomic_counter", atomic_counter)
        self.reset_parameters()


    def set_init_buffer(self, intermediate_buffer, save_unique_I12, lock, atomic_counter):
        self.intermediate_buffer = intermediate_buffer
        self.save_unique_I12 = save_unique_I12
        self.lock = lock
        self.atomic_counter = atomic_counter

    def _empty_output(self, batch_size: int):
        output = self.tt_cores[0].new_zeros((batch_size, self.embedding_dim))
        if torch.is_grad_enabled():
            output = output + self.tt_cores[0].reshape(-1)[0] * 0
        return output

    def reset_parameters(self):
        if self.weight_dist == "uniform":
            lamb = 2.0 / (self.num_embeddings + self.embedding_dim)
            stddev = np.sqrt(lamb)
            tt_ranks = self.tt_ranks.numpy()
            cr_exponent = -1.0 / (2 * self.num_tt_core)
            var = np.prod(tt_ranks**cr_exponent)
            core_stddev = stddev ** (1.0 / self.num_tt_core) * var
            for i in range(self.num_tt_core):
                torch.nn.init.uniform_(self.tt_cores[i], 0.0, core_stddev)
        elif self.weight_dist == "normal":
            mu = 0.0
            sigma = 1.0 / np.sqrt(self.num_embeddings)
            scale = 1.0 / self.tt_ranks[0].item()
            for i in range(self.num_tt_core):
                torch.nn.init.normal_(self.tt_cores[i], mu, sigma)
                self.tt_cores[i].data *= scale
        else:
            raise ValueError("Unknown weight_dist: {}".format(self.weight_dist))


    
    # @torch.no_grad()
    # def indices_to_mixed_radix(self, indices: Tensor) -> Tuple[List[Tensor], List[Tensor], Tensor]:
    #     fliped_tt_p_shapes = self.fliped_tt_p_shapes
    #     nvtx.range_push("sort unique")
    #     residual, unique_indices_inverse = torch.unique(indices, sorted=True, return_inverse=True)
    #     nvtx.range_pop()
    #     mixed_radix_idx = []
    #     mixed_radix_offsets = []
    #     t = fliped_tt_p_shapes.numel()
    #     for tt_p_shape in fliped_tt_p_shapes[:-1]:
    #         digit = residual % tt_p_shape
    #         nvtx.range_push(f"unique consecutive: {t}")
    #         t -= 1
    #         residual, counts = torch.unique_consecutive(residual // tt_p_shape, return_counts=True)
    #         nvtx.range_pop()
    #         offset = torch.cat([counts.new_zeros(1), counts.cumsum(dim=0)], dim=0)
    #         mixed_radix_idx.append(digit)
    #         mixed_radix_offsets.append(offset)
    #     mixed_radix_idx.append(residual)
    #     return mixed_radix_idx, mixed_radix_offsets, unique_indices_inverse
    # @torch.no_grad()
    # def indices_to_mixed_radix_TEST(self, indices):
    #     unique_indices, inverse_indices = torch.unique(indices, sorted=True, return_inverse=True)
    #     sorted_I123 = (unique_indices//self.tt_p_shapes_div) % self.tt_p_shapes_mod
    #     unique_I1, counts = torch.unique_consecutive(sorted_I123[0], return_counts=True)
    #     offset_I1 = torch.cat((counts.new_zeros((1,)), counts.cumsum(0)))
    #     return unique_I1, sorted_I123[1], sorted_I123[2], offset_I1, inverse_indices
    @torch.no_grad()
    def indices_to_mixed_radix(self, indices, offsets, lengths):
        # Keep the sorted/prefix contract expected by the CUDA kernels,
        # but preserve every occurrence instead of collapsing duplicates.
        sorted_indices, sorted_inverse = torch.sort(indices.to(torch.int32))
        sorted_length = sorted_indices.numel()

        if sorted_length == 0:
            empty_i32 = sorted_indices.new_empty((0,), dtype=torch.int32)
            empty_i8 = sorted_indices.new_empty((0,), dtype=torch.int8)
            return [empty_i32, empty_i32], empty_i32, empty_i8, empty_i32, empty_i32, empty_i32

        p2_shape = self.tt_p_shapes[2]
        I12_sorted = torch.div(sorted_indices, p2_shape, rounding_mode="floor")
        I3_sorted = sorted_indices - (I12_sorted * p2_shape)

        if offsets is None:
            assert lengths is not None
            batch_indices = torch.repeat_interleave(torch.arange(len(lengths), dtype=torch.int32, device=lengths.device), lengths)
        else:
            batch_indices = self.cuda_kernel.offset_to_batch_indices(offsets, indices)

        sorted_batch_indices = batch_indices[sorted_inverse] 
        reduce_unique_indices = torch.arange(sorted_length, device=sorted_indices.device, dtype=torch.int32)
        reduce_offsets = torch.arange(sorted_length + 1, device=sorted_indices.device, dtype=torch.int32)
        flag = torch.ones((sorted_length,), device=sorted_indices.device, dtype=torch.int8)
        # flag = torch.zeros((sorted_length,), device=sorted_indices.device, dtype=torch.int8)
        # flag[0] = 1
        # if sorted_length > 1:
        #     flag[1:] = (I12_sorted[1:] != I12_sorted[:-1]).to(torch.int8)

        # prefix_offsets = torch.nonzero(flag, as_tuple=False).squeeze(1).to(torch.int32)
        # tail = torch.full((1,), sorted_length, device=sorted_indices.device, dtype=torch.int32)
        # unique_offsets = torch.cat((prefix_offsets, tail), dim=0)
        unique_offsets = torch.arange(sorted_length + 1, device=sorted_indices.device, dtype=torch.int32)
        I123_sorted = [I12_sorted, I3_sorted]
        return I123_sorted, unique_offsets, flag, reduce_offsets, reduce_unique_indices, sorted_batch_indices
    
    def _forward_impl(
        self,
        indices: Tensor,
        offsets: Optional[Tensor] = None,
        lengths: Optional[Tensor] = None,
    ):
        

        nvtx.range_push("gen uniques indices, offsets and inverse")
        I123, unique_offsets, flag, reduce_offsets, reduce_unique_indices, sorted_batch_indices = self.indices_to_mixed_radix(indices, offsets, lengths)
        
        nvtx.range_pop()
        nvtx.range_push("tt_lookup forward")
        if offsets is not None:
            batch_len = len(offsets) - 1
        else:
            assert lengths is not None
            batch_len = len(lengths)
        if len(self.out_buffer) != batch_len:
            self.out_buffer = indices.new_zeros((batch_len, self.embedding_dim), dtype=torch.float32)
        # I1 = I123[0]//self.tt_p_shapes[1]
        # print(torch.all(I1 < self.tt_p_shapes[0]))
        # print(torch.all((I123[0] - I1*self.tt_p_shapes[1]) < self.tt_p_shapes[1]))
        # print(torch.all(I123[1] < self.tt_p_shapes[2]))
        # print(self.intermediate_buffer.device,
        #     self.tt_p_shapes[1].device,
        #     [core.device for core in self.tt_cores],
        #     I123[0].device, I123[1].device,
        #     unique_offsets.device,
        #     reduce_offsets.device,
        #     reduce_unique_indices.device,
        #     sorted_batch_indices.device,
        #     self.save_unique_I12.device,
        #     self.lock.device,
        #     self.atomic_counter.device,
        #     self.out_buffer.device)
        # print(self.intermediate_buffer.numel(),
        #     self.tt_p_shapes[1].numel(),
        #     [core.numel() for core in self.tt_cores],
        #     I123[0].numel(), I123[1].numel(),
        #     unique_offsets.numel(),
        #     reduce_offsets.numel(),
        #     reduce_unique_indices.numel(),
        #     sorted_batch_indices.numel(),
        #     self.save_unique_I12.numel(),
        #     self.lock.numel(),
        #     self.atomic_counter.numel(),
        #     self.out_buffer.numel())

        self.out_buffer.zero_()
        self.cuda_kernel.tt_lookup_forward(
            self.intermediate_buffer,
            self.tt_p_shapes[1].item(),
            list(self.tt_cores),
            I123,
            unique_offsets,
            reduce_offsets,
            reduce_unique_indices,
            sorted_batch_indices,
            self.save_unique_I12,
            self.lock,
            self.atomic_counter,
            self.out_buffer
        )
        
        nvtx.range_pop()
        return self.out_buffer

    
    def forward(
        self,
        indices: Tensor,
        offsets: Optional[Tensor] = None,
        lengths: Optional[Tensor] = None,
    ):
        if indices.numel() == 0:
            if offsets is not None:
                batch_len = max(len(offsets) - 1, 0)
            else:
                assert lengths is not None
                batch_len = len(lengths)
            return self._empty_output(batch_len)
        if not torch.is_grad_enabled():
            return self._forward_impl(indices, offsets, lengths)
        return TTEmbeddingBag_Function.apply(
            indices,
            offsets,
            lengths,
            self,
            *self.tt_cores
        )
