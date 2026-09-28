from typing import Dict, List, Optional, Tuple, cast
import numpy as np
import torch
import torch.cuda.nvtx as nvtx
from tt_util import suggested_tt_shapes, import_kernel_module
import os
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

# --- PyTorch 라이브러리 경로 자동 설정 (해결책) ---
try:
    import torch
    import torch.utils.cpp_extension
    
    # 1. PyTorch가 C++ 라이브러리를 찾는 경로를 가져옵니다.
    #    (e.g., .../envs/ttrec/lib/python3.12/site-packages/torch/lib)
    torch_lib_paths = torch.utils.cpp_extension.library_paths()
    
    # 2. 현재 LD_LIBRARY_PATH를 가져옵니다.
    current_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
    
    new_paths = []
    # 3. PyTorch 경로가 현재 경로에 없으면 추가합니다.
    for path in torch_lib_paths:
        if path not in current_ld_path:
            new_paths.append(path)
            
    if new_paths:
        # 4. 새로운 경로들을 :로 구분하여 기존 경로 앞에 추가합니다.
        updated_ld_path = f"{':'.join(new_paths)}:{current_ld_path}"
        os.environ['LD_LIBRARY_PATH'] = updated_ld_path
        r0_print(f"Updated LD_LIBRARY_PATH to include: {':'.join(new_paths)}")
        
        # ★★★ 중요 ★★★
        # 이미 시작된 프로세스의 환경 변수를 변경한 후,
        # 새 라이브러리 경로를 적용하여 스크립트를 '재시작'합니다.
        # 이렇게 하면 importlib가 새 경로를 인식할 수 있습니다.
        r0_print("Re-executing script with updated environment...")
        os.execv(sys.executable, [sys.executable] + sys.argv)
        
except ImportError:
    r0_print("Torch not found, skipping LD_LIBRARY_PATH update.")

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
        
        r0_print(f"--- 2. {version_name} 빌드 성공! (결과: {build_dir}) ---")
        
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
    r0_print(f"--- 런타임에 vector dimension={version_to_use_list[0]}, ranks={version_to_use_list[1:]} 버전을 로드합니다. ---")
    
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
        r0_print(f"성공적으로 임포트 (캐시된 모듈): {kernel_lib}") 
        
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


def mixed_3d_radix_check(indices, offset, radices):
    sorted_indices, arg_indices = torch.sort(indices)
    length = offset[1:] - offset[:-1]
    
    uniques, counts = torch.unique_consecutive(sorted_indices, return_counts=True, dim=0)
    I1_unique_consecutive = uniques//(radices[1]*radices[2])
    I2_unique_consecutive = (uniques//radices[2])%radices[1]
    I3_unique_consecutive = uniques%radices[2]
    I1_uniques, I1_counts = torch.unique_consecutive(I1_unique_consecutive, return_counts=True)
    unique_offsets = torch.cat((I1_counts.new_zeros((1,)), I1_counts.cumsum(0)))
    flag = unique_offsets
    reduce_offsets = torch.cat((counts.new_zeros((1,)), counts.cumsum(0)))
    reduce_unique_indices = torch.repeat_interleave(torch.arange(len(uniques), dtype=torch.int64, device='cuda'), counts)
    sorted_batch_indices = torch.repeat_interleave(torch.arange(len(length), dtype=torch.int64, device='cuda'), length)[arg_indices]
    
    return I1_unique_consecutive, I2_unique_consecutive, I3_unique_consecutive, unique_offsets, flag, reduce_offsets, reduce_unique_indices, sorted_batch_indices

warmup_iters = 100
vector_dim = 32
max_sum = 10
ranks_list = [32, 32]
embedding_length = 1000_000
tt_ranks = torch.tensor(ranks_list, dtype=torch.int64, device='cuda')
q_shape = suggested_tt_shapes(vector_dim, d=3, allow_round_up=True)
p_shape = suggested_tt_shapes(embedding_length, d=3, allow_round_up=True)
tt_p_shape = torch.tensor(p_shape, dtype=torch.int32, device='cuda')
tt_q_shape = torch.tensor(q_shape, dtype=torch.int64, device='cuda')


print(f"TT embedding shape P: {p_shape}, Q: {q_shape}, Ranks: {tt_ranks.tolist()}")

# --- 2. 커널 모듈 임포트 ---
kernel_lib = import_kernel_module([vector_dim] + ranks_list, os.path.dirname(os.path.abspath(__file__)))
tt_cores_1 = torch.randn((tt_p_shape[0], tt_q_shape[0], tt_ranks[0]), dtype=torch.float32, device='cuda')
tt_cores_2 = torch.randn((tt_p_shape[1], tt_ranks[0], tt_q_shape[1], tt_ranks[1]), dtype=torch.float32, device='cuda')
tt_cores_3 = torch.randn((tt_p_shape[2], tt_ranks[1], tt_q_shape[2]), dtype=torch.float32, device='cuda')
intermediate_size = tt_q_shape[0] * tt_q_shape[1] * tt_ranks[1]
max_griddim, intermediate_result_size = kernel_lib.set_l2_limit(0)
intermediate_buffer = torch.zeros((max_griddim, intermediate_result_size), dtype=torch.float32, device='cuda')
save_task_count_per_group = torch.zeros((max_griddim,), dtype=torch.int32, device='cuda')
guest_queue_per_group = torch.zeros((max_griddim,), dtype=torch.int32, device='cuda')
unique_count_per_group = torch.zeros((max_griddim,), dtype=torch.int32, device='cuda')
print("gridDim: {}".format(max_griddim))
def mixed_3d_radix(indices, radices):
    I1 = indices // (radices[1]*radices[2])
    I2 = (indices // radices[2]) % radices[1]
    I3 = indices % radices[2]
    return I1, I2, I3
def indices_to_mixed_radix(indices, offsets=None, lengths=None):
    # Keep the sorted/prefix contract expected by the CUDA kernels,
    # but preserve every occurrence instead of collapsing duplicates.
    sorted_indices, sorted_inverse = torch.sort(indices.to(torch.int32))
    sorted_length = sorted_indices.numel()

    if sorted_length == 0:
        empty_i32 = sorted_indices.new_empty((0,), dtype=torch.int32)
        empty_i8 = sorted_indices.new_empty((0,), dtype=torch.int8)
        return [empty_i32, empty_i32], empty_i32, empty_i8, empty_i32, empty_i32, empty_i32

    p2_shape = tt_p_shape[2]
    I12_sorted = torch.div(sorted_indices, p2_shape, rounding_mode="floor")
    I3_sorted = sorted_indices - (I12_sorted * p2_shape)

    if offsets is None:
        assert lengths is not None
        batch_indices = torch.repeat_interleave(torch.arange(len(lengths), dtype=torch.int32, device=lengths.device), lengths)
    else:
        batch_indices = kernel_lib.offset_to_batch_indices(offsets, indices)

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

def run_bmm(indices, offsets):
    nvtx.range_push("BMM")
    I1, I2, I3 = mixed_3d_radix(indices, p_shape)
    I1_test = tt_cores_1[I1]
    I2_test = tt_cores_2[I2].view(-1, tt_ranks[0], tt_q_shape[1]*tt_ranks[1])  # [N, Q2, R1]
    I12_test = torch.bmm(I1_test, I2_test)
    I12_test_reshape = I12_test.view(-1, tt_q_shape[0]*tt_q_shape[1], tt_ranks[1])
    I3_test = tt_cores_3[I3]
    bmm_result = torch.bmm(I12_test_reshape, I3_test).view(-1, vector_dim)
    bmm_reduced = torch.segment_reduce(bmm_result, reduce='sum', offsets=offsets)
    nvtx.range_pop()
    return bmm_reduced


def run_kernel(indices, offsets, output_buffer):
    #nvtx.range_push("CUDA Kernel")
    # output_buffer.zero_()
    # unique_I1, sorted_I2, sorted_I3, offset_I1, sorted_batch_idx = mixed_3d_radix_for_kernel(indices, offsets, p_shape)  # Warmup
    # kernel_lib.tt_lookup_forward(
    #     [tt_cores_1, tt_cores_2, tt_cores_3],
    #     [unique_I1, sorted_I2, sorted_I3],W
    #     offset_I1,
    #     sorted_batch_idx,
    #     output_buffer
    # )
    
    # check =  mixed_3d_radix_check(indices, offsets, p_shape)
    # kernel = kernel_lib.total_index_decomposition(indices, offsets, tt_p_shape)
    # a = []
    # for i, s in enumerate(["I1_uniques", "I2_unique_consecutive", "I3_unique_consecutive", "unique_offsets", "reduce_offsets", "reduce_unique_indices", "sorted_batch_indices"]):
    #     a.append(torch.all(kernel[i]==check[i]))
    #     #print(f"{s}: equals check? {torch.all(kernel[i]==check[i])}")
    # if not all(a):
    #     for i, s in enumerate(["I1_uniques", "I2_unique_consecutive", "I3_unique_consecutive", "unique_offsets", "reduce_offsets", "reduce_unique_indices", "sorted_batch_indices"]):
    #         print(f"{s}: equals check? {torch.all(kernel[i]==check[i])}")
    #print("All decomposition checks:", all(a))
    
    output_buffer.zero_()
    torch.cuda.nvtx.range_push("Index Decomposition")
    I123_unique, unique_offsets, flag, reduce_offsets, reduce_unique_indices, sorted_batch_indices = indices_to_mixed_radix(indices, offsets)
    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_push("Lookup")
    #test_unique_tensor = torch.zeros((I123_unique[0].numel(), vector_dim), dtype=torch.float32, device='cuda')
    """
    check =  mixed_3d_radix_check(indices, offsets, p_shape)
    kernel = I123_unique
    a = []
    for i, s in enumerate(["I1_uniques", "I2_unique_consecutive", "I3_unique_consecutive"]):
        a.append(torch.all(kernel[i]==check[i]))
        #print(f"{s}: equals check? {torch.all(kernel[i]==check[i])}")
    if not all(a):
        for i, s in enumerate(["I1_uniques", "I2_unique_consecutive", "I3_unique_consecutive"]):
            print(f"{s}: equals check? {torch.all(kernel[i]==check[i])}")
    print(a)
    """
    kernel_lib.tt_lookup_forward(
        #test_unique_tensor,
        intermediate_buffer,
        p_shape[1],
        [tt_cores_1, tt_cores_2, tt_cores_3],
        I123_unique,
        unique_offsets,
        reduce_offsets,
        reduce_unique_indices,
        sorted_batch_indices,
        save_task_count_per_group,
        guest_queue_per_group,
        unique_count_per_group,
        output_buffer
    )
    torch.cuda.nvtx.range_pop()
    return output_buffer, None

for batch_size in [2048, 4096, 8192, 16384, 32768]:
    print(f"Batch size: {batch_size}")
    # lengths = torch.randint(1, max_sum, (batch_size,), dtype=torch.int64, device='cuda')
    lengths = torch.full((batch_size,), max_sum, dtype=torch.int64, device='cuda')
    offsets = torch.cat((lengths.new_zeros((1,)), lengths.cumsum(0)))
    original_indices_size = lengths.sum().item()
    indices = torch.randint(0, embedding_length-1, (original_indices_size,), dtype=torch.int64, device='cuda')
    output_buffer = torch.zeros((batch_size, vector_dim), dtype=torch.float32, device='cuda')
    print(f"Indices Length: {len(indices)}")
    for _ in range(warmup_iters):
        _ = run_bmm(indices, offsets)
    torch.cuda.synchronize()
    bmm_starter = torch.cuda.Event(enable_timing=True)
    bmm_ender = torch.cuda.Event(enable_timing=True)
    bmm_starter.record()
    result_test = run_bmm(indices, offsets)
    bmm_ender.record()
    torch.cuda.synchronize()
    for _ in range(warmup_iters):
        _ = run_kernel(indices, offsets, output_buffer)
        torch.cuda.synchronize()
    torch.cuda.synchronize()

    kernel_starter = torch.cuda.Event(enable_timing=True)
    kernel_ender = torch.cuda.Event(enable_timing=True)
    kernel_starter.record()
    result, test_unique_tensor = run_kernel(indices, offsets, output_buffer)
    
    kernel_ender.record()
    torch.cuda.synchronize()
    tol = 1e-4
    print(f"BMM elapsed (ms): {bmm_starter.elapsed_time(bmm_ender):.3f}")
    print(f"Kernel elapsed (ms): {kernel_starter.elapsed_time(kernel_ender):.3f}")
    
    print("result_test sum:\t\t\t{:.6f}".format(result_test.sum().item()))
    print("result sum:\t\t\t{:.6f}".format(result.sum().item()))
    check_close = torch.abs(result - result_test) > tol
    check_nonzero = torch.nonzero(check_close)
    #print("result:\t\t{}{}".format(result[0], result_test[0]))
    print("all close:\t\t{}".format(torch.allclose(result, result_test, rtol=tol, atol=tol)))
    print("error ratio:\t\t{}".format(check_close.sum()/check_close.numel()))
    print("max diff:\t\t{}".format(torch.abs(result - result_test).max().item()))
    unique_idx = kernel_lib.unique_mixed_radix(indices, tt_p_shape)
    #flat_test_unique_tensor = test_unique_tensor.flatten()
    #print("index check: ", (flat_test_unique_tensor[:len(unique_idx[1])].to(torch.int32) == unique_idx[1]).sum()/len(unique_idx[1]))
    # print("unique tensor non-zero elements: {}".format((last_idx+1)/unique_idx[0].numel()))
    # print("allclose: ", torch.allclose(test_unique_tensor.flatten(), torch.arange(last_idx+1, dtype=torch.float32, device="cuda")))
    I1_t = unique_idx[0]/p_shape[1]
    I2_t = unique_idx[0]%p_shape[1]
    I3_t = unique_idx[1]
    
    I1_test = tt_cores_1[I1_t.to(torch.long)]
    I2_test = tt_cores_2[I2_t.to(torch.long)].view(-1, tt_ranks[0], tt_q_shape[1]*tt_ranks[1])  # [N, Q2, R1]
    I12_test = torch.bmm(I1_test, I2_test)
    I12_test_reshape = I12_test.view(-1, tt_q_shape[0]*tt_q_shape[1], tt_ranks[1])
    I3_test = tt_cores_3[I3_t.to(torch.long)]
    bmm_result = torch.bmm(I12_test_reshape, I3_test).view(-1, vector_dim)
    # unique_indices = torch.unique(indices)
    # I3_ttt = tt_cores_3[unique_indices % p_shape[2]]
    # print(I3_ttt.sum())
    # print(test_unique_tensor.sum()) 
    print(bmm_result.sum())
    
    #print((torch.abs(test_unique_tensor - bmm_result.view(unique_idx[0].numel(), -1)) < tol).sum()/test_unique_tensor.numel())

    #print("unique tensor non-zero elements: {}".format(flat_test_unique_tensor.numel()/(unique_idx[0].numel()*q_shape[2]*tt_ranks[1])))
    for i, text in enumerate(["I12_unique", "I3_uniquee", "reduce_offsets", "reduce_unique_indices", "sorted_inverse", "unique_offsets"]):
        print("length of {}:\t{}".format(text, len(unique_idx[i])))
    # print(torch.nonzero(intermediate_buffer).numel())
    # I3_test = tt_cores_3[I123_unique_unique[:,2]]
    # # C_output = C_output.permute(0,2,1).contiguous()

    # C_output_inversed = C_output[I2_inverse]


    # #print("B_output vs I2_unique:", torch.allclose(B_output, I2_unique.float(), rtol=1e-5, atol=1e-5))
    # print("check 3rd tensor:\t{}".format(torch.allclose(unique_output.view(-1),torch.bmm(C_output_inversed, I3_test).view(-1), rtol=1e-5, atol=1e-5)))

    # # Debug: Compare B_output with Python's first slice
    # # Python: Get first unique I2 index's data: [R1, Q2*R2]
    # # CUDA uses I2_unique from tt_cores_2, so we should also use tt_cores_2!
    # first_I2_idx = I2_unique[0].item()  # Use I2_unique, not I123_unique_unique
    # python_B = tt_cores_2_copy[first_I2_idx]  # [R1, Q2*R2]
    # num_i = 2
    # python_B_slice = python_B[(num_i-1)*tt_ranks[0]//pipeline_depth:tt_ranks[0]]  # Slice [R1, 32]
    # cuda_B_slice = B_output[0].contiguous()  # [R1, n1] = [R1, 32]
    
    # # Find where CUDA values exist in Python tensor
    # # nonzero_idx = torch.nonzero(torch.abs(python_B.view(1,-1) - cuda_B_slice.view(-1,1)) < 1e-6)
    # nonzero_idx = torch.nonzero(python_B.view(1,-1) == cuda_B_slice.view(-1,1))
    # idx_check = torch.unique(torch.nonzero((python_B.view(1,-1) == cuda_B_slice.view(-1,1)).sum(0))//(tt_q_shape[1] * tt_ranks[1]))
    # print("Index check:", idx_check," len", len(idx_check))
    # print(f"Number of matches: {len(nonzero_idx)}")
    # if len(nonzero_idx) > 0:
    #     matched_python_idx = nonzero_idx[:,1]  # Linear indices in python_B (32x128)
    #     matched_cuda_idx = nonzero_idx[:,0]    # Linear indices in cuda_B_slice (16x125)
    #     # Convert to 2D indices
    #     python_rows = matched_python_idx // (tt_q_shape[1] * tt_ranks[1])
    #     python_cols = matched_python_idx % (tt_q_shape[1] * tt_ranks[1])
    #     cuda_rows = matched_cuda_idx // (tt_q_shape[1] * tt_ranks[1])
    #     cuda_cols = matched_cuda_idx % (tt_q_shape[1] * tt_ranks[1])
    #     first_match_len = max(len(nonzero_idx), 10)
    #     print(f"First {first_match_len} matches:")
    #     for i in range(first_match_len):
    #         print(f"  CUDA[{cuda_rows[i]},{cuda_cols[i]}] = Python[{python_rows[i]},{python_cols[i]}] = {cuda_B_slice.view(-1)[matched_cuda_idx[i]]:.4f}")
        
    #     # Analyze pattern: which k-chunk is being read?
    #     # k=0: cols 0-31, k=1: cols 32-63, k=2: cols 64-95, k=3: cols 96-127
    #     min_col = python_cols.min().item()
    #     max_col = python_cols.max().item()
    #     k_chunk = min_col // 32
    #     print(f"Python columns range: {min_col}-{max_col}, k_chunk: {k_chunk} (should be {num_i-1})")
    # print(f"Match: {torch.allclose(python_B_slice, cuda_B_slice, rtol=1e-5, atol=1e-5)}")
    # if not torch.allclose(python_B_slice, cuda_B_slice, rtol=1e-5, atol=1e-5):
    #     print(f"Max diff: {torch.max(torch.abs(python_B_slice - cuda_B_slice))}")
    
    # # Compare intermediate results (C_output_transposed)
    # intermediate_reshaped = intermediate_test.view(len(intermediate_test), -1)
    # C_output_flat = C_output.view(len(C_output), -1)
    # print(f"C_output shape: {C_output_flat.shape}, intermediate shape: {intermediate_reshaped.shape}")
    # print(f"C_output sum: {C_output_flat.sum():0.6}, intermediate sum: {intermediate_reshaped.sum():0.6}")
    # diff = (C_output_flat - intermediate_reshaped).abs()
    # print(f"Max diff: {diff.max():0.6}, Mean diff: {diff.mean():0.6}")
    # print(f"C vs intermediate match: {torch.allclose(C_output_flat, intermediate_reshaped, rtol=1e-3, atol=1e-3)}")
    # nonzero_i = torch.nonzero(torch.abs(intermediate_reshaped.view(-1,1) - C_output_flat.view(1,-1)) < 1e-5)
    # matched_python_idx = nonzero_i[:,0]  # Linear indices in python_B (32x128)
    # matched_cuda_idx = nonzero_i[:,1]    # Linear indices in cuda_B_slice (32x32)
    # # Convert to 2D indices
    # python_rows = matched_python_idx // (tt_q_shape[1]*tt_ranks[1])
    # python_cols = matched_python_idx % (tt_q_shape[1]*tt_ranks[1])
    # cuda_rows = matched_cuda_idx // (tt_q_shape[1]*tt_ranks[1])
    # cuda_cols = matched_cuda_idx % (tt_q_shape[1]*tt_ranks[1])
    # print(f"Number of C matches: {len(nonzero_i)}") 
    # first_match_len = min(len(nonzero_i),  tt_q_shape[1]*tt_q_shape[0]*tt_ranks[1]+1)
    # for i in range(first_match_len):
    #         print(f"Python[{python_rows[i]},{python_cols[i]}] = CUDA[{cuda_rows[i]},{cuda_cols[i]}] = {C_output_flat.view(-1)[matched_cuda_idx[i]]:.4f}")
    # torch.cuda.synchronize()
    
    
    

    