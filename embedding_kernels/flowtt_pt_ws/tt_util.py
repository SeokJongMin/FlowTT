from typing import Dict, List, Tuple
import numpy as np
import os
import sys
import importlib
import subprocess
from pathlib import Path
def r0_print(*args, **kwargs):
    """
    PyTorch 분산 환경에서 rank 0인 경우에만 print를 실행하는 함수.
    """
    # 2.1. 분산 환경이 초기화되었는지 확인
    if torch.distributed.is_initialized():
        # 2.2. 현재 프로세스의 글로벌 rank를 가져옴
        current_rank = torch.distributed.get_rank()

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


def get_parent_dir_name_as_int_list() -> List[int]:
    """
    현재 스크립트의 상위 디렉토리 이름을 읽어와서 언더바('_')로 구분된
    숫자를 정수형 리스트로 변환하여 반환합니다.
    
    예시: 상위 디렉토리 이름이 '32_32_32'인 경우 -> [32, 32, 32]
    """
    # 1. 현재 스크립트의 상위 디렉토리 경로를 얻습니다.
    # Path(__file__)는 현재 파일의 경로를, .parent는 그 상위 디렉토리를 나타냅니다.
    # resolve()는 심볼릭 링크를 따라가고 경로를 절대 경로로 만듭니다.
    # __file__은 스크립트가 모듈로 실행될 때만 존재하므로, 대화형 세션에서는 주의가 필요합니다.
    try:
        current_script_path = Path(os.path.abspath(__file__))
    except NameError:
        # 대화형 세션이나 특수 환경에서 __file__이 없을 때 현재 작업 디렉토리를 사용합니다.
        current_script_path = Path(os.getcwd())
    parent_dir_path = current_script_path.parent
    # 2. 상위 디렉토리 이름을 추출합니다. (예: '32_32_32')
    dir_name = parent_dir_path.name 
    r0_print(f"DEBUG: 상위 디렉토리 이름: {dir_name}")
    # 3. 언더바('_')를 기준으로 문자열을 분리합니다.
    parts = dir_name.split('_')
    # 4. 각 부분을 정수(int)로 변환하여 리스트에 저장합니다.
    int_list = []
    for part in parts:
        try:
            # 빈 문자열이나 숫자가 아닌 부분이 있을 수 있으므로 try-except로 처리합니다.
            if part: # 빈 문자열이 아닌 경우에만 처리
                int_list.append(int(part))
        except ValueError:
            r0_print(f"경고: '{part}'은(는) 유효한 숫자가 아닙니다. 건너뜁니다.")
            continue # 다음 부분으로 넘어갑니다.
    return int_list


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

if __name__ == "__main__":
    import_kernel_module("16_16_16","/home/sjm/custom_dlrm/embedding_kernels/tt_emb_gf")