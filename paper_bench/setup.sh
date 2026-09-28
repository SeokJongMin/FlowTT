# 코어 패키지 버전 고정 설치
pip install --no-cache-dir torch==2.10.0 numpy fbgemm-gpu==1.5.0 torchmetrics --index-url https://download.pytorch.org/whl/cu128

# TorchRec 버전 고정 설치
pip install --no-cache-dir torchrec==1.5.0 --extra-index-url https://download.pytorch.org/whl/cu128

# 나머지 의존성 패키지들 (기존과 동일)
pip install scipy click matplotlib pyre-extensions ninja iopath scikit-learn


pip install -e . --no-build-isolation 
pip install ./FBTT-Embedding --no-build-isolation 
pip install ./elrec_ext/Efficient_TT --no-build-isolation 