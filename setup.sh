pip install --no-cache-dir torch==2.10.0 numpy fbgemm-gpu==1.5.0 torchmetrics --index-url https://download.pytorch.org/whl/cu128
pip install --no-cache-dir torchrec==1.5.0 --extra-index-url https://download.pytorch.org/whl/cu128
pip install scipy click matplotlib pyre-extensions ninja iopath scikit-learn

pip install --no-build-isolation /home/sjm/custom_dlrm/embedding_kernels/ecorec
pip install --no-build-isolation /home/sjm/custom_dlrm/embedding_kernels/fbttrec
pip install --no-build-isolation /home/sjm/custom_dlrm/embedding_kernels/elrec

# cc