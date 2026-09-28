import os
import re
import sys
import zipfile
import numpy as np
import types
from contextlib import contextmanager

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset
from typing import (Any, Dict, Iterable, Iterator, List, Optional, Tuple,
                    Union, cast)
from dlrm_utils import load_terabyte_fea_counts, r0_print, make_batch_size
from dlrm_distributed import rank, world_size
import data_preprocess as data_utils


class CustomDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class CriteoKaggleDataset(Dataset):
    def _default_preprocess(self, X_int, X_cat, y, max_ind_range, local_emb_list=[]):
        X_int = torch.log(torch.tensor(X_int, dtype=torch.float) + 1)
        if len(local_emb_list) > 0:
            X_cat = X_cat[:, local_emb_list]
        if max_ind_range > 0:
            X_cat = torch.tensor(X_cat % max_ind_range, dtype=torch.long)
        else:
            X_cat = torch.tensor(X_cat, dtype=torch.long)
        y = torch.tensor(y, dtype=torch.float)
        return X_int, X_cat, y
    
    def __init__(
        self,
        local_emb_list = [],
        preprossed_file = "kaggleAdDisplayChallenge_processed.npz",
        raw_file = "train.txt",
        day_count_file = "train_day_count.npz",
        fea_count_file = "train_fea_count.npz",
        npzfile = "train_day_{0}_reordered.npz",
        max_ind_range=0,
        randomize="total",
        split="train",
        memory_map=False,
        root_path=".",
        dataset_multiprocessing=False,
        days = 7
    ):
        self.local_emb_list = local_emb_list
        self.max_ind_range = max_ind_range
        self.memory_map = memory_map
        preprossed_path = os.path.join(root_path, preprossed_file)
        self.npzfile = npzfile
        den_fea = 13
        raw_path = os.path.join(root_path, raw_file)
        # day_count_file = "train_day_count.npz"
        # fea_count_file = "train_fea_count.npz"
        day_count_path = os.path.join(root_path, day_count_file)
        fea_count_path = os.path.join(root_path, fea_count_file)

        data_ready = True
        if memory_map:
            for i in range(days):
                reo_data = npzfile.format(i)
                if not os.path.exists(str(reo_data)):
                    data_ready = False
                    break
        else:
            if not os.path.exists(str(preprossed_path)):
                data_ready = False
        

        # pre-process data if needed
        # WARNNING: when memory mapping is used we get a collection of files
        if data_ready:
            r0_print("Reading pre-processed data=%s" % (str(preprossed_path)))
            file = str(preprossed_path)
        else:
            r0_print("Reading raw data=%s" % (str(raw_path)))
            file = data_utils.getCriteoAdData(
                raw_path,
                preprossed_file.split(".")[0],
                max_ind_range,
                0.0,
                days,
                split,
                randomize,
                True,
                memory_map,
                dataset_multiprocessing,
            )

        # get a number of samples per day


        with np.load(day_count_path) as data:
            total_per_file = data["total_per_file"]
        self.offset_per_file = np.array([0] + total_per_file[:days].cumsum().tolist())
        # compute offsets per file
        # setup data
        if memory_map:
            # setup the training/testing split
            self.split = split
            if split == "none" or split == "train":
                self.day = 0
                self.max_day_range = days if split == "none" else days - 1
            elif split == "test" or split == "val":
                self.day = days - 1
                num_samples = (
                    self.offset_per_file[days] - self.offset_per_file[days - 1]
                )
                self.test_size = int(np.ceil(num_samples / 2.0))
                self.val_size = num_samples - self.test_size
            else:
                sys.exit("ERROR: dataset split is neither none, nor train or test.")

            # load unique counts
            with np.load(fea_count_path) as data:
                self.counts = data["counts"]
            self.m_den = den_fea  # X_int.shape[1]
            self.n_emb = len(self.counts)
            r0_print("Sparse features= %d, Dense features= %d" % (self.n_emb, self.m_den))

            # Load the test data
            # Only a single day is used for testing
            if self.split == "test" or self.split == "val":
                # only a single day is used for testing
                fi = npzfile.format(self.day)
                with np.load(fi) as data:
                    self.X_int, self.X_cat, self.y = self._default_preprocess(data["X_int"], data["X_cat"], data["y"], max_ind_range, local_emb_list)

        else:
            # load and preprocess data
            with np.load(file) as data:
                X_int = data["X_int"]  # continuous  feature
                X_cat = data["X_cat"]  # categorical feature
                y = data["y"]  # target
                self.counts = data["counts"]
            self.m_den = X_int.shape[1]  # den_fea
            self.n_emb = len(self.counts)
            r0_print("Sparse fea = %d, Dense fea = %d" % (self.n_emb, self.m_den))

            # create reordering
            indices = np.arange(len(y))

            if split == "none":
                # randomize all data
                if randomize == "total":
                    indices = np.random.permutation(indices)
                    r0_print("Randomized indices...")

                X_int[indices] = X_int
                X_cat[indices] = X_cat
                y[indices] = y
                self.X_int, self.X_cat, self.y = self._default_preprocess(X_int, X_cat, y, max_ind_range, local_emb_list)
            else:
                indices = np.array_split(indices, self.offset_per_file[1:-1])

                # randomize train data (per day)
                if randomize == "day":  # or randomize == "total":
                    for i in range(len(indices) - 1):
                        indices[i] = np.random.permutation(indices[i])
                    r0_print("Randomized indices per day ...")

                train_indices = np.concatenate(indices[:-1])
                test_indices = indices[-1]
                test_indices, val_indices = np.array_split(test_indices, 2)

                r0_print("Defined %s indices..." % (split))

                # randomize train data (across days)
                if randomize == "total":
                    train_indices = np.random.permutation(train_indices)
                    r0_print("Randomized indices across days ...")

                # create training, validation, and test sets
                if split == "train":
                    self.X_int, self.X_cat, self.y = self._default_preprocess(X_int[train_indices], X_cat[train_indices], y[train_indices], max_ind_range, local_emb_list)
                elif split == "val":
                    self.X_int, self.X_cat, self.y = self._default_preprocess(X_int[val_indices], X_cat[val_indices], y[val_indices], max_ind_range, local_emb_list)
                elif split == "test":
                    self.X_int, self.X_cat, self.y = self._default_preprocess(X_int[test_indices], X_cat[test_indices], y[test_indices], max_ind_range, local_emb_list)
            
            r0_print("Split data according to indices...")

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [
                self[idx]
                for idx in range(
                    index.start or 0, index.stop or len(self), index.step or 1
                )
            ]

        if self.memory_map:
            if self.split == "none" or self.split == "train":
                # check if need to swicth to next day and load data
                if index == self.offset_per_file[self.day]:
                    # r0_print("day_boundary switch", index)
                    self.day_boundary = self.offset_per_file[self.day]
                    fi = self.npzfile.format(self.day)
                    # r0_print('Loading file: ', fi)
                    with np.load(fi) as data:
                        self.X_int, self.X_cat, self.y = self._default_preprocess(data["X_int"], data["X_cat"], data["y"], self.max_ind_range, self.local_emb_list)
                    self.day = (self.day + 1) % self.max_day_range

                i = index - self.day_boundary
            elif self.split == "test" or self.split == "val":
                # only a single day is used for testing
                i = index + (0 if self.split == "test" else self.test_size)
            else:
                sys.exit("ERROR: dataset split is neither none, nor train or test.")
        else:
            i = index
        
        return self.X_int[i], self.X_cat[i], self.y[i]

    

    def __len__(self):
        if self.memory_map:
            if self.split == "none":
                return self.offset_per_file[-1]
            elif self.split == "train":
                return self.offset_per_file[-2]
            elif self.split == "test":
                return self.test_size
            elif self.split == "val":
                return self.val_size
            else:
                sys.exit("ERROR: dataset split is neither none, nor train nor test.")
        else:
            return len(self.y)


def _discover_terabyte_day_files(root_path: str) -> List[str]:
    pattern = re.compile(r"day_(\d+)_reordered\.npz$")
    matches: List[Tuple[int, str]] = []
    for file_name in os.listdir(root_path):
        match = pattern.fullmatch(file_name)
        if match is not None:
            matches.append((int(match.group(1)), os.path.join(root_path, file_name)))
    matches.sort(key=lambda item: item[0])
    return [path for _, path in matches]


def _read_npy_header_from_stream(stream) -> Tuple[Tuple[int, ...], bool, np.dtype]:
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version in ((2, 0), (3, 0)):
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"Unsupported npy version: {version}")
    return tuple(shape), bool(fortran_order), np.dtype(dtype)


def _read_npy_header_from_npz(npz_path: str, member: str) -> Tuple[Tuple[int, ...], bool, np.dtype]:
    with zipfile.ZipFile(npz_path) as archive:
        with archive.open(member) as stream:
            return _read_npy_header_from_stream(stream)


def _row_nbytes(dtype: np.dtype, row_shape: Tuple[int, ...]) -> int:
    row_size = int(np.prod(row_shape)) if row_shape else 1
    return int(dtype.itemsize) * row_size


def _read_exact_bytes(stream, num_bytes: int) -> bytes:
    if num_bytes == 0:
        return b""

    chunks = bytearray(num_bytes)
    view = memoryview(chunks)
    read_total = 0
    while read_total < num_bytes:
        chunk = stream.read(num_bytes - read_total)
        if not chunk:
            raise EOFError(f"Unexpected EOF while reading {num_bytes} bytes.")
        chunk_size = len(chunk)
        view[read_total : read_total + chunk_size] = chunk
        read_total += chunk_size
    return bytes(chunks)


def _skip_rows(stream, dtype: np.dtype, row_shape: Tuple[int, ...], rows: int) -> None:
    bytes_left = _row_nbytes(dtype, row_shape) * rows
    chunk_size = 8 * 1024 * 1024
    while bytes_left > 0:
        chunk = stream.read(min(chunk_size, bytes_left))
        if not chunk:
            raise EOFError(f"Unexpected EOF while skipping {rows} rows.")
        bytes_left -= len(chunk)


def _read_exact_rows(
    stream,
    dtype: np.dtype,
    row_shape: Tuple[int, ...],
    rows: int,
) -> np.ndarray:
    if rows < 0:
        raise ValueError("rows must be non-negative")
    if rows == 0:
        return np.empty((0,) + row_shape, dtype=dtype)

    raw = _read_exact_bytes(stream, _row_nbytes(dtype, row_shape) * rows)
    array = np.frombuffer(raw, dtype=dtype)
    if row_shape:
        return array.reshape((rows,) + row_shape)
    return array.reshape((rows,))


def _append_rows(
    current: Optional[np.ndarray],
    incoming: np.ndarray,
) -> np.ndarray:
    if current is None:
        return incoming
    return np.concatenate((current, incoming), axis=0)


class CriteoTerabyteBatchDataset(IterableDataset):
    def __init__(
        self,
        batch_size: int,
        local_emb_list: List[int] = [],
        fea_count_file: str = "train_fea_count.npz",
        max_ind_range: int = 0,
        split: str = "train",
        root_path: str = ".",
        offset_to_length_converter: bool = False,
        days: int = 24,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        self.batch_size = batch_size
        self.local_emb_list = list(local_emb_list)
        self.max_ind_range = max_ind_range
        self.split = split
        self.root_path = root_path
        self.offset_to_length_converter = offset_to_length_converter
        self.m_den = 13

        self.day_files = _discover_terabyte_day_files(root_path)
        if len(self.day_files) != days:
            raise RuntimeError(
                f"Expected {days} terabyte day files under {root_path}, found {len(self.day_files)}."
            )

        self.counts = np.asarray(
            load_terabyte_fea_counts(root_path, fea_count_file),
            dtype=np.int64,
        )

        if self.local_emb_list:
            self.feature_indices = list(self.local_emb_list)
        else:
            self.feature_indices = list(range(len(self.counts)))

        self.n_emb = len(self.feature_indices)
        self.day_row_counts = []
        for day_path in self.day_files:
            shape, fortran_order, _ = _read_npy_header_from_npz(day_path, "y.npy")
            if fortran_order:
                raise RuntimeError(f"Fortran-order arrays are not supported: {day_path}")
            if len(shape) != 1:
                raise RuntimeError(f"Expected 1D labels in {day_path}, got shape={shape}")
            self.day_row_counts.append(int(shape[0]))

        self.day_ranges = self._build_day_ranges()
        self.total_rows = sum(end_row - start_row for _, start_row, end_row in self.day_ranges)
        self.num_batches = self.total_rows // self.batch_size

        r0_print(
            "Terabyte streaming dataset split=%s, sparse features=%d, dense features=%d, full batches=%d"
            % (self.split, self.n_emb, self.m_den, self.num_batches)
        )

    def _build_day_ranges(self) -> List[Tuple[int, int, int]]:
        last_day = len(self.day_files) - 1
        if self.split == "train":
            return [
                (day_index, 0, self.day_row_counts[day_index])
                for day_index in range(last_day)
            ]
        if self.split == "test":
            midpoint = int(np.ceil(self.day_row_counts[last_day] / 2.0))
            return [(last_day, 0, midpoint)]
        if self.split == "val":
            midpoint = int(np.ceil(self.day_row_counts[last_day] / 2.0))
            return [(last_day, midpoint, self.day_row_counts[last_day])]
        if self.split == "none":
            return [
                (day_index, 0, self.day_row_counts[day_index])
                for day_index in range(len(self.day_files))
            ]
        raise ValueError(f"Unsupported split: {self.split}")

    def _make_batch(
        self,
        dense_batch: np.ndarray,
        sparse_batches: List[np.ndarray],
        label_batch: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = int(label_batch.shape[0])
        X_int = torch.log(torch.tensor(dense_batch, dtype=torch.float32) + 1)

        if sparse_batches:
            X_cat_np = np.stack(sparse_batches, axis=0)
            if self.max_ind_range > 0:
                X_cat_np = X_cat_np % self.max_ind_range
            X_cat = torch.tensor(X_cat_np, dtype=torch.long)
            feature_count = X_cat.shape[0]
            for local_feature_idx, feature_id in enumerate(self.feature_indices):
                feature_max = int(X_cat[local_feature_idx].max())
                feature_count_limit = int(self.counts[feature_id])
                if feature_max >= feature_count_limit:
                    raise ValueError(
                        f"Feature {feature_id} has index {feature_max}, but configured cardinality is "
                        f"{feature_count_limit}. Terabyte count metadata is stale or inconsistent."
                    )
        else:
            feature_count = 0
            X_cat = torch.zeros((0, batch_size), dtype=torch.long)

        T = torch.tensor(label_batch, dtype=torch.float32)
        if self.offset_to_length_converter:
            lS_ol = torch.ones((feature_count, batch_size), dtype=torch.long)
        elif feature_count > 0:
            lS_ol = torch.arange(batch_size + 1, dtype=torch.long).view(1, -1).expand(
                feature_count, batch_size + 1
            )
        else:
            lS_ol = torch.zeros((0, batch_size + 1), dtype=torch.long)

        return X_int, lS_ol, X_cat, T

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            raise RuntimeError("CriteoTerabyteBatchDataset requires num_workers=0.")

        pending_dense: Optional[np.ndarray] = None
        pending_sparse: Optional[List[np.ndarray]] = None
        pending_labels: Optional[np.ndarray] = None
        pending_rows = 0

        for day_index, start_row, end_row in self.day_ranges:
            if start_row >= end_row:
                continue

            day_path = self.day_files[day_index]
            with zipfile.ZipFile(day_path) as archive:
                y_stream = archive.open("y.npy")
                x_int_stream = archive.open("X_int.npy")
                sparse_streams = [
                    archive.open(f"X_cat_{feature_index}.npy")
                    for feature_index in self.feature_indices
                ]

                try:
                    y_shape, y_fortran, y_dtype = _read_npy_header_from_stream(y_stream)
                    x_int_shape, x_int_fortran, x_int_dtype = _read_npy_header_from_stream(x_int_stream)
                    sparse_headers = [
                        _read_npy_header_from_stream(stream)
                        for stream in sparse_streams
                    ]

                    if y_fortran or x_int_fortran or any(fortran for _, fortran, _ in sparse_headers):
                        raise RuntimeError(f"Fortran-order arrays are not supported in {day_path}")
                    if int(y_shape[0]) != self.day_row_counts[day_index]:
                        raise RuntimeError(f"Label/header mismatch in {day_path}")
                    if x_int_shape != (self.day_row_counts[day_index], self.m_den):
                        raise RuntimeError(f"Dense feature shape mismatch in {day_path}: {x_int_shape}")
                    for sparse_shape, _, _ in sparse_headers:
                        if sparse_shape != (self.day_row_counts[day_index],):
                            raise RuntimeError(
                                f"Sparse feature shape mismatch in {day_path}: {sparse_shape}"
                            )

                    if start_row > 0:
                        _skip_rows(y_stream, y_dtype, (), start_row)
                        _skip_rows(x_int_stream, x_int_dtype, (self.m_den,), start_row)
                        for stream, (_, _, dtype) in zip(sparse_streams, sparse_headers):
                            _skip_rows(stream, dtype, (), start_row)

                    rows_left = end_row - start_row
                    while rows_left > 0:
                        rows_needed = self.batch_size - pending_rows
                        rows_to_read = min(rows_needed, rows_left)

                        dense_chunk = _read_exact_rows(
                            x_int_stream, x_int_dtype, (self.m_den,), rows_to_read
                        )
                        label_chunk = _read_exact_rows(y_stream, y_dtype, (), rows_to_read)
                        sparse_chunk = [
                            _read_exact_rows(stream, dtype, (), rows_to_read)
                            for stream, (_, _, dtype) in zip(sparse_streams, sparse_headers)
                        ]

                        pending_dense = _append_rows(pending_dense, dense_chunk)
                        pending_labels = _append_rows(pending_labels, label_chunk)
                        if pending_sparse is None:
                            pending_sparse = sparse_chunk
                        else:
                            pending_sparse = [
                                _append_rows(existing, incoming)
                                for existing, incoming in zip(pending_sparse, sparse_chunk)
                            ]

                        pending_rows += rows_to_read
                        rows_left -= rows_to_read

                        if pending_rows == self.batch_size:
                            assert pending_dense is not None
                            assert pending_labels is not None
                            yield self._make_batch(
                                pending_dense,
                                pending_sparse or [],
                                pending_labels,
                            )
                            pending_dense = None
                            pending_sparse = None
                            pending_labels = None
                            pending_rows = 0
                finally:
                    y_stream.close()
                    x_int_stream.close()
                    for stream in sparse_streams:
                        stream.close()

    def __len__(self) -> int:
        return self.num_batches

def collate_wrapper_criteo_offset(list_of_tuples):
    # where each tuple is (X_int, X_cat, y)
    transposed_data = list(zip(*list_of_tuples))
    X_int = torch.stack(transposed_data[0])
    X_cat = torch.stack(transposed_data[1], dim=1)
    T = torch.stack(transposed_data[2])

    batchSize = X_cat.shape[1]
    featureCnt = X_cat.shape[0]

    
    lS_o = torch.arange(batchSize+1, dtype=torch.long).view(1,-1).expand(featureCnt, batchSize+1)

    return X_int, lS_o, X_cat, T


def collate_wrapper_criteo_length(list_of_tuples):
    # where each tuple is (X_int, X_cat, y)
    transposed_data = list(zip(*list_of_tuples))

    X_int = torch.stack(transposed_data[0])
    X_cat = torch.stack(transposed_data[1], dim=1)
    T = torch.stack(transposed_data[2])
    
    batchSize = X_cat.shape[1]
    featureCnt = X_cat.shape[0]

    lS_l = torch.ones((featureCnt, batchSize), dtype=torch.long)
    
    return X_int, lS_l, X_cat, T


def collate_wrapper_identity(data):
    return data


def _loader_worker_kwargs(num_workers: int) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {"num_workers": num_workers}
    if num_workers > 0:
        kwargs["prefetch_factor"] = 2
        kwargs["persistent_workers"] = True
    return kwargs


def _terabyte_data_and_loader(local_emb_list, args, split):
    batch_size = args.local_mini_batch_size * world_size if world_size > 0 else args.local_mini_batch_size
    dataset = CriteoTerabyteBatchDataset(
        batch_size=batch_size,
        local_emb_list=local_emb_list,
        fea_count_file=args.fea_count_file,
        max_ind_range=args.max_ind_range,
        split=split,
        root_path=args.data_path,
        offset_to_length_converter=args.offset_to_length_converter,
    )
    r0_print("Terabyte streaming loader uses num_workers=0 for compressed npz files.")
    loader = DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_wrapper_identity,
        pin_memory=False,
    )
    return dataset, loader



def test_criteo_data_and_loaders(local_emb_list, args):
    if getattr(args, "dataset_type", "kaggle") == "terabyte":
        test_data, test_loader = _terabyte_data_and_loader(local_emb_list, args, "test")
        r0_print("Test Dataset Ready")
        r0_print("Test Dataloader Ready")
        return test_data, test_loader
    
    test_data = CriteoKaggleDataset(
        local_emb_list=local_emb_list,
        preprossed_file=args.processed_data_file,
        raw_file=args.raw_data_file,
        day_count_file=args.day_count_file,
        fea_count_file=args.fea_count_file,
        npzfile=args.npzfile,
        max_ind_range=args.max_ind_range,
        randomize=args.data_randomize,
        split="test",
        memory_map=args.memory_map,
        root_path=args.data_path, 
        dataset_multiprocessing=args.dataset_multiprocessing
    )
    
    r0_print("Test Dataset Ready")
    collate_wrapper_criteo = collate_wrapper_criteo_offset
    if args.offset_to_length_converter:
        collate_wrapper_criteo = collate_wrapper_criteo_length

    test_loader = DataLoader(
        test_data,
        batch_size=args.local_mini_batch_size*world_size if world_size > 0 else args.local_mini_batch_size,
        shuffle=False,
        collate_fn=collate_wrapper_criteo,
        pin_memory=False,
        drop_last=True, # False
        **_loader_worker_kwargs(args.test_num_workers),
    )
    
    r0_print("Test Dataloader Ready")
    return test_data, test_loader


def train_criteo_data_and_loaders(local_emb_list, args):
    if getattr(args, "dataset_type", "kaggle") == "terabyte":
        train_data, train_loader = _terabyte_data_and_loader(local_emb_list, args, "train")
        r0_print("Train Dataset Ready")
        r0_print("Train Dataloader Ready")
        return train_data, train_loader

    train_data = CriteoKaggleDataset(
        local_emb_list=local_emb_list,
        preprossed_file=args.processed_data_file,
        raw_file=args.raw_data_file,
        day_count_file=args.day_count_file,
        fea_count_file=args.fea_count_file,
        npzfile=args.npzfile,
        max_ind_range=args.max_ind_range,
        randomize=args.data_randomize,
        split="train",
        memory_map=args.memory_map,
        root_path=args.data_path, 
        dataset_multiprocessing=args.dataset_multiprocessing
    )
    
    r0_print("Train Dataset Ready")
    collate_wrapper_criteo = collate_wrapper_criteo_offset
    if args.offset_to_length_converter:
        collate_wrapper_criteo = collate_wrapper_criteo_length

    train_loader = DataLoader(
        train_data,
        batch_size=args.local_mini_batch_size*world_size if world_size > 0 else args.local_mini_batch_size,
        shuffle=False,
        collate_fn=collate_wrapper_criteo,
        pin_memory=False,
        drop_last=True, # False
        **_loader_worker_kwargs(args.num_workers),
    )
    
    r0_print("Train Dataloader Ready")

    return train_data, train_loader



def _chunk_file_filter(
    chunk_lists: List[str],
    keys: List[str],
    num_samples: int,
    shuffle: bool,
    verbose: bool,
):
    def _chunk_list_generator(key):
        import re

        pattern = re.compile(r"(f\d+)_(\d+)_\[(\d+,\d+)\].pt")

        for chunk_list in chunk_lists:
            match = pattern.match(chunk_list)
            if match is not None and match.group(1) == key:
                yield chunk_list, int(match.group(2)), tuple(
                    map(int, match.group(3).split(","))
                )

    # sort by offsets
    keyed_chunk_list_names = {
        key: sorted(list(_chunk_list_generator(key)), key=lambda x: x[2][0])
        for key in keys
    }
    if shuffle:
        for key in keys:
            lst = keyed_chunk_list_names[key]
            np.random.shuffle(lst)
            keyed_chunk_list_names[key] = lst

    keyed_cum_samples = {}
    for key in keys:
        chunk_lst = keyed_chunk_list_names[key]

        new_chunk_lst = []
        cum_samples = 0
        print(
            "Sampling key: {} from {} chunks".format(key, len(chunk_lst))
        ) if verbose else None
        for chunk_name, chunk_size, chunk_ofs in chunk_lst:
            if num_samples >= 0 and cum_samples >= num_samples:
                break
            new_chunk_lst.append((chunk_name, chunk_size, chunk_ofs))

            chunk_num = chunk_size * (chunk_ofs[1] + 1 - chunk_ofs[0])
            cum_samples += chunk_num

        if num_samples >= 0 and cum_samples < num_samples:
            raise RuntimeError(
                "Not enough samples for key: {}[{}/{}]".format(
                    key, cum_samples, num_samples
                )
            )

        keyed_chunk_list_names[key] = new_chunk_lst
        keyed_cum_samples[key] = cum_samples

    # Check cum_samples is same for all keys
    cum_samples = list(keyed_cum_samples.values())
    assert len(set(cum_samples)) == 1, "cum_samples: {} are not same.".format(
        cum_samples
    )

    return keyed_chunk_list_names, cum_samples[0]




def _generate_keyed_chunk_map(keyed_chunk_list_names, batch_size, iter_num, verbose):
    def _gen_keyed_batched_ofs():
        keyed_batched_ofs: Dict[str, List[Tuple[List[str], Tuple[int, int]]]] = {
            key: [] for key in keyed_chunk_list_names.keys()
        }

        for key in keyed_chunk_list_names.keys():

            def _single_batch():
                batch_id = 0
                start_ofs = None
                cum_samples = 0
                batch_chunks = []

                for chunk_name, chunk_size, chunk_ofs in keyed_chunk_list_names[key]:
                    for i in range(chunk_ofs[1] + 1 - chunk_ofs[0]):
                        if start_ofs is None:
                            start_ofs = i
                        if chunk_name not in batch_chunks:
                            batch_chunks.append(chunk_name)

                        cum_samples += chunk_size

                        if cum_samples >= batch_size:
                            end_ofs = i

                            offsets = (start_ofs, end_ofs)
                            keyed_batched_ofs[key].append((batch_chunks, offsets))
                            batch_id += 1

                            cum_samples = 0
                            batch_chunks = []
                            start_ofs = None

                            if batch_id >= iter_num:
                                return

            _single_batch()

        return keyed_batched_ofs

    keyed_batched_ofs = _gen_keyed_batched_ofs()

    return keyed_batched_ofs


class SimpleJaggedTensor:
    def __init__(self, values: torch.Tensor, offsets: torch.Tensor):
        self._values = values
        self._offsets = offsets

    def values(self) -> torch.Tensor:
        return self._values

    def offsets(self) -> torch.Tensor:
        return self._offsets

    def lengths(self) -> torch.Tensor:
        return self._offsets[1:] - self._offsets[:-1]

    def to(self, device: torch.device):
        return SimpleJaggedTensor(
            self._values.to(device),
            self._offsets.to(device),
        )


class SimpleKeyedJaggedTensor:
    def __init__(self, keyed_tensors: Dict[str, SimpleJaggedTensor]):
        self._keyed_tensors = keyed_tensors

    def __getitem__(self, key: str) -> SimpleJaggedTensor:
        return self._keyed_tensors[key]

    def keys(self) -> List[str]:
        return list(self._keyed_tensors.keys())

    def to(self, device: torch.device):
        return SimpleKeyedJaggedTensor(
            {key: value.to(device) for key, value in self._keyed_tensors.items()}
        )


@contextmanager
def _temporary_fake_torchrec():
    previous_modules = {
        name: sys.modules.get(name)
        for name in ("torchrec", "torchrec.sparse", "torchrec.sparse.jagged_tensor")
    }

    class FakeKeyedJaggedTensor:
        __module__ = "torchrec.sparse.jagged_tensor"

        def values(self):
            return self._values

        def offsets(self):
            offsets = getattr(self, "_offsets", None)
            if offsets is not None:
                return offsets
            return torch.cat(
                [self._lengths.new_zeros(1), self._lengths.cumsum(dim=0)], dim=0
            )

        def lengths(self):
            lengths = getattr(self, "_lengths", None)
            if lengths is not None:
                return lengths
            offsets = self.offsets()
            return offsets[1:] - offsets[:-1]

        def keys(self):
            return list(getattr(self, "_keys", []))

        def to(self, device):
            for attr_name in ("_values", "_weights", "_lengths", "_offsets"):
                value = getattr(self, attr_name, None)
                if torch.is_tensor(value):
                    setattr(self, attr_name, value.to(device))
            return self

    fake_torchrec = types.ModuleType("torchrec")
    fake_sparse = types.ModuleType("torchrec.sparse")
    fake_jagged_tensor = types.ModuleType("torchrec.sparse.jagged_tensor")
    fake_jagged_tensor.KeyedJaggedTensor = FakeKeyedJaggedTensor
    fake_sparse.jagged_tensor = fake_jagged_tensor
    fake_torchrec.sparse = fake_sparse
    fake_torchrec.KeyedJaggedTensor = FakeKeyedJaggedTensor

    sys.modules["torchrec"] = fake_torchrec
    sys.modules["torchrec.sparse"] = fake_sparse
    sys.modules["torchrec.sparse.jagged_tensor"] = fake_jagged_tensor
    try:
        yield
    finally:
        for name, module in previous_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _ttrec_chunk_load(full_path: str):
    with _temporary_fake_torchrec():
        return torch.load(full_path, map_location="cpu", weights_only=False)


def _to_simple_jagged_tensor(chunk: Any) -> SimpleJaggedTensor:
    if isinstance(chunk, SimpleJaggedTensor):
        return chunk

    values = chunk.values() if hasattr(chunk, "values") else chunk._values
    offsets = None
    if hasattr(chunk, "offsets"):
        offsets = chunk.offsets()
    elif getattr(chunk, "_offsets", None) is not None:
        offsets = chunk._offsets

    if offsets is None:
        lengths = chunk.lengths() if hasattr(chunk, "lengths") else chunk._lengths
        offsets = torch.cat([lengths.new_zeros(1), lengths.cumsum(dim=0)], dim=0)

    return SimpleJaggedTensor(values=values, offsets=offsets)


class DirMetaDataset:
    def __init__(
        self,
        batch_size: int,
        keyed_chunk_map: Dict[str, List[Tuple[List[str], Tuple[int, int]]]],
        num_iters: int,
        sp_dir: str,
        num_indices: Dict[str, int],
        device: torch.device,
        verbose: bool = False,
    ):
        assert len(keyed_chunk_map.values()) > 0, "keyed_chunk_map is empty."
        assert (
            len(next(iter(keyed_chunk_map.values()))) == num_iters
        ), "num_iters: {} does not match the number of batches: {}".format(
            num_iters, len(next(iter(keyed_chunk_map.values())))
        )

        self.batch_size = batch_size
        self.keyed_chunk_map = keyed_chunk_map
        self.num_iters = num_iters
        self.sp_dir = sp_dir
        self.num_indices = num_indices
        self.verbose = verbose
        self.device = device

        self.keys = list(keyed_chunk_map.keys())

        self.reset()

    def reset(self, keys: Optional[List[int]] = None):
        if keys is None:
            self.indices_cache: Dict[int, SimpleKeyedJaggedTensor] = {}
        else:
            for key in keys:
                if key in self.indices_cache:
                    self.indices_cache.pop(key)

    def _load_chunk_list(self, file_name):
        full_path = os.path.join(self.sp_dir, file_name)
        obj = _ttrec_chunk_load(full_path)
        return obj

    def _load_kjt_from_file(self, idx):
        keyed_tensors = {}
        for key in self.keys:
            chunk_lists, (start_ofs, end_ofs) = self.keyed_chunk_map[key][idx]

            same_chunk_list = len(chunk_lists) == 1
            obj = self._load_chunk_list(chunk_lists[0])
            first_end_ofs = end_ofs + 1 if same_chunk_list else len(obj)
            start_kjt = [
                _to_simple_jagged_tensor(obj[i]["chunk"])
                for i in range(start_ofs, first_end_ofs)
            ]

            if not same_chunk_list:
                obj = self._load_chunk_list(chunk_lists[-1])
                end_kjt = [
                    _to_simple_jagged_tensor(obj[i]["chunk"]) for i in range(end_ofs + 1)
                ]
            else:
                end_kjt = []

            median_kjt = []
            for chunk_list in chunk_lists[1:-1]:
                obj = self._load_chunk_list(chunk_list)
                median_kjt.extend(
                    [_to_simple_jagged_tensor(obj[i]["chunk"]) for i in range(len(obj))]
                )

            key_cat_values = torch.cat(
                [kjt.values() for kjt in start_kjt + median_kjt + end_kjt]
            )
            key_cat_lengths = torch.cat(
                [kjt.lengths() for kjt in start_kjt + median_kjt + end_kjt]
            )
            assert key_cat_lengths.numel() >= self.batch_size
            fixed_lengths = key_cat_lengths[: self.batch_size]
            fixed_values = key_cat_values[: fixed_lengths.sum().item()]
            fixed_offsets = torch.cat(
                [fixed_lengths.new_zeros(1), fixed_lengths.cumsum(dim=0)], dim=0
            )

            assert fixed_lengths.numel() == self.batch_size
            assert fixed_offsets[-1].item() == fixed_values.numel()

            keyed_tensors[key] = SimpleJaggedTensor(
                values=fixed_values,
                offsets=fixed_offsets,
            )

        return SimpleKeyedJaggedTensor(keyed_tensors)

    def cache_and_return(self, idx, kjt: SimpleKeyedJaggedTensor):
        self.indices_cache[idx] = kjt
        return kjt

    def load_kjt(self, idx: int):
        if idx in self.indices_cache:
            print("Loading from cache: {}".format(idx)) if self.verbose else None
            return self.indices_cache[idx]
        else:
            print("Loading from file: {}".format(idx)) if self.verbose else None
            kjt = self._load_kjt_from_file(idx).to(self.device)
            return self.cache_and_return(idx, kjt)

    def __len__(self):
        return self.num_iters

    def __getitem__(self, idx: int) -> SimpleKeyedJaggedTensor:
        if idx >= self.num_iters:
            raise IndexError("Index {} out of range.".format(idx))

        return self.load_kjt(idx)

def load_dir_meta_datasets(
    batch_size: int,
    sp_dir: str,
    keys: List[str],
    num_indices: Optional[Dict[str, int]] = None,
    iter_num: int = 10,
    shuffle: bool = False,
    device: torch.device = torch.device("cpu"),
    verbose: bool = False,
):
    num_indices_save_name = "num_indices_per_key.pt"
    # cast to absolute path
    sp_dir = os.path.abspath(sp_dir)
    _num_indices: Dict[str, int] = torch.load(
        os.path.join(sp_dir, num_indices_save_name), weights_only=False
    )

    if num_indices is not None:
        for key in num_indices.keys():
            assert (
                num_indices[key] <= _num_indices[key]
            ), "num_indices[{}] should be less than {}.".format(key, _num_indices[key])
    else:
        num_indices = _num_indices

    keys = ["f{}".format(i) for i in range(len(num_indices))] if keys is None else keys

    num_samples = batch_size * iter_num
    keyed_chunk_list_names, real_samples = _chunk_file_filter(
        os.listdir(sp_dir), keys, num_samples, shuffle, verbose
    )
    real_samples = real_samples if num_samples < 0 else num_samples
    real_num_iters = real_samples // batch_size

    keyed_chunk_map = _generate_keyed_chunk_map(
        keyed_chunk_list_names, batch_size, real_num_iters, verbose
    )
    dataset = DirMetaDataset(
        batch_size,
        keyed_chunk_map,
        real_num_iters,
        sp_dir,
        num_indices,
        device,
        verbose,
    )
    return dataset


def keyed_meta_datasets_load(
    batch_size: int,
    keys: List[str],
    sp_dir: Optional[str] = None,
    num_indices: Optional[Dict[str, int]] = None,
    iter_num: int = 10,  # If use dir datasets, batches is max iters in sp_dir when iter_num is negative.
    shuffle: bool = False,
    use_random_datasets: bool = False,
    device: torch.device = torch.device("cpu"),
    verbose: bool = False,
):
    assert (sp_dir is not None), "sp_dir should be provided when use_random_datasets is False."

    return load_dir_meta_datasets(
        batch_size, sp_dir, keys, num_indices, iter_num, shuffle, device, verbose
    )


class MetaDataset:
    def __init__(
        self,
        batch_size: int,
        dense_in_features: int,
        sparse: DirMetaDataset,
        iter_num = 10,
        device: torch.device = torch.device("cpu"),
        verbose: bool = False
    ): 
        self.batch_size = batch_size
        self.dense_in_features = dense_in_features
        self.sparse = sparse
        self.iter_num = iter_num
        self.device = device
        self.verbose = verbose

    def __len__(self):
        return self.iter_num
    
    def __getitem__(self, idx: int):
        if idx >= self.iter_num:
            raise IndexError("Index {} out of range.".format(idx))

        sparse = self.sparse[idx]
        dense = torch.randn(self.batch_size, self.dense_in_features, device=self.device) 
        label = torch.randint(0, 2, (self.batch_size,), device=self.device).float()

        return sparse, dense, label

    def __iter__(self):
        for i in range(self.iter_num):
            yield self[i]

class MetaDatasetWrapper:
    def __init__(self, ttrec_dataset, local_emb_list, offset_to_length_converter):
        self.dataset = ttrec_dataset
        self.local_emb_list = local_emb_list
        self.offset_to_length_converter = offset_to_length_converter

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx: int):
        sparse, dense, label = self.dataset[idx]

        lS_i = []
        lS_o = []
        lS_l = []
        batch_size = dense.size(0)

        for emb_idx in self.local_emb_list:
            key = f"f{emb_idx}"
            jagged_tensor = sparse[key]
            lS_i.append(jagged_tensor.values())
            if self.offset_to_length_converter:
                lS_l.append(jagged_tensor.lengths())
            else:
                lS_o.append(jagged_tensor.offsets())

        if self.offset_to_length_converter:
            if lS_l:
                lS_ol = torch.stack(lS_l)
            else:
                lS_ol = torch.zeros((0, batch_size), dtype=torch.long, device=dense.device)
        else:
            if lS_o:
                lS_ol = torch.stack(lS_o)
            else:
                lS_ol = torch.zeros((0, batch_size + 1), dtype=torch.long, device=dense.device)

        return dense, lS_ol, lS_i, label


def test_meta_data_and_loaders(local_emb_list, args):
    global_keys = [f"f{i}" for i in range(args.num_sparse_features)]
    feature_batches = keyed_meta_datasets_load(
        batch_size=args.local_mini_batch_size * world_size if world_size > 0 else args.local_mini_batch_size,
        keys=global_keys,
        sp_dir=args.data_path,
        iter_num=args.iters,
        device=torch.device('cpu'),
        verbose=False,
    )
    dataset = MetaDataset(
        batch_size=args.local_mini_batch_size * world_size if world_size > 0 else args.local_mini_batch_size,
        dense_in_features=args.num_dense_features,
        sparse=feature_batches,
        iter_num=args.iters,
        device=torch.device('cpu') 
    )
    wrapper = MetaDatasetWrapper(dataset, local_emb_list, args.offset_to_length_converter)
    r0_print("Test Dataset (TTRec) Ready")
    test_loader = DataLoader(
        wrapper,
        batch_size=None,
        shuffle=False,
        collate_fn=collate_wrapper_identity,
        pin_memory=False,
        **_loader_worker_kwargs(args.test_num_workers),
    )
    r0_print("Test Dataloader (TTRec) Ready")
    return wrapper, test_loader


def train_meta_data_and_loaders(local_emb_list, args):
    global_keys = [f"f{i}" for i in range(args.num_sparse_features)]
    feature_batches = keyed_meta_datasets_load(
        batch_size=args.local_mini_batch_size * world_size if world_size > 0 else args.local_mini_batch_size,
        keys=global_keys,
        sp_dir=args.data_path,
        iter_num=args.iters,
        device=torch.device('cpu'),
        verbose=False,
    )
    dataset = MetaDataset(
        batch_size=args.local_mini_batch_size * world_size if world_size > 0 else args.local_mini_batch_size,
        dense_in_features=args.num_dense_features,
        sparse=feature_batches,
        iter_num=args.iters,
        device=torch.device('cpu') 
    )
    wrapper = MetaDatasetWrapper(dataset, local_emb_list, args.offset_to_length_converter)
    r0_print("Train Dataset (TTRec) Ready")
    train_loader = DataLoader(
        wrapper,
        batch_size=None,
        shuffle=False,
        collate_fn=collate_wrapper_identity,
        pin_memory=False,
        **_loader_worker_kwargs(args.num_workers),
    )
    r0_print("Train Dataloader (TTRec) Ready")
    return wrapper, train_loader
