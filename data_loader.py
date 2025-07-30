from datetime import datetime
from collections import OrderedDict
import math
# from torch.utils.data import Dataset
import os
from pathlib import Path
import random
import glob
from functools import partial
from utils_mp import load_chunk, load_chunk_safe
from multiprocessing import Pool
from itertools import chain
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import torch
from torch.utils.data import DataLoader, Dataset
from collator import Collator
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from datasets import concatenate_datasets
from transformers import AutoTokenizer, get_scheduler
import argparse
import json
from typing import Union

# helper to compute total real tokens in a Dataset
def compute_total_tokens(ds: Union[Dataset, object]) -> int:
    """
    If `ds` has an index_map of (path, seq_idx, start, end) tuples,
    sum up (end - start). Otherwise assume __getitem__ returns a dict
    with 'input_ids' and sum their lengths.
    """
    if hasattr(ds, "index_map"):
        return sum(end - start for (_, _, start, end) in ds.index_map)
    # fallback for map‐style datasets returning dicts
    return sum(len(ex["input_ids"]) for ex in ds)

def _load_chunk_path(path):
    """Top‐level helper so ProcessPoolExecutor can pickle it."""
    return torch.load(path, map_location="cpu")

def _chunk_to_sequences(args):
    """Helper to build fixed‐size blocks from one chunk in parallel."""
    chunk, block_size, pad_token_id = args
    sequences = []
    for sequence in chunk:
        seq = sequence.tolist() if isinstance(sequence, torch.Tensor) else sequence
        if len(seq) < block_size:
            pad = pad_token_id or 0
            sequences.append(seq + [pad] * (block_size - len(seq)))
        else:
            for i in range(0, len(seq), block_size):
                sub = seq[i : i + block_size]
                if len(sub) < block_size:
                    pad = pad_token_id or 0
                    sub = sub + [pad] * (block_size - len(sub))
                sequences.append(sub)
    return sequences

# helper to build index entries for one chunk file in parallel
def _index_for_path(args):
    path, block_size = args
    seqs = torch.load(path, map_location="cpu")
    entries = []
    for seq_i, seq in enumerate(seqs):
        length = len(seq)
        if length <= block_size:
            entries.append((path, seq_i, 0, length))
        else:
            for i in range(0, length, block_size):
                j = min(length, i + block_size)
                entries.append((path, seq_i, i, j))
    return entries

class ChunkedDataset(Dataset):
    def __init__(self, chunk_paths, block_size, dtype=torch.uint16, pad_token_id=None, cache_size=2):
        # shuffle once
        self.chunk_paths = list(chunk_paths)
        random.shuffle(self.chunk_paths)
        self.block_size   = block_size
        self.dtype        = dtype
        self.pad_token_id = pad_token_id or 0
        self.cache_size   = cache_size
        # path -> loaded list of sequences
        self._chunk_cache = OrderedDict()
        # build a flat index of every block
        self._build_index()

    def _build_index(self):
        """Create self.index_map = [ (path, seq_idx, start, end), ... ]"""
        # build flat index in parallel by chunk file
        args = [(path, self.block_size) for path in self.chunk_paths]
        max_workers = min(mp.cpu_count(), len(args))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            lists_of_entries = executor.map(_index_for_path, args)
        # flatten into a single index_map
        self.index_map = list(chain.from_iterable(lists_of_entries))

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        path, seq_i, start, end = self.index_map[idx]
        # simple LRU cache
        if path not in self._chunk_cache:
            data = torch.load(path, map_location="cpu")
            self._chunk_cache[path] = data
            # evict oldest if over capacity
            if len(self._chunk_cache) > self.cache_size:
                self._chunk_cache.popitem(last=False)
        seq = self._chunk_cache[path][seq_i]
        sub = seq[start:end] if isinstance(seq, torch.Tensor) else seq[start:end]
        lst = sub.tolist() if isinstance(sub, torch.Tensor) else sub
        if len(lst) < self.block_size:
            lst = lst + [self.pad_token_id] * (self.block_size - len(lst))
        return torch.tensor(lst, dtype=self.dtype)


# class ChunkedDataset(Dataset):
#     def __init__(self, chunk_paths, block_size, dtype=torch.uint16):
#         # shuffle once for randomness
#         self.chunk_paths = random.sample(chunk_paths, k=len(chunk_paths))
#         self.block_size = block_size
#         self.dtype = dtype
#         self.chunk_cache = {}      # will hold loaded chunks
#         self._build_index()        # build flat index of all blocks

#     def _build_index(self):
#         """Build a flat index of (path, seq_idx, start, end) for every block."""
#         self.index_map = []
#         for path in self.chunk_paths:
#             sequences = torch.load(path, map_location="cpu")
#             for seq_idx, seq in enumerate(sequences):
#                 length = len(seq)
#                 if length <= self.block_size:
#                     self.index_map.append((path, seq_idx, 0, length))
#                 else:
#                     for i in range(0, length, self.block_size):
#                         self.index_map.append((path, seq_idx, i, min(length, i + self.block_size)))

#     def __len__(self):
#         return len(self.index_map)

#     def __getitem__(self, idx):
#         path, seq_idx, start, end = self.index_map[idx]
#         if path not in self.chunk_cache:
#             self.chunk_cache[path] = torch.load(path, map_location="cpu")
#         seq = self.chunk_cache[path][seq_idx]
#         return torch.tensor(seq[start:end], dtype=self.dtype)


def count_batches_in_chunk(args):
    path, block_size, batch_size = args
    seqs = torch.load(path, map_location="cpu")
    # count how many sequences have length <= block_size
    total = 0
    total += sum(1 for seq in seqs if len(seq) < block_size)
    total += sum(len(seq) // block_size for seq in seqs if len(seq) >= block_size)
    return total // batch_size
    # return sum(len(seq)//block_size for seq in seqs)


def create_and_cache_splits(config):
    """Create train/val/test splits once and cache them."""
    
    cache_path = config["cache_path"]
    # Create splits directory
    splits_dir = Path(cache_path) / "splits"
    splits_dir.mkdir(exist_ok=True)
    
    # Check if splits already exist
    splits_file = splits_dir / "dataset_splits.json"
    if splits_file.exists():
        print("Dataset splits already exist, loading cached splits...")
        with open(splits_file, 'r') as f:
            splits = json.load(f)
        return splits['train_paths'], splits['val_paths'], splits['test_paths']
    
    # Create new splits
    print("Creating new dataset splits...")
    chunk_paths = sorted(glob.glob(os.path.join(cache_path, "chunk*.pt")))
    
    # Shuffle once and save the order
    random.shuffle(chunk_paths)
    
    train_frac = config.get("train_frac", 0.95)
    # val_frac   = config.get("val_frac", 0.025)
    val_frac   = config.get("val_frac", 0.0005)
    
    N = len(chunk_paths)
    idx1 = int(train_frac * N)
    idx2 = int((train_frac + val_frac) * N)

    train_paths = chunk_paths[:idx1]
    val_paths   = chunk_paths[idx1:idx2]
    test_paths  = chunk_paths[idx2:]
    
    # Cache the splits
    splits = {
        'train_paths': train_paths,
        'val_paths': val_paths,
        'test_paths': test_paths,
        'created_at': str(datetime.now()),
        'config': {
            'train_frac': train_frac,
            'val_frac': val_frac,
            'total_chunks': N
        }
    }
    
    with open(splits_file, 'w') as f:
        json.dump(splits, f, indent=2)
    
    print(f"Cached dataset splits to {splits_file}")
    print(f"Train: {len(train_paths)}, Val: {len(val_paths)}, Test: {len(test_paths)}")
    
    return train_paths, val_paths, test_paths

def data_loader(config, tokenizer, cache_path):
    block_size = config["block_size"]
    batch_size = config["batch_size"]

    # Load or create cached splits
    train_paths, val_paths, test_paths = create_and_cache_splits(config)

    pad_id = tokenizer.pad_token_id
    print("Creating ChunkedDataset instances (with padding)...")
    train_ds = ChunkedDataset(train_paths, block_size=block_size, pad_token_id=pad_id)
    val_ds   = ChunkedDataset(val_paths,   block_size=block_size, pad_token_id=pad_id)
    test_ds  = ChunkedDataset(test_paths,  block_size=block_size, pad_token_id=pad_id)

    # Compute total tokens for each split
    total_tokens_train = compute_total_tokens(train_ds)
    total_tokens_val   = compute_total_tokens(val_ds)
    total_tokens_test  = compute_total_tokens(test_ds)
    print(f"Total tokens → train: {total_tokens_train:,}, val: {total_tokens_val:,}, test: {total_tokens_test:,}")

    # Print length of datasets
    print(f"Train dataset length: {len(train_ds)}")
    print(f"Val dataset length: {len(val_ds)}")
    print(f"Test dataset length: {len(test_ds)}")

    collate_fn = Collator(pad_id)

    # build loaders (now we can use shuffle since it's a regular Dataset)
    print("Creating DataLoader instances...")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=16, pin_memory=True,
                              collate_fn=collate_fn, prefetch_factor=8, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True,
                              collate_fn=collate_fn, prefetch_factor=2, drop_last=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True,
                              collate_fn=collate_fn, prefetch_factor=2, drop_last=True)

    print(f"Data preparation complete. "
          f"Train files: {len(train_paths)}, "
          f"Val files: {len(val_paths)}, "
          f"Test files: {len(test_paths)}")

    # return train_loader, val_loader, test_loader, collate_fn, total_tokens_train
    return val_loader, val_loader, test_loader, collate_fn, total_tokens_val

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Iter Data Loader Script")
    parser.add_argument("--config_path", type=str, required=True, help="Path to the configuration file")
    args = parser.parse_args()

    with open(args.config_path, "r") as config_file:
        config = json.load(config_file)

    block_size = config["block_size"]
    batch_size = config["batch_size"]

    # Load or create cached splits
    train_paths, val_paths, test_paths = create_and_cache_splits(config)