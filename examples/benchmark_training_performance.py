"""Benchmark matched-target reads or similarity loss without changing training files."""

import argparse
import json
import platform
import resource
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from vaedecon.data.datasets import (
    _IndexedSCTTargets,
    _iter_indexed_sct_profiles,
    _load_cached_aligned_sct_geps,
)
from vaedecon.models.base.base_utils import EPS
from vaedecon.models.vae.vae_model import VAE
from vaedecon.trainers.base_trainer import _collect_non_finite_output_terms
from vaedecon.utility.read_file import ReadH5AD


def original_similarity(pred, truth, mask):
    result = pred.new_zeros(())
    count = 0
    for cell in range(pred.shape[2]):
        selected = mask[:, cell]
        n = int(selected.sum().item())
        if n < 2:
            continue
        p = F.normalize(pred[selected, :, cell], dim=1, eps=EPS)
        t = F.normalize(truth[selected, :, cell], dim=1, eps=EPS)
        difference = (p @ p.T - t @ t.T).abs()
        off_diagonal = ~torch.eye(n, device=pred.device, dtype=torch.bool)
        result = result + difference[off_diagonal].mean()
        count += 1
    return result / max(count, 1)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_loss(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    pred = torch.randn(args.batch_size, args.genes, args.cell_types, device=device, requires_grad=True)
    truth = torch.randn_like(pred)
    mask = torch.rand(args.batch_size, args.cell_types, device=device) > 0.1
    proportions = torch.ones_like(mask, dtype=pred.dtype)

    def candidate():
        return VAE._masked_inter_sample_similarity_loss(
            object(), pred, truth, mask, proportions, 0.005
        ).mean()

    def baseline():
        return original_similarity(pred, truth, mask)

    results = {}
    for name, function in (("baseline", baseline), ("candidate", candidate)):
        if args.compile:
            function = torch.compile(function)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        warmup_seconds = 0.0
        for step in range(args.warmup + args.iterations):
            synchronize(device)
            start = time.perf_counter()
            if args.phase == "validation":
                with torch.no_grad():
                    result = function()
            else:
                result = function()
                torch.autograd.grad(result, pred)
            synchronize(device)
            elapsed = time.perf_counter() - start
            if step >= args.warmup:
                times.append(elapsed)
            else:
                warmup_seconds += elapsed
        results[name] = {
            "median_seconds": statistics.median(times),
            "min_seconds": min(times),
            "max_seconds": max(times),
            "loss": float(result.detach().cpu()),
            "warmup_seconds": warmup_seconds,
        }
        if device.type == "cuda":
            results[name]["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(device)
    results["device"] = str(device)
    results["phase"] = args.phase
    results["compiled"] = args.compile
    results["shape"] = [args.batch_size, args.genes, args.cell_types]
    results["dtype"] = str(pred.dtype)
    return results


class TargetCacheDataset(Dataset):
    def __init__(self, cache_dir, storage):
        self.cache_dir = Path(cache_dir)
        self.storage = storage
        self.targets = None
        path = self.cache_dir / (
            "indexed_sct_indices.npy" if storage == "indexed" else "true_sct_gep.npy"
        )
        self.length = np.load(path, mmap_mode="r", allow_pickle=False).shape[0]

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if self.targets is None:
            if self.storage == "indexed":
                bank = np.load(self.cache_dir / "indexed_sct_bank.npy", mmap_mode="r")
                indices = np.load(self.cache_dir / "indexed_sct_indices.npy", mmap_mode="r")
                self.targets = _IndexedSCTTargets(bank, indices)
            else:
                self.targets = np.load(self.cache_dir / "true_sct_gep.npy", mmap_mode="r")
        return torch.tensor(self.targets[index], dtype=torch.float32)


def benchmark_loader(args):
    dataset = TargetCacheDataset(args.cache_dir, args.storage)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, generator=generator,
    )
    iterator = iter(loader)
    times = []
    samples = 0
    for step in range(args.warmup + args.iterations):
        start = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        elapsed = time.perf_counter() - start
        if step >= args.warmup:
            times.append(elapsed)
            samples += batch.shape[0]
    return {
        "storage": args.storage,
        "dataset_samples": len(dataset),
        "samples_per_second": samples / sum(times),
        "median_batch_seconds": statistics.median(times),
        "workers": args.workers,
        "batch_size": args.batch_size,
        "iterations": args.iterations,
        "warmup_batches": args.warmup,
        "platform": platform.system(),
        "parent_peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def benchmark_finite(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    shape = (args.batch_size, args.genes, args.cell_types)
    output = {f"tensor_{i}": torch.randn(shape, device=device) for i in range(3)}
    output["loss"] = torch.tensor(1.0, device=device)

    def baseline():
        return all(bool(torch.isfinite(value).all()) for value in output.values())

    def candidate():
        return not _collect_non_finite_output_terms(output)

    results = {}
    for name, function in (("baseline", baseline), ("candidate", candidate)):
        times = []
        for step in range(args.warmup + args.iterations):
            synchronize(device)
            start = time.perf_counter()
            valid = function()
            synchronize(device)
            elapsed = time.perf_counter() - start
            if step >= args.warmup:
                times.append(elapsed)
        results[name] = {"median_seconds": statistics.median(times), "all_finite": valid}
    results.update({"device": str(device), "shape": list(shape), "dtype": "torch.float32"})
    return results


def benchmark_reference(args):
    reader = ReadH5AD(args.reference, backed="r")
    try:
        source = reader.get_h5ad()
        source_ids = source.obs_names.drop_duplicates().to_numpy()
        genes = (
            args.gene_list_file.read_text(encoding="utf-8").splitlines()
            if args.gene_list_file else source.var_names.to_list()
        )
        if not genes or args.profiles > len(source_ids):
            raise ValueError("The gene list must be nonempty and profiles cannot exceed source rows.")
        rng = np.random.default_rng(args.seed)
        selected = source_ids[rng.choice(len(source_ids), args.profiles, replace=False)].tolist()
    finally:
        reader.close()

    def baseline():
        for start in range(0, len(selected), 4096):
            yield _load_cached_aligned_sct_geps(
                args.reference, selected[start:start + 4096], genes,
                cache_sct_query_results=False,
            )

    started_at = time.perf_counter()
    chunks = (
        baseline() if args.implementation == "baseline"
        else _iter_indexed_sct_profiles(args.reference, selected, genes)
    )
    count = 0
    checksum = 0.0
    for chunk in chunks:
        values = chunk.to_numpy(dtype=np.float32, copy=False)
        count += len(values)
        checksum += float(values.sum(dtype=np.float64))
    elapsed = time.perf_counter() - started_at
    return {
        "implementation": args.implementation,
        "source": str(args.reference),
        "profiles_requested": len(selected),
        "profiles_read": count,
        "genes": len(genes),
        "elapsed_seconds": elapsed,
        "profiles_per_second": count / elapsed,
        "value_sum": checksum,
        "platform": platform.system(),
        "parent_peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("loss", "finite", "loader", "reference"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--phase", choices=("train", "validation"), default="train")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--genes", type=int, default=6025)
    parser.add_argument("--cell-types", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--storage", choices=("dense", "indexed"), default="dense")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--gene-list-file", type=Path)
    parser.add_argument("--profiles", type=int, default=8192)
    parser.add_argument("--implementation", choices=("baseline", "candidate"), default="candidate")
    args = parser.parse_args()
    if min(args.batch_size, args.genes, args.cell_types, args.iterations) < 1 or args.warmup < 0:
        parser.error("batch size, dimensions, and iterations must be positive; warmup must be nonnegative")
    if args.mode == "loader" and args.cache_dir is None:
        parser.error("--cache-dir is required for loader mode")
    if args.mode == "reference" and (args.reference is None or args.profiles < 1):
        parser.error("reference mode requires --reference and a positive --profiles count")
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.compile and args.warmup == 0:
        parser.error("--compile requires at least one warmup iteration")
    functions = {
        "loss": benchmark_loss, "finite": benchmark_finite, "loader": benchmark_loader,
        "reference": benchmark_reference,
    }
    result = functions[args.mode](args)
    result.update({"torch_version": torch.__version__, "seed": args.seed})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
