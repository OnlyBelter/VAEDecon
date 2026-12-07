from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import gc
import hashlib
import json
import shutil
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import logging
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate
from tqdm.auto import tqdm

from ..utility.read_file import ReadExp, ReadH5AD
from ..utility import non_log2log_cpm, check_dir, log_message
from ..configs import GEPDatasetConfig

logger = logging.getLogger(__name__)

# make it print to the console.
console = logging.StreamHandler()
logger.addHandler(console)
logger.setLevel(logging.INFO)

_DEFAULT_MAX_PARALLEL_SOURCE_FILE_LOADS = 2
_LARGE_DATASET_DIRECT_PREPROCESSING_THRESHOLD = 12
_LARGE_SCT_TARGET_SAMPLE_THRESHOLD = 500_000
_SCT_TARGET_MAX_BLOCK_BYTES = 32 * 1024 * 1024
_SCT_TARGET_PROGRESS_LOG_INTERVAL_SECONDS = 60.0
SCT_TARGET_SCALE_VERSION = "model-genes-cpm-log2-v1"


class DatasetOutput(OrderedDict):
    """Base DatasetOutput class fixing the output type from the dataset. This class is inspired from
    the ``ModelOutput`` class from huggingface transformers library"""

    def __getitem__(self, k):
        if isinstance(k, str):
            self_dict = {k: v for (k, v) in self.items()}
            return self_dict[k]
        else:
            return self.to_tuple()[k]

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __setattr__(self, name, value):
        if name.startswith("_"):
            super().__setattr__(name, value)
        else:
            self[name] = value
            super().__setattr__(name, value)

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        super().__setattr__(key, value)

    def to_tuple(self) -> tuple[Any, ...]:
        """
        Convert self to a tuple containing all the attributes/keys that are not ``None``.
        """
        return tuple(self[k] for k in self.keys())


def collate_dataset_output(batch):
    """Collate function that treats the `DatasetOutput` class correctly."""
    if isinstance(batch[0], DatasetOutput):
        # `default_collate` returns a dict for older versions of PyTorch.
        return DatasetOutput(**default_collate(batch))
    else:
        return default_collate(batch)


class BaseDataset(Dataset):
    """This class is the Base class for pythae's dataset

    A ``__getitem__`` is redefined and outputs a python dictionnary
    with the keys corresponding to `data` and `labels`.
    This Class should be used for any new data sets.
    """

    def __init__(self, data, labels):
        self.labels = labels.type(torch.float)
        self.data = data.type(torch.float)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        """Generates one sample of data

        Args:
            index (int): The index of the data in the Dataset

        Returns:
            (dict): A dictionnary with the keys 'data' and 'labels' and corresponding
            torch.Tensor
        """
        # Select sample
        X = self.data[index]
        y = self.labels[index]

        return DatasetOutput(data=X, labels=y)


def load_gene_list(file_path: Path) -> list[str]:
    with open(file_path, 'r') as f:
        gene_list = f.read().splitlines()
    # gene_list = [gene.strip() for gene in gene_list]
    return gene_list


def _read_source_gene_names(file_path: Union[str, Path]) -> list[str]:
    """Read only gene names from one source file without materializing full data."""
    path = Path(file_path)
    path_str = str(path)
    if path_str.endswith(".h5ad"):
        h5ad_obj = ReadH5AD(path, backed="r")
        try:
            return [str(gene) for gene in h5ad_obj.get_var_names()]
        finally:
            h5ad_obj.close()
    if path_str.endswith(".csv"):
        header_df = pd.read_csv(path, nrows=0)
        return [str(col) for col in header_df.columns.tolist()[1:]]
    raise ValueError(f"Unrecognized file format: {path}")


def _ordered_intersection(base_order: Sequence[str], keep: set[str]) -> list[str]:
    """Return items from base_order that are present in keep, preserving order."""
    return [item for item in base_order if item in keep]


def _discover_final_target_gene_list(
    file_paths: Sequence[Union[str, Path]],
    gene_list_file: Optional[Union[str, Path]] = None,
) -> list[str]:
    """Compute the final ordered common gene list before reading full matrices."""
    if not file_paths:
        raise ValueError("No data loaded. Please check file_paths.")

    source_gene_lists = [_read_source_gene_names(path_like) for path_like in file_paths]
    common_gene_set = set(source_gene_lists[0])
    for gene_list in source_gene_lists[1:]:
        common_gene_set &= set(gene_list)

    if gene_list_file is not None:
        configured_gene_list = [str(gene) for gene in load_gene_list(Path(gene_list_file))]
        final_genes = _ordered_intersection(configured_gene_list, common_gene_set)
    else:
        final_genes = _ordered_intersection(source_gene_lists[0], common_gene_set)

    if not final_genes:
        raise ValueError("No common genes remain after source intersection and configured gene filtering.")

    log_message(f"Discovered {len(final_genes)} common target genes before full matrix loading.")
    return final_genes


def _load_or_create_cached_common_gene_list(
    file_paths: Sequence[Union[str, Path]],
    *,
    gene_list_file: Optional[Union[str, Path]] = None,
    cache_file_path: Optional[Union[str, Path]] = None,
) -> list[str]:
    """Load the cache-local common gene list when available, otherwise discover and save it."""
    cache_path = Path(cache_file_path) if cache_file_path is not None else None
    if cache_path is not None and cache_path.exists():
        cached_genes = [str(gene) for gene in load_gene_list(cache_path)]
        if cached_genes:
            log_message(f"Loaded {len(cached_genes)} common target genes from {cache_path}")
            return cached_genes
        logger.warning(f"Cached common gene list is empty at {cache_path}; rediscovering it.")

    final_genes = _discover_final_target_gene_list(
        file_paths=file_paths,
        gene_list_file=gene_list_file,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        GEPCacheManager.save_list_txt(final_genes, cache_path)
        log_message(f"Saved {len(final_genes)} common target genes to {cache_path}")
        return [str(gene) for gene in load_gene_list(cache_path)]
    return final_genes


def _reindex_expression_to_gene_list(exp_df: pd.DataFrame, target_gene_list: Sequence[str]) -> pd.DataFrame:
    """Reindex expression columns to the requested gene order, filling missing genes with zeros."""
    if exp_df.empty:
        return pd.DataFrame(columns=list(target_gene_list), index=exp_df.index)
    return exp_df.reindex(columns=list(target_gene_list), fill_value=0.0)


def _normalize_matched_sct_geps(exp_df: pd.DataFrame, source: Path) -> pd.DataFrame:
    """Normalize selected log-expression genes per SCT profile without modifying the raw cache."""
    if exp_df.empty:
        return exp_df.copy()
    result = np.empty(exp_df.shape, dtype=np.float32)
    for start in range(0, len(exp_df), 1024):
        stop = min(start + 1024, len(exp_df))
        values = exp_df.iloc[start:stop].to_numpy(dtype=np.float64)
        invalid = (~np.isfinite(values) | (values < 0)).any(axis=1)
        with np.errstate(over="ignore", invalid="ignore"):
            linear = np.expm1(values * np.log(2.0))
        totals = linear.sum(axis=1)
        invalid |= ~np.isfinite(totals) | (totals <= 0)
        if invalid.any():
            ids = exp_df.index[start:stop][invalid].tolist()[:5]
            raise ValueError(
                f"Invalid or zero selected-gene SCT expression in {source}; "
                f"affected SCT profiles: {ids}"
            )
        result[start:stop] = np.log2(1.0 + linear * (1e6 / totals[:, None]))
    return pd.DataFrame(result, index=exp_df.index, columns=exp_df.columns)


def _load_bulk_sample_ids_from_file(file_path: Union[str, Path]) -> list[str]:
    """Load bulk sample IDs from a training expression file without full preprocessing."""
    path = Path(file_path)
    if str(path).endswith(".h5ad"):
        h5ad_obj = ReadH5AD(path, backed="r")
        try:
            return h5ad_obj.get_h5ad().obs_names.to_list()
        finally:
            h5ad_obj.close()
    if str(path).endswith(".csv"):
        df = pd.read_csv(path, index_col=0)
        return df.index.astype(str).tolist()
    raise ValueError(f"Unrecognized training set file format: {path}")


def _namespace_sample_ids(sample_ids: Sequence[Union[str, Path]], namespace: Optional[str]) -> list[str]:
    """Add a stable namespace prefix to sample IDs for internal dataset alignment."""
    if namespace is None or str(namespace).strip() == "":
        return [str(sample_id) for sample_id in sample_ids]
    prefix = str(namespace).strip()
    return [f"{prefix}::{sample_id}" for sample_id in sample_ids]


def _load_cached_aligned_sct_geps(
    sct_gep_fp: Path,
    selected_cell_ids: list[str],
    target_gene_list: list[str],
    cache_sct_query_results: bool = True,
    sct_query_cache_file_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Load matched SCT cells and align them to the requested bulk gene order."""
    if not selected_cell_ids:
        return pd.DataFrame(columns=target_gene_list)

    source_stat = sct_gep_fp.stat()
    cache_identity = [str(sct_gep_fp.resolve()), source_stat.st_size, source_stat.st_mtime_ns,
                      target_gene_list, "unrounded-v1"]
    gene_key = hashlib.sha256(json.dumps(cache_identity).encode("utf-8")).hexdigest()[:16]
    cache_base = Path(sct_query_cache_file_path) if sct_query_cache_file_path else Path(
        str(sct_gep_fp) + ".query_cache.pkl"
    )
    cache_fp = cache_base.with_name(f"{cache_base.name}.{gene_key}.pkl")

    cached_df = pd.DataFrame()
    if cache_sct_query_results and cache_fp.exists():
        try:
            cache_obj = pd.read_pickle(cache_fp)
            if (
                isinstance(cache_obj, dict)
                and cache_obj.get("source_path") == str(sct_gep_fp)
                and cache_obj.get("source_mtime_ns") == sct_gep_fp.stat().st_mtime_ns
                and cache_obj.get("gene_list") == target_gene_list
                and isinstance(cache_obj.get("df"), pd.DataFrame)
            ):
                cached_df = cache_obj["df"]
        except Exception as e:
            logger.warning(f"Failed to read SCT query cache {cache_fp}: {e}")

    cached_index = set(cached_df.index.tolist())
    missing_ids = [cid for cid in selected_cell_ids if cid not in cached_index]
    if missing_ids:
        sct_loader = ReadH5AD(sct_gep_fp, backed="r")
        try:
            fetched_df = sct_loader.get_df(
                obs_names=missing_ids,
                var_names=target_gene_list,
                round_decimals=None,
            )
        finally:
            sct_loader.close()
        if not fetched_df.empty:
            cached_df = pd.concat([cached_df, fetched_df], axis=0)
            cached_df = cached_df[~cached_df.index.duplicated(keep="last")]

            if cache_sct_query_results:
                try:
                    cache_fp.parent.mkdir(parents=True, exist_ok=True)
                    pd.to_pickle(
                        {
                            "source_path": str(sct_gep_fp),
                            "source_mtime_ns": sct_gep_fp.stat().st_mtime_ns,
                            "gene_list": target_gene_list,
                            "df": cached_df,
                        },
                        cache_fp,
                    )
                except Exception as e:
                    logger.warning(f"Failed to write SCT query cache {cache_fp}: {e}")

    cached_index = set(cached_df.index.tolist())
    present_ids = [cid for cid in selected_cell_ids if cid in cached_index]
    sct_geps_df_raw = cached_df.loc[present_ids, :]

    if sct_geps_df_raw.empty:
        return pd.DataFrame(columns=target_gene_list)

    aligned = _reindex_expression_to_gene_list(sct_geps_df_raw, target_gene_list)
    return _normalize_matched_sct_geps(aligned, sct_gep_fp)


def _read_indexed_csc_block(matrix, selected_rows, gene_positions, block_bytes):
    """Gather CSC columns without materializing the full sparse source."""
    group = getattr(matrix, "group", None)
    if group is None:
        group = getattr(matrix, "_group", None)
    if group is None:
        raise ValueError("Cannot access the backed CSC reference arrays.")
    source_indices = group["indices"]
    source_values = group["data"]
    indptr = group["indptr"]
    result = np.zeros((len(selected_rows), len(gene_positions)), dtype=matrix.dtype)
    bytes_per_entry = source_indices.dtype.itemsize + source_values.dtype.itemsize
    entries_per_block = max(1, block_bytes // max(1, bytes_per_entry))
    for column, gene_position in enumerate(gene_positions):
        start, end = int(indptr[gene_position]), int(indptr[gene_position + 1])
        for offset in range(start, end, entries_per_block):
            stop = min(offset + entries_per_block, end)
            rows = np.asarray(source_indices[offset:stop])
            locations = np.searchsorted(selected_rows, rows)
            valid = locations < len(selected_rows)
            valid[valid] &= selected_rows[locations[valid]] == rows[valid]
            if valid.any():
                values = np.asarray(source_values[offset:stop])
                np.add.at(result[:, column], locations[valid], values[valid])
    return result


def _iter_indexed_sct_profiles(
    sct_gep_fp: Path,
    selected_cell_ids: Sequence[str],
    target_gene_list: Sequence[str],
    *,
    block_bytes: int = _SCT_TARGET_MAX_BLOCK_BYTES,
):
    """Yield normalized profiles from bounded source-ordered row reads."""
    if not selected_cell_ids:
        return
    reader = ReadH5AD(sct_gep_fp, backed="r")
    try:
        source = reader.get_h5ad()
        source_rows = {str(name): i for i, name in enumerate(source.obs_names)}
        positions = np.array(
            sorted({source_rows[str(name)] for name in selected_cell_ids if str(name) in source_rows}),
            dtype=np.int64,
        )
        source_genes = pd.Index(source.var_names)
        if not source_genes.is_unique:
            raise ValueError(f"Duplicate gene names in SCT reference: {sct_gep_fp}")
        gene_positions = source_genes.get_indexer(target_gene_list)
        present_genes = gene_positions >= 0
        if positions.size == 0 or not present_genes.any():
            return

        matrix = source.X
        sparse_format = getattr(matrix, "format", None)
        if sparse_format is None:
            sparse_format = getattr(matrix, "format_str", None)
        # Account conservatively for dense values and sparse index arrays.
        bytes_per_row = max(1, source.n_vars * max(16, np.dtype(matrix.dtype).itemsize))
        rows_per_block = max(1, block_bytes // bytes_per_row)
        chunks = getattr(matrix, "chunks", None)
        chunk_rows = int(chunks[0]) if chunks else 1
        align_chunks = 1 < chunk_rows <= rows_per_block
        if align_chunks:
            rows_per_block = (rows_per_block // chunk_rows) * chunk_rows
        current = 0
        while current < len(positions):
            first = int(positions[current])
            if align_chunks:
                first = (first // chunk_rows) * chunk_rows
            stop_at = min(source.n_obs, first + rows_per_block)
            following = int(np.searchsorted(positions, stop_at, side="left"))
            selected_rows = positions[current:following]
            stop = int(selected_rows[-1]) + 1
            if align_chunks:
                stop = min(source.n_obs, ((stop + chunk_rows - 1) // chunk_rows) * chunk_rows)
            if sparse_format == "csc":
                block = _read_indexed_csc_block(
                    matrix, selected_rows, gene_positions[present_genes], block_bytes
                )
            else:
                block = matrix[first:stop, :]
                block = block[selected_rows - first, :][:, gene_positions[present_genes]]
                if hasattr(block, "toarray"):
                    block = block.toarray()
            values = np.zeros((len(selected_rows), len(target_gene_list)), dtype=np.float32)
            values[:, present_genes] = np.asarray(block, dtype=np.float32)
            aligned = pd.DataFrame(
                values,
                index=source.obs_names[selected_rows],
                columns=target_gene_list,
            )
            yield _normalize_matched_sct_geps(aligned, sct_gep_fp)
            current = following
    finally:
        reader.close()


def _filter_sample2cell_mapping(
    sample2cell_fp: Path,
    raw_bulk_sample_ids: list[str],
) -> pd.DataFrame:
    """Filter one sample-to-cell mapping file to the requested bulk samples."""
    sample2cell_df_all = pd.read_csv(sample2cell_fp, index_col=0)
    if sample2cell_df_all.empty:
        return pd.DataFrame(columns=["cell_type", "selected_cell_id"])

    filtered_mapping_df = sample2cell_df_all.loc[
        sample2cell_df_all.index.astype(str).isin(raw_bulk_sample_ids),
        ["cell_type", "selected_cell_id"],
    ].copy()
    filtered_mapping_df["selected_cell_id"] = filtered_mapping_df["selected_cell_id"].astype(str)
    filtered_mapping_df = (
        filtered_mapping_df
        .rename_axis("sample_id")
        .reset_index()
        .drop_duplicates(subset=["sample_id", "cell_type"], keep="first")
        .set_index("sample_id")
    )
    return filtered_mapping_df


def _materialize_true_sct_gep_targets(
    raw_bulk_sample_ids: list[str],
    target_gene_list: list[str],
    cell_types: list[str],
    filtered_mapping_df: pd.DataFrame,
    aligned_sct_geps_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Build dense matched targets from a filtered mapping and aligned SCT rows."""
    n_samples = len(raw_bulk_sample_ids)
    n_genes = len(target_gene_list)
    n_cell_types = len(cell_types)
    true_sct_gep = np.zeros((n_samples, n_genes, n_cell_types), dtype=np.float32)
    true_sct_gep_present_mask = np.zeros((n_samples, n_cell_types), dtype=bool)
    cell_type_to_idx = {cell_type: idx for idx, cell_type in enumerate(cell_types)}

    if filtered_mapping_df.empty or aligned_sct_geps_df.empty:
        return true_sct_gep, true_sct_gep_present_mask

    for sample_idx, sample_id in enumerate(raw_bulk_sample_ids):
        if sample_id not in filtered_mapping_df.index:
            continue
        sample_rows = filtered_mapping_df.loc[[sample_id], :]
        for _, row in sample_rows.iterrows():
            cell_type = str(row["cell_type"])
            selected_cell_id = str(row["selected_cell_id"])
            cell_type_idx = cell_type_to_idx.get(cell_type)
            if cell_type_idx is None or selected_cell_id not in aligned_sct_geps_df.index:
                continue
            true_sct_gep[sample_idx, :, cell_type_idx] = aligned_sct_geps_df.loc[selected_cell_id, :].to_numpy(
                dtype=np.float32,
                copy=False,
            )
            true_sct_gep_present_mask[sample_idx, cell_type_idx] = True

    return true_sct_gep, true_sct_gep_present_mask


def _write_true_sct_gep_targets_into(
    raw_bulk_sample_ids: list[str],
    row_positions: np.ndarray,
    cell_types: list[str],
    filtered_mapping_df: pd.DataFrame,
    aligned_sct_geps_df: pd.DataFrame,
    true_sct_gep_dest: np.ndarray,
    true_sct_gep_present_mask_dest: np.ndarray,
    progress_bar: Optional[Any] = None,
) -> int:
    """Write matched targets directly into destination arrays without a large temporary tensor."""
    if filtered_mapping_df.empty or aligned_sct_geps_df.empty:
        return 0

    cell_type_to_idx = {cell_type: idx for idx, cell_type in enumerate(cell_types)}
    sample_id_to_dataset_row = {
        str(sample_id): int(row_positions[sample_idx])
        for sample_idx, sample_id in enumerate(raw_bulk_sample_ids)
    }
    sct_row_by_id = {
        str(cell_id): idx for idx, cell_id in enumerate(aligned_sct_geps_df.index.tolist())
    }
    sct_values = aligned_sct_geps_df.to_numpy(dtype=np.float32, copy=False)

    write_records: list[tuple[int, int, int]] = []
    for sample_id, row in filtered_mapping_df.iterrows():
        dataset_row_idx = sample_id_to_dataset_row.get(str(sample_id))
        cell_type_idx = cell_type_to_idx.get(str(row["cell_type"]))
        sct_row_idx = sct_row_by_id.get(str(row["selected_cell_id"]))
        if dataset_row_idx is None or cell_type_idx is None or sct_row_idx is None:
            continue
        write_records.append((dataset_row_idx, cell_type_idx, sct_row_idx))

    batched_progress = 0
    for dataset_row_idx, cell_type_idx, sct_row_idx in write_records:
        true_sct_gep_dest[dataset_row_idx, :, cell_type_idx] = sct_values[sct_row_idx]
        true_sct_gep_present_mask_dest[dataset_row_idx, cell_type_idx] = True
        batched_progress += 1
        if progress_bar is not None and batched_progress >= 256:
            progress_bar.update(batched_progress)
            batched_progress = 0

    if progress_bar is not None and batched_progress > 0:
        progress_bar.update(batched_progress)

    return len(write_records)


def _scale_sct_gep_values_in_place(
    sct_values: np.ndarray,
    scaling_factor: float,
    progress_desc: str,
) -> np.ndarray:
    """Scale aligned reference profiles in bounded, in-memory row chunks."""
    if sct_values.size == 0 or scaling_factor == 1.0:
        return sct_values

    if not sct_values.flags.writeable:
        sct_values = sct_values.copy()

    n_cells, n_genes = sct_values.shape
    row_bytes = max(1, n_genes * sct_values.dtype.itemsize)
    chunk_rows = max(1, min(4096, _SCT_TARGET_MAX_BLOCK_BYTES // row_bytes))
    started_at = time.monotonic()
    last_log_at = started_at
    scaled_cells = 0

    with tqdm(
        total=n_cells,
        desc=progress_desc,
        unit="cell",
        leave=True,
        mininterval=10.0,
    ) as progress_bar:
        for start in range(0, n_cells, chunk_rows):
            end = min(start + chunk_rows, n_cells)
            values_chunk = sct_values[start:end]
            np.divide(values_chunk, scaling_factor, out=values_chunk)
            scaled_cells += end - start
            progress_bar.update(end - start)

            now = time.monotonic()
            if (
                now - last_log_at >= _SCT_TARGET_PROGRESS_LOG_INTERVAL_SECONDS
                or scaled_cells == n_cells
            ):
                elapsed = now - started_at
                log_message(
                    f"{progress_desc}: scaled {scaled_cells:,}/{n_cells:,} "
                    f"reference cells in {elapsed:.1f}s"
                )
                last_log_at = now

    return sct_values


def _write_true_sct_gep_targets_in_sample_blocks(
    raw_bulk_sample_ids: list[str],
    row_positions: np.ndarray,
    cell_types: list[str],
    filtered_mapping_df: pd.DataFrame,
    aligned_sct_geps_df: pd.DataFrame,
    aligned_sct_values: np.ndarray,
    true_sct_gep_dest: np.ndarray,
    true_sct_gep_present_mask_dest: np.ndarray,
    progress_callback: Optional[Any] = None,
) -> int:
    """Write matched targets in bounded sample blocks and contiguous array slices."""
    if filtered_mapping_df.empty or aligned_sct_geps_df.empty:
        return 0
    if len(raw_bulk_sample_ids) != len(row_positions):
        raise ValueError("raw_bulk_sample_ids and row_positions must have equal lengths.")

    n_genes = aligned_sct_values.shape[1]
    n_cell_types = len(cell_types)
    bytes_per_sample = max(
        1,
        n_genes * n_cell_types * np.dtype(np.float32).itemsize,
    )
    sample_block_rows = max(
        1,
        _SCT_TARGET_MAX_BLOCK_BYTES // bytes_per_sample,
    )

    mapping_for_lookup = filtered_mapping_df
    if filtered_mapping_df.index.inferred_type != "string":
        mapping_for_lookup = filtered_mapping_df.copy(deep=False)
        mapping_for_lookup.index = mapping_for_lookup.index.map(str)

    cell_type_to_idx = {str(cell_type): idx for idx, cell_type in enumerate(cell_types)}
    sct_row_by_id = {
        str(cell_id): idx for idx, cell_id in enumerate(aligned_sct_geps_df.index.tolist())
    }
    mapping_index = mapping_for_lookup.index
    mapping_sample_ids: Optional[set[str]] = None
    written_assignments = 0

    for start in range(0, len(raw_bulk_sample_ids), sample_block_rows):
        end = min(start + sample_block_rows, len(raw_bulk_sample_ids))
        sample_ids_block = [
            str(sample_id) for sample_id in raw_bulk_sample_ids[start:end]
        ]
        sample_to_block_row = {
            sample_id: row_idx for row_idx, sample_id in enumerate(sample_ids_block)
        }
        try:
            block_mapping = mapping_for_lookup.loc[sample_ids_block]
        except KeyError:
            if mapping_sample_ids is None:
                mapping_sample_ids = set(mapping_index)
            available_sample_ids = [
                sample_id
                for sample_id in sample_ids_block
                if sample_id in mapping_sample_ids
            ]
            if not available_sample_ids:
                continue
            block_mapping = mapping_for_lookup.loc[available_sample_ids]
        block_row_indices = np.asarray(
            block_mapping.index.map(sample_to_block_row),
            dtype=np.intp,
        )
        cell_type_indices = (
            block_mapping["cell_type"]
            .astype(str)
            .map(cell_type_to_idx)
            .fillna(-1)
            .to_numpy(dtype=np.intp)
        )
        sct_row_indices = (
            block_mapping["selected_cell_id"]
            .astype(str)
            .map(sct_row_by_id)
            .fillna(-1)
            .to_numpy(dtype=np.intp)
        )
        valid = (cell_type_indices >= 0) & (sct_row_indices >= 0)

        target_block = np.zeros(
            (end - start, n_genes, n_cell_types),
            dtype=np.float32,
        )
        present_block = np.zeros((end - start, n_cell_types), dtype=bool)
        if np.any(valid):
            target_block[
                block_row_indices[valid],
                :,
                cell_type_indices[valid],
            ] = aligned_sct_values[sct_row_indices[valid]]
            present_block[
                block_row_indices[valid],
                cell_type_indices[valid],
            ] = True
            written_assignments += int(np.count_nonzero(valid))

        block_positions = row_positions[start:end]
        if len(block_positions) == 1 or np.all(np.diff(block_positions) == 1):
            destination = slice(
                int(block_positions[0]),
                int(block_positions[-1]) + 1,
            )
        else:
            destination = block_positions
        true_sct_gep_dest[destination, :, :] = target_block
        true_sct_gep_present_mask_dest[destination, :] = present_block

        if progress_callback is not None:
            progress_callback(len(block_mapping))

    return written_assignments


def build_matched_sct_gep_training_targets(
    sct_gep_dataset_file_path: Union[str, Path],
    sample2cell_id_file_path: Union[str, Path],
    bulk_sample_ids: list[str],
    target_gene_list: list[str],
    cell_types: list[str],
    cache_sct_query_results: bool = True,
    sct_query_cache_file_path: Optional[Union[str, Path]] = None,
    sample_id_namespace: Optional[str] = None,
) -> Dict[str, Any]:
    """Build dense matched sctGEP targets aligned to bulk sample order."""
    sct_gep_fp = Path(sct_gep_dataset_file_path)
    sample2cell_fp = Path(sample2cell_id_file_path)
    raw_bulk_sample_ids = [str(sample_id) for sample_id in bulk_sample_ids]
    processed_bulk_sample_ids = _namespace_sample_ids(raw_bulk_sample_ids, sample_id_namespace)

    if not sct_gep_fp.exists():
        raise FileNotFoundError(f"SCT GEP dataset file not found: {sct_gep_fp}")
    if not sample2cell_fp.exists():
        raise FileNotFoundError(f"Sample to cell ID mapping file not found: {sample2cell_fp}")

    filtered_mapping_df = _filter_sample2cell_mapping(sample2cell_fp, raw_bulk_sample_ids)
    if filtered_mapping_df.empty:
        return {
            "sample_ids": processed_bulk_sample_ids,
            "gene_list": target_gene_list,
            "cell_types": cell_types,
            "true_sct_gep": np.zeros((len(processed_bulk_sample_ids), len(target_gene_list), len(cell_types)), dtype=np.float32),
            "true_sct_gep_present_mask": np.zeros((len(processed_bulk_sample_ids), len(cell_types)), dtype=bool),
            "selected_sample2cell_id": pd.DataFrame(columns=["cell_type", "selected_cell_id"]),
            "aligned_sct_geps_df": pd.DataFrame(columns=target_gene_list),
        }

    unique_sct_cell_ids = list(dict.fromkeys(filtered_mapping_df["selected_cell_id"].tolist()))
    aligned_sct_geps_df = _load_cached_aligned_sct_geps(
        sct_gep_fp=sct_gep_fp,
        selected_cell_ids=unique_sct_cell_ids,
        target_gene_list=target_gene_list,
        cache_sct_query_results=cache_sct_query_results,
        sct_query_cache_file_path=sct_query_cache_file_path,
    )

    true_sct_gep, true_sct_gep_present_mask = _materialize_true_sct_gep_targets(
        raw_bulk_sample_ids=raw_bulk_sample_ids,
        target_gene_list=target_gene_list,
        cell_types=cell_types,
        filtered_mapping_df=filtered_mapping_df,
        aligned_sct_geps_df=aligned_sct_geps_df,
    )

    return {
        "sample_ids": processed_bulk_sample_ids,
        "gene_list": target_gene_list,
        "cell_types": cell_types,
        "true_sct_gep": true_sct_gep,
        "true_sct_gep_present_mask": true_sct_gep_present_mask,
        "selected_sample2cell_id": filtered_mapping_df,
        "aligned_sct_geps_df": aligned_sct_geps_df,
    }


def _load_dataset_frames_from_path(
    path_like: Union[str, Path],
    *,
    namespace: Optional[str] = None,
    target_gene_list: Optional[Sequence[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one source file into aligned expression and label DataFrames."""
    path_str = str(path_like)
    log_message(f"Reading data from {path_str}")

    if path_str.endswith(".h5ad"):
        h5ad_obj = ReadH5AD(path_str, backed="r" if target_gene_list is not None else None)
        try:
            # When we subset genes here, convert_to_tpm=True renormalizes the remaining
            # genes to TPM before later preprocessing steps recover log2(TPM + 1).
            gep_data_df = h5ad_obj.get_df(
                convert_to_tpm=True,
                var_names=list(target_gene_list) if target_gene_list is not None else None,
            )
            if gep_data_df.values.dtype != np.float32:
                gep_data_df = gep_data_df.astype(np.float32)
            cell_prop_df = h5ad_obj.get_cell_fraction()
        finally:
            h5ad_obj.close()
        if cell_prop_df is None:
            cell_prop_df = pd.DataFrame(index=gep_data_df.index)
    elif path_str.endswith(".csv"):
        if target_gene_list is not None:
            header_df = pd.read_csv(path_str, nrows=0)
            index_col_name = header_df.columns.tolist()[0]
            available_genes = set(str(col) for col in header_df.columns.tolist()[1:])
            selected_genes = [str(gene) for gene in target_gene_list if str(gene) in available_genes]
            gep_data_df = pd.read_csv(path_str, index_col=0, usecols=[index_col_name] + selected_genes)
            gep_data_df = gep_data_df.loc[:, selected_genes]
        else:
            gep_data_df = pd.read_csv(path_str, index_col=0)
        cell_prop_df = pd.DataFrame(index=gep_data_df.index)
    else:
        raise ValueError(f"Unrecognized file format: {path_str}")

    if namespace is not None:
        namespaced_index = pd.Index(
            _namespace_sample_ids(gep_data_df.index.astype(str).tolist(), namespace),
            dtype=object,
        )
        gep_data_df.index = namespaced_index
        cell_prop_df.index = namespaced_index

    log_message(f"Loaded data shape: {gep_data_df.shape}")
    return gep_data_df, cell_prop_df

# =============================================================================
# 1) Cache Manager
# =============================================================================

class GEPCacheManager:
    """
    Responsible only for cache file paths, read/write arrays, and metadata I/O.

    This class centralizes cache naming logic so we never mutate path attributes
    dynamically in different methods (a common source of subtle bugs).
    """

    def __init__(self, cache_dir: Path, compress: bool = False):
        self.cache_dir = cache_dir
        self.compress = compress
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Define canonical cache file paths once
        self.data_path = self.cache_dir / ("data.npz" if self.compress else "data.npy")
        self.labels_path = self.cache_dir / ("labels.npz" if self.compress else "labels.npy")
        self.true_sct_gep_path = self.cache_dir / ("true_sct_gep.npz" if self.compress else "true_sct_gep.npy")
        self.true_sct_gep_present_mask_path = self.cache_dir / (
            "true_sct_gep_present_mask.npz" if self.compress else "true_sct_gep_present_mask.npy"
        )
        self.indexed_sct_bank_path = self.cache_dir / "indexed_sct_bank.npy"
        self.indexed_sct_indices_path = self.cache_dir / "indexed_sct_indices.npy"
        self.indexed_sct_metadata_path = self.cache_dir / "indexed_sct_metadata.json"
        self.common_gene_list_path = self.cache_dir / "common_gene_list.txt"
        self.gene_list_path = self.cache_dir / "gene_list.txt"
        self.cell_types_path = self.cache_dir / "cell_types.txt"
        self.sample_ids_path = self.cache_dir / "sample_ids.txt"
        self.metadata_path = self.cache_dir / "metadata.json"

    # -------------------------------------------------------------------------
    # Text I/O helpers
    # -------------------------------------------------------------------------
    @staticmethod
    def save_list_txt(data_list: Sequence[str], file_path: Path) -> None:
        """Save a list of strings to text file (one item per line)."""
        with open(file_path, "w", encoding="utf-8") as f:
            for item in data_list:
                f.write(f"{item}\n")

    @staticmethod
    def load_list_txt(file_path: Path) -> List[str]:
        """Load a text file as a list of lines."""
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read().splitlines()

    # -------------------------------------------------------------------------
    # Cache existence checks
    # -------------------------------------------------------------------------
    def has_required_cache(self) -> bool:
        """
        Check if minimum required cache files exist.

        Required:
        - processed data array
        - gene list
        - sample IDs

        Labels/cell types may not exist for unlabeled/eval datasets.
        """
        required = [self.data_path, self.gene_list_path, self.sample_ids_path]
        return all(p.exists() for p in required)

    # -------------------------------------------------------------------------
    # Array save/load
    # -------------------------------------------------------------------------
    def save_arrays(self, data_array: np.ndarray, labels_array: Optional[np.ndarray]) -> None:
        """
        Save data and optional labels arrays.

        - compress=False: .npy (supports memmap on load)
        - compress=True: .npz (smaller but no true memmap for inner arrays)
        """
        if self.compress:
            np.savez_compressed(self.data_path, data=data_array)
            if labels_array is not None:
                np.savez_compressed(self.labels_path, labels=labels_array)
        else:
            np.save(self.data_path, data_array)
            if labels_array is not None:
                np.save(self.labels_path, labels_array)

    def save_optional_array(self, array_path: Path, array: Optional[np.ndarray], key: str) -> None:
        """Save an optional array using the same compression policy as the main cache."""
        if array is None:
            return
        if self.compress:
            np.savez_compressed(array_path, **{key: array})
        else:
            np.save(array_path, array)

    def load_data(self, use_memmap: bool) -> np.ndarray:
        """
        Load data array.

        Important behavior:
        - For .npz, np.load returns NpzFile; inner array is not true memmap.
        - For .npy + use_memmap=True, return memory-mapped ndarray.
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        if self.compress:
            arr = np.load(self.data_path, allow_pickle=False)["data"]
            return arr.astype(np.float32, copy=False)

        if use_memmap:
            return np.load(self.data_path, mmap_mode="r", allow_pickle=False)
        return np.load(self.data_path, allow_pickle=False).astype(np.float32, copy=False)

    def load_labels(self, use_memmap: bool) -> np.ndarray:
        """Load labels array. Returns empty array if labels cache is absent."""
        if not self.labels_path.exists():
            return np.array([], dtype=np.float32)

        if self.compress:
            arr = np.load(self.labels_path, allow_pickle=False)["labels"]
            return arr.astype(np.float32, copy=False)

        if use_memmap:
            return np.load(self.labels_path, mmap_mode="r", allow_pickle=False)
        return np.load(self.labels_path, allow_pickle=False).astype(np.float32, copy=False)

    def load_optional_array(
        self,
        array_path: Path,
        key: str,
        use_memmap: bool,
        dtype: Optional[np.dtype] = None,
    ) -> np.ndarray:
        """Load an optional cached array or return an empty array when absent."""
        if not array_path.exists():
            return np.array([], dtype=dtype or np.float32)

        if self.compress:
            arr = np.load(array_path, allow_pickle=False)[key]
        elif use_memmap:
            arr = np.load(array_path, mmap_mode="r", allow_pickle=False)
        else:
            arr = np.load(array_path, allow_pickle=False)

        if dtype is not None and arr.dtype != dtype:
            arr = arr.astype(dtype, copy=False)
        return arr

    # -------------------------------------------------------------------------
    # Metadata save/load
    # -------------------------------------------------------------------------
    def save_metadata(
        self,
        gene_list: Sequence[str],
        sample_ids: Sequence[str],
        cell_types: Sequence[str],
        scaling_value: float,
        apply_scaling: bool,
        sct_target_scale: Optional[str] = None,
    ) -> None:
        """Save text metadata + JSON metadata."""
        self.save_list_txt(gene_list, self.gene_list_path)
        self.save_list_txt(sample_ids, self.sample_ids_path)
        self.save_list_txt(cell_types, self.cell_types_path)

        metadata = {
            "n_samples": len(sample_ids),
            "n_genes": len(gene_list),
            "n_cell_types": len(cell_types),
            "scaling_value": scaling_value,
            "apply_scaling": apply_scaling,
            "compress": self.compress,
            "sct_target_scale": sct_target_scale,
        }
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    def load_metadata(self) -> Dict[str, Any]:
        """Load JSON metadata. Returns empty dict if not found."""
        if not self.metadata_path.exists():
            return {}
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_text_metadata(self) -> Tuple[List[str], List[str], List[str]]:
        """Load gene list, sample IDs, and optional cell types from cache."""
        gene_list = self.load_list_txt(self.gene_list_path)
        sample_ids = self.load_list_txt(self.sample_ids_path)
        if self.cell_types_path.exists():
            cell_types = self.load_list_txt(self.cell_types_path)
        else:
            cell_types = []
        return gene_list, sample_ids, cell_types


# =============================================================================
# 2) Preprocessor
# =============================================================================

class GEPPreprocessor:
    """
    Stateless preprocessor (except chunk_size) that handles data preparation.

    Responsibilities:
    - load and merge source files
    - optional gene list filtering
    - optional low variance gene removal
    - chunked transformation with memory-aware behavior
    """

    def __init__(
        self,
        chunk_size: int = 10000,
        max_parallel_source_file_loads: int = _DEFAULT_MAX_PARALLEL_SOURCE_FILE_LOADS,
        temp_dir: Optional[Union[str, Path]] = None,
    ):
        self.chunk_size = chunk_size
        self.max_parallel_source_file_loads = max(1, int(max_parallel_source_file_loads))
        self.temp_dir = Path(temp_dir) if temp_dir is not None else None

    def run(
        self,
        file_paths: Sequence[Union[str, Path]],
        gene_list_file: Optional[Union[str, Path]] = None,
        common_gene_list_path: Optional[Union[str, Path]] = None,
        remove_low_var_genes: bool = False,
        min_var: float = 1.0,
        cell_cell2ave_exp_file_path: Optional[Union[str, Path]] = None,
        sample_id_namespace_by_path: Optional[Dict[str, str]] = None,
        source_group_key_by_path: Optional[Dict[str, str]] = None,
        max_parallel_source_file_loads: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        End-to-end preprocessing pipeline.
        Returns:
            dict containing final arrays and metadata
        """
        if max_parallel_source_file_loads is not None:
            self.max_parallel_source_file_loads = max(1, int(max_parallel_source_file_loads))

        if self._should_use_staged_preprocessing(file_paths):
            log_message(
                f"Using staged large-dataset preprocessing path for {len(file_paths)} source files."
            )
            return self._run_staged_pipeline(
                file_paths=file_paths,
                gene_list_file=gene_list_file,
                common_gene_list_path=common_gene_list_path,
                remove_low_var_genes=remove_low_var_genes,
                min_var=min_var,
                cell_cell2ave_exp_file_path=cell_cell2ave_exp_file_path,
                sample_id_namespace_by_path=sample_id_namespace_by_path,
                source_group_key_by_path=source_group_key_by_path,
            )

        log_message(
            f"Using direct small-dataset preprocessing path for {len(file_paths)} source files."
        )
        return self._run_direct_pipeline(
            file_paths=file_paths,
            gene_list_file=gene_list_file,
            common_gene_list_path=common_gene_list_path,
            remove_low_var_genes=remove_low_var_genes,
            min_var=min_var,
            cell_cell2ave_exp_file_path=cell_cell2ave_exp_file_path,
            sample_id_namespace_by_path=sample_id_namespace_by_path,
        )

    @staticmethod
    def _should_use_staged_preprocessing(
        file_paths: Sequence[Union[str, Path]],
    ) -> bool:
        """Use the staged/common-gene-aware path only for genuinely large source counts."""
        return len(file_paths) > _LARGE_DATASET_DIRECT_PREPROCESSING_THRESHOLD

    def _run_direct_pipeline(
        self,
        *,
        file_paths: Sequence[Union[str, Path]],
        gene_list_file: Optional[Union[str, Path]] = None,
        common_gene_list_path: Optional[Union[str, Path]] = None,
        remove_low_var_genes: bool = False,
        min_var: float = 1.0,
        cell_cell2ave_exp_file_path: Optional[Union[str, Path]] = None,
        sample_id_namespace_by_path: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Legacy direct load/merge preprocessing path for smaller source counts."""
        log_message("Step 1: Loading and merging data...")
        gep_data_df, cell_prop_df = self._load_and_merge_data(
            file_paths=file_paths,
            sample_id_namespace_by_path=sample_id_namespace_by_path,
        )

        log_message("Step 2: Gene filtering...")
        target_gene_list: Optional[list[str]] = None
        if gene_list_file is not None or common_gene_list_path is not None:
            target_gene_list = _load_or_create_cached_common_gene_list(
                file_paths=file_paths,
                gene_list_file=gene_list_file,
                cache_file_path=common_gene_list_path,
            )
            gep_data_df = self._apply_gene_list_filter(gep_data_df, target_gene_list)

        if remove_low_var_genes:
            ref_path = Path(cell_cell2ave_exp_file_path) if cell_cell2ave_exp_file_path else None
            gep_data_df = self._apply_low_var_gene_removal_from_frame(
                gep_data_df=gep_data_df,
                min_var=min_var,
                cell_cell2ave_exp_file_path=ref_path,
            )
        else:
            log_message("Step 2: Skipping low-variance gene filtering.")

        log_message("Step 3: Applying transformations...")
        gep_data_df = self._apply_transformation_chunked(gep_data_df, chunk_size=self.chunk_size)

        labels_array: Optional[np.ndarray] = None
        final_cell_types: list[str] = []
        if not cell_prop_df.empty:
            cell_prop_df = cell_prop_df.loc[gep_data_df.index]
            labels_array = cell_prop_df.values.astype(np.float32, copy=False)
            final_cell_types = cell_prop_df.columns.astype(str).tolist()

        log_message(f"Final processed array shape: {gep_data_df.shape}")
        return {
            "data_array": gep_data_df.values.astype(np.float32, copy=False),
            "labels_array": labels_array,
            "gene_list": gep_data_df.columns.astype(str).tolist(),
            "sample_ids": gep_data_df.index.astype(str).tolist(),
            "cell_types": final_cell_types,
        }

    def _run_staged_pipeline(
        self,
        *,
        file_paths: Sequence[Union[str, Path]],
        gene_list_file: Optional[Union[str, Path]] = None,
        common_gene_list_path: Optional[Union[str, Path]] = None,
        remove_low_var_genes: bool = False,
        min_var: float = 1.0,
        cell_cell2ave_exp_file_path: Optional[Union[str, Path]] = None,
        sample_id_namespace_by_path: Optional[Dict[str, str]] = None,
        source_group_key_by_path: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Staged/common-gene-aware preprocessing path for large source counts."""
        log_message("Step 1: Discovering common genes...")
        initial_target_gene_list = _load_or_create_cached_common_gene_list(
            file_paths=file_paths,
            gene_list_file=gene_list_file,
            cache_file_path=common_gene_list_path,
        )

        log_message("Step 2: Loading groups and staging raw intermediates...")
        self._prepare_temp_dir()
        try:
            staged = self._stage_group_raw_intermediates(
                file_paths=file_paths,
                target_gene_list=initial_target_gene_list,
                sample_id_namespace_by_path=sample_id_namespace_by_path,
                source_group_key_by_path=source_group_key_by_path,
            )

            final_gene_list = initial_target_gene_list
            if remove_low_var_genes:
                log_message("Step 3: Applying low-variance gene filtering...")
                ref_path = Path(cell_cell2ave_exp_file_path) if cell_cell2ave_exp_file_path else None
                final_gene_list = self._apply_low_var_gene_removal(
                    gene_list=initial_target_gene_list,
                    gene_sums=staged["gene_sums"],
                    gene_squared_sums=staged["gene_squared_sums"],
                    n_samples=int(staged["n_samples"]),
                    min_var=min_var,
                    cell_cell2ave_exp_file_path=ref_path,
                )
            else:
                log_message("Step 3: Skipping low-variance gene filtering.")

            log_message("Step 4: Applying transformations and assembling final arrays...")
            return self._build_final_arrays_from_staged_groups(
                group_records=staged["group_records"],
                final_gene_list=final_gene_list,
                initial_target_gene_list=initial_target_gene_list,
                final_cell_types=staged["final_cell_types"],
                expected_sample_ids=staged["expected_sample_ids"],
            )
        finally:
            self._cleanup_temp_dir()

    def _load_and_merge_data(
        self,
        file_paths: Sequence[Union[str, Path]],
        sample_id_namespace_by_path: Optional[Dict[str, str]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load each file directly and merge into one DataFrame."""
        all_data_dfs: List[pd.DataFrame] = []
        all_cell_prop_dfs: List[pd.DataFrame] = []
        load_jobs: list[tuple[Union[str, Path], Optional[str]]] = []
        for path_like in file_paths:
            namespace = None
            if sample_id_namespace_by_path:
                namespace = sample_id_namespace_by_path.get(
                    str(Path(path_like).expanduser().resolve())
                )
            load_jobs.append((path_like, namespace))

        max_workers = min(self.max_parallel_source_file_loads, len(load_jobs))
        if max_workers > 1:
            log_message(
                f"Loading {len(load_jobs)} source files with {max_workers} worker threads..."
            )
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                loaded_frames = list(
                    executor.map(
                        lambda job: _load_dataset_frames_from_path(job[0], namespace=job[1]),
                        load_jobs,
                    )
                )
        else:
            loaded_frames = [
                _load_dataset_frames_from_path(path_like, namespace=namespace)
                for path_like, namespace in load_jobs
            ]

        for gep_data_df, cell_prop_df in loaded_frames:
            all_data_dfs.append(gep_data_df)
            all_cell_prop_dfs.append(cell_prop_df)

        if not all_data_dfs:
            raise ValueError("No data loaded. Please check file_paths.")

        log_message("Merging datasets...")
        gep_data_df = pd.concat(all_data_dfs, axis=0, join="inner")
        cell_prop_df = pd.concat(all_cell_prop_dfs, axis=0, join="inner")

        del all_data_dfs, all_cell_prop_dfs
        gc.collect()

        if not cell_prop_df.empty:
            if len(gep_data_df) != len(cell_prop_df):
                raise ValueError("Sample count mismatch after merge.")
            if not np.all(gep_data_df.index == cell_prop_df.index):
                raise ValueError("Sample ID mismatch after merge.")

        log_message(f"Merged data shape: {gep_data_df.shape}")
        return gep_data_df, cell_prop_df

    @staticmethod
    def _apply_gene_list_filter(
        gep_data_df: pd.DataFrame,
        target_genes: Sequence[str],
    ) -> pd.DataFrame:
        """Apply target gene list alignment/filtering for the direct preprocessing path."""
        available_genes = set(gep_data_df.columns.astype(str).tolist())
        ordered_genes = [str(gene) for gene in target_genes if str(gene) in available_genes]
        if not ordered_genes:
            raise ValueError("No genes remain after applying the target gene list.")
        result = gep_data_df.loc[:, ordered_genes]
        log_message(f"After gene list filtering: {result.shape}")
        return result

    @staticmethod
    def _apply_low_var_gene_removal_from_frame(
        gep_data_df: pd.DataFrame,
        min_var: float,
        cell_cell2ave_exp_file_path: Optional[Path],
    ) -> pd.DataFrame:
        """Legacy low-variance gene filtering for the direct preprocessing path."""
        n_genes_before = gep_data_df.shape[1]

        log_message("Computing gene variances...")
        gene_variances = gep_data_df.var(axis=0)
        genes_to_keep = gene_variances > min_var
        gep_data_df = gep_data_df.loc[:, genes_to_keep]

        if cell_cell2ave_exp_file_path is not None:
            try:
                cell_ave_exp_df = pd.read_csv(cell_cell2ave_exp_file_path, index_col=0)
                genes_in_ref = cell_ave_exp_df.index
                common_genes = gep_data_df.columns.intersection(genes_in_ref)
                gep_data_df = gep_data_df[common_genes]
                del cell_ave_exp_df
            except Exception as e:
                logger.error(f"Error processing reference file: {e}")

        n_genes_after = gep_data_df.shape[1]
        log_message(
            f"Gene filtering: {n_genes_before} → {n_genes_after} genes "
            f"(removed {n_genes_before - n_genes_after})"
        )
        return gep_data_df

    def _prepare_temp_dir(self) -> None:
        """Create a fresh temporary preprocessing directory."""
        if self.temp_dir is None:
            return
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def _cleanup_temp_dir(self) -> None:
        """Remove temporary preprocessing files after the run finishes."""
        if self.temp_dir is not None and self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def _build_load_jobs(
        self,
        file_paths: Sequence[Union[str, Path]],
        sample_id_namespace_by_path: Optional[Dict[str, str]] = None,
        source_group_key_by_path: Optional[Dict[str, str]] = None,
    ) -> list[dict[str, Any]]:
        """Build file-loading jobs with stable ordering and group keys."""
        load_jobs: list[dict[str, Any]] = []
        for position, path_like in enumerate(file_paths):
            resolved_path = str(Path(path_like).expanduser().resolve())
            namespace = None
            if sample_id_namespace_by_path:
                namespace = sample_id_namespace_by_path.get(resolved_path)
            source_group_key = resolved_path
            if source_group_key_by_path:
                source_group_key = source_group_key_by_path.get(resolved_path, resolved_path)
            load_jobs.append(
                {
                    "position": position,
                    "path_like": path_like,
                    "resolved_path": resolved_path,
                    "namespace": namespace,
                    "source_group_key": str(source_group_key),
                }
            )

        if not load_jobs:
            raise ValueError("No data loaded. Please check file_paths.")
        return load_jobs

    @staticmethod
    def _group_load_jobs(load_jobs: Sequence[dict[str, Any]]) -> OrderedDict[str, list[dict[str, Any]]]:
        """Group jobs while preserving the first-seen group order."""
        grouped_jobs: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        for job in load_jobs:
            grouped_jobs.setdefault(job["source_group_key"], []).append(job)
        return grouped_jobs

    @staticmethod
    def _intersect_ordered_lists(ordered_lists: Sequence[Sequence[str]]) -> list[str]:
        """Intersect multiple ordered lists while preserving the first list's order."""
        if not ordered_lists:
            return []
        common_items = set(ordered_lists[0])
        for values in ordered_lists[1:]:
            common_items &= set(values)
        return [item for item in ordered_lists[0] if item in common_items]

    def _stage_group_raw_intermediates(
        self,
        file_paths: Sequence[Union[str, Path]],
        target_gene_list: Sequence[str],
        sample_id_namespace_by_path: Optional[Dict[str, str]] = None,
        source_group_key_by_path: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Load each preprocessing group, compute global stats, and persist raw group arrays."""
        load_jobs = self._build_load_jobs(
            file_paths=file_paths,
            sample_id_namespace_by_path=sample_id_namespace_by_path,
            source_group_key_by_path=source_group_key_by_path,
        )
        grouped_jobs = self._group_load_jobs(load_jobs)
        if len(grouped_jobs) > 1:
            log_message(
                f"Loading {len(load_jobs)} source files across {len(grouped_jobs)} preprocessing groups..."
            )

        gene_sums = np.zeros(len(target_gene_list), dtype=np.float64)
        gene_squared_sums = np.zeros(len(target_gene_list), dtype=np.float64)
        total_samples = 0
        sample_ids_by_position: dict[int, list[str]] = {}
        cell_type_lists: list[list[str]] = []
        group_records: list[dict[str, Any]] = []

        for group_idx, group_jobs in enumerate(grouped_jobs.values(), start=1):
            max_workers = min(self.max_parallel_source_file_loads, len(group_jobs))
            if max_workers > 1:
                log_message(
                    f"Loading preprocessing group {group_idx}/{len(grouped_jobs)} "
                    f"with {len(group_jobs)} files and {max_workers} worker threads..."
                )
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    loaded_group = list(
                        executor.map(
                            lambda job: (
                                job["position"],
                                _load_dataset_frames_from_path(
                                    job["path_like"],
                                    namespace=job["namespace"],
                                    target_gene_list=target_gene_list,
                                ),
                            ),
                            group_jobs,
                        )
                    )
            else:
                loaded_group = [
                    (
                        group_jobs[0]["position"],
                        _load_dataset_frames_from_path(
                            group_jobs[0]["path_like"],
                            namespace=group_jobs[0]["namespace"],
                            target_gene_list=target_gene_list,
                        ),
                    )
                ]

            group_data_dfs: List[pd.DataFrame] = []
            group_cell_prop_dfs: List[pd.DataFrame] = []
            for position, (gep_data_df, cell_prop_df) in sorted(loaded_group, key=lambda item: item[0]):
                sample_ids_by_position[position] = gep_data_df.index.astype(str).tolist()
                group_data_dfs.append(gep_data_df)
                group_cell_prop_dfs.append(cell_prop_df)

            log_message(f"Merging preprocessing group {group_idx}/{len(grouped_jobs)}...")
            group_gep_data_df = pd.concat(group_data_dfs, axis=0, join="inner")
            group_cell_prop_df = pd.concat(group_cell_prop_dfs, axis=0, join="inner")
            group_gep_data_df = group_gep_data_df.loc[:, list(target_gene_list)]
            if not group_cell_prop_df.empty:
                group_cell_prop_df = group_cell_prop_df.loc[group_gep_data_df.index]

            group_values = group_gep_data_df.values.astype(np.float32, copy=False)
            gene_sums += group_values.sum(axis=0, dtype=np.float64)
            gene_squared_sums += np.square(group_values, dtype=np.float64).sum(axis=0, dtype=np.float64)
            total_samples += int(group_values.shape[0])

            raw_data_path = (self.temp_dir / f"group_{group_idx:04d}_raw_data.npy") if self.temp_dir else None
            if raw_data_path is not None:
                np.save(raw_data_path, group_values)

            group_record: dict[str, Any] = {
                "raw_data_path": raw_data_path,
                "sample_ids": group_gep_data_df.index.astype(str).tolist(),
                "cell_types": group_cell_prop_df.columns.astype(str).tolist(),
                "n_samples": int(group_values.shape[0]),
            }
            if not group_cell_prop_df.empty:
                raw_labels_path = (self.temp_dir / f"group_{group_idx:04d}_raw_labels.npy") if self.temp_dir else None
                group_labels = group_cell_prop_df.values.astype(np.float32, copy=False)
                if raw_labels_path is not None:
                    np.save(raw_labels_path, group_labels)
                group_record["raw_labels_path"] = raw_labels_path
            else:
                group_record["raw_labels_path"] = None
            group_records.append(group_record)
            cell_type_lists.append(group_record["cell_types"])

            del loaded_group, group_data_dfs, group_cell_prop_dfs, group_gep_data_df, group_cell_prop_df, group_values
            gc.collect()

        expected_sample_ids: list[str] = []
        for position in range(len(load_jobs)):
            expected_sample_ids.extend(sample_ids_by_position.get(position, []))

        return {
            "group_records": group_records,
            "gene_sums": gene_sums,
            "gene_squared_sums": gene_squared_sums,
            "n_samples": total_samples,
            "expected_sample_ids": expected_sample_ids,
            "final_cell_types": self._intersect_ordered_lists(cell_type_lists),
        }

    @staticmethod
    def _apply_low_var_gene_removal(
        gene_list: Sequence[str],
        gene_sums: np.ndarray,
        gene_squared_sums: np.ndarray,
        n_samples: int,
        min_var: float,
        cell_cell2ave_exp_file_path: Optional[Path],
    ) -> list[str]:
        """
        Remove low-variance genes from global sufficient statistics and optionally intersect with reference genes.
        """
        n_genes_before = len(gene_list)

        if n_samples <= 1:
            gene_variances = np.full(n_genes_before, np.nan, dtype=np.float64)
        else:
            numerator = gene_squared_sums - (np.square(gene_sums) / float(n_samples))
            gene_variances = numerator / float(n_samples - 1)
            gene_variances = np.maximum(gene_variances, 0.0)

        genes_to_keep = gene_variances > float(min_var)
        final_gene_list = [str(gene_list[idx]) for idx, keep in enumerate(genes_to_keep) if keep]

        if cell_cell2ave_exp_file_path is not None:
            try:
                cell_ave_exp_df = pd.read_csv(cell_cell2ave_exp_file_path, index_col=0)
                genes_in_ref = set(str(gene) for gene in cell_ave_exp_df.index.tolist())
                final_gene_list = [gene for gene in final_gene_list if gene in genes_in_ref]
                del cell_ave_exp_df
            except Exception as e:
                logger.error(f"Error processing reference file: {e}")

        n_genes_after = len(final_gene_list)
        if n_genes_after == 0:
            raise ValueError("Low-variance filtering removed all genes.")
        log_message(
            f"Gene filtering: {n_genes_before} → {n_genes_after} genes "
            f"(removed {n_genes_before - n_genes_after})"
        )
        return final_gene_list

    def _build_final_arrays_from_staged_groups(
        self,
        *,
        group_records: Sequence[dict[str, Any]],
        final_gene_list: Sequence[str],
        initial_target_gene_list: Sequence[str],
        final_cell_types: Sequence[str],
        expected_sample_ids: Sequence[str],
    ) -> Dict[str, Any]:
        """Transform staged raw group arrays and assemble one final dataset array."""
        gene_index_by_name = {str(gene): idx for idx, gene in enumerate(initial_target_gene_list)}
        final_gene_indices = [gene_index_by_name[str(gene)] for gene in final_gene_list]
        total_samples = sum(int(record["n_samples"]) for record in group_records)

        data_array = np.empty((total_samples, len(final_gene_list)), dtype=np.float32)
        labels_array: Optional[np.ndarray] = None
        if final_cell_types:
            labels_array = np.empty((total_samples, len(final_cell_types)), dtype=np.float32)

        aggregated_sample_ids: list[str] = []
        cursor = 0
        for record in group_records:
            raw_data = np.load(record["raw_data_path"], mmap_mode="r") if record["raw_data_path"] else None
            if raw_data is None:
                raise ValueError("Missing staged raw data for preprocessing group.")
            raw_subset = np.asarray(raw_data[:, final_gene_indices], dtype=np.float32)
            transformed_group_df = self._apply_transformation_chunked(
                pd.DataFrame(raw_subset, index=record["sample_ids"], columns=list(final_gene_list)),
                chunk_size=self.chunk_size,
            )
            group_values = transformed_group_df.values.astype(np.float32, copy=False)
            n_group_samples = int(record["n_samples"])
            data_array[cursor:cursor + n_group_samples] = group_values

            if labels_array is not None:
                raw_labels = np.load(record["raw_labels_path"], mmap_mode="r") if record["raw_labels_path"] else None
                if raw_labels is None:
                    raise ValueError("Expected staged label array for a labeled preprocessing group.")
                local_cell_types = list(record["cell_types"])
                col_indices = [local_cell_types.index(cell_type) for cell_type in final_cell_types]
                labels_array[cursor:cursor + n_group_samples] = np.asarray(raw_labels[:, col_indices], dtype=np.float32)
                del raw_labels

            aggregated_sample_ids.extend(record["sample_ids"])
            cursor += n_group_samples

            del raw_data, raw_subset, transformed_group_df, group_values
            gc.collect()

        if expected_sample_ids and len(set(aggregated_sample_ids)) == len(aggregated_sample_ids):
            sample_id_to_idx = {sample_id: idx for idx, sample_id in enumerate(aggregated_sample_ids)}
            reorder_idx = np.asarray([sample_id_to_idx[sample_id] for sample_id in expected_sample_ids], dtype=np.int64)
            data_array = data_array[reorder_idx]
            if labels_array is not None:
                labels_array = labels_array[reorder_idx]
            final_sample_ids = list(expected_sample_ids)
        else:
            final_sample_ids = aggregated_sample_ids

        log_message(f"Final processed array shape: {data_array.shape}")
        return {
            "data_array": data_array,
            "labels_array": labels_array,
            "gene_list": list(final_gene_list),
            "sample_ids": final_sample_ids,
            "cell_types": list(final_cell_types),
        }

    @staticmethod
    def _apply_transformation_chunked(
        gep_data_df: pd.DataFrame,
        chunk_size: int = 10000
    ) -> pd.DataFrame:
        """
        Apply transformation in chunks to reduce peak RAM usage.

        Returns:
            float32 DataFrame with same index/columns
        """
        log_message(f"Applying transformation to {gep_data_df.shape} data...")
        log_message(f"Chunk size: {chunk_size}")

        n_samples, n_genes = gep_data_df.shape
        if n_samples <= chunk_size:
            transformed_df = non_log2log_cpm(gep_data_df, transpose=False)
            return transformed_df.astype(np.float32, copy=False)

        n_chunks = (n_samples + chunk_size - 1) // chunk_size
        index = gep_data_df.index
        columns = gep_data_df.columns

        result_array = np.empty((n_samples, n_genes), dtype=np.float32)

        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, n_samples)

            chunk_df = gep_data_df.iloc[start_idx:end_idx]
            try:
                transformed_chunk = non_log2log_cpm(chunk_df, transpose=False)
                result_array[start_idx:end_idx] = transformed_chunk.values.astype(np.float32, copy=False)
            except MemoryError:
                logger.error(f"Memory error in chunk {i + 1}/{n_chunks}. Reduce chunk_size.")
                raise
            finally:
                del chunk_df
                if "transformed_chunk" in locals():
                    del transformed_chunk

            if (i + 1) % 5 == 0:
                gc.collect()

        result = pd.DataFrame(result_array, index=index, columns=columns)
        del result_array
        gc.collect()

        log_message(f"Transformation complete: {result.shape}, dtype={result.values.dtype}")
        return result


# =============================================================================
# 3) Dataset
# =============================================================================

class _ConcatenatedFeatures:
    """Index several disk-backed feature arrays without copying them."""

    def __init__(self, arrays):
        self.arrays = arrays
        self.ends = np.cumsum([len(array) for array in arrays])
        self.shape = (int(self.ends[-1]), arrays[0].shape[1])
        self.dtype = np.dtype(np.float32)

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            if index < 0:
                index += self.shape[0]
            if index < 0 or index >= self.shape[0]:
                raise IndexError(index)
            part = int(np.searchsorted(self.ends, index, side="right"))
            start = int(self.ends[part - 1]) if part else 0
            return np.array(self.arrays[part][index - start], copy=True)
        if isinstance(index, slice):
            indices = range(*index.indices(self.shape[0]))
        else:
            indices = np.asarray(index).reshape(-1)
        rows = [self[int(i)] for i in indices]
        return np.stack(rows) if rows else np.empty((0, self.shape[1]), dtype=self.dtype)


class _IndexedSCTTargets:
    """Read batch-sized dense targets from a shared profile bank."""

    def __init__(self, bank: np.ndarray, indices: np.ndarray):
        self.bank = bank
        self.indices = indices
        self.shape = (indices.shape[0], bank.shape[1], indices.shape[1])
        self.size = int(np.prod(self.shape))
        self.dtype = np.dtype(np.float32)

    def __getstate__(self):
        state = self.__dict__.copy()
        for name in ("bank", "indices"):
            value = state[name]
            if isinstance(value, np.memmap) and value.filename:
                state[name] = None
                state[f"_{name}_path"] = str(value.filename)
        return state

    def __setstate__(self, state):
        for name in ("bank", "indices"):
            path = state.pop(f"_{name}_path", None)
            if path is not None:
                state[name] = np.load(path, mmap_mode="r", allow_pickle=False)
        self.__dict__.update(state)

    def __getitem__(self, key):
        row_key = key[0] if isinstance(key, tuple) else key
        rows = np.asarray(self.indices[row_key])
        single_row = rows.ndim == 1
        if single_row:
            rows = rows[np.newaxis, :]
        if self.bank.shape[0] == 0:
            result = np.zeros((len(rows), self.shape[1], self.shape[2]), dtype=np.float32)
        else:
            result = np.asarray(self.bank[np.maximum(rows, 0)]).transpose(0, 2, 1)
            result = np.where((rows >= 0)[:, None, :], result, 0.0)
        if single_row:
            result = result[0]
        if isinstance(key, tuple):
            remaining = key[1:] if single_row else (slice(None),) + key[1:]
            result = result[remaining]
        return result


class GEPDataset(Dataset):
    """
    Memory-efficient Dataset class for GEP data with lazy loading and cache support.

    Key improvements:
    - Uses memory-mapped files for large datasets when possible (.npy)
    - Lazy loading: only loads data when accessed
    - Chunked preprocessing through GEPPreprocessor
    - Optional data compression (.npz)
    - Centralized cache strategy through GEPCacheManager
    """

    def __init__(self, config: GEPDatasetConfig, staged_bulk=None, staged_extra=None):
        """
        Args:
            config:
                Typed configuration object. Replaces long constructor signature.
        """
        self.config = config

        # Scaling logic:
        # - True  => use config.scaling_factor
        # - float => use that float
        # - False => no scaling
        self.scaling_value = (
            config.scaling_factor if config.scaling_by_constant is True
            else config.scaling_by_constant if isinstance(config.scaling_by_constant, (float, int))
            else 1.0
        )
        self.apply_scaling = bool(config.scaling_by_constant)

        # Important: compressed npz does not provide true memmap arrays.
        self.compress = bool(config.compress)
        self.use_memmap = bool(config.use_memmap and not self.compress)
        self.persist_processed_data = bool(config.persist_processed_data)
        if config.use_memmap and self.compress:
            warnings.warn(
                "compress=True disables true memmap behavior for arrays inside .npz. "
                "Proceeding with in-memory loading for compressed cache."
            )
        if not self.persist_processed_data:
            self.use_memmap = False

        self.chunk_size = int(config.chunk_size)
        self.processed_data_dir = (
            Path(config.processed_data_dir)
            if config.processed_data_dir is not None
            else None
        )
        if self.persist_processed_data:
            if self.processed_data_dir is None:
                raise ValueError(
                    "processed_data_dir must not be None when persist_processed_data=True."
                )
            self.cache = GEPCacheManager(self.processed_data_dir, compress=self.compress)
        else:
            self.cache = None

        # Lazy-loaded arrays
        self._data: Optional[np.ndarray] = None
        self._labels: Optional[np.ndarray] = None
        self._true_sct_gep: Optional[np.ndarray] = None
        self._true_sct_gep_present_mask: Optional[np.ndarray] = None

        # Metadata
        self.gene_list: List[str] = []
        self.cell_types: List[str] = []
        self.sample_ids: List[str] = []
        self._n_samples = 0
        self._n_genes = 0
        self._n_cell_types = 0

        if staged_bulk is not None:
            self._initialize_staged_bulk(staged_bulk, staged_extra)
        elif not self.persist_processed_data:
            log_message("Preprocessing dataset in memory without writing persistent cache.")
            self._preprocess_in_memory()
        else:
            has_cache = self.cache.has_required_cache()

            if has_cache and config.training_target_sets and (
                self.cache.load_metadata().get("sct_target_scale")
                != SCT_TARGET_SCALE_VERSION
            ):
                raise ValueError(
                    "Existing matched SCT target cache uses an unknown or obsolete scale. "
                    "Preserve it and use a new processed data directory."
                )
            # Try cache first unless force_reprocess=True
            if (not config.force_reprocess) and has_cache:
                if self._load_from_cache_metadata():
                    log_message(f"Successfully loaded cache metadata from {self.processed_data_dir}")
                else:
                    log_message("Cache metadata load failed. Reprocessing from scratch...")
                    self._preprocess_and_cache()
                    self._load_from_cache_metadata()
            else:
                if config.force_reprocess and has_cache:
                    log_message(
                        f"force_reprocess=True, rebuilding processed dataset cache at {self.processed_data_dir}"
                    )
                log_message("Preprocessing data from scratch...")
                self._preprocess_and_cache()
                self._load_from_cache_metadata()

    def _initialize_staged_bulk(self, bulk, extra):
        """Attach immutable stage-one features and build only reconstruction targets."""
        datasets = [bulk] + ([extra] if extra is not None else [])
        for dataset in datasets:
            if dataset.gene_list != bulk.gene_list or dataset.cell_types != bulk.cell_types:
                raise ValueError("Additional staged inputs must match the bulk genes and cell types")
        self.gene_list = list(bulk.gene_list)
        self.cell_types = list(bulk.cell_types)
        self.sample_ids = [sample_id for dataset in datasets for sample_id in dataset.sample_ids]
        if len(self.sample_ids) != len(set(self.sample_ids)):
            raise ValueError("Staged reconstruction inputs contain duplicate sample IDs")
        self._data = _ConcatenatedFeatures([dataset.data for dataset in datasets])
        self._labels = np.concatenate([dataset.labels for dataset in datasets], axis=0)
        self._n_samples = len(self.sample_ids)
        self._n_genes = len(self.gene_list)
        self._n_cell_types = len(self.cell_types)
        self._staged_bulk_ids = set(bulk.sample_ids)
        self._staged_excluded_ids = set(bulk.excluded_sample_ids)
        marker = self.processed_data_dir / "staged_bulk_metadata.json"
        expected = {
            "bulk_fingerprint": bulk.fingerprint,
            "extra_fingerprint": extra.fingerprint if extra is not None else None,
            "sample_ids": self.sample_ids,
            "gene_list": self.gene_list,
            "cell_types": self.cell_types,
        }
        if self.config.training_target_sets:
            expected["sct_target_scale"] = SCT_TARGET_SCALE_VERSION
            if self.config.matched_sct_target_storage == "indexed":
                expected["matched_sct_target_storage"] = "indexed"
        if marker.is_file() and not self.config.force_reprocess:
            if json.loads(marker.read_text(encoding="utf-8")) != expected:
                raise ValueError("Staged reconstruction cache metadata does not match bulk inputs")
            target_path = (
                self.cache.indexed_sct_metadata_path
                if self.config.matched_sct_target_storage == "indexed"
                else self.cache.true_sct_gep_path
            )
            if self.config.training_target_sets and (
                not target_path.is_file()
                or not self.cache.true_sct_gep_present_mask_path.is_file()
            ):
                raise ValueError("Staged reconstruction cache is missing matched targets")
            if self.config.training_target_sets and self.config.matched_sct_target_storage == "indexed":
                self._validate_indexed_sct_cache()
            return
        if self.config.protect_existing_cache and any(self.processed_data_dir.iterdir()):
            raise FileExistsError(f"Processed training cache contains existing files: {self.processed_data_dir}")
        if self.config.training_target_sets:
            targets, masks, pre_saved, temp_paths = self._build_true_sct_gep_targets(
                self.sample_ids, self.gene_list, self.cell_types
            )
            if (
                self.apply_scaling
                and self.config.matched_sct_target_storage == "dense"
                and len(self.sample_ids) <= _LARGE_SCT_TARGET_SAMPLE_THRESHOLD
            ):
                for start in range(0, len(self.sample_ids), self.chunk_size):
                    targets[start:start + self.chunk_size] /= float(self.scaling_value)
                if hasattr(targets, "flush"):
                    targets.flush()
            if not pre_saved:
                self.cache.save_optional_array(self.cache.true_sct_gep_path, targets, "true_sct_gep")
                self.cache.save_optional_array(
                    self.cache.true_sct_gep_present_mask_path, masks, "true_sct_gep_present_mask"
                )
            del targets, masks
            for path in temp_paths:
                path.unlink(missing_ok=True)
        marker.write_text(json.dumps(expected, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Lazy-loading properties
    # -------------------------------------------------------------------------
    @property
    def data(self) -> np.ndarray:
        """Lazy loading of data array."""
        if self._data is None:
            if self.cache is None:
                raise RuntimeError("In-memory dataset data was not initialized.")
            self._data = self.cache.load_data(use_memmap=self.use_memmap)
            log_message(f"Loaded data: shape={self._data.shape}, dtype={self._data.dtype}")
            if self._data.dtype != np.float32:
                logger.warning(
                    f"Data dtype is {self._data.dtype}, converting to float32 for efficiency."
                )
                self._data = self._data.astype(np.float32, copy=False)
        return self._data

    @property
    def labels(self) -> np.ndarray:
        """Lazy loading of labels array."""
        if self._labels is None:
            if self.cache is None:
                self._labels = np.array([], dtype=np.float32)
                return self._labels
            self._labels = self.cache.load_labels(use_memmap=self.use_memmap)
            log_message(f"Loaded labels: shape={self._labels.shape}, dtype={self._labels.dtype}")
            if self._labels.size > 0 and self._labels.dtype != np.float32:
                self._labels = self._labels.astype(np.float32, copy=False)
        return self._labels

    @property
    def true_sct_gep(self) -> np.ndarray:
        """Lazy loading of matched true sctGEP targets."""
        if self._true_sct_gep is None:
            if self.cache is None:
                self._true_sct_gep = np.array([], dtype=np.float32)
                return self._true_sct_gep
            if self.config.matched_sct_target_storage == "indexed" and self.config.training_target_sets:
                self._validate_indexed_sct_cache()
                self._true_sct_gep = _IndexedSCTTargets(
                    np.load(self.cache.indexed_sct_bank_path, mmap_mode="r", allow_pickle=False),
                    np.load(self.cache.indexed_sct_indices_path, mmap_mode="r", allow_pickle=False),
                )
                return self._true_sct_gep
            self._true_sct_gep = self.cache.load_optional_array(
                array_path=self.cache.true_sct_gep_path,
                key="true_sct_gep",
                use_memmap=self.use_memmap,
                dtype=np.float32,
            )
        return self._true_sct_gep

    @property
    def true_sct_gep_present_mask(self) -> np.ndarray:
        """Lazy loading of matched true-sctGEP presence masks."""
        if self._true_sct_gep_present_mask is None:
            if self.cache is None:
                self._true_sct_gep_present_mask = np.array([], dtype=bool)
                return self._true_sct_gep_present_mask
            self._true_sct_gep_present_mask = self.cache.load_optional_array(
                array_path=self.cache.true_sct_gep_present_mask_path,
                key="true_sct_gep_present_mask",
                use_memmap=self.use_memmap,
                dtype=bool,
            )
        return self._true_sct_gep_present_mask

    # -------------------------------------------------------------------------
    # Internal cache metadata loader
    # -------------------------------------------------------------------------
    def _load_from_cache_metadata(self) -> bool:
        """Load metadata and small text files without loading large arrays."""
        if self.cache is None:
            return False
        try:
            metadata = self.cache.load_metadata()
            self.gene_list, self.sample_ids, self.cell_types = self.cache.load_text_metadata()

            self._n_samples = int(metadata.get("n_samples", len(self.sample_ids)))
            self._n_genes = int(metadata.get("n_genes", len(self.gene_list)))
            self._n_cell_types = int(metadata.get("n_cell_types", len(self.cell_types)))

            log_message(
                f"Cache metadata loaded: {self._n_samples} samples, "
                f"{self._n_genes} genes, {self._n_cell_types} cell types"
            )
            return True
        except Exception as e:
            logger.error(f"Error loading cache metadata: {e}")
            return False

    def _build_sample_id_namespace_by_path(self) -> Dict[str, str]:
        """Build stable per-file sample-ID namespaces for training-time merged datasets."""
        training_target_sets = dict(self.config.training_target_sets or {})
        explicit_namespaces = dict(self.config.sample_id_namespace_by_path or {})
        if not training_target_sets and not explicit_namespaces:
            return {}

        namespace_by_path: Dict[str, str] = explicit_namespaces
        for target_set_name, target_cfg in training_target_sets.items():
            resolved_path = str(Path(target_cfg.training_set_file_path).expanduser().resolve())
            namespace_by_path[resolved_path] = str(target_set_name)

        for path_like in self.config.file_paths:
            resolved_path = str(Path(path_like).expanduser().resolve())
            if resolved_path not in namespace_by_path:
                namespace_by_path[resolved_path] = Path(path_like).stem

        return namespace_by_path

    def _build_source_group_key_by_path(self) -> Dict[str, str]:
        """Group bulk source files by shared matched-target SCT reference."""
        source_group_key_by_path: Dict[str, str] = {}
        for target_cfg in dict(self.config.training_target_sets or {}).values():
            resolved_bulk_path = str(Path(target_cfg.training_set_file_path).expanduser().resolve())
            resolved_sct_gep_path = str(Path(target_cfg.training_sct_gep_file_path).expanduser().resolve())
            source_group_key_by_path[resolved_bulk_path] = resolved_sct_gep_path

        for path_like in self.config.file_paths:
            resolved_path = str(Path(path_like).expanduser().resolve())
            source_group_key_by_path.setdefault(resolved_path, f"source::{resolved_path}")

        return source_group_key_by_path

    # -------------------------------------------------------------------------
    # Preprocess + cache
    # -------------------------------------------------------------------------
    def _run_preprocessor(
        self,
        *,
        temp_dir: Optional[Path],
        common_gene_list_path: Optional[Path],
    ) -> Dict[str, Any]:
        """Run preprocessing with shared config for both cached and in-memory modes."""
        preprocessor = GEPPreprocessor(
            chunk_size=self.chunk_size,
            max_parallel_source_file_loads=self.config.max_parallel_source_file_loads,
            temp_dir=temp_dir,
        )
        sample_id_namespace_by_path = self._build_sample_id_namespace_by_path()
        source_group_key_by_path = self._build_source_group_key_by_path()

        return preprocessor.run(
            file_paths=self.config.file_paths,
            gene_list_file=self.config.gene_list_file,
            common_gene_list_path=common_gene_list_path,
            remove_low_var_genes=self.config.remove_low_var_genes,
            min_var=self.config.min_var,
            cell_cell2ave_exp_file_path=self.config.cell_cell2ave_exp_file_path,
            sample_id_namespace_by_path=sample_id_namespace_by_path,
            source_group_key_by_path=source_group_key_by_path,
            max_parallel_source_file_loads=self.config.max_parallel_source_file_loads,
        )

    def _preprocess_and_cache(self) -> None:
        """Run preprocessing pipeline and save outputs to cache."""
        if self.config.protect_existing_cache and any(self.processed_data_dir.iterdir()):
            raise FileExistsError(
                f"Processed training cache contains existing files: {self.processed_data_dir}. "
                "No cache files were overwritten; restart training to review the collision."
            )
        processed = self._run_preprocessor(
            temp_dir=self.processed_data_dir / "_tmp_preprocess",
            common_gene_list_path=self.cache.common_gene_list_path,
        )
        data_array = processed["data_array"]
        labels_array = processed["labels_array"]
        gene_list = processed["gene_list"]
        sample_ids = processed["sample_ids"]
        cell_types = processed["cell_types"]
        large_sct_target_build = (
            len(sample_ids) > _LARGE_SCT_TARGET_SAMPLE_THRESHOLD
        )

        # Arrays are already float32 at this point; only apply optional scaling.
        log_message("Applying final array scaling...")
        if self.apply_scaling:
            data_array = data_array / float(self.scaling_value)

        true_sct_gep_array: Optional[np.ndarray] = None
        true_sct_gep_present_mask_array: Optional[np.ndarray] = None
        sct_target_arrays_pre_saved = False
        temp_optional_cache_paths: list[Path] = []
        if self.config.training_target_sets:
            if labels_array is None or len(cell_types) == 0:
                raise ValueError(
                    "training_target_sets requires cell-fraction labels so matched "
                    "sctGEP targets can align with training cell types."
                )
            (
                true_sct_gep_array,
                true_sct_gep_present_mask_array,
                sct_target_arrays_pre_saved,
                temp_optional_cache_paths,
            ) = self._build_true_sct_gep_targets(
                sample_ids=[str(sample_id) for sample_id in sample_ids],
                gene_list=[str(gene) for gene in gene_list],
                cell_types=[str(cell_type) for cell_type in cell_types],
            )
            if (
                self.apply_scaling
                and true_sct_gep_array is not None
                and self.config.matched_sct_target_storage == "dense"
                and not large_sct_target_build
            ):
                if sct_target_arrays_pre_saved:
                    true_sct_gep_array[:] = true_sct_gep_array[:] / float(self.scaling_value)
                    if hasattr(true_sct_gep_array, "flush"):
                        true_sct_gep_array.flush()
                else:
                    true_sct_gep_array = true_sct_gep_array / float(self.scaling_value)

        # Save arrays + metadata
        cache_save_started_at = time.monotonic()
        if large_sct_target_build:
            log_message("Saving processed arrays and metadata to the large-dataset cache...")
        self.cache.save_arrays(data_array, labels_array)
        if not sct_target_arrays_pre_saved:
            self.cache.save_optional_array(
                array_path=self.cache.true_sct_gep_path,
                array=true_sct_gep_array,
                key="true_sct_gep",
            )
            self.cache.save_optional_array(
                array_path=self.cache.true_sct_gep_present_mask_path,
                array=true_sct_gep_present_mask_array,
                key="true_sct_gep_present_mask",
            )
        self.cache.save_metadata(
            gene_list=gene_list,
            sample_ids=sample_ids,
            cell_types=cell_types,
            scaling_value=float(self.scaling_value),
            apply_scaling=self.apply_scaling,
            sct_target_scale=SCT_TARGET_SCALE_VERSION if self.config.training_target_sets else None,
        )
        if large_sct_target_build:
            log_message(
                "Saved processed arrays and metadata to the large-dataset cache "
                f"in {time.monotonic() - cache_save_started_at:.1f}s"
            )

        # Set in-memory metadata immediately
        self.gene_list = list(gene_list)
        self.sample_ids = list(sample_ids)
        self.cell_types = list(cell_types)

        self._n_samples = len(self.sample_ids)
        self._n_genes = len(self.gene_list)
        self._n_cell_types = len(self.cell_types)

        # Cleanup
        del processed, data_array, labels_array
        if true_sct_gep_array is not None:
            del true_sct_gep_array
        if true_sct_gep_present_mask_array is not None:
            del true_sct_gep_present_mask_array
        for temp_path in temp_optional_cache_paths:
            if temp_path.exists():
                temp_path.unlink()
        gc.collect()

        log_message(
            f"Preprocessing complete: {self._n_samples} samples, "
            f"{self._n_genes} genes"
        )

    def _preprocess_in_memory(self) -> None:
        """Run preprocessing without writing persistent cache artifacts."""
        if self.config.training_target_sets:
            raise ValueError(
                "persist_processed_data=False is currently supported for inference-style "
                "datasets without training_target_sets."
            )

        processed = self._run_preprocessor(
            temp_dir=None,
            common_gene_list_path=None,
        )
        data_array = processed["data_array"]
        labels_array = processed["labels_array"]
        gene_list = processed["gene_list"]
        sample_ids = processed["sample_ids"]
        cell_types = processed["cell_types"]

        log_message("Applying final array scaling...")
        if self.apply_scaling:
            data_array = data_array / float(self.scaling_value)

        self._data = data_array.astype(np.float32, copy=False)
        if labels_array is None:
            self._labels = np.array([], dtype=np.float32)
        else:
            self._labels = labels_array.astype(np.float32, copy=False)
        self._true_sct_gep = np.array([], dtype=np.float32)
        self._true_sct_gep_present_mask = np.array([], dtype=bool)

        self.gene_list = list(gene_list)
        self.sample_ids = list(sample_ids)
        self.cell_types = list(cell_types)
        self._n_samples = len(self.sample_ids)
        self._n_genes = len(self.gene_list)
        self._n_cell_types = len(self.cell_types)

        del processed
        gc.collect()

        log_message(
            f"In-memory preprocessing complete: {self._n_samples} samples, "
            f"{self._n_genes} genes"
        )

    def _indexed_sct_identity(self, sample_ids, gene_list, cell_types) -> str:
        sources = {}
        for name, target in sorted(self.config.training_target_sets.items()):
            sources[name] = {}
            for field in (
                "training_set_file_path",
                "training_set_sample2cell_id_file_path",
                "training_sct_gep_file_path",
            ):
                path = Path(getattr(target, field)).expanduser().resolve()
                stat = path.stat()
                sources[name][field] = [str(path), stat.st_size, stat.st_mtime_ns]
        payload = {
            "version": 1,
            "scale_version": SCT_TARGET_SCALE_VERSION,
            "scaling": float(self.scaling_value) if self.apply_scaling else None,
            "genes": list(gene_list),
            "cell_types": list(cell_types),
            "sample_ids": list(sample_ids),
            "sources": sources,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _validate_indexed_sct_cache(self) -> None:
        cache = self.cache
        required = (
            cache.indexed_sct_metadata_path,
            cache.indexed_sct_bank_path,
            cache.indexed_sct_indices_path,
            cache.true_sct_gep_present_mask_path,
        )
        if not all(path.is_file() for path in required):
            raise ValueError("Indexed SCT target cache is incomplete; use a fresh cache directory.")
        metadata = json.loads(cache.indexed_sct_metadata_path.read_text(encoding="utf-8"))
        expected = self._indexed_sct_identity(self.sample_ids, self.gene_list, self.cell_types)
        if metadata.get("identity") != expected:
            raise ValueError("Indexed SCT target cache does not match its inputs; use a fresh cache directory.")
        bank = np.load(cache.indexed_sct_bank_path, mmap_mode="r", allow_pickle=False)
        indices = np.load(cache.indexed_sct_indices_path, mmap_mode="r", allow_pickle=False)
        if (
            bank.dtype != np.float32
            or bank.ndim != 2
            or bank.shape[1] != len(self.gene_list)
            or indices.dtype != np.int32
            or indices.shape != (len(self.sample_ids), len(self.cell_types))
            or metadata.get("bank_rows") != bank.shape[0]
        ):
            raise ValueError("Indexed SCT target cache has invalid array metadata.")
        mask = cache.load_optional_array(
            cache.true_sct_gep_present_mask_path,
            "true_sct_gep_present_mask",
            use_memmap=self.use_memmap,
            dtype=bool,
        )
        if (
            mask.shape != indices.shape
            or np.any(indices < -1)
            or np.any(indices >= bank.shape[0])
            or not np.array_equal(mask, indices >= 0)
        ):
            raise ValueError("Indexed SCT target cache has invalid indices or presence masks.")

    def _build_indexed_sct_targets(self, sample_ids, gene_list, cell_types):
        """Build a float32 profile bank and sample-by-cell-type row indices."""
        sample_positions = {str(sample_id): i for i, sample_id in enumerate(sample_ids)}
        if len(sample_positions) != len(sample_ids):
            raise ValueError("Processed sample IDs are duplicated.")
        groups = {}
        for name, target in self.config.training_target_sets.items():
            raw_ids = _load_bulk_sample_ids_from_file(target.training_set_file_path)
            exclusions = getattr(self, "_staged_excluded_ids", set())
            raw_ids = [sid for sid in raw_ids if f"{name}::{sid}" not in exclusions]
            namespaced = _namespace_sample_ids(raw_ids, namespace=str(name))
            missing = [sid for sid in namespaced if sid not in sample_positions]
            if missing:
                raise ValueError(f"Could not align matched sctGEP targets: {missing[:5]}")
            mapping = _filter_sample2cell_mapping(
                Path(target.training_set_sample2cell_id_file_path), raw_ids
            )
            source = str(Path(target.training_sct_gep_file_path).expanduser().resolve())
            group = groups.setdefault(source, {"ids": {}, "items": []})
            group["items"].append((name, mapping))
            group["ids"].update((str(cid), None) for cid in mapping["selected_cell_id"].unique())

        n_profiles = sum(len(group["ids"]) for group in groups.values())
        if n_profiles >= np.iinfo(np.int32).max:
            raise ValueError("Too many SCT profiles for int32 indices.")
        bank = np.lib.format.open_memmap(
            self.cache.indexed_sct_bank_path, mode="w+", dtype=np.float32,
            shape=(n_profiles, len(gene_list)),
        )
        indices = np.full((len(sample_ids), len(cell_types)), -1, dtype=np.int32)
        cell_positions = {str(cell_type): i for i, cell_type in enumerate(cell_types)}
        offset = 0
        for source, group in groups.items():
            profile_positions = {}
            selected_ids = list(group["ids"])
            progress_logger = logging.getLogger("vaedecon.data.indexed_sct")
            started_at = last_report = time.monotonic()
            progress_logger.info(
                "Building indexed SCT bank from %s: %s selected profiles",
                source, len(selected_ids),
            )
            with closing(_iter_indexed_sct_profiles(
                sct_gep_fp=Path(source),
                selected_cell_ids=selected_ids,
                target_gene_list=gene_list,
            )) as batches:
                for aligned in batches:
                    values = aligned.to_numpy(dtype=np.float32, copy=True)
                    if self.apply_scaling:
                        np.divide(values, float(self.scaling_value), out=values)
                    bank[offset:offset + len(values)] = values
                    profile_positions.update(
                        (str(cell_id), offset + i) for i, cell_id in enumerate(aligned.index)
                    )
                    offset += len(values)
                    now = time.monotonic()
                    if now - last_report >= _SCT_TARGET_PROGRESS_LOG_INTERVAL_SECONDS:
                        elapsed = max(now - started_at, 1e-9)
                        progress_logger.info(
                            "Indexed SCT bank %s: %s/%s profiles loaded in %.1fs (%.1f profiles/s)",
                            source, len(profile_positions), len(selected_ids),
                            elapsed, len(profile_positions) / elapsed,
                        )
                        last_report = now
            elapsed = max(time.monotonic() - started_at, 1e-9)
            progress_logger.info(
                "Indexed SCT bank %s finished: %s/%s profiles loaded in %.1fs (%.1f profiles/s)",
                source, len(profile_positions), len(selected_ids),
                elapsed, len(profile_positions) / elapsed,
            )
            for name, mapping in group["items"]:
                rows = pd.Index(_namespace_sample_ids(mapping.index.astype(str), str(name))).map(
                    sample_positions
                ).to_numpy()
                columns = mapping["cell_type"].astype(str).map(cell_positions).fillna(-1).to_numpy(dtype=np.int64)
                profiles = mapping["selected_cell_id"].astype(str).map(profile_positions).fillna(-1).to_numpy(dtype=np.int64)
                valid = (columns >= 0) & (profiles >= 0)
                indices[rows[valid].astype(np.int64), columns[valid]] = profiles[valid]
        bank.flush()
        np.save(self.cache.indexed_sct_indices_path, indices)
        mask = indices >= 0
        self.cache.save_optional_array(
            self.cache.true_sct_gep_present_mask_path, mask, "true_sct_gep_present_mask"
        )
        metadata = {
            "identity": self._indexed_sct_identity(sample_ids, gene_list, cell_types),
            "bank_rows": n_profiles,
        }
        self.cache.indexed_sct_metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        return _IndexedSCTTargets(bank, indices), mask, True, []

    def _build_true_sct_gep_targets(
        self,
        sample_ids: list[str],
        gene_list: list[str],
        cell_types: list[str],
    ) -> tuple[np.ndarray, np.ndarray, bool, list[Path]]:
        """Build dataset-aligned matched sctGEP targets for configured training bulk sets."""
        if self.config.matched_sct_target_storage == "indexed":
            return self._build_indexed_sct_targets(sample_ids, gene_list, cell_types)
        n_samples = len(sample_ids)
        n_genes = len(gene_list)
        n_cell_types = len(cell_types)
        use_batched_target_build = (
            n_samples > _LARGE_SCT_TARGET_SAMPLE_THRESHOLD
        )
        temp_paths: list[Path] = []
        arrays_pre_saved = not self.compress
        if self.compress:
            true_sct_gep_path = self.processed_data_dir / "_tmp_true_sct_gep.npy"
            true_sct_gep_present_mask_path = self.processed_data_dir / "_tmp_true_sct_gep_present_mask.npy"
            temp_paths.extend([true_sct_gep_path, true_sct_gep_present_mask_path])
        else:
            true_sct_gep_path = self.cache.true_sct_gep_path
            true_sct_gep_present_mask_path = self.cache.true_sct_gep_present_mask_path

        true_sct_gep = np.lib.format.open_memmap(
            true_sct_gep_path,
            mode="w+",
            dtype=np.float32,
            shape=(n_samples, n_genes, n_cell_types),
        )
        true_sct_gep_present_mask = np.lib.format.open_memmap(
            true_sct_gep_present_mask_path,
            mode="w+",
            dtype=bool,
            shape=(n_samples, n_cell_types),
        )
        # `open_memmap(..., mode="w+")` creates zero-initialized files, so skipping
        # the explicit full-array fill avoids an immediate multi-GB write.
        log_message(
            "Building matched sctGEP targets "
            f"({n_samples} samples x {n_genes} genes x {n_cell_types} cell types)..."
        )

        sample_id_to_positions: Dict[str, list[int]] = {}
        for row_idx, sample_id in enumerate(sample_ids):
            sample_id_to_positions.setdefault(str(sample_id), []).append(row_idx)

        grouped_target_sets: dict[str, dict[str, Any]] = {}
        for target_set_name, target_cfg in self.config.training_target_sets.items():
            raw_bulk_sample_ids = _load_bulk_sample_ids_from_file(target_cfg.training_set_file_path)
            exclusions = getattr(self, "_staged_excluded_ids", set())
            raw_bulk_sample_ids = [
                sample_id for sample_id in raw_bulk_sample_ids
                if f"{target_set_name}::{sample_id}" not in exclusions
            ]
            bulk_sample_ids = _namespace_sample_ids(
                raw_bulk_sample_ids,
                namespace=str(target_set_name),
            )
            if not raw_bulk_sample_ids:
                continue

            row_positions: list[int] = []
            missing_sample_ids: list[str] = []
            duplicate_sample_ids: list[str] = []
            for bulk_sample_id in bulk_sample_ids:
                positions = sample_id_to_positions.get(bulk_sample_id, [])
                if len(positions) == 1:
                    row_positions.append(positions[0])
                elif len(positions) == 0:
                    missing_sample_ids.append(bulk_sample_id)
                else:
                    duplicate_sample_ids.append(bulk_sample_id)

            if missing_sample_ids:
                preview = ", ".join(missing_sample_ids[:5])
                raise ValueError(
                    "Could not align matched sctGEP targets because some training bulk "
                    f"samples are missing from the processed dataset: {preview}"
                )
            if duplicate_sample_ids:
                preview = ", ".join(duplicate_sample_ids[:5])
                raise ValueError(
                    "Could not align matched sctGEP targets because some processed sample "
                    f"IDs are duplicated: {preview}"
                )

            sample2cell_fp = Path(target_cfg.training_set_sample2cell_id_file_path)
            filtered_mapping_df = _filter_sample2cell_mapping(sample2cell_fp, raw_bulk_sample_ids)
            sct_gep_fp = Path(target_cfg.training_sct_gep_file_path)
            resolved_sct_gep_fp = str(sct_gep_fp.expanduser().resolve())

            group_entry = grouped_target_sets.setdefault(
                resolved_sct_gep_fp,
                {
                    "sct_gep_fp": sct_gep_fp,
                    "items": [],
                    "selected_cell_ids": {},
                },
            )
            group_entry["items"].append(
                {
                    "raw_bulk_sample_ids": raw_bulk_sample_ids,
                    "row_positions": np.asarray(row_positions),
                    "filtered_mapping_df": filtered_mapping_df,
                }
            )
            if not filtered_mapping_df.empty:
                group_entry["selected_cell_ids"].update(
                    (str(cell_id), None)
                    for cell_id in filtered_mapping_df["selected_cell_id"].unique()
                )

        for group_idx, group_entry in enumerate(grouped_target_sets.values(), start=1):
            unique_sct_cell_ids = list(group_entry["selected_cell_ids"])
            log_message(
                "Matched sctGEP group "
                f"{group_idx}/{len(grouped_target_sets)}: loading {len(unique_sct_cell_ids)} "
                f"reference cells from {group_entry['sct_gep_fp']}"
            )
            aligned_sct_geps_df = _load_cached_aligned_sct_geps(
                sct_gep_fp=Path(group_entry["sct_gep_fp"]),
                selected_cell_ids=unique_sct_cell_ids,
                target_gene_list=gene_list,
            )
            aligned_sct_values: Optional[np.ndarray] = None
            if use_batched_target_build:
                aligned_sct_values = aligned_sct_geps_df.to_numpy(
                    dtype=np.float32,
                    copy=False,
                )
                if self.apply_scaling:
                    log_message(
                        "Scaling aligned sctGEP reference profiles before assignment..."
                    )
                    aligned_sct_values = _scale_sct_gep_values_in_place(
                        aligned_sct_values,
                        float(self.scaling_value),
                        progress_desc="scale_sctGEP_reference",
                    )
            total_assignments = int(
                sum(len(item["filtered_mapping_df"]) for item in group_entry["items"])
            )
            log_message(
                "Matched sctGEP group "
                f"{group_idx}/{len(grouped_target_sets)}: writing about {total_assignments} "
                "sample-cell-type assignments..."
            )
            progress_bar = tqdm(
                total=total_assignments,
                desc=f"matched_sct_gep {group_idx}/{len(grouped_target_sets)}",
                unit="mapping" if use_batched_target_build else "assign",
                leave=use_batched_target_build,
                mininterval=10.0 if use_batched_target_build else 0.1,
            )
            progress_started_at = time.monotonic()
            progress_completed = 0
            progress_last_log_at = progress_started_at

            def _report_batched_progress(increment: int) -> None:
                nonlocal progress_completed, progress_last_log_at
                progress_completed += increment
                progress_bar.update(increment)
                now = time.monotonic()
                if (
                    now - progress_last_log_at
                    >= _SCT_TARGET_PROGRESS_LOG_INTERVAL_SECONDS
                    or progress_completed >= total_assignments
                ):
                    elapsed = now - progress_started_at
                    percentage = (
                        100.0 * progress_completed / total_assignments
                        if total_assignments
                        else 100.0
                    )
                    log_message(
                        f"Matched sctGEP group {group_idx}/{len(grouped_target_sets)} "
                        f"progress: {progress_completed:,}/{total_assignments:,} "
                        f"mapping rows ({percentage:.1f}%) in {elapsed:.1f}s"
                    )
                    progress_last_log_at = now

            try:
                for item in group_entry["items"]:
                    if use_batched_target_build:
                        _write_true_sct_gep_targets_in_sample_blocks(
                            raw_bulk_sample_ids=item["raw_bulk_sample_ids"],
                            row_positions=item["row_positions"],
                            cell_types=cell_types,
                            filtered_mapping_df=item["filtered_mapping_df"],
                            aligned_sct_geps_df=aligned_sct_geps_df,
                            aligned_sct_values=aligned_sct_values,
                            true_sct_gep_dest=true_sct_gep,
                            true_sct_gep_present_mask_dest=true_sct_gep_present_mask,
                            progress_callback=_report_batched_progress,
                        )
                    else:
                        _write_true_sct_gep_targets_into(
                            raw_bulk_sample_ids=item["raw_bulk_sample_ids"],
                            row_positions=item["row_positions"],
                            cell_types=cell_types,
                            filtered_mapping_df=item["filtered_mapping_df"],
                            aligned_sct_geps_df=aligned_sct_geps_df,
                            true_sct_gep_dest=true_sct_gep,
                            true_sct_gep_present_mask_dest=true_sct_gep_present_mask,
                            progress_bar=progress_bar,
                        )
            finally:
                progress_bar.close()
            if use_batched_target_build:
                log_message(
                    f"Flushing matched sctGEP arrays for group "
                    f"{group_idx}/{len(grouped_target_sets)}..."
                )
            if hasattr(true_sct_gep, "flush"):
                true_sct_gep.flush()
            if hasattr(true_sct_gep_present_mask, "flush"):
                true_sct_gep_present_mask.flush()
            if use_batched_target_build:
                log_message(
                    f"Matched sctGEP group {group_idx}/{len(grouped_target_sets)} finished "
                    f"after {time.monotonic() - progress_started_at:.1f}s "
                    f"({progress_completed:,}/{total_assignments:,} mapping rows)."
                )
            else:
                log_message(
                    f"Matched sctGEP group {group_idx}/{len(grouped_target_sets)} finished."
                )
            del aligned_sct_geps_df
            gc.collect()

        return true_sct_gep, true_sct_gep_present_mask, arrays_pre_saved, temp_paths

    # -------------------------------------------------------------------------
    # PyTorch Dataset interface
    # -------------------------------------------------------------------------
    def __len__(self) -> int:
        """Return dataset size without forcing full data load."""
        if self._n_samples > 0:
            return self._n_samples
        return int(self.data.shape[0])

    def __getitem__(self, index: int):
        """
        Get one sample.

        Using torch.as_tensor avoids an unnecessary extra copy in most cases.
        """
        return self.get_item(index, include_sct_gep=True, include_sct_mask=True)

    def get_item(
        self,
        index: int,
        *,
        include_sct_gep: bool,
        include_sct_mask: bool,
    ) -> DatasetOutput:
        """Read only the matched target fields required by a training stage."""
        x = torch.as_tensor(self.data[index], dtype=torch.float32)

        if self.labels.size > 0:
            y = torch.as_tensor(self.labels[index], dtype=torch.float32)
        else:
            y = torch.empty(0, dtype=torch.float32)
        true_sct_gep = torch.empty(0, dtype=torch.float32)
        true_sct_gep_present_mask = torch.empty(0, dtype=torch.bool)
        if include_sct_gep or include_sct_mask:
            if self.true_sct_gep.size > 0:
                if include_sct_gep:
                    true_sct_gep = torch.as_tensor(
                        self.true_sct_gep[index], dtype=torch.float32
                    )
                if include_sct_mask:
                    true_sct_gep_present_mask = torch.as_tensor(
                        self.true_sct_gep_present_mask[index], dtype=torch.bool
                    )

        return DatasetOutput(
            data=x,
            labels=y,
            true_sct_gep=true_sct_gep,
            true_sct_gep_present_mask=true_sct_gep_present_mask,
            sample_id=str(self.sample_ids[index]),
        )

    # -------------------------------------------------------------------------
    # Convenience methods
    # -------------------------------------------------------------------------
    def get_batch(self, indices: List[int]) -> Dict[str, torch.Tensor]:
        """Get multiple items efficiently (batch loading)."""
        x = torch.as_tensor(self.data[indices], dtype=torch.float32)
        if self.labels.size > 0:
            y = torch.as_tensor(self.labels[indices], dtype=torch.float32)
        else:
            y = torch.empty(0, dtype=torch.float32)
        if self.true_sct_gep.size > 0:
            true_sct_gep = torch.as_tensor(self.true_sct_gep[indices], dtype=torch.float32)
            true_sct_gep_present_mask = torch.as_tensor(
                self.true_sct_gep_present_mask[indices],
                dtype=torch.bool,
            )
        else:
            true_sct_gep = torch.empty(0, dtype=torch.float32)
            true_sct_gep_present_mask = torch.empty(0, dtype=torch.bool)
        return {
            "data": x,
            "labels": y,
            "true_sct_gep": true_sct_gep,
            "true_sct_gep_present_mask": true_sct_gep_present_mask,
            "sample_id": [str(self.sample_ids[idx]) for idx in indices],
        }

    def save_gene_list(self, file_path: Union[str, Path]) -> None:
        """Save gene list to file."""
        fp = Path(file_path)
        check_dir(fp.parent)
        GEPCacheManager.save_list_txt(self.gene_list, fp)
        logger.info(f"Gene list saved to {fp}")

    def save_cell_types(self, file_path: Union[str, Path]) -> None:
        """Save cell types to file."""
        fp = Path(file_path)
        check_dir(fp.parent)
        GEPCacheManager.save_list_txt(self.cell_types, fp)
        logger.info(f"Cell types saved to {fp}")

    def get_gene_list(self) -> List[str]:
        """Get gene list."""
        return self.gene_list

    def get_cell_types(self) -> List[str]:
        """Get cell types."""
        return self.cell_types

    def get_sample_ids(self) -> List[str]:
        """Get sample IDs."""
        return self.sample_ids

    def get_cell_prop(self) -> pd.DataFrame:
        """
        Get cell proportions as DataFrame (loads labels lazily if needed).
        Returns empty DataFrame if labels do not exist.
        """
        if self.labels.size == 0:
            return pd.DataFrame()
        return pd.DataFrame(self.labels, index=self.sample_ids, columns=self.cell_types)

    def get_memory_usage(self) -> Dict[str, float]:
        """
        Get memory usage statistics in MB for loaded arrays only.

        Notes:
        - For memmap arrays, nbytes reflects logical size, not necessarily resident RAM.
        """
        usage: Dict[str, float] = {}

        if self._data is not None:
            usage["data_mb"] = float(self._data.nbytes / (1024 ** 2))

        if self._labels is not None and self._labels.size > 0:
            usage["labels_mb"] = float(self._labels.nbytes / (1024 ** 2))
        if self._true_sct_gep is not None and self._true_sct_gep.size > 0:
            usage["true_sct_gep_mb"] = float(self._true_sct_gep.nbytes / (1024 ** 2))
        if self._true_sct_gep_present_mask is not None and self._true_sct_gep_present_mask.size > 0:
            usage["true_sct_gep_present_mask_mb"] = float(
                self._true_sct_gep_present_mask.nbytes / (1024 ** 2)
            )

        usage["total_mb"] = float(sum(usage.values()))
        return usage

    def unload_data(self) -> None:
        """
        Unload currently loaded arrays from memory references.

        Useful for manual memory management between pipeline stages.
        """
        self._data = None
        self._labels = None
        self._true_sct_gep = None
        self._true_sct_gep_present_mask = None
        gc.collect()
        log_message("Data references unloaded from memory.")


def find_sct_gep_of_bulk_sample(
    sct_gep_dataset_file_path: Union[str, Path],
    sample2cell_id_file_path: Union[str, Path],
    bulk_dataset: GEPDataset,
    cell_types: List[str],
    result_dir: Optional[Union[str, Path]] = None,
    random_seed: Optional[int] = 42,
    n_samples: int = 3,
    selected_sample2cell_id_file_path: Optional[Union[str, Path]] = None,
    cache_sct_query_results: bool = True,
    sct_query_cache_file_path: Optional[Union[str, Path]] = None,
) -> Optional[Dict[str, pd.DataFrame]]:
    """
    Select random bulk samples and retrieve aligned SCT GEPs by cell type.

    Workflow:
    1) Validate input files
    2) Randomly select bulk samples
    3) Filter sample->cell mapping to selected samples
    4) Load only required SCT cells from .h5ad
    5) Align SCT genes to bulk gene list
    6) Group by target cell types
    7) Save to disk OR return as dict

    Returns:
        - dict[cell_type -> DataFrame] if result_dir is None
        - None if saving files to result_dir
    """
    all_bulk_sample_ids = bulk_dataset.get_sample_ids()
    target_gene_list = bulk_dataset.get_gene_list()  # bulk gene space

    if not all_bulk_sample_ids:
        logger.warning("No sample IDs found in bulk_dataset. Cannot select samples.")
        return {} if not result_dir else None

    # --- 2) Random bulk sample selection ---
    rng = np.random.default_rng(seed=random_seed)
    n_available = len(all_bulk_sample_ids)
    n_to_select = min(n_samples, n_available)

    if n_to_select < n_samples:
        logger.warning(
            f"Requested {n_samples} samples, but only {n_available} available. Selecting {n_to_select}."
        )
    if n_to_select == 0:
        logger.warning("No samples to select.")
        return {} if not result_dir else None

    selected_idx = rng.choice(n_available, size=n_to_select, replace=False)
    query_bulk_ids = [all_bulk_sample_ids[i] for i in selected_idx]
    logger.info(f"Selected bulk sample IDs: {query_bulk_ids}")

    matched_targets = build_matched_sct_gep_training_targets(
        sct_gep_dataset_file_path=sct_gep_dataset_file_path,
        sample2cell_id_file_path=sample2cell_id_file_path,
        bulk_sample_ids=query_bulk_ids,
        target_gene_list=target_gene_list,
        cell_types=cell_types,
        cache_sct_query_results=cache_sct_query_results,
        sct_query_cache_file_path=sct_query_cache_file_path,
    )
    filtered_mapping_df = matched_targets["selected_sample2cell_id"].copy()

    if filtered_mapping_df.empty:
        logger.warning("Selected bulk IDs have no valid mapping rows.")
        return {} if not result_dir else None

    # Ensure suitable type for obs_name indexing in H5AD
    filtered_mapping_df["selected_cell_id"] = filtered_mapping_df["selected_cell_id"].astype(str)

    if selected_sample2cell_id_file_path:
        selected_fp = Path(selected_sample2cell_id_file_path)
        try:
            selected_fp.parent.mkdir(parents=True, exist_ok=True)
            filtered_mapping_df.to_csv(selected_fp)
            logger.info(f"Saved selected mapping to: {selected_fp}")
        except Exception as e:
            logger.error(f"Error saving selected mapping: {e}")

    processed_sct_geps_df = matched_targets["aligned_sct_geps_df"].copy()
    if processed_sct_geps_df.empty:
        logger.warning("No SCT GEP data loaded for selected cell IDs.")
        return {} if not result_dir else None
    logger.info(f"Processed SCT GEP shape: {processed_sct_geps_df.shape}")

    # --- 5) Group by cell type and save/return ---
    output_geps_by_celltype: Dict[str, pd.DataFrame] = {}

    result_dir_path: Optional[Path] = None
    if result_dir:
        result_dir_path = Path(result_dir)
        result_dir_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving SCT GEPs by cell type to: {result_dir_path}")

    # Build cell_id -> cell_type map and drop duplicated selected_cell_id
    cell_id_to_type = (
        filtered_mapping_df
        .drop_duplicates(subset=["selected_cell_id"], keep="first")
        .set_index("selected_cell_id")["cell_type"]
        .to_dict()
    )

    for cell_type_target in cell_types:
        # Find processed SCT cell IDs belonging to current target cell type
        matched_ids = [
            cid for cid in processed_sct_geps_df.index
            if cell_id_to_type.get(cid) == cell_type_target
        ]

        if not matched_ids:
            logger.warning(f"No SCT GEPs found for cell type '{cell_type_target}'.")
            specific_df = pd.DataFrame(columns=processed_sct_geps_df.columns)
        else:
            specific_df = processed_sct_geps_df.loc[matched_ids, :]

        if result_dir_path is not None:
            # Note: n_to_select is #bulk samples selected, not #single cells.
            out_file = result_dir_path / f"sct_gep_{cell_type_target}_from_{n_to_select}_bulksamples.csv"
            try:
                specific_df.T.to_csv(out_file, float_format='%g')  # genes x cells format
                logger.info(f"Saved {cell_type_target}: {specific_df.shape[0]} cells -> {out_file}")
            except Exception as e:
                logger.error(f"Error saving {cell_type_target} output: {e}")
        else:
            output_geps_by_celltype[cell_type_target] = specific_df

    if result_dir_path is not None:
        return None
    return output_geps_by_celltype
