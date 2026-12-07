from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

import vaedecon.data.datasets as datasets
from vaedecon.data.datasets import GEPCacheManager, GEPDataset, _IndexedSCTTargets


class TargetDataset(torch.utils.data.Dataset):
    def __init__(self, targets):
        self.targets = targets

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return self.targets[index]


def test_indexed_targets_support_rows_slices_and_missing_values():
    bank = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    indices = np.array([[0, 1], [-1, 0], [1, -1]], dtype=np.int32)
    targets = _IndexedSCTTargets(bank, indices)
    expected = np.array(
        [[[1, 4], [2, 5], [3, 6]], [[0, 1], [0, 2], [0, 3]],
         [[4, 0], [5, 0], [6, 0]]],
        dtype=np.float32,
    )
    assert targets.shape == (3, 3, 2)
    np.testing.assert_array_equal(targets[0], expected[0])
    np.testing.assert_array_equal(targets[0, :, 1], expected[0, :, 1])
    np.testing.assert_array_equal(targets[1:3], expected[1:3])
    np.testing.assert_array_equal(targets[[2, 0]], expected[[2, 0]])
    np.testing.assert_array_equal(targets[[]], expected[[]])


def test_indexed_builder_aligns_genes_and_preserves_source_identity(tmp_path, monkeypatch):
    genes = ["g2", "g1"]
    bulk1, bulk2 = tmp_path / "bulk1.csv", tmp_path / "bulk2.csv"
    ref1, ref2 = tmp_path / "ref1.h5ad", tmp_path / "ref2.h5ad"
    for path in (bulk1, bulk2, ref1, ref2):
        path.write_text("source")
    map1, map2 = tmp_path / "map1.csv", tmp_path / "map2.csv"
    pd.DataFrame(
        {"cell_type": ["CT1", "CT2", "CT1"],
         "selected_cell_id": ["shared", "absent", "shared"]},
        index=["a", "a", "b"],
    ).to_csv(map1)
    pd.DataFrame(
        {"cell_type": ["CT1"], "selected_cell_id": ["shared"]}, index=["c"]
    ).to_csv(map2)
    bundles = {
        "one": SimpleNamespace(
            training_set_file_path=bulk1, training_set_sample2cell_id_file_path=map1,
            training_sct_gep_file_path=ref1,
        ),
        "two": SimpleNamespace(
            training_set_file_path=bulk2, training_set_sample2cell_id_file_path=map2,
            training_sct_gep_file_path=ref2,
        ),
    }
    monkeypatch.setattr(
        datasets, "_load_bulk_sample_ids_from_file",
        lambda path: ["a", "b"] if path == bulk1 else ["c"],
    )

    def load_bank(sct_gep_fp, selected_cell_ids, target_gene_list, **kwargs):
        values = [30.0, 10.0] if sct_gep_fp == ref1 else [10.0, 30.0]
        raw = pd.DataFrame([np.log2(np.array(values) + 1)], index=["shared"], columns=genes)
        return datasets._normalize_matched_sct_geps(raw, sct_gep_fp)

    monkeypatch.setattr(datasets, "_load_cached_aligned_sct_geps", load_bank)
    dataset = GEPDataset.__new__(GEPDataset)
    dataset.config = SimpleNamespace(training_target_sets=bundles)
    dataset.cache = GEPCacheManager(tmp_path / "cache")
    dataset.apply_scaling = True
    dataset.scaling_value = 20.0
    dataset.use_memmap = True
    dataset.sample_ids = ["two::c", "one::b", "one::a"]
    dataset.gene_list = genes
    dataset.cell_types = ["CT1", "CT2"]
    target, mask, pre_saved, _ = dataset._build_indexed_sct_targets(
        dataset.sample_ids, genes, dataset.cell_types
    )
    assert pre_saved
    assert mask.tolist() == [[True, False], [True, False], [True, False]]
    np.testing.assert_array_equal(target[1], target[2])
    cpm = np.exp2(target[0, :, 0].astype(np.float64) * 20) - 1
    np.testing.assert_allclose(cpm, [250000, 750000], rtol=2e-5)
    cpm = np.exp2(target[1, :, 0].astype(np.float64) * 20) - 1
    np.testing.assert_allclose(cpm, [750000, 250000], rtol=2e-5)
    dataset._validate_indexed_sct_cache()
    bad_indices = np.load(dataset.cache.indexed_sct_indices_path)
    bad_indices[0, 0] = 999
    np.save(dataset.cache.indexed_sct_indices_path, bad_indices)
    with pytest.raises(ValueError, match="invalid indices"):
        dataset._validate_indexed_sct_cache()
    bad_indices[0, 0] = 1
    np.save(dataset.cache.indexed_sct_indices_path, bad_indices)
    map1.write_text(map1.read_text() + "\n")
    with pytest.raises(ValueError, match="does not match"):
        dataset._validate_indexed_sct_cache()


@pytest.mark.parametrize("workers", [0, 2])
def test_indexed_targets_work_with_data_loader(workers):
    targets = _IndexedSCTTargets(
        np.array([[1, 2], [3, 4]], dtype=np.float32),
        np.array([[0, -1], [1, 0]], dtype=np.int32),
    )

    rows = list(DataLoader(TargetDataset(targets), batch_size=1, num_workers=workers))
    np.testing.assert_array_equal(rows[1].numpy()[0], targets[1])
