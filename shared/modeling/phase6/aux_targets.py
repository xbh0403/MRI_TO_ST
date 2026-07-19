"""Load auxiliary targets aligned to the primary fold.

Both Phase 3 and Phase 4 data prep are deterministic in (target_name,
fold, seed, store_path); the valid masks come from `valid_masks` and are
identical across targets. We therefore obtain aux targets by calling the
SAME prepare function with the aux target_name and assert mask identity as
the alignment guard.

IMPORTANT (gene-axis alignment): the valid masks are gene-INDEPENDENT
(one support mask broadcast across all genes), so the mask-equality guard
alone does NOT prove the gene axis is aligned. If the primary run subsets
or reorders genes (e.g. via a --genes flag), the aux arrays — returned in
the store's native gene order — would silently pair the wrong genes in the
multi-task loss. We therefore additionally assert the aux fold's
`gene_names` equals the primary fold's `gene_names`. The Phase 6 runners do
not subset genes, so this holds by construction; the assert makes it
impossible to break silently if that ever changes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from modeling.phase3.phase3_data import prepare_hemisphere_transfer_fold
from modeling.phase4.phase4_data import prepare_hemisphere_transfer_patch_fold


def assert_aligned_masks(primary_mask: np.ndarray, aux_mask: np.ndarray, context: str) -> None:
    if not np.array_equal(primary_mask, aux_mask):
        raise RuntimeError(
            f"Aux target masks misaligned with primary ({context}). "
            f"Aux load must use the same fold/seed/store as primary."
        )


def assert_aligned_genes(primary_genes, aux_genes, context: str) -> None:
    if list(primary_genes) != list(aux_genes):
        raise RuntimeError(
            f"Aux target gene order misaligned with primary ({context}). "
            f"primary[:3]={list(primary_genes)[:3]} aux[:3]={list(aux_genes)[:3]}. "
            f"The aux head would train against the wrong genes."
        )


def load_aux_slice_targets(
    train_side: str, aux_target: str, store_path: Path | None, input_norm: str,
    primary_train_mask: np.ndarray, primary_val_mask: np.ndarray, primary_test_mask: np.ndarray,
    primary_gene_names: list[str] | None = None,
):
    """Return (aux_train_y, aux_val_y, aux_test_y) aligned to the primary fold."""
    aux = prepare_hemisphere_transfer_fold(
        train_side, target_name=aux_target, store_path=store_path, input_norm=input_norm,
    )
    assert_aligned_masks(primary_train_mask, aux.train_mask, "slice/train")
    assert_aligned_masks(primary_val_mask, aux.val_mask, "slice/val")
    assert_aligned_masks(primary_test_mask, aux.test_mask, "slice/test")
    if primary_gene_names is not None:
        assert_aligned_genes(primary_gene_names, aux.gene_names, "slice")
    return aux.train_y, aux.val_y, aux.test_y


def load_aux_patch_y_all(
    train_side: str, aux_target: str, store_path: Path | None,
    max_train_centers, max_val_centers, max_test_centers, seed: int,
    primary_test_coords: np.ndarray,
    primary_gene_names: list[str] | None = None,
) -> np.ndarray:
    """Return the aux full-brain (K, G, H, W) target volume, asserting the
    deterministic test coords match the primary fold's."""
    aux = prepare_hemisphere_transfer_patch_fold(
        train_side=train_side, target_name=aux_target,
        max_train_centers=max_train_centers, max_val_centers=max_val_centers,
        max_test_centers=max_test_centers, seed=int(seed), store_path=store_path,
    )
    if not np.array_equal(np.asarray(aux.test_coords), np.asarray(primary_test_coords)):
        raise RuntimeError(
            "Aux patch test coords misaligned with primary; check seed/store."
        )
    if primary_gene_names is not None:
        assert_aligned_genes(primary_gene_names, aux.gene_names, "patch")
    return aux.y_all
