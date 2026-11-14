"""Periodic neighbor graphs and graph batching."""

import numpy as np
import torch
from nequip.data import AtomicDataDict as K

from .neighbors import NeighborCache
from .records import collate_records


def prepare_batch(records, config, device="cpu", *, neighbor_cache=None):
    """ASE periodic graph; NequIP computes displacements in torch for gradients.

    Both directed edges and nonzero periodic self images are kept. Zero-shift
    self edges are excluded. Atom ordering is unchanged.
    """
    records = list(records)
    raw = collate_records(records)
    neighbor_cache = neighbor_cache if neighbor_cache is not None else NeighborCache()
    species = {z: i for i, z in enumerate(config.species)}
    try:
        atom_types = [species[int(z)] for z in raw["atomic_numbers"]]
    except KeyError as err:
        raise ValueError("Unsupported atomic number: %s" % err.args[0]) from err
    edges, shifts = [], []
    for b, row in enumerate(records):
        i, j, s = neighbor_cache.get(row, config.cutoff)
        if len(i):
            positions = np.asarray(row["positions"])
            d = positions[j] - positions[i] + s @ np.asarray(row["cell"])
            if np.any(np.linalg.norm(d, axis=1) < 1e-8):
                raise ValueError("Coincident atoms or periodic images")
        edges.append(np.array([i, j]) + raw["atom_ptr"][b])
        shifts.append(s)
    dtype = getattr(torch, config.dtype)

    def tensor(x, kind=dtype):
        return torch.as_tensor(x, dtype=kind, device=device)

    graph = {
        K.POSITIONS_KEY: tensor(raw["positions"]),
        K.ATOM_TYPE_KEY: tensor(atom_types, torch.long).reshape(-1, 1),
        K.EDGE_INDEX_KEY: tensor(np.concatenate(edges, axis=1), torch.long),
        K.EDGE_CELL_SHIFT_KEY: tensor(np.concatenate(shifts, axis=0)),
        K.CELL_KEY: tensor(raw["cell"]),
        K.BATCH_KEY: tensor(raw["atom_batch"], torch.long),
        K.NUM_NODES_KEY: tensor(np.diff(raw["atom_ptr"]), torch.long),
    }
    labels = {
        k: tensor(
            raw[k],
            torch.bool
            if k.endswith("mask")
            else torch.long
            if k in ("fidelity", "atom_batch", "atom_ptr")
            else dtype,
        )
        for k in (
            "energy",
            "forces",
            "energy_mask",
            "force_mask",
            "fidelity",
            "atom_batch",
            "atom_ptr",
        )
    }
    return {"graph": graph, "labels": labels, "structure_ids": raw["structure_ids"]}


def combine_batches(batches):
    """Concatenate prepared graphs on one device without rebuilding neighbors."""
    if not batches:
        raise ValueError("No batches")
    graphs, labels, ids = [], [], []
    n_atoms, n_graphs = 0, 0
    for batch in batches:
        g, y = dict(batch["graph"]), dict(batch["labels"])
        g[K.EDGE_INDEX_KEY] = g[K.EDGE_INDEX_KEY] + n_atoms
        g[K.BATCH_KEY] = g[K.BATCH_KEY] + n_graphs
        y["atom_batch"] = y["atom_batch"] + n_graphs
        y["atom_ptr"] = y["atom_ptr"][:-1] + n_atoms
        graphs.append(g)
        labels.append(y)
        ids.extend(batch["structure_ids"])
        n_atoms += len(g[K.POSITIONS_KEY])
        n_graphs += len(batch["structure_ids"])
    graph = {
        k: torch.cat([g[k] for g in graphs], dim=1 if k == K.EDGE_INDEX_KEY else 0)
        for k in graphs[0]
    }
    target = {k: torch.cat([y[k] for y in labels], dim=0) for k in labels[0]}
    target["atom_ptr"] = torch.cat((target["atom_ptr"], target["atom_ptr"].new_tensor([n_atoms])))
    return {"graph": graph, "labels": target, "structure_ids": ids}
