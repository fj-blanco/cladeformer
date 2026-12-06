"""Top-down beam search over the tree.

The encoder runs once per haplotype; the search then descends level by level,
scoring only the children of the nodes in the beam. Because every level is a
softmax over siblings, the probabilities of the kept nodes are coherent:
``P(parent) = sum P(children)`` (``BASAL`` included).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..model.tree_head import TreeHead


@dataclass
class BeamResult:
    """Visited nodes and their path probabilities for one haplotype."""

    probs: dict[int, float]  # node id -> P(v | x)

    def deepest(self, threshold: float, depth) -> tuple[int, float]:
        """Deepest node with ``P >= threshold`` (ties: highest probability)."""
        best, key = 0, (-1, -1.0)
        for v, p in self.probs.items():
            if p >= threshold and (int(depth[v]), p) > key:
                best, key = v, (int(depth[v]), p)
        return best, self.probs.get(best, 1.0)

    def ranked_at_depth(self, d: int, depth) -> list[tuple[int, float]]:
        return sorted(((v, p) for v, p in self.probs.items() if depth[v] == d), key=lambda x: -x[1])


@torch.no_grad()
def beam_search(head: TreeHead, q: torch.Tensor, beam_width: int = 16, min_prob: float = 1e-3) -> list[BeamResult]:
    """Run the search for a batch of queries ``q`` (output of ``TreeHead.encode_query``)."""
    b = q.shape[0]
    device = q.device
    fan = head.child_ptr[1:] - head.child_ptr[:-1]
    nodes = torch.zeros((b, 1), dtype=torch.long, device=device)
    logp = torch.zeros((b, 1), device=device)
    alive = torch.ones((b, 1), dtype=torch.bool, device=device)
    results = [{0: 1.0} for _ in range(b)]
    floor = math.log(min_prob) if min_prob > 0 else float("-inf")
    while True:
        expandable = alive & (fan[nodes.clamp_min(0)] > 0)
        if not expandable.any():
            break
        parents = torch.where(expandable, nodes, torch.zeros_like(nodes))
        lp, children, valid = head.child_log_probs(q, parents)
        valid = valid & expandable.unsqueeze(-1)
        cand = (logp.unsqueeze(-1) + lp).masked_fill(~valid, float("-inf"))
        cand = torch.nan_to_num(cand, nan=float("-inf"), neginf=float("-inf"))
        flat = cand.view(b, -1)
        k = min(beam_width, flat.shape[1])
        top, idx = flat.topk(k, dim=1)
        keep = (top >= floor) & torch.isfinite(top)
        new_nodes = children.reshape(b, -1).gather(1, idx)
        # one host transfer per level (indexing CUDA tensors element by element syncs every time)
        for r, v, p in zip(keep.nonzero(as_tuple=True)[0].tolist(), new_nodes[keep].tolist(), top[keep].exp().tolist()):
            results[r][v] = p
        nodes = torch.where(keep, new_nodes, torch.full_like(new_nodes, -1))
        logp = torch.where(keep, top, torch.zeros_like(top))
        alive = keep
    return [BeamResult(r) for r in results]
