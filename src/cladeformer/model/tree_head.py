"""Shared-embedding hierarchical softmax over the tree.

Every node ``c`` has an embedding ``E_c`` and a bias ``b_c``; the logit of
``c`` among its siblings is

* Euclidean: ``s(x, c) = h(x)·E_c / sqrt(d) + b_c``
* Lorentz:   ``s(x, c) = -d_L(exp_0(W h(x)), exp_0(u_c)) / tau + b_c``

and ``P(c | parent(c), x)`` is the softmax over the children of the parent
(``BASAL(parent)`` included). Path probabilities are sums of log-conditionals.

Training never scores the whole tree: for a batch, only the children of the
parents that appear on the label paths are scored (typically a few thousand
nodes for 50-90k-node trees).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ..data.tree_builder import Tree


# ------------------------------------------------------------ Lorentz model
def lorentz_exp0(v: torch.Tensor, max_norm: float = 8.0) -> torch.Tensor:
    """Exponential map at the hyperboloid origin. ``v``: [..., d] spatial tangent vector -> [..., d+1]."""
    norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = norm.clamp_max(max_norm) / norm
    v = v * scale
    norm = norm.clamp_max(max_norm)
    return torch.cat([torch.cosh(norm), torch.sinh(norm) * v / norm], dim=-1)


def lorentz_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pairwise geodesic distances. ``x``: [B, d+1], ``y``: [N, d+1] -> [B, N]."""
    inner = x[:, :1] @ y[:, :1].T - x[:, 1:] @ y[:, 1:].T  # = -<x, y>_L
    return torch.acosh(inner.clamp_min(1.0 + 1e-6))


def lorentz_to_poincare(x: torch.Tensor) -> torch.Tensor:
    """Hyperboloid -> Poincaré ball (for visualisation)."""
    return x[..., 1:] / (1.0 + x[..., :1])


class TreeHead(nn.Module):
    def __init__(self, tree: Tree, d_model: int, geometry: str = "euclidean", init_std: float = 0.1):
        super().__init__()
        if geometry not in {"euclidean", "lorentz"}:
            raise ValueError(f"unknown geometry {geometry!r}")
        self.geometry = geometry
        self.d_model = d_model
        n = tree.n_nodes
        # per-level step: ~init_std for dot products, ~0.5/level norm on the hyperboloid
        std = init_std if geometry == "euclidean" else 0.5 / math.sqrt(d_model)
        self.node_emb = nn.Parameter(self._hierarchical_init(tree, d_model, std))
        self.node_bias = nn.Parameter(torch.zeros(n))
        if geometry == "lorentz":
            self.query = nn.Linear(d_model, d_model)
            self.log_tau = nn.Parameter(torch.zeros(()))
        self.register_buffer("child_ptr", torch.as_tensor(tree.child_ptr, dtype=torch.long), persistent=False)
        self.register_buffer("child_idx", torch.as_tensor(tree.child_idx, dtype=torch.long), persistent=False)
        self.register_buffer("child_rank", torch.as_tensor(tree.child_rank, dtype=torch.long), persistent=False)

    @staticmethod
    def _hierarchical_init(tree: Tree, d: int, std: float) -> torch.Tensor:
        """Children start near their parent: ``E_c = E_parent + N(0, std^2)`` (root at 0)."""
        g = torch.Generator().manual_seed(0)
        noise = torch.randn(tree.n_nodes, d, generator=g) * std
        emb = torch.zeros(tree.n_nodes, d)
        parent = torch.as_tensor(tree.parent, dtype=torch.long)
        # ids are topologically ordered (parent < child)
        order = torch.argsort(torch.as_tensor(tree.depth, dtype=torch.long), stable=True)
        for depth_level in torch.unique(torch.as_tensor(tree.depth)):
            idx = order[torch.as_tensor(tree.depth, dtype=torch.long)[order] == depth_level]
            idx = idx[idx > 0]
            emb[idx] = emb[parent[idx]] + noise[idx]
        return emb

    # ------------------------------------------------------------ scoring
    def encode_query(self, h: torch.Tensor) -> torch.Tensor:
        return lorentz_exp0(self.query(h)) if self.geometry == "lorentz" else h

    def node_points(self, nodes: torch.Tensor | None = None) -> torch.Tensor:
        e = self.node_emb if nodes is None else self.node_emb[nodes]
        return lorentz_exp0(e) if self.geometry == "lorentz" else e

    def scores(self, q: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
        """Logits ``s(x, c)`` for every query in ``q`` [B, ...] and node in ``nodes`` [N] -> [B, N]."""
        e = self.node_points(nodes)
        if self.geometry == "lorentz":
            s = -lorentz_distance(q, e) / self.log_tau.exp()
        else:
            s = q @ e.T / math.sqrt(self.d_model)
        return s + self.node_bias[nodes]

    def _children_matrix(self, parents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Padded children of each parent: ``(children [P, F], valid [P, F])``."""
        start = self.child_ptr[parents]
        fan = self.child_ptr[parents + 1] - start
        width = int(fan.max().item()) if len(parents) else 1
        ar = torch.arange(max(width, 1), device=parents.device)
        valid = ar.unsqueeze(0) < fan.unsqueeze(1)
        pos = (start.unsqueeze(1) + ar).clamp_max(len(self.child_idx) - 1)
        children = torch.where(valid, self.child_idx[pos], torch.zeros_like(pos))
        return children, valid

    def child_log_probs(
        self, q: torch.Tensor, parents: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """For each query ``b`` and parent ``parents[b, k]``: log P(child | parent, x) over its children.

        Returns ``(log_probs [B, K, F], children [B, K, F], valid [B, K, F])``.
        """
        b, k = parents.shape
        uniq, inv = torch.unique(parents, return_inverse=True)
        children, valid = self._children_matrix(uniq)  # [P, F]
        nodes, pos = torch.unique(children[valid], return_inverse=True)
        child_pos = torch.zeros_like(children)
        child_pos[valid] = pos
        s = self.scores(q, nodes)  # [B, U]
        f = children.shape[1]
        gather_pos = child_pos[inv]  # [B, K, F]
        logits = s.gather(1, gather_pos.view(b, k * f)).view(b, k, f)
        v = valid[inv]
        logits = logits.masked_fill(~v, float("-inf"))
        return torch.log_softmax(logits, dim=-1), children[inv], v

    def path_log_probs(
        self, q: torch.Tensor, path_parent: torch.Tensor, path_child: torch.Tensor, path_mask: torch.Tensor
    ) -> torch.Tensor:
        """``log P(v_{k+1} | v_k, x)`` for every step of the label paths -> [B, L] (0 where masked)."""
        logp, _children, _valid = self.child_log_probs(q, path_parent)
        rank = self.child_rank[path_child].unsqueeze(-1)  # position of the target among its siblings
        step = logp.gather(-1, rank).squeeze(-1)
        return step.masked_fill(~path_mask, 0.0)


def path_loss_per_sample(step_logp: torch.Tensor, path_mask: torch.Tensor, alpha: float = 0.0) -> torch.Tensor:
    """Partial-depth path loss of each sample: mean over its known forks, weighted ``1 + alpha k/L``."""
    lengths = path_mask.sum(1).clamp_min(1)
    k = torch.arange(step_logp.shape[1], device=step_logp.device).unsqueeze(0)
    w = 1.0 + alpha * k / lengths.unsqueeze(1)
    return -(w * step_logp * path_mask).sum(1) / lengths


def path_loss(step_logp: torch.Tensor, path_mask: torch.Tensor, alpha: float = 0.0) -> torch.Tensor:
    """Partial-depth path loss, averaged over the batch."""
    return path_loss_per_sample(step_logp, path_mask, alpha).mean()


@torch.no_grad()
def min_node_distance(head: TreeHead, q: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
    """Distance from each query to the closest node embedding (out-of-distribution score).

    Geodesic distance on the hyperboloid, or Euclidean distance between ``h(x)``
    and the node embeddings in Euclidean mode.
    """
    best = torch.full((q.shape[0],), float("inf"), device=q.device)
    n = head.node_emb.shape[0]
    for start in range(0, n, chunk):
        nodes = torch.arange(start, min(n, start + chunk), device=q.device)
        e = head.node_points(nodes)
        d = lorentz_distance(q, e) if head.geometry == "lorentz" else torch.cdist(q, e)
        best = torch.minimum(best, d.min(1).values)
    return best
