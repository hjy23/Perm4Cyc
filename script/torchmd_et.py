"""Dependency-free PyTorch implementation of the TorchMD-ET representation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineCutoff(nn.Module):
    def __init__(self, lower: float, upper: float):
        super().__init__()
        if lower < 0 or upper <= lower:
            raise ValueError("cutoff bounds must satisfy 0 <= lower < upper")
        self.lower = float(lower)
        self.upper = float(upper)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        if self.lower == 0:
            values = 0.5 * (
                torch.cos(math.pi * distances / self.upper) + 1.0
            )
            return values * distances.lt(self.upper)
        scaled = 2.0 * (distances - self.lower) / (
            self.upper - self.lower
        ) + 1.0
        values = 0.5 * (torch.cos(math.pi * scaled) + 1.0)
        return values * distances.gt(self.lower) * distances.lt(self.upper)


class ExpNormalRBF(nn.Module):
    """Trainable exponential-normal radial basis used by TorchMD-ET."""

    def __init__(self, lower: float, upper: float, num_rbf: int):
        super().__init__()
        if num_rbf <= 0:
            raise ValueError("num_rbf must be greater than zero")
        self.lower = float(lower)
        self.upper = float(upper)
        self.num_rbf = int(num_rbf)
        self.alpha = 5.0 / (self.upper - self.lower)
        self.cutoff = CosineCutoff(0.0, self.upper)

        start = math.exp(-self.upper + self.lower)
        means = torch.linspace(start, 1.0, self.num_rbf)
        beta = (2.0 / self.num_rbf * (1.0 - start)) ** -2
        self.means = nn.Parameter(means)
        self.betas = nn.Parameter(torch.full((self.num_rbf,), beta))

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        expanded = distances.unsqueeze(-1)
        transformed = torch.exp(
            self.alpha * (-expanded + self.lower)
        )
        return self.cutoff(expanded) * torch.exp(
            -self.betas * (transformed - self.means).pow(2)
        )


def radius_graph(
    positions: torch.Tensor,
    batch: torch.Tensor,
    cutoff_lower: float,
    cutoff_upper: float,
    max_num_neighbors: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a directed radius graph with a per-target neighbor cap."""
    if positions.ndim != 2 or positions.size(-1) != 3:
        raise ValueError("positions must have shape [atoms, 3]")
    if batch.ndim != 1 or batch.numel() != positions.size(0):
        raise ValueError("batch must have one graph index per atom")
    if max_num_neighbors <= 0:
        raise ValueError("max_num_neighbors must be greater than zero")

    source_parts = []
    target_parts = []
    for graph_id in torch.unique(batch, sorted=True).unbind():
        atom_indices = batch.eq(graph_id).nonzero(as_tuple=False).flatten()
        atom_count = atom_indices.numel()
        if atom_count == 0:
            continue
        graph_positions = positions.index_select(0, atom_indices)
        # [target, source, xyz]
        pair_vectors = (
            graph_positions.unsqueeze(0) - graph_positions.unsqueeze(1)
        )
        pair_distances = torch.linalg.vector_norm(pair_vectors, dim=-1)
        in_range = pair_distances.ge(cutoff_lower) & pair_distances.lt(
            cutoff_upper
        )
        candidate_distances = pair_distances.masked_fill(
            ~in_range, float("inf")
        )
        neighbor_count = min(max_num_neighbors, atom_count)
        selected_distances, selected_sources = torch.topk(
            candidate_distances,
            k=neighbor_count,
            dim=1,
            largest=False,
            sorted=False,
        )
        selected_targets = (
            torch.arange(atom_count, device=positions.device)
            .unsqueeze(1)
            .expand_as(selected_sources)
        )
        selected_mask = torch.isfinite(selected_distances)
        source_parts.append(
            atom_indices.index_select(0, selected_sources[selected_mask])
        )
        target_parts.append(
            atom_indices.index_select(0, selected_targets[selected_mask])
        )

    if not source_parts:
        edge_index = torch.empty(
            (2, 0), dtype=torch.long, device=positions.device
        )
        return edge_index, positions.new_empty((0,)), positions.new_empty((0, 3))

    edge_source = torch.cat(source_parts)
    edge_target = torch.cat(target_parts)
    edge_vectors = positions.index_select(0, edge_source) - positions.index_select(
        0, edge_target
    )
    edge_distances = torch.linalg.vector_norm(edge_vectors, dim=-1)
    edge_index = torch.stack((edge_source, edge_target), dim=0)
    return edge_index, edge_distances, edge_vectors


def _reset_linear(module: nn.Linear) -> None:
    nn.init.xavier_uniform_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


class NeighborEmbedding(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_rbf: int,
        cutoff_lower: float,
        cutoff_upper: float,
        max_z: int,
    ):
        super().__init__()
        self.atom_embedding = nn.Embedding(max_z, hidden_size)
        self.distance_projection = nn.Linear(num_rbf, hidden_size)
        self.combine = nn.Linear(hidden_size * 2, hidden_size)
        self.cutoff = CosineCutoff(cutoff_lower, cutoff_upper)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.atom_embedding.reset_parameters()
        _reset_linear(self.distance_projection)
        _reset_linear(self.combine)

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        node_states: torch.Tensor,
        edge_index: torch.Tensor,
        edge_distances: torch.Tensor,
        edge_rbf: torch.Tensor,
    ) -> torch.Tensor:
        edge_source, edge_target = edge_index
        non_self = edge_source.ne(edge_target)
        edge_source = edge_source[non_self]
        edge_target = edge_target[non_self]
        edge_distances = edge_distances[non_self]
        edge_rbf = edge_rbf[non_self]

        neighbor_sum = torch.zeros_like(node_states)
        if edge_source.numel() > 0:
            filters = self.distance_projection(edge_rbf)
            filters = filters * self.cutoff(edge_distances).unsqueeze(-1)
            neighbor_types = self.atom_embedding(
                atomic_numbers.index_select(0, edge_source)
            )
            messages = filters * neighbor_types
            neighbor_sum.index_add_(0, edge_target, messages)
        return self.combine(torch.cat((node_states, neighbor_sum), dim=-1))


class EquivariantAttentionLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_rbf: int,
        num_heads: int,
        cutoff_lower: float,
        cutoff_upper: float,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.query_projection = nn.Linear(hidden_size, hidden_size)
        self.key_projection = nn.Linear(hidden_size, hidden_size)
        self.value_projection = nn.Linear(hidden_size, hidden_size * 3)
        self.output_projection = nn.Linear(hidden_size, hidden_size * 3)
        self.vector_projection = nn.Linear(
            hidden_size, hidden_size * 3, bias=False
        )
        self.distance_key_projection = nn.Linear(num_rbf, hidden_size)
        self.distance_value_projection = nn.Linear(num_rbf, hidden_size * 3)
        self.cutoff = CosineCutoff(cutoff_lower, cutoff_upper)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.layer_norm.reset_parameters()
        for module in (
            self.query_projection,
            self.key_projection,
            self.value_projection,
            self.output_projection,
            self.vector_projection,
            self.distance_key_projection,
            self.distance_value_projection,
        ):
            _reset_linear(module)

    def forward(
        self,
        node_states: torch.Tensor,
        vector_states: torch.Tensor,
        edge_index: torch.Tensor,
        edge_distances: torch.Tensor,
        edge_rbf: torch.Tensor,
        edge_directions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        atom_count = node_states.size(0)
        normalized = self.layer_norm(node_states)
        queries = self.query_projection(normalized).reshape(
            atom_count, self.num_heads, self.head_size
        )
        keys = self.key_projection(normalized).reshape(
            atom_count, self.num_heads, self.head_size
        )
        values = self.value_projection(normalized).reshape(
            atom_count, self.num_heads, self.head_size * 3
        )

        vector_1, vector_2, vector_3 = torch.chunk(
            self.vector_projection(vector_states), 3, dim=-1
        )
        vector_dot = (vector_1 * vector_2).sum(dim=1)
        headed_vectors = vector_states.reshape(
            atom_count, 3, self.num_heads, self.head_size
        )

        edge_source, edge_target = edge_index
        accumulation_dtype = (
            torch.float32
            if node_states.dtype in {torch.float16, torch.bfloat16}
            else node_states.dtype
        )
        scalar_messages = torch.zeros(
            (atom_count, self.num_heads, self.head_size),
            dtype=accumulation_dtype,
            device=node_states.device,
        )
        vector_messages = torch.zeros(
            (atom_count, 3, self.num_heads, self.head_size),
            dtype=accumulation_dtype,
            device=node_states.device,
        )
        if edge_source.numel() > 0:
            distance_keys = F.silu(
                self.distance_key_projection(edge_rbf)
            ).reshape(-1, self.num_heads, self.head_size)
            distance_values = F.silu(
                self.distance_value_projection(edge_rbf)
            ).reshape(-1, self.num_heads, self.head_size * 3)

            attention = (
                queries.index_select(0, edge_target)
                * keys.index_select(0, edge_source)
                * distance_keys
            ).sum(dim=-1)
            attention = F.silu(attention) * self.cutoff(
                edge_distances
            ).unsqueeze(-1)

            edge_values = values.index_select(0, edge_source) * distance_values
            value_scalar, value_vector_1, value_vector_2 = torch.chunk(
                edge_values, 3, dim=-1
            )
            edge_scalar_messages = value_scalar * attention.unsqueeze(-1)
            edge_vector_messages = (
                headed_vectors.index_select(0, edge_source)
                * value_vector_1.unsqueeze(1)
                + edge_directions[:, :, None, None]
                * value_vector_2[:, None, :, :]
            )
            scalar_messages.index_add_(
                0,
                edge_target,
                edge_scalar_messages.to(accumulation_dtype),
            )
            vector_messages.index_add_(
                0,
                edge_target,
                edge_vector_messages.to(accumulation_dtype),
            )

        scalar_messages = scalar_messages.reshape(
            atom_count, self.hidden_size
        ).to(node_states.dtype)
        vector_messages = vector_messages.reshape(
            atom_count, 3, self.hidden_size
        ).to(node_states.dtype)
        output_1, output_2, output_3 = torch.chunk(
            self.output_projection(scalar_messages), 3, dim=-1
        )
        delta_scalar = vector_dot * output_2 + output_3
        delta_vector = vector_3 * output_1.unsqueeze(1) + vector_messages
        return delta_scalar, delta_vector


class TorchMDETRepresentation(nn.Module):
    """TorchMD-ET scalar/vector representation implemented with PyTorch only."""

    def __init__(
        self,
        hidden_channels: int = 128,
        num_layers: int = 6,
        num_rbf: int = 50,
        num_heads: int = 8,
        cutoff_lower: float = 0.0,
        cutoff_upper: float = 5.0,
        max_z: int = 120,
        max_num_neighbors: int = 32,
    ):
        super().__init__()
        if hidden_channels <= 0 or num_layers <= 0:
            raise ValueError("hidden_channels and num_layers must be positive")
        if hidden_channels % num_heads != 0:
            raise ValueError("hidden_channels must be divisible by num_heads")
        self.cutoff_lower = float(cutoff_lower)
        self.cutoff_upper = float(cutoff_upper)
        self.max_num_neighbors = int(max_num_neighbors)
        self.atom_embedding = nn.Embedding(max_z, hidden_channels)
        self.input_feature_projection = nn.Linear(
            hidden_channels, hidden_channels
        )
        self.input_feature_norm = nn.LayerNorm(hidden_channels)
        _reset_linear(self.input_feature_projection)
        self.distance_expansion = ExpNormalRBF(
            cutoff_lower, cutoff_upper, num_rbf
        )
        self.neighbor_embedding = NeighborEmbedding(
            hidden_channels,
            num_rbf,
            cutoff_lower,
            cutoff_upper,
            max_z,
        )
        self.attention_layers = nn.ModuleList(
            EquivariantAttentionLayer(
                hidden_channels,
                num_rbf,
                num_heads,
                cutoff_lower,
                cutoff_upper,
            )
            for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(hidden_channels)

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        batch: torch.Tensor,
        initial_node_states: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        edge_index, edge_distances, edge_vectors = radius_graph(
            positions,
            batch,
            self.cutoff_lower,
            self.cutoff_upper,
            self.max_num_neighbors,
        )
        denominator = edge_distances.clamp_min(
            torch.finfo(edge_distances.dtype).eps
        ).unsqueeze(-1)
        edge_directions = edge_vectors / denominator
        edge_directions = torch.where(
            edge_distances.unsqueeze(-1).gt(0),
            edge_directions,
            torch.zeros_like(edge_directions),
        )
        edge_rbf = self.distance_expansion(edge_distances)

        node_states = self.atom_embedding(atomic_numbers)
        if initial_node_states is not None:
            if initial_node_states.shape != node_states.shape:
                raise ValueError(
                    "initial_node_states must have shape "
                    f"{tuple(node_states.shape)}, got "
                    f"{tuple(initial_node_states.shape)}"
                )
            node_states = self.input_feature_norm(
                node_states
                + self.input_feature_projection(initial_node_states)
            )
        node_states = self.neighbor_embedding(
            atomic_numbers,
            node_states,
            edge_index,
            edge_distances,
            edge_rbf,
        )
        vector_states = node_states.new_zeros(
            (node_states.size(0), 3, node_states.size(1))
        )
        for layer in self.attention_layers:
            delta_scalar, delta_vector = layer(
                node_states,
                vector_states,
                edge_index,
                edge_distances,
                edge_rbf,
                edge_directions,
            )
            node_states = node_states + delta_scalar
            vector_states = vector_states + delta_vector
        node_states = self.output_norm(node_states)
        return node_states, vector_states, atomic_numbers, positions, batch
