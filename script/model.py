# model.py
import copy
import json
import logging
import math
import sys
from itertools import combinations
from io import open
import numpy as np
from transformers import AutoModel

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from pytorch_metric_learning import miners, distances, losses, reducers
except ModuleNotFoundError:
    # The default supervised contrastive loss and all inference paths are
    # implemented locally. Only the optional metric_cont/metric_trip variants
    # require pytorch-metric-learning.
    miners = distances = losses = reducers = None

from script.local_transformers import (
    has_local_auto_class,
    is_local_pretrained_directory,
    load_local_model,
)
from script.torchmd_et import TorchMDETRepresentation

# full_atom_feature_dims = [x + 10 for x in get_atom_feature_dims()]  # 0 for padding idx
full_atom_feature_dims = [129, 19, 22, 22, 20, 16, 16, 12, 12]
# full_bond_feature_dims = [x + 10 for x in get_bond_feature_dims()]  # 0 for padding idx
full_bond_feature_dims = [15, 16, 12]

gelu = nn.GELU()

CONTRASTIVE_MODALITIES = ("sequence", "graph2d", "graph3d", "helm")
REGRESSION_INTRA_MODES = frozenset({"continuous", "threshold", "hybrid"})
CONTRASTIVE_METRIC_COMPONENTS = tuple(
    f"{name}_metric_loss" for name in CONTRASTIVE_MODALITIES
)
CONTRASTIVE_MATCH_COMPONENTS = tuple(
    f"{left}_{right}_match_loss"
    for left, right in combinations(CONTRASTIVE_MODALITIES, 2)
)
CONTRASTIVE_COMPONENT_NAMES = (
    "within_modal_loss",
    "within_modal_continuous_loss",
    "within_modal_threshold_loss",
    "cross_modal_loss",
    *CONTRASTIVE_METRIC_COMPONENTS,
    *CONTRASTIVE_MATCH_COMPONENTS,
    "active_metric_modalities",
    "active_cross_modal_pairs",
)


def is_contrastive_learning_active(
    *,
    enabled,
    intra_enabled,
    cross_enabled,
    loss_weight,
    task_type,
    modality_count,
    intra_weight,
    cross_weight,
):
    """Return whether the configured run has a usable CL objective."""
    if not enabled or loss_weight <= 0 or modality_count <= 0:
        return False
    has_within_modal_objective = (
        intra_enabled
        and task_type in {"classification", "regression"}
        and intra_weight > 0
    )
    has_cross_modal_objective = (
        cross_enabled and modality_count >= 2 and cross_weight > 0
    )
    return has_within_modal_objective or has_cross_modal_objective


class AtomEncoder(torch.nn.Module):

    def __init__(self, emb_dim):
        super(AtomEncoder, self).__init__()

        self.atom_embedding_list = torch.nn.ModuleList()

        for i, dim in enumerate(full_atom_feature_dims):
            emb = torch.nn.Embedding(dim, emb_dim, padding_idx=0)
            torch.nn.init.xavier_uniform_(emb.weight)
            with torch.no_grad():
                emb.weight[emb.padding_idx].zero_()
            self.atom_embedding_list.append(emb)

    def forward(self, x):
        # x: [bs, nodes, n_feature]
        x_embedding = 0
        for i in range(x.shape[-1]):
            x_embedding += self.atom_embedding_list[i](x[:, :, i])

        return x_embedding


class BondEncoder(torch.nn.Module):

    def __init__(self, emb_dim):
        super(BondEncoder, self).__init__()

        self.bond_embedding_list = torch.nn.ModuleList()

        for i, dim in enumerate(full_bond_feature_dims):
            emb = torch.nn.Embedding(dim, emb_dim, padding_idx=0)
            torch.nn.init.xavier_uniform_(emb.weight)
            with torch.no_grad():
                emb.weight[emb.padding_idx].zero_()
            self.bond_embedding_list.append(emb)

    def forward(self, edge_attr):
        bond_embedding = 0
        for i in range(edge_attr.shape[-1]):
            bond_embedding += self.bond_embedding_list[i](edge_attr[..., i])

        return bond_embedding


class GraphormerConfig(object):

    def __init__(self,
                 config_json_file=-1,
                 max_degree=25,
                 multi_hop_max_dist=3,
                 max_spd=128,
                 num_kernel=128,
                 edge_types=150,
                 pos_encoding_scale=0.1,
                 hidden_size=512,
                 num_hidden_layers=4,
                 num_attention_heads=8,
                 intermediate_size=768,
                 hidden_dropout_prob=0.1,
                 embedding_dropout_prob=0.1,
                 attention_probs_dropout_prob=0.1,
                 nodes_attention_dropout_prob=0.0,
                 initializer_range=0.02,
                 layer_norm_eps=1e-5,
                 post_ln=True
                 ):

        if isinstance(config_json_file, str) or (sys.version_info[0] == 2
                                                 and isinstance(config_json_file, unicode)):
            with open(config_json_file, "r", encoding='utf-8') as reader:
                json_config = json.loads(reader.read())
            for key, value in json_config.items():
                self.__dict__[key] = value
        elif isinstance(config_json_file, int):
            self.max_degree = max_degree
            self.multi_hop_max_dist = multi_hop_max_dist
            self.max_spd = max_spd
            self.num_kernel = num_kernel
            self.edge_types = edge_types
            self.pos_encoding_scale = pos_encoding_scale  # scale for positional encoding
            self.hidden_size = hidden_size
            self.num_hidden_layers = num_hidden_layers
            self.num_attention_heads = num_attention_heads
            self.intermediate_size = intermediate_size
            self.hidden_dropout_prob = hidden_dropout_prob
            self.embedding_dropout_prob = embedding_dropout_prob
            self.attention_probs_dropout_prob = attention_probs_dropout_prob
            self.nodes_attention_dropout_prob = nodes_attention_dropout_prob
            self.initializer_range = initializer_range
            self.layer_norm_eps = layer_norm_eps
            # compute atom embedding scale, including degree embeddings
            self.atom_embedding_scale = math.sqrt(1 / (self.initializer_range * (len(full_atom_feature_dims) + 1)))
            # compute bond scale
            self.bond_embedding_scale = math.sqrt(1 / (self.initializer_range * len(full_bond_feature_dims)))
            # compute spd scale
            self.spd_scale = math.sqrt(1 / self.initializer_range)
            self.post_ln = post_ln
        else:
            raise ValueError("First argument must be either a vocabulary size (int)"
                             "or the path to a pretrained model config file (str)")

    @classmethod
    def from_dict(cls, json_object):
        """Constructs a `BertConfig` from a Python dictionary of parameters."""
        config = GraphormerConfig(config_json_file=-1)
        for key, value in json_object.items():
            config.__dict__[key] = value
        return config

    @classmethod
    def from_json_file(cls, json_file):
        """Constructs a `BertConfig` from a json file of parameters."""
        with open(json_file, "r", encoding='utf-8') as reader:
            text = reader.read()
        return cls.from_dict(json.loads(text))

    def __repr__(self):
        return str(self.to_json_string())

    def to_dict(self):
        """Serializes this instance to a Python dictionary."""
        output = copy.deepcopy(self.__dict__)
        return output

    def to_json_string(self):
        """Serializes this instance to a JSON string."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    def to_json_file(self, json_file_path):
        """ Save this instance to a json file."""
        with open(json_file_path, "w", encoding='utf-8') as writer:
            writer.write(self.to_json_string())


class GraphormerLayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5):
        """Construct a layernorm module in the TF style (epsilon inside the square root).
        """
        super(GraphormerLayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size), requires_grad=True)
        self.bias = nn.Parameter(torch.zeros(hidden_size), requires_grad=True)
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        # s = x.var(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class GraphormerEmbeddings(nn.Module):

    def __init__(self, config):
        super(GraphormerEmbeddings, self).__init__()
        self.post_ln = config.post_ln
        self.atom_embedding_scale = config.atom_embedding_scale
        self.pos_encoding_scale = config.pos_encoding_scale
        self.atom_embeddings = AtomEncoder(emb_dim=config.hidden_size)
        self.degree_encoder = nn.Embedding(config.max_degree, config.hidden_size, padding_idx=0)
        self.graph_token = nn.Embedding(1, config.hidden_size)  # graph level special token
        if self.post_ln:
            self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
            self.dropout = nn.Dropout(config.embedding_dropout_prob)

    def forward(self, batched_data, pos_encoding=None):
        x, degree = batched_data['x'], batched_data['in_degree']
        batch_size, _, _ = x.shape

        # [batch_size, nodes, hid]
        atom_embeddings = self.atom_embeddings(x)
        embeddings = atom_embeddings

        degree_embeddings = self.degree_encoder(degree)
        embeddings = embeddings + degree_embeddings

        graph_token_embedding = self.graph_token.weight.unsqueeze(0).repeat(batch_size, 1, 1)
        embeddings = torch.cat([graph_token_embedding, embeddings], dim=1)

        embeddings = embeddings * self.atom_embedding_scale

        if pos_encoding is not None:
            pos_encoding = torch.clamp(pos_encoding, min=-1, max=1)
            embeddings = embeddings + pos_encoding * self.pos_encoding_scale

        if not self.post_ln:
            return embeddings
        else:
            embeddings = self.LayerNorm(embeddings)
            return self.dropout(embeddings)


class Graphormer2DAttentionBias(nn.Module):

    def __init__(self, config):
        super(Graphormer2DAttentionBias, self).__init__()
        self.bond_embedding_scale = config.bond_embedding_scale
        self.spd_scale = config.spd_scale
        self.num_heads = config.num_attention_heads
        self.multi_hop_max_dist = config.multi_hop_max_dist
        self.num_layers = config.num_hidden_layers

        self.spatial_pos_encoder = nn.Embedding(config.max_spd, config.num_hidden_layers * config.num_attention_heads,
                                                padding_idx=0)
        self.graph_token_virtual_dist = nn.Parameter(
            torch.randn(1, config.num_attention_heads * config.num_hidden_layers).normal_(mean=0.0,
                                                                                          std=config.initializer_range),
            requires_grad=True)
        self.edge_encoder = BondEncoder(emb_dim=config.num_hidden_layers * config.num_attention_heads)
        self.edge_dis_encoder = nn.Parameter(
            torch.randn(self.multi_hop_max_dist, self.num_layers * self.num_heads,
                        self.num_layers * self.num_heads).normal_(mean=0.0, std=config.initializer_range),
            requires_grad=True)

    def forward(self, batched_data):
        attn_bias, spatial_pos, x, edge_input = (
            batched_data["attn_bias"],
            batched_data["spatial_pos"],
            batched_data["x"],
            batched_data["edge_input"]
        )

        batch_size, nodes, hid = x.shape

        graph_attn_bias = attn_bias.clone()
        # [bs, nodes+1, nodes+1] -> [bs, layers, heads, nodes+1, nodes+1]
        graph_attn_bias = graph_attn_bias.unsqueeze(1).unsqueeze(2).repeat(1, self.num_layers, self.num_heads, 1, 1)

        # spatial pos
        # [bs, nodes, nodes, layers*n_head] -> [bs, layers, heads, nodes, nodes]
        spatial_pos_bias = self.spatial_pos_encoder(spatial_pos).permute(0, 3, 1, 2).reshape(batch_size,
                                                                                             self.num_layers,
                                                                                             self.num_heads, nodes,
                                                                                             nodes)
        # spatial_pos_bias = spatial_pos_bias * self.spd_scale
        graph_attn_bias[:, :, :, 1:, 1:] = graph_attn_bias[:, :, :, 1:, 1:] + spatial_pos_bias

        # graph spatial pos here
        graph_token = self.graph_token_virtual_dist.view(1, self.num_layers, self.num_heads, 1)
        graph_attn_bias[:, :, :, 1:, 0] = graph_attn_bias[:, :, :, 1:, 0] + graph_token
        graph_attn_bias[:, :, :, 0, :] = graph_attn_bias[:, :, :, 0, :] + graph_token

        # edge feature
        spatial_pos_ = spatial_pos.clone()
        spatial_pos_[spatial_pos_ == 0] = 1  # set pad to 1
        spatial_pos_ = torch.where(spatial_pos_ > 1, spatial_pos_ - 1, spatial_pos_)  # set 1 to 1, x > 1 to x - 1
        spatial_pos_ = spatial_pos_.clamp(0, self.multi_hop_max_dist)

        edge_input = edge_input[:, :, :, :self.multi_hop_max_dist, :]
        # [bs, nodes, nodes, max_dist, layers*n_head]
        edge_input = self.edge_encoder(edge_input)
        # edge_input = edge_input * self.bond_embedding_scale

        max_dist = edge_input.size(-2)
        # [max_dist, bs*nodes*nodes, layers*n_head]
        edge_input_flat = edge_input.permute(3, 0, 1, 2, 4).reshape(max_dist, -1, self.num_layers * self.num_heads)
        # bmm [max_dist, bs*nodes*nodes, layers*n_head] and [max_dist, layers*n_head, layers*n_head] -> [max_dist, bs*nodes*nodes, layers*n_head]
        edge_input_flat = torch.einsum('bij,bjh->bih', edge_input_flat, self.edge_dis_encoder)

        # to [bs, nodes, nodes, max_dist, layers*n_head]
        edge_input = edge_input_flat.reshape(max_dist, batch_size, nodes, nodes,
                                             self.num_layers * self.num_heads).permute(1, 2, 3, 0, 4)
        # [bs, nodes, nodes, layers*n_head] -> [bs, layers*n_head, nodes, nodes]
        edge_input = (edge_input.sum(-2) / (spatial_pos_.float().unsqueeze(-1))).permute(0, 3, 1, 2)
        #
        edge_input = edge_input.reshape(batch_size, self.num_layers, self.num_heads, nodes, nodes)

        graph_attn_bias[:, :, :, 1:, 1:] = graph_attn_bias[:, :, :, 1:, 1:] + edge_input

        # [bs, layers, nodes+1, nodes+1]
        return graph_attn_bias


class GraphormerGaussianLayer(nn.Module):
    def __init__(self, config):
        super(GraphormerGaussianLayer, self).__init__()
        self.num_kernel = config.num_kernel

        self.mul = nn.Embedding(config.edge_types, 1, padding_idx=0)  # edge_types = 200
        self.bias = nn.Embedding(config.edge_types, 1, padding_idx=0)
        self.means = nn.Embedding(1, config.num_kernel)
        self.stds = nn.Embedding(1, config.num_kernel)

    def forward(self, dist, edge_types):
        '''
            dist: [bs, nodes+1, nodes+1]
            edge_types: [bs, nodes+1, nodes+1, 2]
        '''

        mul = self.mul(edge_types).sum(dim=-2)
        # [bs, nodes+1, nodes+1, 2, 1] -> [bs, nodes+1, nodes+1, 1]
        bias = self.bias(edge_types).sum(dim=-2)
        # [bs, nodes+1, nodes+1, 1] * [bs, nodes+1, nodes+1, 1]
        dist = mul * dist.unsqueeze(-1) + bias
        # [bs, nodes+1, nodes+1, K]
        dist = dist.expand(-1, -1, -1, self.num_kernel)
        mean = self.means.weight.float().view(-1)
        std = self.stds.weight.float().view(-1).abs() + 1e-2
        # [bs, nodes+1, nodes+1, K]
        return self.gaussian(dist.float(), mean, std).type_as(self.means.weight)

    def gaussian(self, x, mean, std):
        pi = 3.141593
        a = (2 * pi) ** 0.5
        return torch.exp(-0.5 * (((x - mean) / std) ** 2)) / (a * std)


class Graphormer3DAttentionBias(nn.Module):
    def __init__(self, config):
        super(Graphormer3DAttentionBias, self).__init__()
        self.num_heads = config.num_attention_heads
        self.num_layers = config.num_hidden_layers + 1  # for equivariant attention head
        self.gbf = GraphormerGaussianLayer(config)
        self.gbf_proj = nn.Sequential(nn.Linear(config.num_kernel, config.num_kernel),
                                      nn.GELU(),
                                      nn.Linear(config.num_kernel, config.num_attention_heads * self.num_layers))
        self.graph_token_virtual_dist = nn.Parameter(
            torch.randn(1, config.num_attention_heads * self.num_layers).normal_(mean=0.0,
                                                                                 std=config.initializer_range),
            requires_grad=True)
        self.edge_proj = nn.Linear(config.num_kernel, config.hidden_size)

    def forward(self, batched_data):
        # pos: [bs, nodes, 3]
        # node_type_edge: [bs, nodes, nodes, 2]
        pos, node_type_edge, attn_bias = batched_data['pos'], batched_data['node_type_edge'], batched_data["attn_bias"]

        batch_size, nodes, _ = pos.shape
        attention_mask = batched_data.get("attention_mask")
        if attention_mask is None:
            node_mask = torch.ones((batch_size, nodes), dtype=torch.bool, device=pos.device)
        else:
            if attention_mask.ndim != 2 or tuple(attention_mask.shape) != (batch_size, nodes):
                raise ValueError(
                    "attention_mask must have shape "
                    f"[{batch_size}, {nodes}], got {tuple(attention_mask.shape)}"
                )
            node_mask = attention_mask.to(device=pos.device, dtype=torch.bool)
        pair_mask = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)

        delta_pos = pos.unsqueeze(1) - pos.unsqueeze(2)
        # [bs, nodes, nodes]
        dist = delta_pos.norm(dim=-1).view(-1, nodes, nodes)
        # [bs, nodes, nodes, 3]
        delta_pos = delta_pos / (dist.unsqueeze(-1) + 1e-6)
        delta_pos = delta_pos * pair_mask.unsqueeze(-1).to(delta_pos.dtype)

        # [bs, nodes, nodes, K]
        edge_feature = self.gbf(dist, node_type_edge)
        edge_feature = edge_feature * pair_mask.unsqueeze(-1).to(edge_feature.dtype)
        # [bs, nodes, nodes, K] -> [bs, nodes, nodes, layers*n_head]
        gbf_result = self.gbf_proj(edge_feature).permute(0, 3, 1, 2).contiguous()
        # [bs, nodes, nodes, layers*n_head] -> [bs, layers, heads, nodes, nodes]
        gbf_result = gbf_result.reshape(batch_size, self.num_layers, self.num_heads, nodes, nodes)
        # gbf_proj contains biased Linear layers, so invalid pairs must also be
        # masked after projection; masking only its input is insufficient.
        gbf_result = gbf_result * pair_mask[:, None, None, :, :].to(gbf_result.dtype)

        graph_attn_bias = attn_bias.clone()
        # [bs, nodes+1, nodes+1] -> [bs, layers, heads, nodes+1, nodes+1]
        graph_attn_bias = graph_attn_bias.unsqueeze(1).unsqueeze(2).repeat(1, self.num_layers, self.num_heads, 1, 1)

        # graph spatial pos here
        graph_token = self.graph_token_virtual_dist.view(1, self.num_layers, self.num_heads, 1)
        graph_attn_bias[:, :, :, 1:, 0] = graph_attn_bias[:, :, :, 1:, 0] + graph_token
        graph_attn_bias[:, :, :, 0, :] = graph_attn_bias[:, :, :, 0, :] + graph_token

        # graph_attn_bias[:, :, :, 1:, 1:] = graph_attn_bias[:, :, :, 1:, 1:] + gbf_result
        graph_attn_bias = graph_attn_bias + gbf_result

        valid_neighbor_count = pair_mask.sum(dim=-1, keepdim=True).clamp_min(1).to(edge_feature.dtype)
        mean_edge_features = edge_feature.sum(dim=-2) / valid_neighbor_count
        merge_edge_features = self.edge_proj(mean_edge_features)
        # edge_proj has a bias term; keep padded node representations exactly zero.
        merge_edge_features = merge_edge_features * node_mask.unsqueeze(-1).to(merge_edge_features.dtype)

        # _, [bs, nodes, hid], [bs, nodes, nodes]
        return graph_attn_bias, merge_edge_features, delta_pos


class GraphormerSelfAttention(nn.Module):
    def __init__(self, config):
        super(GraphormerSelfAttention, self).__init__()
        self.config = config
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (config.hidden_size, config.num_attention_heads))
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        if not self.config.post_ln:
            self.LayerNorm_2d = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
            self.LayerNorm_3d = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        self.attn_scaling = (config.hidden_size // config.num_attention_heads) ** -0.5

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states, attention_mask, attention_bias, mode='2d'):
        if mode == '2d' and not self.config.post_ln:
            hidden_states = self.LayerNorm_2d(hidden_states)
        elif mode == '3d' and not self.config.post_ln:
            hidden_states = self.LayerNorm_3d(hidden_states)

        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer) * math.sqrt(self.attn_scaling)
        key_layer = self.transpose_for_scores(mixed_key_layer) * math.sqrt(self.attn_scaling)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores + attention_mask + attention_bias
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        return context_layer, attention_scores


class GraphormerSelfOutput(nn.Module):
    def __init__(self, config):
        super(GraphormerSelfOutput, self).__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = hidden_states + input_tensor
        return hidden_states


class GraphormerAttention(nn.Module):
    def __init__(self, config):
        super(GraphormerAttention, self).__init__()
        self.config = config
        self.self = GraphormerSelfAttention(config)
        self.output = GraphormerSelfOutput(config)
        if config.post_ln:
            self.LayerNorm_2d = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
            self.LayerNorm_3d = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, input_tensor, attention_mask, attention_bias, mode='2d'):
        self_output = self.self(input_tensor, attention_mask, attention_bias, mode)
        self_output, layer_att = self_output
        attention_output = self.output(self_output, input_tensor)

        if mode == '2d' and self.config.post_ln:
            attention_output = self.LayerNorm_2d(attention_output)
        elif mode == '3d' and self.config.post_ln:
            attention_output = self.LayerNorm_3d(attention_output)

        return attention_output, layer_att


class GraphormerIntermediate(nn.Module):
    def __init__(self, config):
        super(GraphormerIntermediate, self).__init__()
        self.config = config
        if not config.post_ln:
            self.LayerNorm_2d = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
            self.LayerNorm_3d = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        self.intermediate_act_fn = gelu

    def forward(self, hidden_states, mode='2d'):
        if mode == '2d' and not self.config.post_ln:
            hidden_states = self.LayerNorm_2d(hidden_states)
        elif mode == '3d' and not self.config.post_ln:
            hidden_states = self.LayerNorm_3d(hidden_states)

        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states


class GraphormerOutput(nn.Module):
    def __init__(self, config):
        super(GraphormerOutput, self).__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = hidden_states + input_tensor
        return hidden_states


class GraphormerLayer(nn.Module):
    def __init__(self, config):
        super(GraphormerLayer, self).__init__()
        self.config = config
        self.attention = GraphormerAttention(config)
        self.intermediate = GraphormerIntermediate(config)
        self.output = GraphormerOutput(config)
        if config.post_ln:
            self.LayerNorm_2d = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
            self.LayerNorm_3d = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states, attention_mask, attention_bias, mode='2d'):
        attention_output = self.attention(hidden_states, attention_mask, attention_bias, mode)
        attention_output, layer_att = attention_output
        intermediate_output = self.intermediate(attention_output, mode)
        layer_output = self.output(intermediate_output, attention_output)

        if mode == '2d' and self.config.post_ln:
            layer_output = self.LayerNorm_2d(layer_output)
        elif mode == '3d' and self.config.post_ln:
            layer_output = self.LayerNorm_3d(layer_output)

        return layer_output, layer_att


class GraphormerEncoder(nn.Module):
    def __init__(self, config):
        super(GraphormerEncoder, self).__init__()
        layer = GraphormerLayer(config)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(config.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask, attention_bias, mode='2d'):
        # attention_bias: [bs, layers, heads, nodes+1, nodes+1]
        all_encoder_layers = []
        all_encoder_att = []
        for i, layer_module in enumerate(self.layer):
            all_encoder_layers.append(hidden_states)
            hidden_states = layer_module(all_encoder_layers[i], attention_mask, attention_bias[:, i, :, :, :], mode)
            hidden_states, layer_att = hidden_states
            all_encoder_att.append(layer_att)
        all_encoder_layers.append(hidden_states)
        return all_encoder_layers, all_encoder_att


class GraphormerPooler(nn.Module):
    def __init__(self, config):
        super(GraphormerPooler, self).__init__()

    def forward(self, hidden_states):
        first_token_tensor = hidden_states[:, 0]
        pooled_output = first_token_tensor
        return pooled_output


class GraphormerPreTrainedModel(nn.Module):
    """ An abstract class to handle weights initialization and
        a simple interface for dowloading and loading pretrained models.
    """

    def __init__(self, config, *inputs, **kwargs):
        super(GraphormerPreTrainedModel, self).__init__()
        if not isinstance(config, GraphormerConfig):
            raise ValueError(
                "Parameter config in `{}(config)` should be an instance of class `BertConfig`. "
                "To create a model from a Google pretrained model use "
                "`model = {}.from_pretrained(PRETRAINED_MODEL_NAME)`".format(
                    self.__class__.__name__, self.__class__.__name__
                ))
        self.config = config

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, (GraphormerLayerNorm, nn.LayerNorm)):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        elif isinstance(module, (nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class GraphormerModel(GraphormerPreTrainedModel):
    def __init__(self, config, mode=None):
        super(GraphormerModel, self).__init__(config)
        if mode not in {None, "2d", "3d"}:
            raise ValueError("mode must be None, '2d', or '3d'")
        self.supported_mode = mode
        if mode in {None, "2d"}:
            self.embeddings_2d = GraphormerEmbeddings(config)
        if mode in {None, "3d"}:
            self.embeddings_3d = GraphormerEmbeddings(config)

        # modality specific attention biases
        if mode in {None, "2d"}:
            self.attention_2d_bias = Graphormer2DAttentionBias(config)
        if mode in {None, "3d"}:
            self.attention_3d_bias = Graphormer3DAttentionBias(config)

        self.encoder = GraphormerEncoder(config)

        # modality specific layer normalization
        if not config.post_ln:
            if mode in {None, "2d"}:
                self.LayerNorm_2d = nn.LayerNorm(
                    config.hidden_size, eps=config.layer_norm_eps
                )
            if mode in {None, "3d"}:
                self.LayerNorm_3d = nn.LayerNorm(
                    config.hidden_size, eps=config.layer_norm_eps
                )

        if mode in {None, "2d"}:
            self.pooler_2d = GraphormerPooler(config)
        if mode in {None, "3d"}:
            self.pooler_3d = GraphormerPooler(config)

        self.apply(self._init_weights)

    def forward(self, batched_data, mode='2d', return_attention=False, pretraining=False):
        """
        :param batched_data: a dict including: x, attention_mask, in_degree
        :param mode:
        :param return_attention:
        :param pretraining:
        :return:
        """

        if self.supported_mode is not None and mode != self.supported_mode:
            raise ValueError(
                f"This Graphormer branch supports only mode={self.supported_mode!r}, "
                f"received mode={mode!r}"
            )
        batch_size, nodes, hid = batched_data['x'].shape
        attention_mask = batched_data['attention_mask']
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, nodes + 1)

        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)  # fp16 compatibility
        extended_attention_mask = (1.0 - extended_attention_mask) * -1e6

        if mode == '2d':
            attention_2d_bias = self.attention_2d_bias(batched_data)
            attention_bias = attention_2d_bias
            pos_encoding = None
            embedding_output = self.embeddings_2d(batched_data, pos_encoding)
        elif mode == '3d':
            attention_3d_bias, pos_encoding, delta_pos = self.attention_3d_bias(batched_data)
            attention_bias = attention_3d_bias
            embedding_output = self.embeddings_3d(batched_data, pos_encoding)

        encoded_layers = self.encoder(embedding_output,
                                      extended_attention_mask,
                                      attention_bias, mode)

        encoded_layers, attention_layers = encoded_layers

        last_hidden_states = encoded_layers[-1]

        if mode == '2d':
            if not self.config.post_ln:
                last_hidden_states = self.LayerNorm_2d(last_hidden_states)
            pooled_output = self.pooler_2d(last_hidden_states)
            if return_attention:
                return last_hidden_states, pooled_output, attention_layers
            elif pretraining:
                return last_hidden_states, pooled_output
            else:
                return last_hidden_states, pooled_output

        elif mode == '3d':
            if not self.config.post_ln:
                last_hidden_states = self.LayerNorm_3d(last_hidden_states)
            pooled_output = self.pooler_3d(last_hidden_states)
            # return the 3d attn_bias of last layer
            if return_attention:
                return last_hidden_states, pooled_output, attention_3d_bias[:, -1, :, :, :], delta_pos, attention_layers
            elif pretraining:
                return last_hidden_states, pooled_output, attention_3d_bias[:, -1, :, :, :], delta_pos
            else:
                return last_hidden_states, pooled_output, attention_3d_bias[:, -1, :, :, :], delta_pos


class GINEMessagePassing(nn.Module):
    """Sparse GINE update used by the local branch of a GraphGPS layer."""

    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, hidden_size),
        )

    def forward(self, node_states, edge_batch, edge_source, edge_target, edge_states):
        batch_size, node_count, hidden_size = node_states.shape
        flat_states = node_states.reshape(batch_size * node_count, hidden_size)
        aggregate = torch.zeros_like(flat_states)
        if edge_batch.numel() > 0:
            source_index = edge_batch * node_count + edge_source
            target_index = edge_batch * node_count + edge_target
            messages = F.relu(flat_states.index_select(0, source_index) + edge_states)
            aggregate.index_add_(0, target_index, messages)
        updated = (1.0 + self.eps) * flat_states + aggregate
        return self.mlp(updated).reshape(batch_size, node_count, hidden_size)


class GraphGPSLayer(nn.Module):
    """GraphGPS block with GINE locally and Graphormer attention globally."""

    def __init__(self, config):
        super().__init__()
        self.local_model = GINEMessagePassing(
            config.hidden_size, config.intermediate_size
        )
        self.global_attention = GraphormerAttention(config)
        self.local_norm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.output_norm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            nn.GELU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.intermediate_size, config.hidden_size),
        )

    def forward(
        self,
        node_states,
        node_mask,
        edge_batch,
        edge_source,
        edge_target,
        edge_states,
        attention_mask,
        attention_bias,
        mode,
    ):
        atom_states = node_states[:, 1:]
        local_atom_states = self.local_model(
            atom_states,
            edge_batch,
            edge_source,
            edge_target,
            edge_states,
        )
        local_update = torch.cat(
            (torch.zeros_like(node_states[:, :1]), local_atom_states), dim=1
        )
        local_states = self.local_norm(
            node_states + self.dropout(local_update)
        )

        global_states, _ = self.global_attention(
            node_states,
            attention_mask,
            attention_bias,
            mode=mode,
        )

        combined_states = local_states + global_states
        combined_states = self.output_norm(
            combined_states + self.dropout(self.feed_forward(combined_states))
        )
        return combined_states * node_mask.unsqueeze(-1).to(combined_states.dtype)


class GraphGPSModel(nn.Module):
    """GraphGPS with Graphormer input, biases, graph token, and readout."""

    def __init__(self, config, mode="2d"):
        super().__init__()
        if mode not in {"2d", "3d"}:
            raise ValueError("GraphGPS mode must be '2d' or '3d'")
        self.config = config
        self.mode = mode
        self.embeddings = GraphormerEmbeddings(config)
        self.attention_bias = (
            Graphormer2DAttentionBias(config)
            if mode == "2d"
            else Graphormer3DAttentionBias(config)
        )
        self.bond_encoder = BondEncoder(config.hidden_size)
        self.layers = nn.ModuleList(
            GraphGPSLayer(config)
            for _ in range(config.num_hidden_layers)
        )
        self.output_norm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.pooler = GraphormerPooler(config)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(
                mean=0.0, std=self.config.initializer_range
            )
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (GraphormerLayerNorm, nn.LayerNorm)):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(
                mean=0.0, std=self.config.initializer_range
            )
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    @staticmethod
    def _direct_bonds(batched_data, node_mask):
        spatial_pos = batched_data.get("spatial_pos")
        edge_input = batched_data.get("edge_input")
        if spatial_pos is None or edge_input is None:
            raise KeyError(
                "GraphGPS requires spatial_pos and edge_input in batched_data"
            )
        if spatial_pos.ndim != 3:
            raise ValueError(
                "spatial_pos must have shape [batch, nodes, nodes], got "
                f"{tuple(spatial_pos.shape)}"
            )
        if edge_input.ndim != 5 or edge_input.size(3) < 1:
            raise ValueError(
                "edge_input must have shape [batch, nodes, nodes, hops, features], "
                f"got {tuple(edge_input.shape)}"
            )

        # Preprocessing stores shortest-path distance plus one. Direct bonds
        # therefore have value 2, while 0 is padding and 1 is the diagonal.
        direct_mask = spatial_pos.eq(2)
        direct_mask &= node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
        edge_batch, edge_source, edge_target = direct_mask.nonzero(as_tuple=True)
        direct_edge_attr = edge_input[
            edge_batch, edge_source, edge_target, 0
        ]
        return edge_batch, edge_source, edge_target, direct_edge_attr

    def forward(self, batched_data):
        x = batched_data["x"]
        if x.ndim != 3:
            raise ValueError(
                f"x must have shape [batch, nodes, features], got {tuple(x.shape)}"
            )
        node_mask = x[..., 0].ne(0)
        if not node_mask.any(dim=1).all():
            raise ValueError("Each GraphGPS sample must contain at least one atom")

        batch_size, node_count = node_mask.shape
        working_data = dict(batched_data)
        if working_data.get("attention_mask") is None:
            working_data["attention_mask"] = torch.cat(
                (
                    torch.ones(
                        (batch_size, 1),
                        dtype=torch.long,
                        device=x.device,
                    ),
                    node_mask.to(torch.long),
                ),
                dim=1,
            )
        attention_mask = working_data["attention_mask"]
        expected_mask_shape = (batch_size, node_count + 1)
        if tuple(attention_mask.shape) != expected_mask_shape:
            raise ValueError(
                "GraphGPS attention_mask must have shape "
                f"{expected_mask_shape}, got {tuple(attention_mask.shape)}"
            )
        if working_data.get("attn_bias") is None:
            working_data["attn_bias"] = torch.zeros(
                (batch_size, node_count + 1, node_count + 1),
                dtype=torch.float32,
                device=x.device,
            )

        pos_encoding = None
        if self.mode == "2d":
            layer_attention_bias = self.attention_bias(working_data)
        else:
            layer_attention_bias, pos_encoding, _ = self.attention_bias(
                working_data
            )
        node_states = self.embeddings(working_data, pos_encoding)
        extended_attention_mask = attention_mask[:, None, None, :].to(
            dtype=node_states.dtype
        )
        extended_attention_mask = (1.0 - extended_attention_mask) * -1e6

        edge_batch, edge_source, edge_target, edge_attr = self._direct_bonds(
            working_data, node_mask
        )
        edge_states = self.bond_encoder(edge_attr)
        token_and_node_mask = attention_mask.to(dtype=torch.bool)
        for layer_index, layer in enumerate(self.layers):
            node_states = layer(
                node_states,
                token_and_node_mask,
                edge_batch,
                edge_source,
                edge_target,
                edge_states,
                extended_attention_mask,
                layer_attention_bias[:, layer_index],
                self.mode,
            )
        node_states = self.output_norm(node_states)
        pooled_output = self.pooler(node_states)
        return node_states, pooled_output


class TorchMDETModel(nn.Module):
    """TorchMD-ET with Graphormer atom features and graph-token readout."""

    def __init__(self, config, args, backend_class=None):
        super().__init__()
        self.max_z = int(getattr(args, "torchmd_max_z", 120))
        self.atom_encoder = AtomEncoder(config.hidden_size)
        self.degree_encoder = nn.Embedding(
            config.max_degree, config.hidden_size, padding_idx=0
        )
        nn.init.xavier_uniform_(self.degree_encoder.weight)
        with torch.no_grad():
            self.degree_encoder.weight[0].zero_()
        self.atom_embedding_scale = config.atom_embedding_scale
        if backend_class is None:
            backend_class = TorchMDETRepresentation
        self.encoder = backend_class(
            hidden_channels=config.hidden_size,
            num_layers=config.num_hidden_layers,
            num_rbf=int(getattr(args, "torchmd_num_rbf", 50)),
            num_heads=config.num_attention_heads,
            cutoff_lower=float(getattr(args, "torchmd_cutoff_lower", 0.0)),
            cutoff_upper=float(getattr(args, "torchmd_cutoff_upper", 5.0)),
            max_z=self.max_z,
            max_num_neighbors=int(getattr(args, "torchmd_max_neighbors", 64)),
        )
        self.graph_token = nn.Embedding(1, config.hidden_size)
        self.readout_layer = GraphormerLayer(config)
        self.readout_pooler = GraphormerPooler(config)
        nn.init.normal_(
            self.graph_token.weight,
            mean=0.0,
            std=config.initializer_range,
        )
        self.readout_layer.apply(self._init_readout_weights)

    def _init_readout_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=self.readout_layer.config.initializer_range,
            )
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (GraphormerLayerNorm, nn.LayerNorm)):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward(self, batched_data):
        x = batched_data["x"]
        positions = batched_data["pos"]
        if x.ndim != 3:
            raise ValueError(
                f"x must have shape [batch, nodes, features], got {tuple(x.shape)}"
            )
        if positions.ndim != 3 or positions.size(-1) != 3:
            raise ValueError(
                "pos must have shape [batch, nodes, 3] for TorchMD-ET, got "
                f"{tuple(positions.shape)}"
            )
        if positions.size(1) == x.size(1) + 1:
            # Cached 3D tensors prepend the legacy Graphormer graph token.
            positions = positions[:, 1:]
        elif positions.size(1) != x.size(1):
            raise ValueError(
                "TorchMD-ET position count must equal the atom count or include "
                "one leading graph-token coordinate"
            )

        node_mask = x[..., 0].ne(0)
        if not node_mask.any(dim=1).all():
            raise ValueError("Each TorchMD-ET sample must contain at least one atom")
        atomic_numbers = x[..., 0][node_mask].long()
        if atomic_numbers.max().item() >= self.max_z:
            raise ValueError(
                f"Atomic number index must be smaller than torchmd_max_z={self.max_z}"
            )
        flat_positions = positions[node_mask]
        graph_atom_states = self.atom_encoder(x)
        in_degree = batched_data.get("in_degree")
        if in_degree is not None:
            graph_atom_states = graph_atom_states + self.degree_encoder(
                in_degree
            )
        graph_atom_states = graph_atom_states * self.atom_embedding_scale
        flat_graph_atom_states = graph_atom_states[node_mask]
        batch_size, node_count = node_mask.shape
        batch_index = (
            torch.arange(batch_size, device=x.device)
            .unsqueeze(1)
            .expand(batch_size, node_count)[node_mask]
        )

        backend_output = self.encoder(
            atomic_numbers,
            flat_positions,
            batch_index,
            initial_node_states=flat_graph_atom_states,
        )
        if not isinstance(backend_output, tuple) or not backend_output:
            raise TypeError("TorchMD-ET must return its scalar atom states first")
        atom_states = backend_output[0]
        dense_atom_states = atom_states.new_zeros(
            (batch_size, node_count, atom_states.size(-1))
        )
        dense_atom_states[node_mask] = atom_states
        graph_token = self.graph_token.weight.unsqueeze(0).expand(
            batch_size, -1, -1
        )
        readout_states = torch.cat((graph_token, dense_atom_states), dim=1)
        readout_mask = torch.cat(
            (
                torch.ones(
                    (batch_size, 1),
                    dtype=torch.bool,
                    device=x.device,
                ),
                node_mask,
            ),
            dim=1,
        )
        extended_readout_mask = readout_mask[:, None, None, :].to(
            dtype=readout_states.dtype
        )
        extended_readout_mask = (1.0 - extended_readout_mask) * -1e6
        readout_bias = readout_states.new_zeros(
            (
                batch_size,
                self.readout_layer.attention.self.num_attention_heads,
                node_count + 1,
                node_count + 1,
            )
        )
        readout_states, _ = self.readout_layer(
            readout_states,
            extended_readout_mask,
            readout_bias,
            mode="3d",
        )
        pooled_output = self.readout_pooler(readout_states)
        return atom_states, pooled_output


class GraphormerModelForClassification(GraphormerPreTrainedModel):
    def __init__(self, config, args, classes=1, dropout_p=0.1):
        super(GraphormerModelForClassification, self).__init__(config)

        self.graphormer = GraphormerModel(config)
        self.classification_head = nn.Sequential(nn.Dropout(p=dropout_p),
                                                 nn.Linear(512, classes))

    def forward(self, batched_data):
        _, graph_token = self.graphormer(batched_data)
        logits = self.classification_head(graph_token)

        return logits


class GraphormerCLHead(nn.Module):
    def __init__(self, config, reduction='sum', projection_dim=64, tau=0.1, normalize=False,
                 CL_similarity_metric='infonce'):
        super(GraphormerCLHead, self).__init__()
        self.tau = tau
        self.normalize = normalize
        self.CL_similarity_metric = CL_similarity_metric
        if CL_similarity_metric == 'infonce':
            self.projection_2d = nn.Linear(config.hidden_size, projection_dim)
            self.projection_3d = nn.Linear(config.hidden_size, projection_dim)
        elif CL_similarity_metric == 'directclr':
            pass
        else:
            raise ValueError
        self.criterion = nn.CrossEntropyLoss(reduction=reduction)

    def forward(self, pooled_output_2d, pooled_output_3d, feature=False):
        if self.CL_similarity_metric == 'infonce':
            pooled_cl_2d = self.projection_2d(pooled_output_2d)
            pooled_cl_3d = self.projection_3d(pooled_output_3d)
        elif self.CL_similarity_metric == 'directclr':
            pooled_cl_2d = pooled_output_2d[:, :self.projection_dim]
            pooled_cl_3d = pooled_output_3d[:, :self.projection_dim]

        if feature:
            return pooled_cl_2d, pooled_cl_3d

        if dist.is_initialized():
            pooled_cl_2d = torch.cat(torch.distributed.nn.all_gather(pooled_cl_2d), dim=0)
            pooled_cl_3d = torch.cat(torch.distributed.nn.all_gather(pooled_cl_3d), dim=0)

        CL_loss_1, CL_acc_1 = self.do_CL(pooled_cl_2d, pooled_cl_3d)
        CL_loss_2, CL_acc_2 = self.do_CL(pooled_cl_3d, pooled_cl_2d)

        return (CL_loss_1 + CL_loss_2) / 2, (CL_acc_1 + CL_acc_2) / 2

    def do_CL(self, X, Y):
        if self.normalize:
            X = F.normalize(X, dim=-1)
            Y = F.normalize(Y, dim=-1)

        B = X.shape[0]
        logits = torch.mm(X, Y.transpose(1, 0))
        logits = torch.div(logits, self.tau)
        labels = torch.arange(B).long().to(logits.device)

        CL_loss = self.criterion(logits, labels)
        pred = logits.argmax(dim=1, keepdim=False)
        CL_acc = pred.eq(labels).sum().detach().cpu().item() * 1. / B

        return CL_loss, CL_acc


class MetricLoss(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()

        metric_backend_available = all(
            backend is not None
            for backend in (miners, distances, losses, reducers)
        )
        if metric_backend_available:
            self.miner = miners.MultiSimilarityMiner()
            self.distances = distances.CosineSimilarity()
            self.reducer = reducers.MeanReducer()
            self.metric_trip_loss = losses.TripletMarginLoss(
                distance=self.distances,
                reducer=self.reducer,
            )
            self.metric_cont_loss = losses.ContrastiveLoss(
                distance=self.distances,
                pos_margin=1,
                neg_margin=0,
            )
        else:
            self.miner = None
            self.distances = None
            self.reducer = None
            self.metric_trip_loss = None
            self.metric_cont_loss = None

        self.cont_loss = ContrastiveLoss(reduction=reduction)

    def forward(
        self,
        positive_embeddings,
        negative_embeddings,
        temperature,
        loss_type="cont",
    ):
        if loss_type not in {"cont", "metric_cont", "metric_trip"}:
            raise ValueError(f"Unsupported metric loss type: {loss_type}")

        embeddings = torch.concat(
            (positive_embeddings, negative_embeddings), dim=0
        )

        positive_labels = torch.ones(
            len(positive_embeddings),
            device=positive_embeddings.device,
            dtype=torch.long,
        )
        negative_labels = torch.zeros(
            len(negative_embeddings),
            device=negative_embeddings.device,
            dtype=torch.long,
        )
        labels = torch.concat((positive_labels, negative_labels))

        if loss_type == "cont":
            loss = self.cont_loss(embeddings, labels, temperature)
        elif loss_type == "metric_cont":
            if self.metric_cont_loss is None:
                raise ModuleNotFoundError(
                    "loss_type='metric_cont' requires pytorch-metric-learning"
                )
            loss = self.metric_cont_loss(embeddings, labels)
        else:
            if self.miner is None or self.metric_trip_loss is None:
                raise ModuleNotFoundError(
                    "loss_type='metric_trip' requires pytorch-metric-learning"
                )
            hard_pairs = self.miner(embeddings, labels)
            loss = self.metric_trip_loss(embeddings, labels, hard_pairs)

        return loss


class ContrastiveLoss(nn.Module):
    """Pairwise supervised contrastive loss with explicit normalization.

    ``mean`` gives every valid anchor equal weight after averaging over that
    anchor's positive pairs. This removes the legacy objective's accidental
    linear growth with the number of same-class pairs in a mini-batch.
    ``legacy`` is retained so experiments can reproduce MCPerm's original
    loss scale.
    """

    def __init__(self, reduction="mean"):
        super().__init__()
        reduction = str(reduction).strip().lower()
        if reduction not in {"mean", "legacy"}:
            raise ValueError(
                "Contrastive loss reduction must be 'mean' or 'legacy'"
            )
        self.reduction = reduction

    def forward(self, features, labels, temperature):
        if features.ndim != 2:
            raise ValueError("Contrastive features must have shape [batch, hidden]")

        # Run similarity and logsumexp in float32 even under autocast. The
        # projection heads still receive gradients through this cast.
        features = F.normalize(features.float(), dim=-1)
        temperature = temperature.float()
        logits = torch.matmul(features, features.transpose(0, 1)) / temperature
        sample_count = labels.shape[0]
        self_mask = torch.eye(sample_count, device=features.device, dtype=torch.bool)
        positive_mask = labels[:, None].eq(labels[None, :]) & ~self_mask
        negative_mask = labels[:, None].ne(labels[None, :])
        valid_anchor_mask = positive_mask.any(dim=1) & negative_mask.any(dim=1)
        if not valid_anchor_mask.any():
            return features.new_zeros(())

        # Pair loss: -log(exp(sim_pos) / (exp(sim_pos) + sum(exp(sim_neg)))).
        # logsumexp avoids the overflow present in the original implementation.
        negative_log_sums = torch.logsumexp(
            logits.masked_fill(~negative_mask, float("-inf")),
            dim=1,
            keepdim=True,
        )
        pair_losses = torch.logaddexp(logits, negative_log_sums) - logits

        if self.reduction == "legacy":
            return pair_losses.masked_select(positive_mask).sum() / (
                2 * sample_count
            )

        positive_counts = positive_mask.sum(dim=1).clamp_min(1)
        per_anchor_loss = (
            pair_losses.masked_fill(~positive_mask, 0.0).sum(dim=1)
            / positive_counts
        )
        return per_anchor_loss[valid_anchor_mask].mean()


class RegressionContrastiveLoss(nn.Module):
    """Continuous-target supervised contrastive loss for regression.

    Each sample's regression target defines a soft distribution over the other
    samples in its mini-batch: targets that are closer receive more probability
    mass. The feature-space InfoNCE distribution is trained to match that
    target distribution, so distant target values act as relatively stronger
    negatives without discretizing the regression label.

    ``target_scale='auto'`` uses the median non-zero pairwise target distance
    within the mini-batch. A positive numeric scale can instead be supplied in
    the native units of the regression target.
    """

    def __init__(self, target_scale="auto", label_temperature=1.0):
        super().__init__()
        self.target_scale = self._parse_target_scale(target_scale)
        if (
            isinstance(label_temperature, bool)
            or not isinstance(label_temperature, (int, float))
            or not math.isfinite(float(label_temperature))
            or label_temperature <= 0
        ):
            raise ValueError(
                "Regression contrastive label_temperature must be greater "
                "than zero"
            )
        self.label_temperature = float(label_temperature)

    @staticmethod
    def _parse_target_scale(target_scale):
        if isinstance(target_scale, str):
            normalized = target_scale.strip().lower()
            if normalized == "auto":
                return normalized
            try:
                target_scale = float(normalized)
            except ValueError as exc:
                raise ValueError(
                    "Regression contrastive target_scale must be 'auto' or "
                    "a positive number"
                ) from exc
        if (
            isinstance(target_scale, bool)
            or not isinstance(target_scale, (int, float))
            or not math.isfinite(float(target_scale))
            or target_scale <= 0
        ):
            raise ValueError(
                "Regression contrastive target_scale must be 'auto' or a "
                "positive number"
            )
        return float(target_scale)

    def _resolve_target_scale(self, targets):
        if self.target_scale != "auto":
            return targets.new_tensor(self.target_scale)

        pairwise_distances = (targets[:, None] - targets[None, :]).abs()
        non_diagonal = ~torch.eye(
            len(targets), device=targets.device, dtype=torch.bool
        )
        non_zero_distances = pairwise_distances[
            non_diagonal & (pairwise_distances > 0)
        ]
        if not len(non_zero_distances):
            return None
        return non_zero_distances.median()

    def forward(self, features, targets, temperature, return_active=False):
        """Return the loss, optionally accompanied by whether it was active."""
        if features.ndim != 2:
            raise ValueError("Contrastive features must have shape [batch, hidden]")

        sample_count = features.shape[0]
        targets = targets.to(device=features.device, dtype=torch.float32).reshape(-1)
        if len(targets) != sample_count:
            raise ValueError(
                "Regression contrastive targets must contain one value per "
                "feature row"
            )
        if not torch.isfinite(targets).all():
            raise ValueError("Regression contrastive targets must be finite")

        zero = features.new_zeros(())
        if sample_count < 2:
            return (zero, False) if return_active else zero

        if not (targets.max() > targets.min()):
            return (zero, False) if return_active else zero

        target_scale = self._resolve_target_scale(targets)
        if target_scale is None or not torch.isfinite(target_scale):
            return (zero, False) if return_active else zero

        # A constant-target batch has no target-distance signal. Skipping it
        # avoids arbitrarily treating every other sample as an equal positive.
        if target_scale <= torch.finfo(targets.dtype).tiny:
            return (zero, False) if return_active else zero

        features = F.normalize(features.float(), dim=-1)
        temperature = temperature.float()
        feature_logits = torch.matmul(features, features.transpose(0, 1))
        feature_logits = feature_logits / temperature

        target_distances = (targets[:, None] - targets[None, :]).abs()
        scaled_distances = target_distances / (
            target_scale * self.label_temperature
        )
        target_logits = -0.5 * scaled_distances.square()
        self_mask = torch.eye(
            sample_count, device=features.device, dtype=torch.bool
        )
        target_logits = target_logits.masked_fill(self_mask, float("-inf"))
        target_probabilities = F.softmax(target_logits, dim=1)

        feature_logits = feature_logits.masked_fill(self_mask, float("-inf"))
        log_feature_probabilities = F.log_softmax(feature_logits, dim=1)
        # Avoid the indeterminate 0 * -inf term at the masked diagonal.
        log_feature_probabilities = log_feature_probabilities.masked_fill(
            self_mask, 0.0
        )
        loss = -(
            target_probabilities * log_feature_probabilities
        ).sum(dim=1).mean()
        return (loss, True) if return_active else loss


class MatchLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, feature_left, feature_right, temperature, match_type="graph"):
        if match_type not in {"node", "graph"}:
            raise ValueError(f"Unsupported match loss type: {match_type}")

        if match_type == "node":
            similarity = F.cosine_similarity(
                feature_left.float(), feature_right.float(), dim=1
            )
            return -(similarity / temperature).mean()

        left = F.normalize(feature_left.float(), dim=-1)
        right = F.normalize(feature_right.float(), dim=-1)
        logits = torch.matmul(left, right.transpose(0, 1)) / temperature.float()
        targets = torch.arange(len(left), device=left.device)
        return 0.5 * (
            F.cross_entropy(logits, targets)
            + F.cross_entropy(logits.transpose(0, 1), targets)
        )


class ConformerPooling(nn.Module):
    """Aggregate a variable number of conformer-level graph representations."""

    def __init__(self, hidden_size, mode="mean", attention_hidden_size=128):
        super().__init__()
        self.mode = str(mode).strip().lower()
        if self.mode not in {"single", "mean", "attention"}:
            raise ValueError(
                "conformer pooling mode must be 'single', 'mean', or 'attention'"
            )
        self.attention = None
        if self.mode == "attention":
            if attention_hidden_size <= 0:
                raise ValueError(
                    "conformer attention hidden size must be greater than zero"
                )
            self.attention = nn.Sequential(
                nn.Linear(hidden_size, attention_hidden_size),
                nn.Tanh(),
                nn.Linear(attention_hidden_size, 1, bias=False),
            )

    def forward(self, conformer_features, conformer_mask):
        if conformer_features.ndim != 3:
            raise ValueError(
                "conformer_features must have shape [batch, conformers, hidden]"
            )
        expected_mask_shape = conformer_features.shape[:2]
        if tuple(conformer_mask.shape) != tuple(expected_mask_shape):
            raise ValueError(
                "conformer_mask must have shape "
                f"{tuple(expected_mask_shape)}, got {tuple(conformer_mask.shape)}"
            )
        conformer_mask = conformer_mask.to(
            device=conformer_features.device, dtype=torch.bool
        )
        if not conformer_mask.any(dim=1).all():
            raise ValueError("Each sample must contain at least one valid conformer")

        mask = conformer_mask.unsqueeze(-1).to(conformer_features.dtype)
        if self.mode == "single":
            first_valid = conformer_mask.to(torch.long).argmax(dim=1)
            batch_indices = torch.arange(
                conformer_features.size(0), device=conformer_features.device
            )
            return conformer_features[batch_indices, first_valid]
        if self.mode == "mean":
            return (conformer_features * mask).sum(dim=1) / mask.sum(
                dim=1
            ).clamp_min(1.0)

        scores = self.attention(conformer_features).squeeze(-1)
        scores = scores.masked_fill(~conformer_mask, float("-inf"))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (conformer_features * weights).sum(dim=1)


class GraphormerModelForCL(GraphormerPreTrainedModel):
    def __init__(self, config, args):
        super(GraphormerModelForCL, self).__init__(config)
        if args.cl_temperature <= 0:
            raise ValueError("cl_temperature must be greater than zero")
        if args.task_type not in {"classification", "regression"}:
            raise ValueError(f"Unsupported task_type: {args.task_type}")

        self.task_type = args.task_type
        self.cl_loss_reduction = str(
            getattr(args, "cl_loss_reduction", "legacy")
        ).strip().lower()
        if self.cl_loss_reduction not in {"mean", "legacy"}:
            raise ValueError("cl_loss_reduction must be 'mean' or 'legacy'")
        self.cl_cross_modal_scope = str(
            getattr(args, "cl_cross_modal_scope", "positive")
        ).strip().lower()
        if self.cl_cross_modal_scope not in {"all", "positive"}:
            raise ValueError(
                "cl_cross_modal_scope must be 'all' or 'positive'"
            )
        self.cl_intra_weight = float(getattr(args, "cl_intra_weight", 1.0))
        self.cl_cross_weight = float(getattr(args, "cl_cross_weight", 1.0))
        self.cl_regression_target_scale = getattr(
            args, "cl_regression_target_scale", "auto"
        )
        self.cl_regression_label_temperature = float(
            getattr(args, "cl_regression_label_temperature", 1.0)
        )
        self.cl_regression_intra_mode = str(
            getattr(args, "cl_regression_intra_mode", "continuous")
        ).strip().lower()
        if self.cl_regression_intra_mode not in REGRESSION_INTRA_MODES:
            raise ValueError(
                "Regression intra-modal mode must be one of "
                f"{sorted(REGRESSION_INTRA_MODES)}"
            )
        self.cl_regression_threshold = float(
            getattr(args, "cl_regression_threshold", -5.5)
        )
        if not math.isfinite(self.cl_regression_threshold):
            raise ValueError("Regression contrastive threshold must be finite")
        self.cl_regression_continuous_weight = float(
            getattr(args, "cl_regression_continuous_weight", 1.0)
        )
        self.cl_regression_threshold_weight = float(
            getattr(args, "cl_regression_threshold_weight", 0.25)
        )
        if (
            not math.isfinite(self.cl_regression_continuous_weight)
            or self.cl_regression_continuous_weight <= 0
            or not math.isfinite(self.cl_regression_threshold_weight)
            or self.cl_regression_threshold_weight <= 0
        ):
            raise ValueError(
                "Regression intra-modal component weights must be greater "
                "than zero"
            )
        self.cl_enabled = bool(getattr(args, "cl_enabled", True))
        self.cl_intra_enabled = bool(getattr(args, "cl_intra_enabled", True))
        self.cl_cross_enabled = bool(getattr(args, "cl_cross_enabled", True))
        if self.cl_intra_weight < 0 or self.cl_cross_weight < 0:
            raise ValueError("Contrastive family weights must be non-negative")
        self.sequence_enabled = bool(getattr(args, "sequence_enabled", True))
        self.graph_2d_enabled = bool(getattr(args, "graph_2d_enabled", True))
        self.graph_3d_enabled = bool(getattr(args, "graph_3d_enabled", True))
        self.helm_enabled = bool(getattr(args, "helm_enabled", False))
        if not any(
            (
                self.sequence_enabled,
                self.graph_2d_enabled,
                self.graph_3d_enabled,
                self.helm_enabled,
            )
        ):
            raise ValueError("At least one input modality must be enabled")

        self.graph_2d_model = str(
            getattr(args, "graph_2d_model", "graphormer")
        ).strip().lower()
        self.graph_3d_model = str(
            getattr(args, "graph_3d_model", "graphormer")
        ).strip().lower()
        if self.graph_2d_model not in {"graphormer", "graphgps"}:
            raise ValueError(
                "graph_2d_model must be 'graphormer' or 'graphgps'"
            )
        if self.graph_3d_model not in {
            "graphormer",
            "graphgps",
            "torchmd_et",
        }:
            raise ValueError(
                "graph_3d_model must be 'graphormer', 'graphgps', or "
                "'torchmd_et'"
            )

        # Every enabled graph modality owns its own encoder instance. No
        # parameters are registered in both the 2D and 3D branches.
        self.graphormer_2d = None
        self.graphgps_2d = None
        if self.graph_2d_enabled:
            if self.graph_2d_model == "graphormer":
                self.graphormer_2d = GraphormerModel(config, mode="2d")
            else:
                self.graphgps_2d = GraphGPSModel(config, mode="2d")

        self.graphormer_3d = None
        self.graphgps_3d = None
        self.torchmd_et_3d = None
        if self.graph_3d_enabled:
            if self.graph_3d_model == "graphormer":
                self.graphormer_3d = GraphormerModel(config, mode="3d")
            elif self.graph_3d_model == "graphgps":
                self.graphgps_3d = GraphGPSModel(config, mode="3d")
            else:
                self.torchmd_et_3d = TorchMDETModel(config, args)
        self.conformer_pooling_mode = str(
            getattr(args, "conformer_pooling", "mean")
        ).strip().lower()
        self.conformer_pool = None
        if self.graph_3d_enabled:
            self.conformer_pool = ConformerPooling(
                config.hidden_size,
                mode=self.conformer_pooling_mode,
                attention_hidden_size=getattr(
                    args, "conformer_attention_hidden_size", 128
                ),
            )
        self.model_name = args.model_name
        self.clm = None
        clm_hidden_size = 0
        if self.sequence_enabled:
            model_load_kwargs = {
                "revision": getattr(args, "model_revision", None),
                "trust_remote_code": getattr(args, "trust_remote_code", False),
            }
            use_safetensors = getattr(args, "use_safetensors", None)
            if use_safetensors is not None:
                model_load_kwargs["use_safetensors"] = use_safetensors
            if (
                is_local_pretrained_directory(self.model_name)
                and has_local_auto_class(
                    self.model_name,
                    "AutoModel",
                    config_filenames=("config.json",),
                )
            ):
                self.clm = load_local_model(
                    self.model_name,
                    use_safetensors=use_safetensors,
                )
            else:
                if is_local_pretrained_directory(self.model_name):
                    model_load_kwargs["local_files_only"] = True
                self.clm = AutoModel.from_pretrained(
                    self.model_name, **model_load_kwargs
                )

            tokenizer_vocab_size = getattr(args, "tokenizer_vocab_size", None)
            tokenizer_max_token_id = getattr(args, "tokenizer_max_token_id", None)
            # PeptideCLM-2's custom PreTrainedModel does not expose
            # get_input_embeddings(), but its config declares vocab_size.
            model_vocab_size = getattr(self.clm.config, "vocab_size", None)
            if isinstance(model_vocab_size, int) and model_vocab_size > 0:
                if (
                    tokenizer_vocab_size is not None
                    and tokenizer_vocab_size != model_vocab_size
                ):
                    raise ValueError(
                        "Tokenizer/model vocabulary mismatch for "
                        f"'{self.model_name}': tokenizer={tokenizer_vocab_size}, "
                        f"model_embeddings={model_vocab_size}"
                    )
                if (
                    tokenizer_max_token_id is not None
                    and tokenizer_max_token_id >= model_vocab_size
                ):
                    raise ValueError(
                        f"Tokenizer emitted token ID {tokenizer_max_token_id}, but "
                        f"'{self.model_name}' has only {model_vocab_size} embeddings"
                    )

            # Standard Transformers use ``hidden_size``. PeptideCLM-2's custom
            # configuration calls the same dimension ``embed_dim``.
            clm_hidden_size = getattr(self.clm.config, "hidden_size", None)
            if clm_hidden_size is None:
                clm_hidden_size = getattr(self.clm.config, "embed_dim", None)
            if not isinstance(clm_hidden_size, int) or clm_hidden_size <= 0:
                raise ValueError(
                    "Cannot determine the chemical language model hidden size; "
                    "expected config.hidden_size or config.embed_dim"
                )

        self.helm_model = None
        helm_hidden_size = 0
        if self.helm_enabled:
            self.helm_model_name = args.helm_model_name
            helm_use_safetensors = getattr(args, "helm_use_safetensors", None)
            if is_local_pretrained_directory(self.helm_model_name):
                self.helm_model = load_local_model(
                    self.helm_model_name,
                    use_safetensors=helm_use_safetensors,
                )
            else:
                helm_load_kwargs = {
                    "revision": getattr(args, "helm_model_revision", None),
                    "trust_remote_code": getattr(
                        args, "helm_trust_remote_code", True
                    ),
                }
                if helm_use_safetensors is not None:
                    helm_load_kwargs["use_safetensors"] = helm_use_safetensors
                self.helm_model = AutoModel.from_pretrained(
                    self.helm_model_name,
                    **helm_load_kwargs,
                )

            helm_hidden_size = getattr(
                self.helm_model.config, "hidden_size", None
            )
            if not isinstance(helm_hidden_size, int) or helm_hidden_size <= 0:
                raise ValueError(
                    "Cannot determine HELM-BERT hidden size from "
                    "config.hidden_size"
                )

            helm_model_vocab_size = getattr(
                self.helm_model.config, "vocab_size", None
            )
            helm_tokenizer_vocab_size = getattr(
                args, "helm_tokenizer_vocab_size", None
            )
            helm_tokenizer_max_token_id = getattr(
                args, "helm_tokenizer_max_token_id", None
            )
            if (
                isinstance(helm_model_vocab_size, int)
                and helm_model_vocab_size > 0
            ):
                if (
                    helm_tokenizer_vocab_size is not None
                    and helm_tokenizer_vocab_size != helm_model_vocab_size
                ):
                    raise ValueError(
                        "HELM tokenizer/model vocabulary mismatch: "
                        f"tokenizer={helm_tokenizer_vocab_size}, "
                        f"model_embeddings={helm_model_vocab_size}"
                    )
                if (
                    helm_tokenizer_max_token_id is not None
                    and helm_tokenizer_max_token_id >= helm_model_vocab_size
                ):
                    raise ValueError(
                        f"HELM tokenizer emitted token ID "
                        f"{helm_tokenizer_max_token_id}, but "
                        f"'{self.helm_model_name}' has only "
                        f"{helm_model_vocab_size} embeddings"
                    )

            helm_max_positions = getattr(
                self.helm_model.config, "max_position_embeddings", None
            )
            if (
                isinstance(helm_max_positions, int)
                and args.helm_max_len > helm_max_positions
            ):
                raise ValueError(
                    f"helm_model.max_len={args.helm_max_len} exceeds "
                    f"HELM-BERT max_position_embeddings={helm_max_positions}"
                )
            # HELM-BERT is a fixed representation encoder. Only the downstream
            # fusion/prediction layers learn from its pooled output.
            self.helm_model.requires_grad_(False)
            self.helm_model.eval()

        self.projection_dim = args.cl_projection_dim
        initial_log_temp = np.log(args.cl_temperature)
        graph_hidden_size = config.hidden_size
        fused_dim = sum(
            (
                clm_hidden_size,
                graph_hidden_size if self.graph_2d_enabled else 0,
                graph_hidden_size if self.graph_3d_enabled else 0,
                helm_hidden_size,
            )
        )
        modality_hidden_sizes = {}
        if self.sequence_enabled:
            modality_hidden_sizes["sequence"] = clm_hidden_size
        if self.graph_2d_enabled:
            modality_hidden_sizes["graph2d"] = graph_hidden_size
        if self.graph_3d_enabled:
            modality_hidden_sizes["graph3d"] = graph_hidden_size
        if self.helm_enabled:
            modality_hidden_sizes["helm"] = helm_hidden_size
        self.contrastive_enabled = is_contrastive_learning_active(
            enabled=self.cl_enabled,
            intra_enabled=self.cl_intra_enabled,
            cross_enabled=self.cl_cross_enabled,
            loss_weight=args.cl_loss_weight,
            task_type=self.task_type,
            modality_count=len(modality_hidden_sizes),
            intra_weight=self.cl_intra_weight,
            cross_weight=self.cl_cross_weight,
        )
        has_within_modal_objective = bool(
            self.contrastive_enabled
            and self.cl_intra_enabled
            and self.cl_intra_weight > 0
            and modality_hidden_sizes
        )
        has_cross_modal_objective = bool(
            self.contrastive_enabled
            and self.cl_cross_enabled
            and self.cl_cross_weight > 0
            and len(modality_hidden_sizes) >= 2
        )
        self.contrastive_modalities = (
            tuple(modality_hidden_sizes) if self.contrastive_enabled else ()
        )
        self.log_temp = nn.Parameter(
            torch.ones([]) * initial_log_temp,
            requires_grad=self.contrastive_enabled,
        )

        self.intra_projection_heads = nn.ModuleDict()
        self.cross_projection_heads = nn.ModuleDict()
        if has_within_modal_objective:
            self.intra_projection_heads.update(
                {
                    name: self._make_projection_head(hidden_size)
                    for name, hidden_size in modality_hidden_sizes.items()
                }
            )
        if has_cross_modal_objective:
            self.cross_projection_heads.update(
                {
                    name: self._make_projection_head(hidden_size)
                    for name, hidden_size in modality_hidden_sizes.items()
                }
            )

        output_size = 2 if self.task_type == "classification" else 1
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.LayerNorm(config.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(config.hidden_size // 2, output_size)
        )

        self.metric_loss = MetricLoss(reduction=self.cl_loss_reduction)
        self.regression_intra_loss = RegressionContrastiveLoss(
            target_scale=self.cl_regression_target_scale,
            label_temperature=self.cl_regression_label_temperature,
        )
        self.match_loss = MatchLoss()

        # Graphormer initializes itself in GraphormerModel.__init__, while the
        # CLM already contains pretrained weights. Initialize only the heads
        # introduced by this class; calling self.apply here would overwrite
        # every pretrained Linear/Embedding/LayerNorm parameter in the CLM.
        modules_to_initialize = [self.classifier]
        if (
            self.conformer_pool is not None
            and self.conformer_pool.attention is not None
        ):
            modules_to_initialize.append(self.conformer_pool)
        if self.contrastive_enabled:
            modules_to_initialize.extend(self.intra_projection_heads.values())
            modules_to_initialize.extend(self.cross_projection_heads.values())
        for module in modules_to_initialize:
            module.apply(self._init_weights)

    def _make_projection_head(self, hidden_size):
        """Build a modality-specific projection into the shared CL space."""
        return nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, self.projection_dim),
        )

    def train(self, mode=True):
        """Keep the fixed HELM encoder in evaluation mode."""
        super().train(mode)
        if self.helm_enabled:
            self.helm_model.eval()
        return self

    def _encode_helm(self, batched_data):
        """Return the official HELM-BERT mean-pooled representation."""
        outputs = self.helm_model(
            input_ids=batched_data["helm_input_ids"],
            attention_mask=batched_data["helm_attention_mask"],
            return_dict=True,
        )
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is not None:
            return pooled

        # Compatibility fallback for a base checkpoint that exposes only token
        # states.  The official HELM-BERT pooler performs this masked mean.
        hidden_states = outputs.last_hidden_state
        attention_mask = batched_data["helm_attention_mask"]
        expanded_mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        return (hidden_states * expanded_mask).sum(dim=1) / expanded_mask.sum(
            dim=1
        ).clamp_min(torch.finfo(hidden_states.dtype).eps)

    def _encode_2d(self, batched_data):
        if self.graph_2d_model == "graphormer":
            _, pooled_output = self.graphormer_2d(batched_data, mode="2d")
        else:
            _, pooled_output = self.graphgps_2d(batched_data)
        return pooled_output

    def _encode_3d_conformers(self, batched_data):
        """Encode valid conformers independently, then pool them per molecule."""
        positions = batched_data["pos"]
        if positions.ndim == 3:
            positions = positions.unsqueeze(1)
        if positions.ndim != 4 or positions.size(-1) != 3:
            raise ValueError(
                "pos must have shape [batch, nodes, 3] or "
                f"[batch, conformers, nodes, 3], got {tuple(positions.shape)}"
            )

        batch_size, conformer_count = positions.shape[:2]
        conformer_mask = batched_data.get("conformer_mask")
        if conformer_mask is None:
            conformer_mask = torch.ones(
                (batch_size, conformer_count),
                dtype=torch.bool,
                device=positions.device,
            )
        else:
            conformer_mask = conformer_mask.to(
                device=positions.device, dtype=torch.bool
            )
            if tuple(conformer_mask.shape) != (batch_size, conformer_count):
                raise ValueError(
                    "conformer_mask must have shape "
                    f"[{batch_size}, {conformer_count}], got "
                    f"{tuple(conformer_mask.shape)}"
                )
        if not conformer_mask.any(dim=1).all():
            raise ValueError("Each sample must contain at least one valid conformer")

        if self.conformer_pool.mode == "single":
            first_valid = conformer_mask.to(torch.long).argmax(dim=1)
            conformer_mask = torch.zeros_like(conformer_mask)
            conformer_mask.scatter_(1, first_valid.unsqueeze(1), True)

        sample_indices, conformer_indices = conformer_mask.nonzero(as_tuple=True)
        shared_graph_fields = {
            "x",
            "in_degree",
            "attention_mask",
            "attn_bias",
            "node_type_edge",
            "spatial_pos",
            "edge_input",
        }
        conformer_batch = {
            key: value.index_select(0, sample_indices)
            for key, value in batched_data.items()
            if key in shared_graph_fields
        }
        conformer_batch["pos"] = positions[sample_indices, conformer_indices]
        if getattr(self, "graph_3d_model", "graphormer") == "graphormer":
            _, encoded_conformers, _, _ = self.graphormer_3d(
                conformer_batch, mode="3d"
            )
        elif self.graph_3d_model == "graphgps":
            _, encoded_conformers = self.graphgps_3d(conformer_batch)
        else:
            _, encoded_conformers = self.torchmd_et_3d(conformer_batch)

        grouped_features = encoded_conformers.new_zeros(
            batch_size, conformer_count, encoded_conformers.size(-1)
        )
        grouped_features[sample_indices, conformer_indices] = encoded_conformers
        return self.conformer_pool(grouped_features, conformer_mask)

    def _pack_training_output(
        self,
        outputs,
        metric_components,
        match_components,
        return_loss_components,
    ):
        """Normalize CL objective families independently of modality count."""
        zero = outputs.new_zeros(())
        components = {name: zero for name in CONTRASTIVE_COMPONENT_NAMES}
        components.update(metric_components)
        components.update(match_components)

        # Regression hybrid diagnostics live beside the per-modality objective
        # values, but must not be counted as extra losses.
        metric_losses = [
            metric_components[name]
            for name in CONTRASTIVE_METRIC_COMPONENTS
            if name in metric_components
        ]
        match_losses = list(match_components.values())
        within_modal_loss = (
            torch.stack([loss.float() for loss in metric_losses]).mean()
            if metric_losses
            else zero
        )
        cross_modal_loss = (
            torch.stack([loss.float() for loss in match_losses]).mean()
            if match_losses
            else zero
        )
        components["within_modal_loss"] = within_modal_loss
        components["cross_modal_loss"] = cross_modal_loss
        components["active_metric_modalities"] = zero.new_tensor(
            float(len(metric_losses))
        )
        components["active_cross_modal_pairs"] = zero.new_tensor(
            float(len(match_losses))
        )

        if metric_losses or match_losses:
            if self.cl_loss_reduction == "legacy":
                contrastive_loss = zero
                if metric_losses:
                    contrastive_loss = (
                        contrastive_loss
                        + self.cl_intra_weight
                        * torch.stack(
                            [loss.float() for loss in metric_losses]
                        ).sum()
                    )
                if match_losses:
                    contrastive_loss = (
                        contrastive_loss
                        + self.cl_cross_weight
                        * torch.stack(
                            [loss.float() for loss in match_losses]
                        ).sum()
                    )
            else:
                weighted_family_losses = []
                active_family_weights = []
                if metric_losses and self.cl_intra_weight > 0:
                    weighted_family_losses.append(
                        self.cl_intra_weight * within_modal_loss
                    )
                    active_family_weights.append(self.cl_intra_weight)
                if match_losses and self.cl_cross_weight > 0:
                    weighted_family_losses.append(
                        self.cl_cross_weight * cross_modal_loss
                    )
                    active_family_weights.append(self.cl_cross_weight)
                contrastive_loss = torch.stack(weighted_family_losses).sum() / sum(
                    active_family_weights
                )
            components["active"] = zero.new_ones(())
        else:
            contrastive_loss = zero
            components["active"] = zero

        if return_loss_components:
            return outputs, contrastive_loss, components
        return outputs, contrastive_loss

    @staticmethod
    def _binary_contrastive_masks(labels):
        """Return class masks and whether a binary SupCon batch is usable."""
        positive_mask = labels == 1
        negative_mask = labels == 0
        positive_count = int(positive_mask.sum().item())
        negative_count = int(negative_mask.sum().item())
        is_valid = (
            positive_count >= 1
            and negative_count >= 1
            and (positive_count >= 2 or negative_count >= 2)
        )
        return positive_mask, negative_mask, is_valid

    def _compute_regression_intra_loss(
        self,
        projected_features,
        targets,
        temperature,
    ):
        """Combine continuous and threshold supervision for regression CL.

        Inner weights are normalized over active objectives. This keeps the
        intra-family scale stable across modes; ``cl_intra_weight`` remains the
        overall control for the intra-family contribution.
        """
        mode = getattr(self, "cl_regression_intra_mode", "continuous")
        targets = targets.to(
            device=projected_features.device, dtype=torch.float32
        ).reshape(-1)
        if len(targets) != len(projected_features):
            raise ValueError(
                "Regression contrastive targets must contain one value per "
                "feature row"
            )
        if not torch.isfinite(targets).all():
            raise ValueError("Regression contrastive targets must be finite")
        weighted_losses = []
        active_weights = []
        diagnostics = {}

        if mode in {"continuous", "hybrid"}:
            continuous_loss, continuous_is_active = self.regression_intra_loss(
                projected_features,
                targets,
                temperature=temperature,
                return_active=True,
            )
            if continuous_is_active:
                diagnostics["continuous"] = continuous_loss
                continuous_weight = float(
                    getattr(self, "cl_regression_continuous_weight", 1.0)
                )
                weighted_losses.append(continuous_weight * continuous_loss)
                active_weights.append(continuous_weight)

        if mode in {"threshold", "hybrid"}:
            threshold = float(getattr(self, "cl_regression_threshold", -5.5))
            binary_targets = (targets.reshape(-1) >= threshold).to(torch.long)
            positive_mask, negative_mask, threshold_is_active = (
                self._binary_contrastive_masks(binary_targets)
            )
            if threshold_is_active:
                threshold_loss = self.metric_loss(
                    projected_features[positive_mask],
                    projected_features[negative_mask],
                    temperature=temperature,
                )
                diagnostics["threshold"] = threshold_loss
                threshold_weight = float(
                    getattr(self, "cl_regression_threshold_weight", 0.25)
                )
                weighted_losses.append(threshold_weight * threshold_loss)
                active_weights.append(threshold_weight)

        if not weighted_losses:
            return projected_features.new_zeros(()), False, diagnostics
        combined_loss = torch.stack(weighted_losses).sum() / sum(active_weights)
        return combined_loss, True, diagnostics

    def _compute_contrastive_components(
        self,
        modality_features,
        targets,
        temperature,
    ):
        """Compute within-modality and all-pairs cross-modal objectives."""
        metric_components = {}
        match_components = {}
        continuous_diagnostics = []
        threshold_diagnostics = []

        if self.task_type == "classification" and self.intra_projection_heads:
            positive_mask, negative_mask, metric_batch_is_valid = (
                self._binary_contrastive_masks(targets)
            )
            if metric_batch_is_valid:
                for name, features in modality_features.items():
                    if name not in self.intra_projection_heads:
                        continue
                    projection = self.intra_projection_heads[name]
                    metric_components[f"{name}_metric_loss"] = self.metric_loss(
                        projection(features[positive_mask]),
                        projection(features[negative_mask]),
                        temperature=temperature,
                    )
        elif self.task_type == "regression" and self.intra_projection_heads:
            for name, features in modality_features.items():
                if name not in self.intra_projection_heads:
                    continue
                loss, is_active, diagnostics = self._compute_regression_intra_loss(
                    self.intra_projection_heads[name](features),
                    targets,
                    temperature,
                )
                if is_active:
                    metric_components[f"{name}_metric_loss"] = loss
                if "continuous" in diagnostics:
                    continuous_diagnostics.append(diagnostics["continuous"])
                if "threshold" in diagnostics:
                    threshold_diagnostics.append(diagnostics["threshold"])
            if continuous_diagnostics:
                metric_components["within_modal_continuous_loss"] = torch.stack(
                    continuous_diagnostics
                ).mean()
            if threshold_diagnostics:
                metric_components["within_modal_threshold_loss"] = torch.stack(
                    threshold_diagnostics
                ).mean()

        cross_features = modality_features
        if (
            self.task_type == "classification"
            and self.cl_cross_modal_scope == "positive"
        ):
            positive_mask = targets == 1
            cross_features = {
                name: features[positive_mask]
                for name, features in modality_features.items()
            }

        if self.cross_projection_heads and cross_features:
            cross_sample_count = len(next(iter(cross_features.values())))
            if cross_sample_count >= 2:
                active_names = [
                    name
                    for name in CONTRASTIVE_MODALITIES
                    if name in cross_features
                    and name in self.cross_projection_heads
                ]
                projected_cross_features = {
                    name: self.cross_projection_heads[name](
                        cross_features[name]
                    )
                    for name in active_names
                }
                for left_name, right_name in combinations(active_names, 2):
                    component_name = f"{left_name}_{right_name}_match_loss"
                    match_components[component_name] = self.match_loss(
                        projected_cross_features[left_name],
                        projected_cross_features[right_name],
                        temperature=temperature,
                        match_type="graph",
                    )
        return metric_components, match_components

    def forward(self, batched_data, return_loss_components=False):
        fused_features = []
        modality_features = {}
        if self.sequence_enabled:
            clm_outputs = self.clm(
                input_ids=batched_data["input_ids"],
                attention_mask=batched_data["attention_mask_clm"],
            )
            clm_embeddings = clm_outputs.last_hidden_state
            attention_mask = batched_data["attention_mask_clm"]
            mask_expanded = attention_mask.unsqueeze(-1).to(
                clm_embeddings.dtype
            )
            sum_embeddings = torch.sum(clm_embeddings * mask_expanded, 1)
            sum_mask = mask_expanded.sum(1).clamp_min(1.0)
            clm_feat = sum_embeddings / sum_mask
            fused_features.append(clm_feat)
            modality_features["sequence"] = clm_feat

        if self.graph_2d_enabled:
            graph_2d = self._encode_2d(batched_data)
            fused_features.append(graph_2d)
            modality_features["graph2d"] = graph_2d
        if self.graph_3d_enabled:
            graph_3d = self._encode_3d_conformers(batched_data)
            fused_features.append(graph_3d)
            modality_features["graph3d"] = graph_3d
        if self.helm_enabled:
            with torch.no_grad():
                helm_feat = self._encode_helm(batched_data)
            fused_features.append(helm_feat)
            modality_features["helm"] = helm_feat

        fused_feat = torch.cat(fused_features, dim=1)
        outputs = self.classifier(fused_feat)
        if self.task_type == "regression":
            outputs = outputs.squeeze(-1)

        if not self.training:
            return outputs

        if not self.contrastive_enabled:
            return self._pack_training_output(
                outputs, {}, {}, return_loss_components
            )

        temperature = torch.exp(self.log_temp).clamp(min=1e-2, max=100.0)
        metric_components, match_components = self._compute_contrastive_components(
            modality_features,
            batched_data["target"],
            temperature,
        )
        return self._pack_training_output(
            outputs,
            metric_components,
            match_components,
            return_loss_components,
        )
