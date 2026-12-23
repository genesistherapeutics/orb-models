"""Pyg implementation of Graph Net Simulator."""

import typing
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from orb_models.common.atoms.batch.abstract_batch import AbstractAtomBatch
from orb_models.common.atoms.batch.graph_batch import AtomGraphs
from orb_models.common.models import base, segment_ops
from orb_models.common.models.angular import SphericalHarmonics, UnitVector
from orb_models.common.models.embedding import AtomEmbedding, AtomEmbeddingBag
from orb_models.common.models.fast_ops import (
    gated_dual_scatter_cat,
    try_fused_bessel_sh_outer_cutoff,
    try_fused_edge_mlp,
    try_fused_mlp_and_norm,
)
from orb_models.common.models.nn_util import (
    ChargeSpinConditioner,
    build_mlp,
    get_cutoff,
    mlp_and_layer_norm,
)

ConditioningType = Literal["additive", "concatenative", "none"]


class Encoder(nn.Module):
    r"""Graph network encoder. Encode nodes and edges states to an MLP.

    The Encode: :math: `\mathcal{X} \rightarrow \mathcal{G}` embeds the
    particle-based state representation, :math: `\mathcal{X}`, as a latent graph, :math:
    `G^0 = encoder(\mathcal{X})`, where :math: `G = (V, E, u), v_i \in V`, and
    :math: `e_{i,j} in E`.
    """

    def __init__(
        self,
        num_node_in_features: int,
        num_edge_in_features: int,
        latent_dim: int,
        num_mlp_layers: int,
        mlp_hidden_dim: int,
        checkpoint: str | None = None,
        activation: str = "ssp",
        mlp_norm: str = "layer_norm",
    ):
        """Graph Network Simulator Encoder.

        Args:
            num_node_in_features (int): Number of node input features.
            num_edge_in_features (int): Number of edge input featuers.
            latent_dim (int): Latent size for encoder
            num_mlp_layers (int): Number of mlp layers.
            mlp_hidden_dim (int): MLP hidden dimension size.
            checkpoint (Optional[str]): Whether or not to use recomputation checkpoint.
                None (no checkpointing), 'reentrant' or 'non-reentrant'.
            activation (str): Activation function to use.
            layer_norm (str): Normalization layer to use in the MLP.
        """
        super().__init__()

        # Encode node features with MLP
        self._node_fn = mlp_and_layer_norm(
            num_node_in_features,
            latent_dim,
            mlp_hidden_dim,
            num_mlp_layers,
            checkpoint=checkpoint,
            activation=activation,
            mlp_norm=mlp_norm,
        )
        # Encode edge features with MLP
        self._edge_fn = mlp_and_layer_norm(
            num_edge_in_features,
            latent_dim,
            mlp_hidden_dim,
            num_mlp_layers,
            checkpoint=checkpoint,
            activation=activation,
            mlp_norm=mlp_norm,
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        *,
        precomputed_nodes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass to encode node and edge features."""
        if precomputed_nodes is not None:
            encoded_nodes = precomputed_nodes
        else:
            fused_nodes = try_fused_mlp_and_norm(
                self._node_fn, node_features, training=self.training
            )
            encoded_nodes = self._node_fn(node_features) if fused_nodes is None else fused_nodes
        fused_edges = try_fused_mlp_and_norm(self._edge_fn, edge_features, training=self.training)
        encoded_edges = self._edge_fn(edge_features) if fused_edges is None else fused_edges
        return encoded_nodes, encoded_edges


class AttentionInteractionNetwork(nn.Module):
    """Attention Interaction Network."""

    def __init__(
        self,
        latent_dim: int,
        num_mlp_layers: int,
        mlp_hidden_dim: int,
        attention_gate: Literal["sigmoid", "softmax"] = "sigmoid",
        conditioning: ConditioningType | tuple[ConditioningType, ConditioningType] = "none",
        distance_cutoff: bool = False,
        checkpoint: str | None = None,
        activation: str = "ssp",
        mlp_norm: str = "layer_norm",
        dropout: float | None = None,
    ):
        """Interaction network, similar to an MPNN.

        This version uses attention to aggregate features from neighbors.
        Additionally, it uses both the sent and recieved features to update
        the node features, as opposed to just the received features.

        Args:
            latent_dim (int): The size of the input and output features.
            num_mlp_layers (int): Number of MLP layers.
            mlp_hidden_dim (int): MLP hidden dimension size.
            attention_gate (Literal["sigmoid", "softmax"]): Which attention gate to use.
            conditioning (Tuple[ConditioningType, ConditioningType]):
                What type of conditioning to use for (nodes, edges).
            distance_cutoff (bool): Whether or not to use a distance cutoff for attention
                to smooth the distribution.
            checkpoint (bool): Whether or not to use recomputation checkpoint.
                None (no checkpointing), 'reentrant' or 'non-reentrant'.
            activation (str): Activation function to use.
            mlp_norm (str): Normalization layer to use in the MLP.
            dropout (float): Dropout rate to use in the MLP.
        """
        super().__init__()
        if isinstance(conditioning, tuple):
            self._node_cond, self._edge_cond = conditioning
        else:
            self._node_cond, self._edge_cond = conditioning, conditioning

        assert self._node_cond in typing.get_args(ConditioningType)
        assert self._edge_cond in typing.get_args(ConditioningType)

        # Get the dimension of the conditioning features for the MLPs
        node_mlp_cond_dim = latent_dim if self._node_cond == "concatenative" else 0
        edge_mlp_cond_dim = latent_dim if self._edge_cond == "concatenative" else 0

        self._node_mlp = mlp_and_layer_norm(
            latent_dim * 3 + node_mlp_cond_dim,
            latent_dim,
            mlp_hidden_dim,
            num_mlp_layers,
            checkpoint=checkpoint,
            activation=activation,
            mlp_norm=mlp_norm,
            dropout=dropout,
        )
        self._edge_mlp = mlp_and_layer_norm(
            latent_dim * 3 + edge_mlp_cond_dim + 2 * node_mlp_cond_dim,
            latent_dim,
            mlp_hidden_dim,
            num_mlp_layers,
            checkpoint=checkpoint,
            activation=activation,
            mlp_norm=mlp_norm,
            dropout=dropout,
        )

        self._receive_attn = nn.Linear(latent_dim + edge_mlp_cond_dim, 1)
        self._send_attn = nn.Linear(latent_dim + edge_mlp_cond_dim, 1)

        if self._node_cond != "none":
            self._cond_node_proj = nn.Linear(latent_dim, latent_dim)
        if self._edge_cond != "none":
            self._cond_edge_proj = nn.Linear(latent_dim, latent_dim)

        self._distance_cutoff = distance_cutoff
        self._attention_gate = attention_gate
        self.latent_dim = latent_dim

    @property
    def conditioning_type(self) -> tuple[ConditioningType, ConditioningType]:
        """The type of conditioning used by the interaction network."""
        return self._node_cond, self._edge_cond

    def _combined_attn_logits(self, edges: torch.Tensor) -> torch.Tensor:
        """Compute [receive_logit, send_logit] in a single Linear projection."""
        wr, br = self._receive_attn.weight, self._receive_attn.bias
        ws, bs = self._send_attn.weight, self._send_attn.bias
        if wr.requires_grad or ws.requires_grad or (br is not None and br.requires_grad):
            w_both = torch.cat([wr, ws], dim=0)
            b_both = torch.cat([br, bs], dim=0) if (br is not None and bs is not None) else None
            return F.linear(edges, w_both, b_both)

        key = (wr.data_ptr(), wr._version, ws.data_ptr(), ws._version, wr.dtype, wr.device)
        cached = self.__dict__.get("_fast_attn_wb")
        if cached is None or cached[0] != key:
            w_both = torch.cat([wr, ws], dim=0).contiguous()
            b_both = (
                torch.cat([br, bs], dim=0).contiguous()
                if (br is not None and bs is not None)
                else None
            )
            cached = (key, (w_both, b_both))
            self.__dict__["_fast_attn_wb"] = cached
        w_both, b_both = cached[1]
        return F.linear(edges, w_both, b_both)

    def _algebraic_edge_mlp(
        self,
        edges: torch.Tensor,
        nodes: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        csr_info: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run _edge_mlp using node-first projection when applicable."""
        updated = try_fused_edge_mlp(
            self._edge_mlp,
            edges,
            nodes,
            senders,
            receivers,
            training=self.training,
            csr_info=csr_info,
        )
        if updated is not None:
            return updated

        mlp = self._edge_mlp[0]
        d_edge = edges.shape[1]
        if (
            type(mlp) is nn.Sequential
            and len(mlp) >= 2
            and isinstance(mlp[0], nn.Linear)
            and nodes.shape[1] == d_edge
            and mlp[0].weight.shape[1] == 3 * d_edge
        ):
            w0 = mlp[0].weight
            b0 = mlp[0].bias
            h_edge = F.linear(edges, w0[:, :d_edge], b0)
            w_sr = torch.cat([w0[:, d_edge : 2 * d_edge], w0[:, 2 * d_edge :]], dim=0)
            node_sr = F.linear(nodes, w_sr)
            h_dim = w0.shape[0]
            h = h_edge + node_sr[senders, :h_dim] + node_sr[receivers, h_dim:]
            for sub in list(mlp.children())[1:]:
                h = sub(h)
            return self._edge_mlp[1](h)

        edge_features = torch.cat([edges, nodes[senders], nodes[receivers]], dim=1)
        return self._edge_mlp(edge_features)

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        cutoff: torch.Tensor,
        cond_nodes: torch.Tensor | None = None,
        cond_edges: torch.Tensor | None = None,
        node_batch_index: torch.Tensor | None = None,
        csr_info: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run interaction network forward pass.

        Args:
            nodes: Node features tensor [num_nodes, hidden_dim]
            edges: Edge features tensor [num_edges, hidden_dim]
            senders: Sender node indices [num_edges]
            receivers: Receiver node indices [num_edges]
            cutoff: Edge cutoff values [num_edges, 1]
            cond_nodes: Optional conditioning for nodes ([num_nodes, D] or [num_systems, D])
            cond_edges: Optional conditioning for edges
            node_batch_index: Optional node-to-system index when cond_nodes is system-level

        Returns:
            Tuple of (updated_nodes, updated_edges)
        """
        # Condition on nodes (project at system level first if cond_nodes is [B, D])
        if cond_nodes is not None and self._node_cond != "none":
            proj_cond = self._cond_node_proj(cond_nodes)
            if self._node_cond == "additive":
                if (
                    proj_cond.shape[0] != nodes.shape[0]
                    and proj_cond.shape[0] != 1
                    and node_batch_index is not None
                ):
                    proj_cond = proj_cond[node_batch_index]
                nodes = nodes + proj_cond
            elif self._node_cond == "concatenative":
                if proj_cond.shape[0] != nodes.shape[0] and node_batch_index is not None:
                    proj_cond = proj_cond[node_batch_index]
                nodes = torch.cat([nodes, proj_cond], dim=-1)

        # Condition on edges
        if self._edge_cond == "additive":
            if cond_edges is not None:
                edges = edges + self._cond_edge_proj(cond_edges)
        elif self._edge_cond == "concatenative" and cond_edges is not None:
            edges = torch.cat([edges, self._cond_edge_proj(cond_edges)], dim=-1)

        cutoff_2d = cutoff.unsqueeze(-1) if cutoff.dim() == 1 else cutoff

        if self._attention_gate == "softmax":
            num_segments = nodes.shape[0]
            receive_attn = segment_ops.segment_softmax(
                self._receive_attn(edges),
                receivers,
                num_segments,
                weights=cutoff_2d if self._distance_cutoff else None,
            )
            send_attn = segment_ops.segment_softmax(
                self._send_attn(edges),
                senders,
                num_segments,
                weights=cutoff_2d if self._distance_cutoff else None,
            )
            if self._distance_cutoff:
                receive_attn = receive_attn * cutoff_2d
                send_attn = send_attn * cutoff_2d

            updated_edges = self._algebraic_edge_mlp(edges, nodes, senders, receivers)
            sent_attributes = segment_ops.segment_sum(
                updated_edges * send_attn, senders, nodes.shape[0]
            )
            received_attributes = segment_ops.segment_sum(
                updated_edges * receive_attn, receivers, nodes.shape[0]
            )
            node_features = torch.cat([nodes, received_attributes, sent_attributes], dim=1)
        else:
            attn_logits = self._combined_attn_logits(edges)
            updated_edges = self._algebraic_edge_mlp(
                edges, nodes, senders, receivers, csr_info=csr_info
            )
            node_features = gated_dual_scatter_cat(
                nodes,
                updated_edges,
                attn_logits,
                cutoff_2d if self._distance_cutoff else None,
                senders,
                receivers,
                training=self.training,
                csr_info=csr_info,
            )

        updated_nodes = try_fused_mlp_and_norm(
            self._node_mlp, node_features, training=self.training
        )
        if updated_nodes is None:
            updated_nodes = self._node_mlp(node_features)

        # Remove the conditioning features, if using concatenation
        if self._node_cond == "concatenative":
            nodes = nodes[:, : self.latent_dim]
        if self._edge_cond == "concatenative":
            edges = edges[:, : self.latent_dim]

        nodes = nodes + updated_nodes
        edges = edges + updated_edges

        return nodes, edges


class Decoder(nn.Module):
    r"""The Decoder.

    :math: `\mathcal{G} \rightarrow \mathcal{Y}` extracts the
    dynamics information from the nodes of the final latent graph,
    :math: `y_i = \delta v (v_i^M)`
    """

    def __init__(
        self,
        num_node_in: int,
        num_node_out: int,
        num_mlp_layers: int,
        mlp_hidden_dim: int,
        checkpoint: str | None = None,
        activation: str = "ssp",
    ):
        """The decoder of the GNS.

        Args:
            num_node_in (int): Number of input nodes features.
            num_node_out (int): Number of output node features.
            num_mlp_layers (int): Number of MLP layers.
            mlp_hidden_dim (int): MLP hidden dimension.
            checkpoint (Optional[str]): Whether or not to use recomputation checkpoint.
                None (no checkpointing), 'reentrant' or 'non-reentrant'.
            activation (str): Activation function to use.
        """
        super().__init__()
        seq = OrderedDict(
            {
                "mlp": build_mlp(
                    num_node_in,
                    [mlp_hidden_dim for _ in range(num_mlp_layers)],
                    num_node_out,
                    activation=activation,
                    checkpoint=checkpoint,
                )
            }
        )
        self.node_fn = nn.Sequential(seq)

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        """Forward pass to decode node features."""
        return self.node_fn(nodes)


class MoleculeGNS(base.ModelMixin):
    """GNS that works on molecular data."""

    _deprecated_args = [
        "noise_scale",
        "add_virtual_node",
        "self_cond",
        "interactions",
        "num_node_in_features",
        "num_edge_in_features",
        "conditioning_encoder",
        "conditioning",
    ]

    def __init__(
        self,
        latent_dim: int,
        num_message_passing_steps: int,
        num_mlp_layers: int,
        mlp_hidden_dim: int,
        rbf_transform: Callable,
        angular_transform: Callable | None = None,
        outer_product_with_cutoff: bool = False,
        use_embedding: bool = False,  # atom type embedding
        expects_atom_type_embedding: bool = False,
        interaction_params: dict[str, Any] | None = None,
        num_node_out_features: int = 3,
        extra_embed_dims: int | tuple[int, int] = 0,
        node_feature_names: list[str] | None = None,
        edge_feature_names: list[str] | None = None,
        conditioner: Callable | None = None,
        conditioning_type: ConditioningType = "additive",
        checkpoint: str | None = None,
        activation="ssp",
        mlp_norm: str = "layer_norm",
        **kwargs,
    ) -> None:
        """Initializes the molecular GNS.

        Args:
            latent_dim (int): Latent dimension of processor.
            num_message_passing_steps (int): Number of message passing steps.
            num_mlp_layers (int): Number of MLP layers.
            mlp_hidden_dim (int): MLP hidden dimension.
            rbf_transform (Callable): A function that takes in edge lengths and returns
                a tensor of RBF features.
            angular_transform (Callable): A function that takes in edge vectors and
                returns a tensor of angular features.
            outer_product_with_cutoff (bool): Create initial edge embeddings via
                an outer product of rbf and angular embeddings and a envelope cutoff.
            use_embedding: Whether to embed atom types using an embedding table or embedding bag.
            expects_atom_type_embedding (bool): Whether or not the model expects the input
                to be pre-embedded. This is used for atom type models, because the one-hot
                embedding is noised, rather than being explicitly one-hot.
            interaction_params (Optional[Dict[str, Any]]): Additional parameters
                to pass to the interaction network.
            num_node_out_features (int): Number output nodes features.
            extra_embed_dims (Union[int, Tuple[int, int]]): Number of extra embedding dimensions to use.
                If an int, both the node and edge embeddings will have this number of extra dims.
                If a tuple, then it is interpreted as [extra_node_embed_dim, extra_edge_embed_dim].
            node_feature_names (List[str]): Which tensors from batch.node_features to
                concatenate to form the initial node latents. Note: These are "extra"
                features - we assume the base atomic number representation is already included.
            edge_feature_names (List[str]): Which tensors from batch.edge_features to
                concatenate to form the initial edge latents. Note: These are "extra"
                features - we assume the base edge vector features are already included.
            conditioner (Optional[Callable]): A conditioner module that takes in a batch and returns
                conditioning features for nodes and edges. The conditioner should have attributes
                `emits_node_embs` and `emits_edge_embs` that indicate what it returns.
            conditioning_type (ConditioningType): 'Additive' / 'Concatenative' / 'None'
            checkpoint (bool): Whether or not to use checkpointing.
            activation (str): Activation function to use.
            mlp_norm (str): Normalization layer to use in the MLP.
        """
        super().__init__()

        kwargs = {k: v for k, v in kwargs.items() if k not in self._deprecated_args}
        if kwargs:
            raise ValueError(
                f"The following kwargs are not arguments to MoleculeGNS: {kwargs.keys()}"
            )

        self.latent_dim = latent_dim
        self.node_feature_names = node_feature_names or []
        self.edge_feature_names = edge_feature_names or []
        self.num_message_passing_steps = num_message_passing_steps

        # Edge embedding
        self.outer_product_with_cutoff = outer_product_with_cutoff
        self.rbf_transform = rbf_transform
        if angular_transform is None:
            angular_transform = UnitVector()
        self.angular_transform = angular_transform
        if self.outer_product_with_cutoff:
            self.edge_embed_size = rbf_transform.num_bases * angular_transform.dim  # type: ignore
        else:
            if hasattr(rbf_transform, "num_bases"):
                num_bases = rbf_transform.num_bases
            else:
                num_bases = rbf_transform.keywords["num_bases"]  # type: ignore
            self.edge_embed_size = num_bases + angular_transform.dim  # type: ignore

        # Node embedding
        self.expects_atom_type_embedding = expects_atom_type_embedding
        self.use_embedding = use_embedding
        if self.use_embedding:
            self.node_embed_size = latent_dim
            if self.expects_atom_type_embedding:
                self.atom_emb = AtomEmbeddingBag(self.node_embed_size, 118)
            else:
                self.atom_emb = AtomEmbedding(self.node_embed_size, 118)  # type: ignore
        else:
            self.node_embed_size = 118
        if isinstance(extra_embed_dims, int):
            extra_embed_dims = (extra_embed_dims, extra_embed_dims)  # type: ignore

        # Conditioning
        if conditioner is not None:
            node_conditioning = conditioning_type if conditioner.emits_node_embs else "none"  # type: ignore
            edge_conditioning = conditioning_type if conditioner.emits_edge_embs else "none"  # type: ignore
            self.conditioner: Callable | None = conditioner
        else:
            node_conditioning, edge_conditioning = "none", "none"
            self.conditioner = None

        self._encoder = Encoder(
            num_node_in_features=self.node_embed_size + extra_embed_dims[0],
            num_edge_in_features=self.edge_embed_size + extra_embed_dims[1],
            latent_dim=latent_dim,
            num_mlp_layers=num_mlp_layers,
            mlp_hidden_dim=mlp_hidden_dim,
            checkpoint=checkpoint,
            activation=activation,
            mlp_norm=mlp_norm,
        )
        self.gnn_stacks = nn.ModuleList(
            [
                AttentionInteractionNetwork(
                    latent_dim=latent_dim,
                    num_mlp_layers=num_mlp_layers,
                    mlp_hidden_dim=mlp_hidden_dim,
                    conditioning=(node_conditioning, edge_conditioning),
                    **(interaction_params or {}),
                    checkpoint=checkpoint,
                    activation=activation,
                    mlp_norm=mlp_norm,
                )
                for _ in range(self.num_message_passing_steps)
            ]
        )
        self._decoder = Decoder(
            num_node_in=latent_dim,
            num_node_out=num_node_out_features,
            num_mlp_layers=num_mlp_layers,
            mlp_hidden_dim=mlp_hidden_dim,
            checkpoint=checkpoint,
            activation=activation,
        )

    def forward(self, batch: AtomGraphs, *, decode: bool = True) -> dict[str, torch.Tensor]:
        """Encode a graph using molecular GNS.

        Args:
            batch: Input molecular graph
            decode: Whether to run the direct position/noise decoder MLP.

        Returns:
            Dictionary containing node_features, edge_features, and (when decode=True) pred.
        """
        vectors = batch.edge_features["vectors"]
        fused_edge_out = None
        if self.outer_product_with_cutoff and not [
            k for k in self.edge_feature_names if k != "feat"
        ]:
            fused_edge_out = try_fused_bessel_sh_outer_cutoff(
                vectors,
                self.rbf_transform,
                self.angular_transform,
                training=self.training,
            )
        if fused_edge_out is not None:
            edge_features, lengths, cutoff = fused_edge_out
        else:
            lengths = vectors.norm(dim=1)
            cutoff = get_cutoff(lengths)
            edge_features = self.featurize_edges(batch, lengths=lengths, cutoff=cutoff)
        precomputed_nodes = (
            getattr(batch, "_precomputed_encoded_nodes", None) if not self.training else None
        )
        node_features = (
            edge_features if precomputed_nodes is not None else self.featurize_nodes(batch)
        )
        node_batch_index = None
        if self.conditioner is not None:
            precomputed_cond = (
                getattr(batch, "_precomputed_cond_nodes", None) if not self.training else None
            )
            if precomputed_cond is not None:
                cond_nodes = precomputed_cond
                cond_edges = None
                node_batch_index = batch.node_batch_index.to(device=edge_features.device)
            elif (
                isinstance(self.conditioner, ChargeSpinConditioner)
                and self.conditioner.emits_node_embs
                and not self.conditioner.emits_edge_embs
            ):
                cond_nodes = self.conditioner.forward_system(batch)
                cond_edges = None
                node_batch_index = batch.node_batch_index.to(device=node_features.device)
            else:
                cond_nodes, cond_edges = self.conditioner(batch)
        else:
            cond_nodes, cond_edges = None, None

        csr_info = None
        if (
            not self.training
            and edge_features.is_cuda
            and getattr(batch, "_neighbor_ptr", None) is not None
            and not torch.compiler.is_compiling()
        ):
            from orb_models.forcefield.inference._md_fast_state import ensure_batch_csr_transpose

            csr_info = ensure_batch_csr_transpose(batch)

        # Encode
        nodes, edges = self._encoder(
            node_features, edge_features, precomputed_nodes=precomputed_nodes
        )

        # Process through interaction networks
        for gnn in self.gnn_stacks:
            nodes, edges = gnn(
                nodes,
                edges,
                batch.senders,
                batch.receivers,
                cutoff,
                cond_nodes=cond_nodes,
                cond_edges=cond_edges,
                node_batch_index=node_batch_index,
                csr_info=csr_info,
            )

        out: dict[str, torch.Tensor] = {
            "node_features": nodes,
            "edge_features": edges,
            "_edge_lengths": lengths,
        }
        if decode:
            out["pred"] = self._decoder(nodes)
        return out

    def featurize_nodes(self, batch: AtomGraphs) -> torch.Tensor:
        """Featurize the nodes of a graph."""
        if self.use_embedding:
            atomic_embedding = self.atom_emb(batch)
        else:
            # Avoid getters because torch.compile can't handle them.
            atomic_embedding = batch.node_features["atomic_numbers_embedding"]

        # Exclusion of 'feat' is for backward compatibility with old code
        feature_names = [k for k in self.node_feature_names if k != "feat"]
        if not feature_names:
            return atomic_embedding
        return torch.cat(
            [atomic_embedding, *[batch.node_features[k] for k in feature_names]], dim=-1
        )

    def featurize_edges(
        self,
        batch: AtomGraphs,
        *,
        lengths: torch.Tensor | None = None,
        cutoff: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Featurize the edges of a graph."""
        vectors = batch.edge_features["vectors"]
        if lengths is None:
            lengths = vectors.norm(dim=1)

        if (
            isinstance(self.angular_transform, SphericalHarmonics)
            and self.angular_transform.normalize
        ):
            r_hat = vectors / lengths.clamp_min(1e-12).unsqueeze(1)
            angular_embedding = self.angular_transform(r_hat, is_normalized=True)
        else:
            angular_embedding = self.angular_transform(vectors)  # (nedges, x)
        rbfs = self.rbf_transform(lengths)  # (nedges, y)

        if self.outer_product_with_cutoff:
            if cutoff is None:
                cutoff = get_cutoff(lengths)
            # (nedges, x, y)
            outer_product = rbfs[:, :, None] * angular_embedding[:, None, :]
            # (nedges, x * y)
            edge_features = cutoff * outer_product.view(vectors.shape[0], self.edge_embed_size)
        else:
            edge_features = torch.cat([rbfs, angular_embedding], dim=1)

        # For backwards compatibility, exclude 'feat'
        feature_names = [k for k in self.edge_feature_names if k != "feat"]
        if not feature_names:
            return edge_features
        return torch.cat([edge_features, *[batch.edge_features[k] for k in feature_names]], dim=-1)

    def loss(self, batch: AbstractAtomBatch) -> base.ModelOutput:
        """Loss function for molecular GNS. NOTE: this is rarely used directly."""
        assert isinstance(batch, AtomGraphs), f"Expected AtomGraphs, got {type(batch)}"
        out = self(batch)
        if batch.node_targets is not None:
            assert "noise_target" in batch.node_targets
            noise_target = batch.node_targets["noise_target"]
            position_loss = torch.mean(
                (out["pred"] - noise_target) ** 2,
            )
            loss = torch.tensor(0).type_as(position_loss)
            loss += position_loss
            metric_kwargs = {"position_loss": position_loss}
        else:
            raise ValueError("Noise scale is None - loss not supported.")

        return base.ModelOutput(loss=loss, log=dict(loss=loss, **metric_kwargs))
