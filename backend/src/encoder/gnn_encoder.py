"""
Graph Neural Network Encoder

Encodes proof graphs using GAT or Graphormer to capture goal + subgoal dependencies.
Transforms proof structure into latent representations for downstream tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, TransformerConv, global_mean_pool
from torch_geometric.data import Data, Batch
from typing import List, Dict, Optional, Tuple, Any
import logging

from ..utils.logger import ai_logger


class ProofGraphEncoder(nn.Module):
    """GNN encoder for proof graph representations"""
    
    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 128,
        output_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        model_type: str = "gat"  # "gat" or "graphormer"
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.model_type = model_type
        
        # Node feature encoder (text embeddings)
        self.node_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Edge feature encoder
        self.edge_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # GNN layers
        self.gnn_layers = nn.ModuleList()
        
        if model_type == "gat":
            for i in range(num_layers):
                in_channels = hidden_dim if i == 0 else hidden_dim
                self.gnn_layers.append(
                    GATConv(
                        in_channels=in_channels,
                        out_channels=hidden_dim,
                        heads=num_heads,
                        concat=True,
                        dropout=dropout
                    )
                )
        elif model_type == "graphormer":
            for i in range(num_layers):
                in_channels = hidden_dim if i == 0 else hidden_dim * num_heads
                self.gnn_layers.append(
                    TransformerConv(
                        in_channels=in_channels,
                        out_channels=hidden_dim,
                        heads=num_heads,
                        dropout=dropout,
                        edge_dim=hidden_dim
                    )
                )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim * num_heads, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through the GNN encoder
        
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge attributes [num_edges, edge_dim]
            batch: Batch indices [num_nodes]
            
        Returns:
            Graph-level embeddings [num_graphs, output_dim]
        """
        # Encode node features
        h = self.node_encoder(x)
        
        # Encode edge features if provided
        if edge_attr is not None:
            edge_attr = self.edge_encoder(edge_attr)
        
        # Apply GNN layers
        for gnn_layer in self.gnn_layers:
            if self.model_type == "gat":
                h = gnn_layer(h, edge_index)
            else:  # graphormer
                h = gnn_layer(h, edge_index, edge_attr)
            
            h = F.relu(h)
            h = F.dropout(h, p=0.1, training=self.training)
        
        # Global pooling to get graph-level representations
        if batch is not None:
            graph_embeddings = global_mean_pool(h, batch)
        else:
            graph_embeddings = torch.mean(h, dim=0, keepdim=True)
        
        # Project to final output dimension
        output = self.output_projection(graph_embeddings)
        
        return output
    
    def encode_proof_graph(
        self,
        proof_graph: Dict[str, Any],
        node_embeddings: torch.Tensor,
        edge_embeddings: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode a proof graph into a latent representation
        
        Args:
            proof_graph: Dictionary containing graph structure
            node_embeddings: Pre-computed node embeddings
            edge_embeddings: Pre-computed edge embeddings
            
        Returns:
            Latent representation of the proof graph
        """
        # Convert graph structure to tensors
        edge_index = self._graph_to_edge_index(proof_graph)
        batch = self._get_batch_indices(proof_graph)
        
        # Forward pass
        embeddings = self.forward(
            x=node_embeddings,
            edge_index=edge_index,
            edge_attr=edge_embeddings,
            batch=batch
        )
        
        return embeddings
    
    def _graph_to_edge_index(self, proof_graph: Dict[str, Any]) -> torch.Tensor:
        """Convert proof graph to edge index tensor"""
        edges = []
        
        for node_id, node_data in proof_graph.get("nodes", {}).items():
            for neighbor_id in node_data.get("neighbors", []):
                edges.append([int(node_id), int(neighbor_id)])
        
        if not edges:
            return torch.empty((2, 0), dtype=torch.long)
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        return edge_index
    
    def _get_batch_indices(self, proof_graph: Dict[str, Any]) -> torch.Tensor:
        """Get batch indices for graph-level pooling"""
        num_nodes = len(proof_graph.get("nodes", {}))
        return torch.zeros(num_nodes, dtype=torch.long)


class ProofGraphBuilder:
    """Builds proof graphs from planning results"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def build_proof_graph(
        self,
        planning_result: Dict[str, Any],
        node_embeddings: List[torch.Tensor]
    ) -> Dict[str, Any]:
        """
        Build a proof graph from planning results
        
        Args:
            planning_result: Result from proof planning
            node_embeddings: Embeddings for each subgoal
            
        Returns:
            Proof graph structure
        """
        graph = {
            "nodes": {},
            "edges": [],
            "node_embeddings": node_embeddings
        }
        
        # Add nodes (subgoals)
        for i, subgoal in enumerate(planning_result.get("subgoals", [])):
            graph["nodes"][str(i)] = {
                "id": i,
                "statement": subgoal.get("statement", ""),
                "type": subgoal.get("type", "unknown"),
                "complexity": subgoal.get("complexity", 3),
                "embedding": node_embeddings[i] if i < len(node_embeddings) else None,
                "neighbors": []
            }
        
        # Add edges (dependencies)
        dependencies = planning_result.get("dependencies", [])
        for from_id, to_id in dependencies:
            from_str, to_str = str(from_id), str(to_id)
            
            if from_str in graph["nodes"] and to_str in graph["nodes"]:
                graph["nodes"][from_str]["neighbors"].append(to_str)
                graph["edges"].append({
                    "from": from_id,
                    "to": to_id,
                    "type": "dependency"
                })
        
        return graph
    
    def compute_edge_embeddings(
        self,
        proof_graph: Dict[str, Any],
        embedding_model: Any
    ) -> torch.Tensor:
        """
        Compute edge embeddings based on node relationships
        
        Args:
            proof_graph: Proof graph structure
            embedding_model: Model to compute embeddings
            
        Returns:
            Edge embeddings tensor
        """
        edges = proof_graph.get("edges", [])
        if not edges:
            return torch.empty((0, 256))
        
        edge_embeddings = []
        
        for edge in edges:
            from_node = proof_graph["nodes"][str(edge["from"])]
            to_node = proof_graph["nodes"][str(edge["to"])]
            
            # Create edge representation based on node features
            edge_features = self._create_edge_features(from_node, to_node)
            edge_embedding = embedding_model.encode(edge_features)
            edge_embeddings.append(edge_embedding)
        
        return torch.stack(edge_embeddings, dim=0)
    
    def _create_edge_features(self, from_node: Dict, to_node: Dict) -> str:
        """Create features for an edge based on connected nodes"""
        features = [
            f"dependency: {from_node['type']} -> {to_node['type']}",
            f"complexity: {from_node['complexity']} -> {to_node['complexity']}",
            f"from: {from_node['statement'][:100]}",
            f"to: {to_node['statement'][:100]}"
        ]
        
        return " | ".join(features)


class ProofGraphEmbedder:
    """Complete pipeline for embedding proof graphs"""
    
    def __init__(
        self,
        encoder_config: Dict[str, Any],
        embedding_model: Any
    ):
        self.encoder = ProofGraphEncoder(**encoder_config)
        self.graph_builder = ProofGraphBuilder()
        self.embedding_model = embedding_model
        self.logger = logging.getLogger(__name__)
    
    def embed_proof(
        self,
        planning_result: Dict[str, Any],
        text_embeddings: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Complete pipeline to embed a proof graph
        
        Args:
            planning_result: Result from proof planning
            text_embeddings: Text embeddings for subgoals
            
        Returns:
            Final proof graph embedding
        """
        # Build proof graph
        proof_graph = self.graph_builder.build_proof_graph(
            planning_result,
            text_embeddings
        )
        
        # Compute edge embeddings
        edge_embeddings = self.graph_builder.compute_edge_embeddings(
            proof_graph,
            self.embedding_model
        )
        
        # Convert to tensors
        node_features = torch.stack(text_embeddings, dim=0)
        edge_index = self.graph_builder._graph_to_edge_index(proof_graph)
        batch = self.graph_builder._get_batch_indices(proof_graph)
        
        # Encode with GNN
        proof_embedding = self.encoder(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_embeddings,
            batch=batch
        )
        
        return proof_embedding
    
    def save_model(self, path: str):
        """Save the encoder model"""
        torch.save(self.encoder.state_dict(), path)
        self.logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load the encoder model"""
        self.encoder.load_state_dict(torch.load(path))
        self.logger.info(f"Model loaded from {path}")
