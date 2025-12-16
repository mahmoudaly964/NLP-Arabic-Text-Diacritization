"""
Core modules used in the CBHG diacritization model.
"""
from typing import List, Optional
import torch
from torch import nn

from layers import BatchNormConv1d


class Prenet(nn.Module):
    """
    Prenet: Stack of linear layers with dropout and ReLU activation.
    Used for preprocessing embeddings before the main CBHG network.
    
    Args:
        input_dim: Dimension of input features
        layer_sizes: List of hidden layer sizes
        dropout: Dropout probability (default: 0.5)
    """

    def __init__(
        self, 
        input_dim: int, 
        layer_sizes: List[int] = [256, 128], 
        dropout: float = 0.5
    ):
        super().__init__()
        
        in_sizes = [input_dim] + layer_sizes[:-1]
        self.layers = nn.ModuleList([
            nn.Linear(in_size, out_size)
            for in_size, out_size in zip(in_sizes, layer_sizes)
        ])
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through prenet layers.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, seq_len, layer_sizes[-1])
        """
        for layer in self.layers:
            x = self.dropout(self.relu(layer(x)))
        return x


class Highway(nn.Module):
    """
    Highway Network layer for adaptive information flow.
    Reference: Srivastava et al., 2015 (https://arxiv.org/abs/1507.06228)
    
    Args:
        input_size: Size of input features
        output_size: Size of output features
    """

    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        
        # H: Transform gate
        self.transform = nn.Linear(input_size, output_size)
        self.transform.bias.data.zero_()
        
        # T: Carry gate
        self.gate = nn.Linear(input_size, output_size)
        self.gate.bias.data.fill_(-1)  # Bias towards carrying input initially
        
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: output = H(x) * T(x) + x * (1 - T(x))
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor with adaptive gating applied
        """
        transformed = self.relu(self.transform(x))
        gate_values = self.sigmoid(self.gate(x))
        
        return transformed * gate_values + x * (1.0 - gate_values)


class CBHG(nn.Module):
    """
    CBHG: 1-D Convolution Bank + Highway Network + Bidirectional GRU
    
    Originally proposed by Lee et al., 2017 for character-level NMT.
    Adapted by Wang et al., 2017 for Tacotron TTS.
    
    Args:
        input_dim: Dimension of input features
        gru_units: Number of GRU hidden units
        num_filters: Number of convolution filters (K)
        conv_projections: List of projection layer sizes
        num_highways: Number of highway network layers (default: 4)
    """

    def __init__(
        self,
        input_dim: int,
        gru_units: int,
        num_filters: int,
        conv_projections: List[int],
        num_highways: int = 4,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.gru_units = gru_units
        self.relu = nn.ReLU()
        
        # 1D Convolution Bank (K filters with varying kernel sizes)
        self.conv_bank = nn.ModuleList([
            BatchNormConv1d(
                in_channels=input_dim,
                out_channels=input_dim,
                kernel_size=k,
                stride=1,
                padding=k // 2,
                activation=self.relu,
            )
            for k in range(1, num_filters + 1)
        ])
        
        # Max pooling
        self.max_pool = nn.MaxPool1d(kernel_size=2, stride=1, padding=1)

        # Conv1D projection layers
        in_sizes = [num_filters * input_dim] + conv_projections[:-1]
        activations = [self.relu] * (len(conv_projections) - 1) + [None]
        
        self.conv_projections = nn.ModuleList([
            BatchNormConv1d(
                in_channels=in_size,
                out_channels=out_size,
                kernel_size=3,
                stride=1,
                padding=1,
                activation=activation
            )
            for in_size, out_size, activation in zip(in_sizes, conv_projections, activations)
        ])

        # Pre-highway linear layer (if needed to match dimensions)
        self.pre_highway = nn.Linear(conv_projections[-1], input_dim, bias=False)
        
        # Highway networks
        self.highways = nn.ModuleList([
            Highway(input_dim, input_dim) 
            for _ in range(num_highways)
        ])

        # Bidirectional GRU
        self.gru = nn.GRU(
            input_dim, 
            gru_units, 
            num_layers=1, 
            batch_first=True, 
            bidirectional=True
        )

    def forward(
        self, 
        x: torch.Tensor, 
        input_lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through CBHG module.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            input_lengths: Optional tensor of actual sequence lengths
            
        Returns:
            Output tensor of shape (batch_size, seq_len, gru_units * 2)
        """
        # Store input for residual connection
        residual = x
        
        # Transpose for conv1d: (B, T, D) -> (B, D, T)
        x = x.transpose(1, 2)
        seq_len = x.size(-1)

        # Apply convolution bank and concatenate
        conv_outputs = [conv(x)[:, :, :seq_len] for conv in self.conv_bank]
        x = torch.cat(conv_outputs, dim=1)
        
        # Max pooling
        x = self.max_pool(x)[:, :, :seq_len]

        # Apply projection layers
        for conv_proj in self.conv_projections:
            x = conv_proj(x)

        # Transpose back: (B, D, T) -> (B, T, D)
        x = x.transpose(1, 2)

        # Adjust dimensions if needed
        if x.size(-1) != self.input_dim:
            x = self.pre_highway(x)

        # Residual connection
        x = x + residual
        
        # Apply highway networks
        for highway in self.highways:
            x = highway(x)

        # Pack sequences if lengths provided
        if input_lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(
                x, input_lengths, batch_first=True, enforce_sorted=False
            )

        # Bidirectional GRU
        self.gru.flatten_parameters()
        x, _ = self.gru(x)

        # Unpack sequences
        if input_lengths is not None:
            x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True)

        return x
