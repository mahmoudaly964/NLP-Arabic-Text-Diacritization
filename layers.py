"""
Custom neural network layers for the CBHG model.
"""
import torch
from torch import nn
from typing import Optional, Callable


class BatchNormConv1d(nn.Module):
    """
    1D Convolution followed by optional activation and batch normalization.
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Size of the convolving kernel
        stride: Stride of the convolution
        padding: Padding added to input
        activation: Optional activation function to apply
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
        activation: Optional[Callable] = None,
    ):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.batch_norm = nn.BatchNorm1d(out_channels)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through conv -> activation -> batch norm.
        
        Args:
            x: Input tensor of shape (batch_size, in_channels, sequence_length)
            
        Returns:
            Output tensor of shape (batch_size, out_channels, sequence_length)
        """
        x = self.conv1d(x)
        if self.activation is not None:
            x = self.activation(x)
        return self.batch_norm(x)
