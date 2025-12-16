"""
CBHG-based model for Arabic text diacritization.
Reference: https://ieeexplore.ieee.org/document/9274427
"""
from typing import List, Optional, Dict, Tuple
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from modules import CBHG, Prenet


class CBHGDiacritizationModel(nn.Module):
    """
    CBHG model for Arabic diacritization.
    
    Architecture:
        1. Character Embedding
        2. Optional Prenet (stacked linear layers with dropout)
        3. CBHG module (Conv Bank + Highway + Bi-GRU)
        4. Post-CBHG LSTM layers
        5. Linear projection to diacritic classes
    
    Args:
        vocab_size: Number of input characters
        num_diacritics: Number of diacritic classes to predict
        embedding_dim: Dimension of character embeddings (default: 512)
        use_prenet: Whether to use prenet preprocessing (default: True)
        prenet_sizes: Hidden layer sizes for prenet (default: [512, 256])
        cbhg_gru_units: GRU hidden units in CBHG (default: 512)
        cbhg_filters: Number of conv filters in CBHG (default: 16)
        cbhg_projections: Conv projection sizes in CBHG (default: [128, 256])
        post_cbhg_layers: LSTM layer sizes after CBHG (default: [256, 256])
        post_cbhg_batch_norm: Use batch norm in post-CBHG layers (default: True)
    """

    def __init__(
        self,
        vocab_size: int,
        num_diacritics: int,
        embedding_dim: int = 512,
        use_prenet: bool = True,
        prenet_sizes: List[int] = [512, 256],
        cbhg_gru_units: int = 512,
        cbhg_filters: int = 16,
        cbhg_projections: List[int] = [128, 256],
        post_cbhg_layers: List[int] = [256, 256],
        post_cbhg_batch_norm: bool = True
    ):
        super().__init__()
        
        self.use_prenet = use_prenet
        self.post_cbhg_batch_norm = post_cbhg_batch_norm
        
        # Character embedding
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Optional prenet
        if self.use_prenet:
            self.prenet = Prenet(embedding_dim, layer_sizes=prenet_sizes)
        
        # CBHG module
        cbhg_input_dim = prenet_sizes[-1] if self.use_prenet else embedding_dim
        self.cbhg = CBHG(
            input_dim=cbhg_input_dim,
            gru_units=cbhg_gru_units,
            num_filters=cbhg_filters,
            conv_projections=cbhg_projections,
        )
        
        # Post-CBHG processing layers
        self.post_cbhg_layers = self._build_post_cbhg_layers(
            cbhg_gru_units, post_cbhg_layers, post_cbhg_batch_norm
        )
        
        # Final projection to diacritic classes
        final_dim = post_cbhg_layers[-1] * 2  # *2 for bidirectional
        self.output_projection = nn.Linear(final_dim, num_diacritics)

    def _build_post_cbhg_layers(
        self, 
        cbhg_units: int, 
        layer_sizes: List[int], 
        use_batch_norm: bool
    ) -> nn.ModuleList:
        """
        Build stacked bidirectional LSTM layers with optional batch norm.
        
        Args:
            cbhg_units: Output size from CBHG
            layer_sizes: Sizes of LSTM hidden layers
            use_batch_norm: Whether to add batch norm after each LSTM
            
        Returns:
            ModuleList containing LSTM and BatchNorm layers
        """
        layers = nn.ModuleList()
        layer_dims = [cbhg_units] + layer_sizes
        
        for i in range(1, len(layer_dims)):
            input_size = layer_dims[i - 1] * 2  # *2 for bidirectional
            hidden_size = layer_dims[i]
            
            layers.append(nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=1,
                bidirectional=True,
                batch_first=True,
            ))
            
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_size * 2))
        
        return layers

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        target: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.
        
        Args:
            input_ids: Character IDs, shape (batch_size, seq_len)
            lengths: Actual sequence lengths, shape (batch_size)
            target: Target diacritics (not used, for API compatibility)
            
        Returns:
            Dictionary with key 'diacritics' containing predictions
            of shape (batch_size, seq_len, num_diacritics)
        """
        # Embed characters
        x = self.embedding(input_ids)
        
        # Apply prenet if enabled
        if self.use_prenet:
            x = self.prenet(x)
        
        # CBHG processing
        x = self.cbhg(x, lengths)
        
        # Post-CBHG layers
        x = self._apply_post_cbhg_layers(x)
        
        # Project to diacritic logits
        predictions = self.output_projection(x)
        
        return {"diacritics": predictions}

    def _apply_post_cbhg_layers(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply post-CBHG LSTM and batch norm layers.
        
        Args:
            x: Input tensor from CBHG
            
        Returns:
            Processed tensor
        """
        hidden = None
        cell = None
        
        for i, layer in enumerate(self.post_cbhg_layers):
            if isinstance(layer, nn.BatchNorm1d):
                # Transpose for batch norm: (B, T, D) -> (B, D, T) -> (B, T, D)
                x = layer(x.transpose(1, 2)).transpose(1, 2)
            else:
                # LSTM layer
                if i == 0:
                    x, (hidden, cell) = layer(x)
                else:
                    x, (hidden, cell) = layer(x, (hidden, cell))
        
        return x


class ModelTrainer:
    """
    Trainer for CBHG diacritization model.
    
    Handles training loop, optimization, and metric tracking.
    """
    
    def __init__(
        self,
        model: CBHGDiacritizationModel,
        device: Optional[torch.device] = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: The CBHG model to train
            device: Device to train on (auto-detected if None)
        """
        self.model = model
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
    
    def train(
        self,
        train_dataset: Dataset,
        batch_size: int = 16,
        num_epochs: int = 15,
        learning_rate: float = 0.001,
    ):
        """
        Train the model.
        
        Args:
            train_dataset: Training dataset
            batch_size: Batch size for training
            num_epochs: Number of training epochs
            learning_rate: Learning rate for optimizer
        """
        # Setup
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True
        )
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Training loop
        self.model.train()
        
        for epoch in range(num_epochs):
            epoch_loss, epoch_accuracy = self._train_epoch(
                train_loader, criterion, optimizer, train_dataset
            )
            
            print(f'Epoch {epoch + 1}/{num_epochs} | '
                  f'Loss: {epoch_loss:.6f} | '
                  f'Accuracy: {epoch_accuracy:.4f}')
        
        print('Training completed!')
    
    def _train_epoch(
        self,
        dataloader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        dataset: Dataset
    ) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Args:
            dataloader: DataLoader for training data
            criterion: Loss function
            optimizer: Optimizer
            dataset: Dataset (for calculating metrics)
            
        Returns:
            Tuple of (average_loss, accuracy)
        """
        total_loss = 0.0
        total_correct = 0
        
        for batch in tqdm(dataloader, desc="Training"):
            inputs, labels = batch[0].to(self.device), batch[1].to(self.device)
            
            # Forward pass
            outputs = self.model(inputs)
            
            # Calculate loss
            loss = criterion(
                outputs['diacritics'].view(-1, outputs['diacritics'].shape[-1]),
                labels.view(-1)
            )
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            predictions = torch.argmax(outputs['diacritics'], dim=-1)
            total_correct += (predictions == labels).sum().item()
        
        # Calculate averages
        avg_loss = total_loss / len(dataset)
        accuracy = total_correct / (len(dataset) * dataset[0][0].shape[0])
        
        return avg_loss, accuracy


class ModelEvaluator:
    """
    Evaluator for CBHG diacritization model.
    
    Handles evaluation on validation/test sets.
    """
    
    def __init__(
        self,
        model: CBHGDiacritizationModel,
        device: Optional[torch.device] = None
    ):
        """
        Initialize evaluator.
        
        Args:
            model: The CBHG model to evaluate
            device: Device to evaluate on (auto-detected if None)
        """
        self.model = model
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
    
    def evaluate(
        self,
        dataset: Dataset,
        batch_size: int = 512,
        pad_token_id: int = 14
    ) -> Tuple[float, float]:
        """
        Evaluate model on dataset.
        
        Args:
            dataset: Dataset to evaluate on
            batch_size: Batch size for evaluation
            pad_token_id: ID of padding token to ignore in metrics
            
        Returns:
            Tuple of (accuracy, average_loss)
        """
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
        
        self.model.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_tokens = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                inputs, labels = batch[0].to(self.device), batch[1].to(self.device)
                
                # Forward pass
                outputs = self.model(inputs)
                
                # Calculate loss
                loss = criterion(
                    outputs['diacritics'].view(-1, outputs['diacritics'].shape[-1]),
                    labels.view(-1)
                )
                total_loss += loss.item() * inputs.size(0)
                
                # Calculate accuracy (excluding padding)
                predictions = torch.argmax(outputs['diacritics'], dim=-1)
                mask = (labels != pad_token_id)
                
                total_correct += ((predictions == labels) & mask).sum().item()
                total_tokens += mask.sum().item()
        
        avg_loss = total_loss / len(dataset)
        accuracy = total_correct / total_tokens if total_tokens > 0 else 0.0
        
        print(f'\nEvaluation Results:')
        print(f'  Loss: {avg_loss:.6f}')
        print(f'  Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)')
        print(f'  Total Tokens: {total_tokens:,}')
        
        return accuracy, avg_loss
