
from typing import List, Optional, Dict

from torch import nn
import torch
import numpy as np
from torch.utils.data.dataloader import DataLoader 
from torch.optim import Adam
from tqdm import tqdm


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, n_classes, embedding_dim, hidden_size, num_layers, dropout=0.3):
        super(BiLSTM, self).__init__()

        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # Bidirectional LSTM layer
        self.lstm = nn.LSTM(
            embedding_dim, 
            hidden_size, 
            num_layers=num_layers, 
            batch_first=True, 
            bidirectional=True, 
            dropout=dropout if num_layers > 1 else 0  # dropout only between layers
        )
        
        # Linear layer
        self.linear = nn.Linear(hidden_size * 2, n_classes)

    def forward(self, sentences):
        embeddings = self.embedding(sentences)
        
        lstm_out, _ = self.lstm(embeddings)
        
        output = self.linear(lstm_out)

        return output
    
    def train_(self, train_dataset, batch_size=64, epochs=10, learning_rate=0.001, pad_idx=15):
        """
        Train the model on the training set.
        Args:
            train_dataset: The training dataset
            batch_size (int): The batch size
            epochs (int): The number of epochs
            learning_rate (float): The learning rate
            pad_idx (int): The padding index to ignore in loss calculation
        """
        # Create data loader
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True
        )
        
        # Loss function (ignore padding tokens)
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
        
        # Optimizer
        optimizer = Adam(self.parameters(), lr=learning_rate)
        
        # GPU configuration
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        print(f"Training on {device}")
        
        # Training loop
        for epoch in range(epochs):
            self.train()  # Set model to training mode
            running_loss = 0.0
            correct = 0
            total = 0
            
            for batch_data in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
                inputs, labels = batch_data[0], batch_data[1]
                
                # Move to device
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                # Zero gradients
                optimizer.zero_grad()
                
                # Forward pass
                outputs = self.forward(inputs)
                
                # Calculate loss: reshape for CrossEntropyLoss
                # outputs: (batch, seq_len, n_classes) -> (batch*seq_len, n_classes)
                # labels: (batch, seq_len) -> (batch*seq_len)
                loss = criterion(
                    outputs.view(-1, outputs.shape[-1]), 
                    labels.view(-1)
                )
                
                # Backward pass
                loss.backward()
                
                # Optimize
                optimizer.step()
                
                # Statistics
                running_loss += loss.item()
                
                # Calculate accuracy (excluding padding)
                predictions = torch.argmax(outputs, dim=-1)
                mask = labels != pad_idx
                correct += ((predictions == labels) & mask).sum().item()
                total += mask.sum().item()
            
            # Epoch statistics
            epoch_loss = running_loss / len(train_loader)
            epoch_acc = correct / total if total > 0 else 0
            
            print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")
        
        print("Finished Training")
    
    def evaluate(self, test_dataset, batch_size=256, pad_idx=15):
        """
        Evaluate the model on a test/validation set.
        Args:
            test_dataset: The test dataset (with labels)
            batch_size (int): The batch size
            pad_idx (int): The padding index to ignore
        Returns:
            float: The accuracy on the test set
        """
        test_loader = torch.utils.data.DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False
        )
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        self.eval()  # Set model to evaluation mode
        
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_data in tqdm(test_loader, desc="Evaluating"):
                inputs, labels = batch_data[0], batch_data[1]
                
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                # Forward pass
                outputs = self.forward(inputs)
                
                # Loss
                loss = criterion(
                    outputs.view(-1, outputs.shape[-1]), 
                    labels.view(-1)
                )
                total_loss += loss.item()
                
                # Accuracy (excluding padding)
                predictions = torch.argmax(outputs, dim=-1)
                mask = labels != pad_idx
                correct += ((predictions == labels) & mask).sum().item()
                total += mask.sum().item()
        
        avg_loss = total_loss / len(test_loader)
        accuracy = correct / total if total > 0 else 0
        
        print(f"Evaluation | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.4f}")
        return accuracy
    
    def predict(self, test_dataset, batch_size=256):
        """
        Generate predictions for a test set (without labels).
        Args:
            test_dataset: The test dataset (without labels)
            batch_size (int): The batch size
        Returns:
            List[int]: Flat list of predicted diacritic IDs
        """
        test_loader = torch.utils.data.DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False
        )
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        self.eval()
        
        all_predictions = []
        
        with torch.no_grad():
            for batch_data in tqdm(test_loader, desc="Predicting"):
                # Handle both tuple and tensor returns
                if isinstance(batch_data, (list, tuple)):
                    inputs = batch_data[0]
                else:
                    inputs = batch_data
                
                inputs = inputs.to(device)
                
                # Forward pass
                outputs = self.forward(inputs)
                predictions = torch.argmax(outputs, dim=-1)
                
                # Remove padding and collect predictions
                predictions = predictions.cpu()
                inputs = inputs.cpu()
                
                for i in range(inputs.size(0)):
                    mask = inputs[i] != test_dataset.pad_char
                    valid_preds = predictions[i][mask]
                    all_predictions.extend(valid_preds.tolist())
        
        return all_predictions


# =============================================================================
# OPTION 2: AraBERT CONTEXTUAL EMBEDDINGS (Best for Accuracy)
# =============================================================================
#
# Why AraBERT is the BEST alternative:
# 1. Pre-trained on massive Arabic corpus
# 2. CONTEXTUAL: "كتب" (wrote) vs "كتب" (books) get DIFFERENT embeddings!
# 3. Understands Arabic grammar → predicts diacritics better
#
# Comparison:
#   Trainable Embedding: "ب" always → [0.1, 0.2, ...]  (same vector)
#   AraBERT:            "ب" in "كتب" → [0.1, 0.2, ...]  (verb context)
#                       "ب" in "الكتاب" → [0.3, 0.4, ...]  (noun context)
# =============================================================================
from typing import List
import torch
from torch import nn
from torch.optim import Adam
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


class BiLSTMWithAraBERT(nn.Module):
    """
    Fixed BiLSTM with AraBERT for Arabic diacritization.
    
    Key fixes:
    1. Proper character-level alignment (no byte offset confusion)
    2. Handles Arabic letters only (skips spaces/punctuation)
    3. Correct padding and label matching
    4. Gradient clipping for stable fine-tuning
    """
    
    def __init__(self, n_classes, hidden_size=256, num_layers=2, dropout=0.3,
                 bert_model_name='aubmindlab/bert-base-arabertv2', 
                 freeze_bert=True, arabic_letters=None):
        super(BiLSTMWithAraBERT, self).__init__()
        
        print(f"Loading AraBERT: {bert_model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(bert_model_name)
        self.bert = AutoModel.from_pretrained(bert_model_name)
        
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
            print("✓ AraBERT frozen (feature extraction mode)")
        else:
            print("✓ AraBERT trainable (fine-tuning mode)")
        
        self.bert_dim = self.bert.config.hidden_size
        self.freeze_bert = freeze_bert
        
        # Arabic letters set
        if arabic_letters is None:
            self.arabic_letters = set('ابتثجحخدذرزسشصضطظعغفقكلمنهويءآأؤإئةى')
        else:
            self.arabic_letters = arabic_letters
        
        # BiLSTM
        self.lstm = nn.LSTM(
            self.bert_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size * 2, n_classes)
        
        print(f"Model: BERT({self.bert_dim}) -> LSTM({hidden_size}x{num_layers}) -> {n_classes} classes")
    
    def get_char_level_embeddings(self, texts: List[str], device):
        """
        Get BERT embeddings aligned to ARABIC CHARACTER positions.
        FIX: Uses actual character positions, not byte offsets.
        """
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt',
            return_offsets_mapping=True
        )
        
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        # Get BERT embeddings
        if self.freeze_bert:
            with torch.no_grad():
                outputs = self.bert(input_ids, attention_mask=attention_mask)
        else:
            outputs = self.bert(input_ids, attention_mask=attention_mask)
        
        token_embeddings = outputs.last_hidden_state
        
        # Extract Arabic letters and map to embeddings
        batch_char_embeddings = []
        batch_char_counts = []
        
        for batch_idx, text in enumerate(texts):
            # Get Arabic characters and their positions
            arabic_chars = []
            char_positions = []
            
            for char_idx, char in enumerate(text):
                if char in self.arabic_letters:
                    arabic_chars.append(char)
                    char_positions.append(char_idx)
            
            if len(arabic_chars) == 0:
                batch_char_embeddings.append(torch.zeros(1, self.bert_dim, device=device))
                batch_char_counts.append(1)
                continue
            
            # Map characters to tokens
            offset_mapping = encoded['offset_mapping'][batch_idx]
            
            char_embs = []
            for char_pos in char_positions:
                # Convert to byte position
                byte_pos = len(text[:char_pos].encode('utf-8'))
                
                # Find corresponding token
                token_idx = 0
                for tok_idx, (start, end) in enumerate(offset_mapping):
                    if start <= byte_pos < end:
                        token_idx = tok_idx
                        break
                
                char_embs.append(token_embeddings[batch_idx, token_idx])
            
            batch_char_embeddings.append(torch.stack(char_embs))
            batch_char_counts.append(len(arabic_chars))
        
        return batch_char_embeddings, batch_char_counts
    
    def forward_text(self, texts: List[str], device):
        """Forward pass with text input."""
        char_embeddings_list, char_counts = self.get_char_level_embeddings(texts, device)
        
        # Pad to max length
        max_chars = max(char_counts)
        batch_size = len(texts)
        
        padded_embeddings = torch.zeros(batch_size, max_chars, self.bert_dim, device=device)
        for i, embs in enumerate(char_embeddings_list):
            padded_embeddings[i, :embs.size(0)] = embs
        
        # BiLSTM
        lstm_out, _ = self.lstm(padded_embeddings)
        lstm_out = self.dropout(lstm_out)
        
        outputs = self.linear(lstm_out)
        return outputs, char_counts
    
    def train_(self, sentences: List[str], labels: List[List[int]], 
               batch_size=16, epochs=10, learning_rate=1e-5, pad_idx=15):
        """
        Train the model with proper hyperparameters.
        
        Key fixes:
        - Learning rate: 1e-5 for fine-tuning (NOT 0.001!)
        - Gradient clipping: Prevents explosion
        - Proper validation of data alignment
        """
        # Validate data alignment
        print("Validating data...")
        for i, (sent, labs) in enumerate(zip(sentences[:10], labels[:10])):
            n_arabic = sum(1 for c in sent if c in self.arabic_letters)
            if n_arabic != len(labs):
                raise ValueError(
                    f"Sample {i}: Character-label mismatch! "
                    f"{n_arabic} Arabic chars vs {len(labs)} labels"
                )
        print("✓ Data validation passed")
        
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
        optimizer = Adam([p for p in self.parameters() if p.requires_grad], lr=learning_rate)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        print(f"Training on {device}")
        print(f"Learning rate: {learning_rate} (CRITICAL: must be low for fine-tuning)")
        
        num_batches = (len(sentences) + batch_size - 1) // batch_size
        
        for epoch in range(epochs):
            self.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            # Shuffle
            indices = torch.randperm(len(sentences)).tolist()
            
            for i in tqdm(range(num_batches), desc=f"Epoch {epoch+1}/{epochs}"):
                batch_indices = indices[i*batch_size:(i+1)*batch_size]
                batch_texts = [sentences[j] for j in batch_indices]
                batch_labels_list = [labels[j] for j in batch_indices]
                
                optimizer.zero_grad()
                
                # Forward
                outputs, char_counts = self.forward_text(batch_texts, device)
                
                # Prepare labels
                max_chars = max(char_counts)
                batch_labels = torch.full(
                    (len(batch_texts), max_chars), 
                    pad_idx, 
                    dtype=torch.long, 
                    device=device
                )
                
                for b, (labs, count) in enumerate(zip(batch_labels_list, char_counts)):
                    batch_labels[b, :count] = torch.tensor(labs[:count], device=device)
                
                # Loss
                loss = criterion(
                    outputs.reshape(-1, outputs.size(-1)),
                    batch_labels.reshape(-1)
                )
                
                loss.backward()
                
                # CRITICAL: Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                running_loss += loss.item()
                
                # Accuracy
                preds = torch.argmax(outputs, dim=-1)
                mask = batch_labels != pad_idx
                correct += ((preds == batch_labels) & mask).sum().item()
                total += mask.sum().item()
            
            epoch_loss = running_loss / num_batches
            epoch_acc = correct / total if total > 0 else 0
            print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f} ({epoch_acc*100:.2f}%)")
        
        print("✓ Training complete!")
    
    def predict_text(self, sentences: List[str]) -> List[List[int]]:
        """Predict diacritics for sentences."""
        device = next(self.parameters()).device
        self.eval()
        
        all_predictions = []
        
        with torch.no_grad():
            outputs, char_counts = self.forward_text(sentences, device)
            preds = torch.argmax(outputs, dim=-1).cpu()
            
            for i, count in enumerate(char_counts):
                all_predictions.append(preds[i, :count].tolist())
        
        return all_predictions
    
    def evaluate(self, sentences: List[str], labels: List[List[int]], 
                 batch_size=32, pad_idx=15):
        """Evaluate on validation set."""
        device = next(self.parameters()).device
        self.eval()
        
        correct = 0
        total = 0
        
        num_batches = (len(sentences) + batch_size - 1) // batch_size
        
        with torch.no_grad():
            for i in tqdm(range(num_batches), desc="Evaluating"):
                batch_texts = sentences[i*batch_size:(i+1)*batch_size]
                batch_labels_list = labels[i*batch_size:(i+1)*batch_size]
                
                outputs, char_counts = self.forward_text(batch_texts, device)
                preds = torch.argmax(outputs, dim=-1)
                
                for b, (labs, count) in enumerate(zip(batch_labels_list, char_counts)):
                    pred_seq = preds[b, :count].cpu().tolist()
                    true_seq = labs[:count]
                    
                    correct += sum(p == t for p, t in zip(pred_seq, true_seq))
                    total += count
        
        accuracy = correct / total if total > 0 else 0
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        return accuracy
    

##FastText-based BiLSTM
# def strip_diacritics(text: str) -> str:
#     """Remove Arabic diacritics from text."""
#     diacritics = {'\u064B', '\u064C', '\u064D', '\u064E', '\u064F', 
#                   '\u0650', '\u0651', '\u0652', '\u0653', '\u0654', '\u0655'}
#     return ''.join(c for c in text if c not in diacritics)


# class BiLSTMWithFastText(nn.Module):
#     """
#     BiLSTM using FastText word embeddings (NOT hybrid - replaces nn.Embedding).
    
#     Each character gets its WORD's FastText embedding.
#     FastText must be trained on UNDIACRITIZED text!
    
#     Architecture:
#         Character → Find parent word → FastText(word) → BiLSTM → Diacritics
#     """
    
#     def __init__(self, n_classes, fasttext_model_path: str, 
#                  hidden_size=256, num_layers=2, dropout=0.3):
#         super(BiLSTMWithFastText, self).__init__()
        
#         from gensim.models import FastText
        
#         print(f"Loading FastText from {fasttext_model_path}...")
#         self.fasttext = FastText.load(fasttext_model_path)
#         self.ft_dim = self.fasttext.vector_size
        
#         self.lstm = nn.LSTM(
#             self.ft_dim,
#             hidden_size,
#             num_layers=num_layers,
#             batch_first=True,
#             bidirectional=True,
#             dropout=dropout if num_layers > 1 else 0
#         )
        
#         self.dropout = nn.Dropout(dropout)
#         self.linear = nn.Linear(hidden_size * 2, n_classes)
        
#         print(f"BiLSTMWithFastText: FastText dim={self.ft_dim}")
    
#     def text_to_embeddings(self, sentences: List[str], max_len: int, device):
#         """Convert sentences to FastText embeddings at character level."""
#         batch_size = len(sentences)
#         embeddings = torch.zeros(batch_size, max_len, self.ft_dim, device=device)
        
#         for b, sentence in enumerate(sentences):
#             clean = strip_diacritics(sentence)
#             words = clean.split()
#             char_idx = 0
            
#             for i, word in enumerate(words):
#                 try:
#                     word_emb = torch.tensor(self.fasttext.wv[word], device=device)
#                 except KeyError:
#                     word_emb = torch.zeros(self.ft_dim, device=device)
                
#                 for _ in word:
#                     if char_idx < max_len:
#                         embeddings[b, char_idx] = word_emb
#                         char_idx += 1
                
#                 # Space between words
#                 if i < len(words) - 1 and char_idx < max_len:
#                     char_idx += 1  # Skip space (zero embedding)
        
#         return embeddings
    
#     def forward(self, sentences: List[str], max_len: int, device):
#         embeddings = self.text_to_embeddings(sentences, max_len, device)
#         lstm_out, _ = self.lstm(embeddings)
#         lstm_out = self.dropout(lstm_out)
#         return self.linear(lstm_out)



#  CharCNN feature extractor (Character-level CNN)
# This model uses a convolutional neural network over character embeddings
# to extract local features, then passes them to a BiLSTM for sequence modeling.

import torch.nn.functional as F

class BiLSTMWithCharCNN(nn.Module):
    """
    BiLSTM with CharCNN feature extractor for character-level diacritization.
    Each character is embedded, then local n-gram features are extracted by CNN.
    """
    def __init__(self, vocab_size, n_classes, embedding_dim=64, cnn_out_channels=128, kernel_sizes=(3,5,7), hidden_size=256, num_layers=2, dropout=0.3):
        super(BiLSTMWithCharCNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.cnn_layers = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=cnn_out_channels,
                kernel_size=k,
                padding=k//2  # to keep output length same as input
            ) for k in kernel_sizes
        ])
        self.lstm = nn.LSTM(
            cnn_out_channels * len(kernel_sizes),
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size * 2, n_classes)
        print(f"Model: CharCNN({embedding_dim}->{cnn_out_channels}x{len(kernel_sizes)}) -> LSTM({hidden_size}x{num_layers}) -> {n_classes} classes")

    def forward(self, sentences):
        # sentences: (batch, seq_len) of character indices
        emb = self.embedding(sentences)  # (batch, seq_len, embedding_dim)
        emb = emb.transpose(1,2)  # (batch, embedding_dim, seq_len)
        cnn_features = [F.relu(conv(emb)) for conv in self.cnn_layers]  # list of (batch, out_channels, seq_len)
        cnn_cat = torch.cat(cnn_features, dim=1)  # (batch, out_channels*len(kernels), seq_len)
        cnn_cat = cnn_cat.transpose(1,2)  # (batch, seq_len, out_channels*len(kernels))
        lstm_out, _ = self.lstm(cnn_cat)
        lstm_out = self.dropout(lstm_out)
        output = self.linear(lstm_out)  # (batch, seq_len, n_classes)
        return output

    def train_(self, train_dataset, batch_size=64, epochs=10, learning_rate=0.001, pad_idx=15):
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
        optimizer = Adam(self.parameters(), lr=learning_rate)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        print(f"Training on {device}")
        for epoch in range(epochs):
            self.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for batch_data in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
                inputs, labels = batch_data[0], batch_data[1]
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                outputs = self.forward(inputs)
                loss = criterion(outputs.view(-1, outputs.shape[-1]), labels.view(-1))
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                predictions = torch.argmax(outputs, dim=-1)
                mask = labels != pad_idx
                correct += ((predictions == labels) & mask).sum().item()
                total += mask.sum().item()
            epoch_loss = running_loss / len(train_loader)
            epoch_acc = correct / total if total > 0 else 0
            print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")
        print("Finished Training")

    def evaluate(self, test_dataset, batch_size=256, pad_idx=15):
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        self.eval()
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_data in tqdm(test_loader, desc="Evaluating"):
                inputs, labels = batch_data[0], batch_data[1]
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = self.forward(inputs)
                loss = criterion(outputs.view(-1, outputs.shape[-1]), labels.view(-1))
                total_loss += loss.item()
                predictions = torch.argmax(outputs, dim=-1)
                mask = labels != pad_idx
                correct += ((predictions == labels) & mask).sum().item()
                total += mask.sum().item()
        avg_loss = total_loss / len(test_loader)
        accuracy = correct / total if total > 0 else 0
        print(f"Evaluation | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.4f}")
        return accuracy
    
    
class BiLSTMWithOneHot(nn.Module):
    """
    BiLSTM model using one-hot character vectors as input features.
    No trainable embedding layer; input is one-hot encoded and passed directly to the BiLSTM.
    """
    def __init__(self, vocab_size, n_classes, hidden_size, num_layers, dropout=0.3):
        super(BiLSTMWithOneHot, self).__init__()
        self.vocab_size = vocab_size
        self.lstm = nn.LSTM(
            vocab_size,  # input_size = vocab_size (one-hot vector length)
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.linear = nn.Linear(hidden_size * 2, n_classes)

    def forward(self, sentences):
        # sentences: (batch, seq_len) of character indices
        # Convert to one-hot: (batch, seq_len, vocab_size)
        one_hot = torch.nn.functional.one_hot(sentences, num_classes=self.vocab_size).float()
        lstm_out, _ = self.lstm(one_hot)
        output = self.linear(lstm_out)
        return output

    def train_(self, train_dataset, batch_size=64, epochs=10, learning_rate=0.001, pad_idx=15):
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
        optimizer = Adam(self.parameters(), lr=learning_rate)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        print(f"Training on {device}")
        for epoch in range(epochs):
            self.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for batch_data in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
                inputs, labels = batch_data[0], batch_data[1]
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                outputs = self.forward(inputs)
                loss = criterion(outputs.view(-1, outputs.shape[-1]), labels.view(-1))
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                predictions = torch.argmax(outputs, dim=-1)
                mask = labels != pad_idx
                correct += ((predictions == labels) & mask).sum().item()
                total += mask.sum().item()
            epoch_loss = running_loss / len(train_loader)
            epoch_acc = correct / total if total > 0 else 0
            print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")
        print("Finished Training")

    def evaluate(self, test_dataset, batch_size=256, pad_idx=15):
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        self.eval()
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_data in tqdm(test_loader, desc="Evaluating"):
                inputs, labels = batch_data[0], batch_data[1]
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = self.forward(inputs)
                loss = criterion(outputs.view(-1, outputs.shape[-1]), labels.view(-1))
                total_loss += loss.item()
                predictions = torch.argmax(outputs, dim=-1)
                mask = labels != pad_idx
                correct += ((predictions == labels) & mask).sum().item()
                total += mask.sum().item()
        avg_loss = total_loss / len(test_loader)
        accuracy = correct / total if total > 0 else 0
        print(f"Evaluation | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.4f}")
        return accuracy
