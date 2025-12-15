import pickle
import re
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from typing import List, Tuple, Set

class PreprocessingDataset(Dataset):
    def __init__(self, window_size: int = 600):
        with open('linguistic_resources/diacritic2id.pickle', 'rb') as file:
            self.diacritic_map = pickle.load(file)
            
        with open('linguistic_resources/diacritics.pickle', 'rb') as file:
            self.valid_diacritics = pickle.load(file)
            
        with open('linguistic_resources/arabic_letters.pickle', 'rb') as file:
            arabic_letters_set = pickle.load(file)
            
        # Ensure deterministic order
        if isinstance(arabic_letters_set, set):
            self.vocab_letters = sorted(list(arabic_letters_set))
        else:
            self.vocab_letters = arabic_letters_set
        
        # Create mappings
        self.char_to_id = {char: i for i, char in enumerate(self.vocab_letters)}
        self.id_to_char = {i: char for char, i in self.char_to_id.items()}
        self.diacritic_list = list(self.diacritic_map.keys())
        
        # Configuration
        self.pad_char_id = len(self.vocab_letters)
        self.pad_label_id = 15
        self.window_size = window_size
        
        # Data containers
        self.input_tensors = []
        self.target_tensors = []
        self.is_training_mode = True

    def load_data(self, file_path: str, is_train: bool = True):
        """
        Reads text, cleans it, segments it smartly, and prepares tensors.
        """
        self.is_training_mode = is_train
        
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_text = f.read()
            
        # 1. Aggressive Cleaning: Remove numbers, English, and punctuation
        clean_text = self._sanitize_text(raw_text)
        
        # 2. Smart Segmentation: Split into windows without breaking words
        text_segments = self._create_smart_chunks(clean_text)
        
        # 3. Feature Extraction
        char_sequences = []
        label_sequences = []
        
        for segment in text_segments:
            chars, labels = self._extract_features_and_labels(segment)
            
            # Skip empty segments
            if not chars:
                continue
                
            char_sequences.append(torch.tensor(chars, dtype=torch.long))
            if is_train:
                label_sequences.append(torch.tensor(labels, dtype=torch.long))
        
        # 4. Padding
        self.input_tensors = pad_sequence(
            char_sequences, 
            batch_first=True, 
            padding_value=self.pad_char_id
        )
        
        if is_train:
            self.target_tensors = pad_sequence(
                label_sequences, 
                batch_first=True, 
                padding_value=self.pad_label_id
            )

    def _sanitize_text(self, text: str) -> str:
        """
        Removes everything except Arabic letters and diacritics.
        Replaces multiple spaces with a single space.
        """
        # Create set of all allowed characters (Letters + Diacritics + Space)
        allowed = set(self.vocab_letters) | self.valid_diacritics | {' '}
        
        # Filter the text
        filtered_chars = [c for c in text if c in allowed]
        cleaned_str = "".join(filtered_chars)
        
        # Collapse multiple spaces into one
        return re.sub(r'\s+', ' ', cleaned_str).strip()

    def _create_smart_chunks(self, text: str) -> List[str]:
        """
        Splits text into chunks of 'window_size'. 
        it backtracks to the nearest space to avoid splitting words.
        """
        chunks = []
        start_idx = 0
        text_len = len(text)
        
        while start_idx < text_len:
            # Determine tentative end index
            end_idx = min(start_idx + self.window_size, text_len)
            
            # If we are not at the absolute end, backtrack to find a space
            if end_idx < text_len:
                # Search backwards from end_idx for a space
                last_space = text.rfind(' ', start_idx, end_idx)
                
                if last_space != -1:
                    end_idx = last_space
            
            # Extract chunk and strip leading/trailing whitespace
            chunk = text[start_idx:end_idx].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start index to the character immediately following the cut
            start_idx = end_idx + 1 # +1 to skip the space we cut at
            
        return chunks

    def _extract_features_and_labels(self, segment: str) -> Tuple[List[int], List[int]]:
        """
        Separates letters from diacritics and converts them to IDs.
        """
        char_ids = []
        label_ids = []
        
        n = len(segment)
        i = 0
        
        while i < n:
            char = segment[i]
            
            if char in self.valid_diacritics:
                i += 1
                continue
                
            # If it's a valid letter or space
            if char in self.char_to_id or char == ' ':
                # Handle space (assign special ID or map to nearest logic if needed)
                if char == ' ':
                    i += 1
                    continue
                
                char_ids.append(self.char_to_id[char])
                
                # Look ahead for diacritics
                diacritic_str = ''
                if i + 1 < n and segment[i+1] in self.valid_diacritics:
                    diacritic_str += segment[i+1]
                    if i + 2 < n and segment[i+2] in self.valid_diacritics:
                        diacritic_str += segment[i+2]
                        
                # Map diacritic to ID (default to empty/no-diacritic if not found)
                if diacritic_str in self.diacritic_map:
                    label_ids.append(self.diacritic_map[diacritic_str])
                else:
                    label_ids.append(self.diacritic_map.get('', 0))
            i += 1
            
        return char_ids, label_ids

    def __len__(self) -> int:
        return self.input_tensors.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_training_mode:
            return self.input_tensors[idx], self.target_tensors[idx]
        else:
            return self.input_tensors[idx]
            
    # Helper to decode for visualization
    def decode_input(self, tensor):
        valid = tensor[tensor != self.pad_char_id]
        return "".join([self.id_to_char[i.item()] for i in valid])