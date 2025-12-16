"""
Utility class for adding diacritics to undiacritized Arabic text.
"""
import pickle
import torch
from typing import List, Dict, Set


class Diacritizer:
    """
    Adds predicted diacritics to undiacritized Arabic text.
    
    Takes raw Arabic text and model predictions to produce diacritized output.
    """
    
    def __init__(self):
        """Load linguistic resources and initialize mappings."""
        self._load_resources()
        self._create_mappings()
    
    def _load_resources(self):
        """Load diacritic and character mappings from pickle files."""
        with open('linguistic_resources/diacritic2id.pickle', 'rb') as f:
            diacritic2id = pickle.load(f)
            self.id2diacritic = {idx: diac for diac, idx in diacritic2id.items()}
        
        with open('linguistic_resources/arabic_letters.pickle', 'rb') as f:
            self.arabic_letters = pickle.load(f)
        
        # Ensure consistent ordering
        if isinstance(self.arabic_letters, set):
            self.arabic_letters = sorted(list(self.arabic_letters))
    
    def _create_mappings(self):
        """Create character encoding dictionary."""
        self.char2id = {char: idx for idx, char in enumerate(self.arabic_letters)}
    
    def decode_diacritics(self, encoded_diacs: torch.Tensor) -> List[str]:
        """
        Convert diacritic IDs to diacritic strings.
        
        Args:
            encoded_diacs: Tensor of diacritic IDs
            
        Returns:
            List of diacritic strings
        """
        return [self.id2diacritic[idx.item()] for idx in encoded_diacs]
    
    def encode_characters(self, chars: List[str]) -> List[int]:
        """
        Convert character strings to IDs.
        
        Args:
            chars: List of character strings
            
        Returns:
            List of character IDs
        """
        return [self.char2id[char] for char in chars]
    
    def diacritize(self, text: str, predicted_diacs: torch.Tensor) -> str:
        """
        Add predicted diacritics to undiacritized text.
        
        Args:
            text: Raw Arabic text without diacritics
            predicted_diacs: Tensor of predicted diacritic IDs
            
        Returns:
            Diacritized text string
        """
        diacritic_strings = self.decode_diacritics(predicted_diacs)
        
        result = []
        diac_idx = 0
        
        for char in text:
            result.append(char)
            
            # Add diacritic after Arabic letters
            if char in self.arabic_letters:
                if diac_idx < len(diacritic_strings):
                    result.append(diacritic_strings[diac_idx])
                    diac_idx += 1
        
        return ''.join(result)
