import torch
from typing import List
import pickle

class Diacritizer():
    def __init__(self):
        with open('linguistic_resources/diacritic2id.pickle', 'rb') as file:
            diacritic2id = pickle.load(file)
            self.id2diacritic = {id:diacritic for diacritic, id in diacritic2id.items()}
            
        with open('linguistic_resources/arabic_letters.pickle', 'rb') as file:
            self.arabic_letters = pickle.load(file)
            
            # ============================================
            # FIXED: Sort the arabic_letters to ensure deterministic order
            # PROBLEM: If arabic_letters is a set, enumerate() gives random order each time
            # SOLUTION: Convert to sorted list before creating the mapping
            # ============================================
            if isinstance(self.arabic_letters, set):
                self.arabic_letters = sorted(list(self.arabic_letters))
            
            self.characters2id = {char:i for i, char in enumerate(self.arabic_letters)}
    
    def decode_diacritics(self, encoded_diacritics: torch.Tensor) -> List[str]:
        diacritics = [self.id2diacritic[diacritic.item()] for diacritic in encoded_diacritics]
        return diacritics
    
    def encode_chars(self, sentence:List[str]) -> List[int]: 
        encoded_chars = [self.characters2id[char] for char in sentence]
        return encoded_chars
    
    def diacritize(self, corpus: str, encoded_diacritics: torch.Tensor) -> str:
        diacritics = self.decode_diacritics(encoded_diacritics)
        diacritized_corpus = ""
        diacritic_idx = 0
        for char in corpus:
            diacritized_corpus += char
            if char in self.arabic_letters:
                diacritized_corpus += diacritics[diacritic_idx]
                diacritic_idx += 1
        return diacritized_corpus