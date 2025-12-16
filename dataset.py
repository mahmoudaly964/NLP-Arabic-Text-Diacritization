"""
Dataset class for Arabic text diacritization.
Handles loading, preprocessing, and encoding of Arabic text with diacritics.
"""
import pickle
import re
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from typing import List, Tuple, Set, Dict
from more_itertools import chunked


class DiacriticsDataset(Dataset):
    """
    PyTorch Dataset for Arabic diacritization task.
    
    Separates Arabic text into characters and their corresponding diacritics,
    encoding them as tensors for model training/inference.
    """
    
    # Class constants
    MAX_SENTENCE_LENGTH = 400
    PAD_DIACRITIC_ID = 14
    
    def __init__(self):
        """Initialize dataset by loading linguistic resources."""
        self._load_linguistic_resources()
        self._initialize_vocabularies()
        
        # Dataset state
        self.character_sentences = None
        self.diacritic_sentences = None
        self.is_train = False

    def _load_linguistic_resources(self):
        """Load diacritics, characters, and mappings from pickle files."""
        with open('linguistic_resources/diacritic2id.pickle', 'rb') as f:
            self.diacritic2id = pickle.load(f)
        self.diacritic_classes = list(self.diacritic2id.keys())
        
        with open('linguistic_resources/diacritics.pickle', 'rb') as f:
            self.diacritics = pickle.load(f)
        
        with open('linguistic_resources/arabic_letters.pickle', 'rb') as f:
            self.arabic_letters = pickle.load(f)
        
        # Ensure arabic_letters is a sorted list for consistent indexing
        if isinstance(self.arabic_letters, set):
            self.arabic_letters = sorted(list(self.arabic_letters))

    def _initialize_vocabularies(self):
        """Create character encoding/decoding dictionaries."""
        self.char2id = {char: idx for idx, char in enumerate(self.arabic_letters)}
        self.id2char = {idx: char for char, idx in self.char2id.items()}
        
        # Padding tokens
        self.pad_char_id = len(self.arabic_letters)
        self.pad_diacritic_id = self.PAD_DIACRITIC_ID

    def load(self, file_path: str, train: bool = True):
        """
        Load and preprocess dataset from file.
        
        Args:
            file_path: Path to the text file
            train: If True, extract both characters and diacritics
                   If False, extract only characters (for inference)
        """
        self.is_train = train
        
        # Read and preprocess corpus
        with open(file_path, 'r', encoding='utf-8') as f:
            corpus = f.read()
        
        cleaned_corpus = self._clean_text(corpus)
        sentences = self._segment_into_sentences(cleaned_corpus)
        
        # Extract and encode data
        if train:
            chars, diacritics = self._extract_chars_and_diacritics(sentences)
            self.diacritic_sentences = self._tensorize_and_pad(
                diacritics, self.pad_diacritic_id
            )
        else:
            chars = [list(sentence) for sentence in sentences]
        
        encoded_chars = self._encode_characters(chars)
        self.character_sentences = self._tensorize_and_pad(
            encoded_chars, self.pad_char_id
        )

    def _clean_text(self, text: str) -> str:
        """
        Remove all characters except Arabic letters, diacritics, and periods.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        allowed_chars = self.diacritics | set(self.arabic_letters) | {'.'}
        pattern = f'[^{"".join(re.escape(c) for c in allowed_chars)}]'
        return re.sub(pattern, '', text)

    def _segment_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences and chunk long sentences.
        
        Args:
            text: Cleaned text string
            
        Returns:
            List of sentence strings
        """
        raw_sentences = text.split('.')
        sentences = []
        
        for sentence in raw_sentences:
            if len(sentence) > self.MAX_SENTENCE_LENGTH:
                # Split long sentences into chunks
                chunks = list(chunked(sentence, self.MAX_SENTENCE_LENGTH))
                sentences.extend([''.join(chunk) for chunk in chunks])
            else:
                sentences.append(sentence)
        
        return sentences

    def _extract_chars_and_diacritics(
        self, sentences: List[str]
    ) -> Tuple[List[List[str]], List[List[int]]]:
        """
        Separate characters and diacritics from diacritized text.
        
        Args:
            sentences: List of diacritized sentence strings
            
        Returns:
            Tuple of (character_lists, diacritic_id_lists)
        """
        char_sentences = []
        diac_sentences = []
        
        for sentence in sentences:
            chars, diacs = self._separate_sentence(sentence)
            char_sentences.append(chars)
            diac_sentences.append(diacs)
        
        return char_sentences, diac_sentences

    def _separate_sentence(self, sentence: str) -> Tuple[List[str], List[int]]:
        """
        Extract characters and their diacritics from a single sentence.
        
        Args:
            sentence: Diacritized sentence string
            
        Returns:
            Tuple of (character_list, diacritic_id_list)
        """
        chars = []
        diacs = []
        i = 0
        
        while i < len(sentence):
            char = sentence[i]
            
            # Skip non-Arabic characters
            if not self._is_arabic_letter(char):
                i += 1
                continue
            
            chars.append(char)
            
            # Look ahead for diacritics (can be 1 or 2 diacritics)
            diacritic = ''
            if i + 1 < len(sentence) and self._is_diacritic(sentence[i + 1]):
                diacritic += sentence[i + 1]
                if i + 2 < len(sentence) and self._is_diacritic(sentence[i + 2]):
                    diacritic += sentence[i + 2]
            
            diacs.append(self.diacritic2id[diacritic])
            i += 1
        
        return chars, diacs

    def _encode_characters(self, char_lists: List[List[str]]) -> List[List[int]]:
        """
        Encode character lists to integer IDs.
        
        Args:
            char_lists: List of character lists
            
        Returns:
            List of encoded ID lists
        """
        return [
            [self.char2id[char] for char in chars]
            for chars in char_lists
        ]

    def _tensorize_and_pad(
        self, sequences: List[List[int]], padding_value: int
    ) -> torch.Tensor:
        """
        Convert sequences to padded tensor.
        
        Args:
            sequences: List of integer sequences
            padding_value: Value to use for padding
            
        Returns:
            Padded tensor of shape (num_sequences, max_length)
        """
        tensors = [torch.tensor(seq, dtype=torch.long) for seq in sequences]
        return pad_sequence(tensors, batch_first=True, padding_value=padding_value)

    def _is_diacritic(self, char: str) -> bool:
        """Check if character is a diacritic mark."""
        return char in self.diacritics

    def _is_arabic_letter(self, char: str) -> bool:
        """Check if character is an Arabic letter."""
        return char in self.arabic_letters

    def decode_characters(self, encoded_chars: torch.Tensor) -> List[str]:
        """
        Decode character IDs back to strings.
        
        Args:
            encoded_chars: Tensor of character IDs
            
        Returns:
            List of character strings
        """
        # Remove padding
        unpadded = encoded_chars[encoded_chars != self.pad_char_id]
        return [self.id2char[idx.item()] for idx in unpadded]

    def decode_diacritics(self, encoded_diacs: torch.Tensor) -> List[str]:
        """
        Decode diacritic IDs back to strings.
        
        Args:
            encoded_diacs: Tensor of diacritic IDs
            
        Returns:
            List of diacritic strings
        """
        return [self.diacritic_classes[idx] for idx in encoded_diacs]

    def __len__(self) -> int:
        """Return number of sentences in dataset."""
        return self.character_sentences.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single data sample.
        
        Args:
            idx: Index of sample
            
        Returns:
            If training: (character_tensor, diacritic_tensor)
            If inference: character_tensor only
        """
        if self.is_train:
            return self.character_sentences[idx], self.diacritic_sentences[idx]
        else:
            return self.character_sentences[idx]


def main():
    """Test the dataset loading and decoding."""
    dataset = DiacriticsDataset()
    dataset.load('dataset/val.txt')

    chars, diacs = dataset[0]
    decoded_chars = dataset.decode_characters(chars)
    
    print("Decoded characters:", decoded_chars)
    print("Diacritics:", diacs[:len(decoded_chars)])


if __name__ == "__main__":
    main()
