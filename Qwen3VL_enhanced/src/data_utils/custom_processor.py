# src/data_utils/custom_processor.py

import re
from typing import List, Union

from transformers import Qwen3VLProcessor, Qwen2TokenizerFast
from transformers.tokenization_utils_base import TextInput, PreTokenizedInput

class CustomQwen3VLProcessor(Qwen3VLProcessor):
    """
    A custom processor that extends Qwen3VLProcessor to handle absolute time tokens.
    
    Innovation 2: Absolute-Time Tokens
    - The tokenizer's vocabulary is extended with special tokens for digits 0-9 and a decimal point.
    - The __call__ method is overridden to find timestamps in text and convert them into
      sequences of these special time tokens, ensuring a clear distinction between temporal
      and other numerical concepts.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._add_time_tokens()

    def _add_time_tokens(self):
        """Adds custom time tokens to the tokenizer's vocabulary."""
        self.time_tokens = {
            f"<time_{i}>": f"TIME_{i}" for i in range(10)
        }
        self.time_tokens["<time_dot>"] = "TIME_DOT"
        
        # add_special_tokens ensures they are treated as whole units
        new_special_tokens = {"additional_special_tokens": list(self.time_tokens.keys())}
        self.tokenizer.add_special_tokens(new_special_tokens)

        # Create mapping from character to token string for easy conversion
        self.char_to_time_token = {
            **{str(i): f"<time_{i}>" for i in range(10)},
            ".": "<time_dot>"
        }

    def _format_time_to_tokens(self, time_str: str) -> str:
        """
        Converts a numerical time string (e.g., "15.7") into a fixed-length
        sequence of absolute time tokens.
        
        Example: 15.7 -> "015.70" -> "<time_0><time_1><time_5><time_dot><time_7><time_0>"
        """
        try:
            time_val = float(time_str)
            # Format to a fixed width string, e.g., '015.70' (total 6 chars)
            # This handles videos up to 999.99 seconds. Adjust format as needed.
            formatted_str = f"{time_val:06.2f}"
            
            token_sequence = [self.char_to_time_token[char] for char in formatted_str]
            return "".join(token_sequence)

        except (ValueError, KeyError):
            # If conversion fails, return the original string
            return time_str

    def _preprocess_text(self, text: str) -> str:
        """
        Finds and replaces all timestamp-like strings in the text with
        the special time token sequences.
        """
        # Regex to find numbers (integer or float) followed by "seconds"
        # or within a [start, end] bracket format commonly used in annotations.
        # This can be expanded to cover more timestamp formats.
        timestamp_pattern = r"(\d+\.?\d*)\s*seconds"
        
        # Use a function with re.sub to replace each found timestamp
        def replacer(match):
            return self._format_time_to_tokens(match.group(1))

        # Replace all occurrences in the text
        processed_text = re.sub(timestamp_pattern, replacer, text)
        
        return processed_text

    def __call__(
        self,
        text: Union[TextInput, PreTokenizedInput, List[TextInput], List[PreTokenizedInput]] = None,
        *args,
        **kwargs
    ):
        """
        Overrides the default __call__ method to preprocess text before tokenization.
        """
        if text:
            if isinstance(text, str):
                text = self._preprocess_text(text)
            elif isinstance(text, list):
                text = [self._preprocess_text(t) for t in text]

        # Call the parent processor's __call__ method with the processed text
        return super().__call__(text=text, *args, **kwargs)

def VQwen3VLProcessor_from_pretrained(model_name_or_path: str):
    """Factory function to load the tokenizer and create our custom processor."""
    tokenizer = Qwen2TokenizerFast.from_pretrained(model_name_or_path)
    processor = CustomQwen3VLProcessor.from_pretrained(model_name_or_path)
    processor.tokenizer = tokenizer
    return processor