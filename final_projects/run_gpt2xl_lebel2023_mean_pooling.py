"""
Extract GPT-2 XL hidden states for LeBel2023 stories with mean pooling over content words.

Pooling: mean over word-level embeddings, excluding function words (the, a, is, ...).
Output: NPZ with hidden_states (n_stories, 48, 1600), story_ids, layer_names.

Run from bbscore_public root with SCIKIT_LEARN_DATA set:
  cd bbscore_public && python gpt2xl_lebel2023/run_gpt2xl_lebel2023_mean_pooling.py
"""

import os
import sys
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add project root for data imports (parent of this script's directory)
if __name__ == "__main__":
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in sys.path:
        sys.path.insert(0, _root)

from data.LeBel2023 import LeBel2023StimulusSet

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
CONTEXT_LENGTH = 1024
N_LAYERS = 48
HIDDEN_DIM = 1600
MODEL_ID = "gpt2-xl"
OUTPUT_NPZ = "gpt2xl_lebel2023_mean_content_pooled.npz"

# Set to True to print debug info for the first story only (to find why output is zeros)
DEBUG = os.environ.get("DEBUG_GPT2XL_EXTRACT", "").lower() in ("1", "true", "yes")

# Function words to exclude from mean pooling (lowercase; match with DeepSeek pipeline)
FUNCTION_WORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "may", "might", "must", "shall", "can", "need", "dare", "ought", "used",
    "it", "its", "this", "that", "these", "those", "i", "you", "he", "she", "we", "they",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "all", "each", "every", "both", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "just",
    "if", "because", "until", "while", "although", "though", "after", "before",
    "during", "into", "through", "over", "under", "again", "further", "then", "once",
})


# -----------------------------------------------------------------------------
# Token alignment (match BBScore GPT-2)
# -----------------------------------------------------------------------------
def strip_token(token: str) -> str:
    if token.startswith("Ġ"):
        return token[1:]
    if token.startswith("##"):
        return token[2:]
    return token


def align_tokens_to_words(
    token_embeddings: torch.Tensor,
    token_list: list,
    words: list,
) -> torch.Tensor:
    """
    Align token-level embeddings to words (mean over subword tokens per word).
    token_embeddings: (valid_length, hidden_dim)
    Returns: (n_words, hidden_dim)
    """
    stripped_tokens = [strip_token(t) for t in token_list]
    aligned_embeddings = []
    token_index = 0

    for word in words:
        if word == "":
            continue
        current_pieces = []
        current_embeddings = []

        while token_index < len(stripped_tokens) and "".join(current_pieces) != word:
            current_pieces.append(stripped_tokens[token_index])
            current_embeddings.append(token_embeddings[token_index])
            token_index += 1

        if current_embeddings:
            stacked = torch.stack(current_embeddings, dim=0)
            aligned_embeddings.append(stacked.mean(dim=0))
        else:
            fallback = token_embeddings[min(token_index, token_embeddings.size(0) - 1)]
            aligned_embeddings.append(fallback)

    if not aligned_embeddings:
        return token_embeddings[-1:].clone()
    return torch.stack(aligned_embeddings, dim=0)


def mean_content_word_pooling(word_embeddings: torch.Tensor, words: list) -> torch.Tensor:
    """
    Mean over embeddings of content words only (exclude function words).
    word_embeddings: (n_words, hidden_dim)
    words: list of str (same length as first dim of word_embeddings)
    Returns: (hidden_dim,)
    """
    content_ix = [
        i for i, w in enumerate(words)
        if w.lower().strip() not in FUNCTION_WORDS
    ]
    if len(content_ix) == 0:
        return word_embeddings.mean(dim=0)
    return word_embeddings[content_ix].mean(dim=0)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Tokenizer (match BBScore GPT-2)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Model
    print(f"Loading {MODEL_ID}...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    model.eval()
    model.to(device)

    # LeBel2023 stories (no preprocess; we tokenize ourselves)
    print("Loading LeBel2023 stimulus set...")
    stimulus_set = LeBel2023StimulusSet(preprocess=None)
    story_ids = list(stimulus_set.stimuli_ids)
    n_stories = len(stimulus_set)
    if DEBUG:
        print("[DEBUG] Enabled: will print diagnostics for the first story.")
    print(f"Found {n_stories} stories.")

    hidden_states_all = np.zeros((n_stories, N_LAYERS, HIDDEN_DIM), dtype=np.float32)
    n_processed = 0

    for idx in tqdm(range(n_stories), desc="Stories"):
        text = stimulus_set.stimuli[idx]
        words = text.split()
        if DEBUG and idx == 0:
            print(f"[DEBUG] story 0: len(text)={len(text)}, len(words)={len(words)}, repr(text[:120])={repr(text[:120])!r}")
        if not words:
            # Fallback: zero vector or skip; use zeros to keep shape
            continue

        n_processed += 1
        # Tokenize (match BBScore: max_length=1024, left padding, get valid_length)
        encoded = tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=CONTEXT_LENGTH,
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"]
        valid_length = int(attention_mask.sum().item())
        valid_length = max(1, min(valid_length, input_ids.size(1)))
        trimmed_ids = input_ids[:, -valid_length:].clone()

        with torch.no_grad():
            outputs = model(
                input_ids,
                attention_mask=encoded["attention_mask"].to(device),
                output_hidden_states=True,
            )

        # hidden_states: tuple of (1, seq_len, 1600)
        # Index 0 = embeddings, 1..48 = transformer.h.0 .. transformer.h.47
        all_hidden = outputs.hidden_states

        token_list = tokenizer.convert_ids_to_tokens(trimmed_ids.squeeze(0).tolist())

        if DEBUG and idx == 0:
            # Debug first story: where do zeros come from?
            _h0 = all_hidden[1][0, -valid_length:, :]  # layer 0, last valid tokens
            print(f"[DEBUG] story 0: n_words={len(words)}, valid_length={valid_length}")
            print(f"[DEBUG] raw hidden (layer 0, last token): min={_h0.min().item():.6f} max={_h0.max().item():.6f} norm={_h0[-1].norm().item():.6f}")

        for layer_idx in range(N_LAYERS):
            # Layer output: (1, seq_len, 1600) -> take last valid_length tokens
            # Use .detach().cpu() so .numpy() gets a proper copy (avoids zeros from some PyTorch versions)
            h = all_hidden[layer_idx + 1]
            token_embeddings = h[0, -valid_length:, :].detach().cpu()

            aligned = align_tokens_to_words(token_embeddings, token_list, words)
            story_vec = mean_content_word_pooling(aligned, words)
            # Ensure we copy to host and get a contiguous numpy array
            hidden_states_all[idx, layer_idx, :] = story_vec.detach().cpu().float().numpy()

            if DEBUG and idx == 0 and layer_idx == 47:
                print(f"[DEBUG] aligned shape={aligned.shape}, story_vec norm={story_vec.norm().item():.6f}")
                print(f"[DEBUG] written slice norm={np.linalg.norm(hidden_states_all[0, 47, :]):.6f}")

    if n_processed == 0:
        print("WARNING: No stories had non-empty text (all words were empty). Output is all zeros.")
        print("Check that LeBel2023 TextGrids are downloaded and parsed (SCIKIT_LEARN_DATA, data dir).")
    elif DEBUG:
        print(f"[DEBUG] Processed {n_processed} stories with non-empty text.")

    # Save
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), OUTPUT_NPZ)
    np.savez(
        out_path,
        hidden_states=hidden_states_all,
        story_ids=np.array(story_ids, dtype=object),
        layer_names=np.array([f"transformer.h.{i}" for i in range(N_LAYERS)], dtype=object),
        pooling="mean_content_words",
    )
    print(f"Saved to {out_path}")
    print(f"  hidden_states: {hidden_states_all.shape}")
    print(f"  story_ids: {len(story_ids)}")
    print(f"  layer_names: {N_LAYERS}")


if __name__ == "__main__":
    main()
