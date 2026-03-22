"""
Extract DeepSeek R1 hidden states for LeBel2023 stories with mean pooling over content words.

Uses the project's model wrapper (models/deepseek_r1.DeepSeekWrapper) for loading.
Same logic as run_gpt2xl_lebel2023_mean_pooling.py: mean over word-level embeddings, excluding function words.
Output: NPZ with hidden_states (n_stories, n_layers, hidden_size), story_ids, layer_names.

Supports DeepSeek-R1 sizes 8b, 14b, and 32b (via --size).

Requires GPU. Run from bbscore_public root with SCIKIT_LEARN_DATA set, e.g.:
  cd bbscore_public && python final_projects/run_deepseek8b_lebel2023_mean_pooling.py --size 8b
"""

import os
import sys
import argparse
import numpy as np
import torch
from tqdm import tqdm

# Add project root for data imports (parent of this script's directory)
if __name__ == "__main__":
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in sys.path:
        sys.path.insert(0, _root)

from data.LeBel2023 import LeBel2023StimulusSet
from models.deepseek_r1 import DeepSeekWrapper

# -----------------------------------------------------------------------------
# Constants (DeepSeek-R1 via wrapper; N_LAYERS/HIDDEN_DIM set from config in main)
# -----------------------------------------------------------------------------
CONTEXT_LENGTH = 1024
OUTPUT_TEMPLATE = "deepseek{size}_lebel2023_mean_content_pooled.npz"

DEBUG = os.environ.get("DEBUG_DEEPSEEK_EXTRACT", "").lower() in ("1", "true", "yes")

# Function words to exclude from mean pooling (same as GPT-2 script)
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
# Token alignment (Llama/SentencePiece uses ▁ for space; also support Ġ, ##)
# -----------------------------------------------------------------------------
def strip_token(token: str) -> str:
    if token.startswith("Ġ"):  # GPT-2
        return token[1:]
    if token.startswith("▁"):  # SentencePiece / Llama
        return token[1:]
    if token.startswith("##"):  # BERT-style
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
    parser = argparse.ArgumentParser(
        description="Extract DeepSeek-R1 hidden states for LeBel2023 with mean content-word pooling."
    )
    parser.add_argument(
        "--size",
        "--model-size",
        dest="size",
        default="8b",
        choices=["8b", "14b", "32b"],
        help="DeepSeek-R1 model size to use (default: 8b).",
    )
    args = parser.parse_args()
    size = args.size

    if not torch.cuda.is_available():
        raise RuntimeError("This script requires a GPU. CUDA is not available.")
    device = "cuda"
    print(f"Using device: {device}")
    print(f"Using DeepSeek-R1-{size}")

    # Use project's DeepSeek R1 wrapper (same as BBScore pipeline)
    wrapper = DeepSeekWrapper(device=device)
    model = wrapper.get_model(size)
    tokenizer = wrapper.tokenizer
    tokenizer.padding_side = "left"  # match GPT-2 script for left-padded context

    N_LAYERS = model.config.num_hidden_layers
    HIDDEN_DIM = model.config.hidden_size
    print(f"Model config: {N_LAYERS} layers, hidden_size={HIDDEN_DIM}")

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
            continue

        n_processed += 1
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

        # hidden_states: index 0 = embeddings, 1..32 = model.layers.0 .. model.layers.31
        all_hidden = outputs.hidden_states

        token_list = tokenizer.convert_ids_to_tokens(trimmed_ids.squeeze(0).tolist())

        if DEBUG and idx == 0:
            _h0 = all_hidden[1][0, -valid_length:, :]
            print(f"[DEBUG] story 0: n_words={len(words)}, valid_length={valid_length}")
            print(f"[DEBUG] raw hidden (layer 0, last token): min={_h0.min().item():.6f} max={_h0.max().item():.6f} norm={_h0[-1].norm().item():.6f}")

        for layer_idx in range(N_LAYERS):
            h = all_hidden[layer_idx + 1]
            # (1, seq_len, hidden_dim) -> last valid_length tokens; cast to float32 for npz
            token_embeddings = h[0, -valid_length:, :].float().detach().cpu()

            aligned = align_tokens_to_words(token_embeddings, token_list, words)
            story_vec = mean_content_word_pooling(aligned, words)
            hidden_states_all[idx, layer_idx, :] = story_vec.detach().cpu().float().numpy()

            if DEBUG and idx == 0 and layer_idx == N_LAYERS - 1:
                print(f"[DEBUG] aligned shape={aligned.shape}, story_vec norm={story_vec.norm().item():.6f}")
                print(f"[DEBUG] written slice norm={np.linalg.norm(hidden_states_all[0, N_LAYERS - 1, :]):.6f}")

    if n_processed == 0:
        print("WARNING: No stories had non-empty text (all words were empty). Output is all zeros.")
        print("Check that LeBel2023 TextGrids are downloaded and parsed (SCIKIT_LEARN_DATA, data dir).")
    elif DEBUG:
        print(f"[DEBUG] Processed {n_processed} stories with non-empty text.")

    # Save (same npz layout as GPT-2 script: hidden_states, story_ids, layer_names, pooling)
    output_npz = OUTPUT_TEMPLATE.format(size=size)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), output_npz)
    np.savez(
        out_path,
        hidden_states=hidden_states_all,
        story_ids=np.array(story_ids, dtype=object),
        layer_names=np.array([f"model.layers.{i}" for i in range(N_LAYERS)], dtype=object),
        pooling="mean_content_words",
    )
    print(f"Saved to {out_path}")
    print(f"  hidden_states: {hidden_states_all.shape}")
    print(f"  story_ids: {len(story_ids)}")
    print(f"  layer_names: {N_LAYERS}")


if __name__ == "__main__":
    main()
