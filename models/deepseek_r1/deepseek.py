import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np

MODEL_MAP = {
    "8b": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "14b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "32b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
}


class DeepSeekWrapper:
    def __init__(self, device="auto"):
        # BBScore required attributes; model loads in get_model(model_id)
        self.postprocess_fn = None
        self.static = False
        self.slug = "DeepSeek-R1"
        self.commit = "main"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._device_map = device
        self.model = None
        self.tokenizer = None
        self.model_id = None
        self.preprocess_fn = lambda x: x

    def layers(self):
        """Return supported layer spec; framework uses 'all'."""
        return ["all"]

    def get_model(self, model_id=None):
        """Load and return the underlying model. model_id is '8b', '14b', or '32b'."""
        size = (model_id or "8b").strip().lower()
        if size not in MODEL_MAP:
            raise ValueError(f"Unknown model_id: {model_id}. Choose from 8b, 14b, 32b.")
        if self.model_id == MODEL_MAP[size]:
            return self.model
        self.model_id = MODEL_MAP[size]
        print(f"[BBScore] Loading DeepSeek-R1-{size} from {self.model_id}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
            device_map=self._device_map,
            output_hidden_states=True,
            trust_remote_code=True,
        )
        self.model.eval()
        self.slug = self.model_id.split("/")[-1]
        return self.model

    def get_preprocessing(self):
        """Return identity transform; text model does not need image preprocessing."""
        return lambda x: x

    @property
    def identifier(self):
        """Unique identifier for result filenames."""
        return f"deepseek-{self.slug}"

    def __call__(self, sentences, layers=None):
        """
        Core extraction: encode sentences and return mean-pooled hidden states per layer.
        """
        if isinstance(sentences, str):
            sentences = [sentences]

        inputs = self.tokenizer(
            sentences,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        all_layer_features = []
        mask = inputs["attention_mask"]

        for layer_hs in outputs.hidden_states:
            expanded_mask = mask.unsqueeze(-1).expand(layer_hs.size()).float()
            sum_embeddings = torch.sum(layer_hs * expanded_mask, 1)
            count_mask = torch.clamp(expanded_mask.sum(1), min=1e-9)
            mean_pooled = (sum_embeddings / count_mask).cpu().numpy()
            all_layer_features.append(mean_pooled)

        return np.array(all_layer_features)
