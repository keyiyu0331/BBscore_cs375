from models import MODEL_REGISTRY
from .deepseek import DeepSeekWrapper

MODEL_REGISTRY["deepseek-8b"] = {
    "class": DeepSeekWrapper,
    "model_id_mapping": "8b",
}
MODEL_REGISTRY["deepseek-14b"] = {
    "class": DeepSeekWrapper,
    "model_id_mapping": "14b",
}
MODEL_REGISTRY["deepseek-32b"] = {
    "class": DeepSeekWrapper,
    "model_id_mapping": "32b",
}
