from typing import Any, Dict, Optional, Tuple
from services.api.core.logging import logger

try:
    import torch
    from transformers import AutoTokenizer, BertModel, EsmModel

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.warning("PyTorch or Transformers library not installed; pretrained protein LMs unavailable.")


class ModelUnavailableError(RuntimeError):
    """Raised when required pretrained protein language model weights cannot be loaded."""


class ModelManager:
    _instance: Optional["ModelManager"] = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.device = "cpu"
        if HAS_TORCH:
            if torch.cuda.is_available():
                self.device = "cuda"
                logger.info(f"CUDA available. Serving protein LMs on GPU: {torch.cuda.get_device_name(0)}")
            else:
                logger.info("CUDA not available. Serving protein LMs on CPU.")

        self.models: Dict[str, Any] = {}
        self.tokenizers: Dict[str, Any] = {}
        self._initialized = True

    def get_model_and_tokenizer(self, model_name: str) -> Tuple[Any, Any]:
        """Loads and returns pretrained model and tokenizer; never falls back to random mock weights."""
        key = model_name.lower()
        if key in self.models and self.tokenizers.get(key) is not None:
            return self.models[key], self.tokenizers[key]

        if not HAS_TORCH:
            raise ModelUnavailableError(
                f"Cannot load '{key}': PyTorch and HuggingFace transformers are not installed."
            )

        try:
            if "esm2" in key:
                hf_name = "facebook/esm2_t30_150M_UR50D"
                tokenizer = AutoTokenizer.from_pretrained(hf_name)
                model = EsmModel.from_pretrained(hf_name)
            elif "protbert" in key:
                hf_name = "Rostlab/prot_bert"
                tokenizer = AutoTokenizer.from_pretrained(hf_name)
                model = BertModel.from_pretrained(hf_name)
            else:
                raise ValueError(f"Unknown protein language model request: {model_name}")

            model.to(self.device)
            model.eval()
            self.models[key] = model
            self.tokenizers[key] = tokenizer
            logger.info(f"Loaded and cached pretrained protein model '{key}' on {self.device}.")
            return model, tokenizer
        except ValueError:
            raise
        except Exception as e:
            raise ModelUnavailableError(
                f"Pretrained protein model '{key}' unavailable (offline or missing weights): {e}. "
                "Random fallback embeddings are prohibited by PROTEA scientific policy."
            ) from e


model_manager = ModelManager()
