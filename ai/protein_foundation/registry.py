from typing import Dict
import numpy as np

from ai.protein_foundation.model_manager import HAS_TORCH, ModelUnavailableError, model_manager

if HAS_TORCH:
    import torch


class BaseProteinModel:
    def embed(self, sequence: str) -> Dict[str, np.ndarray]:
        """Calculates embeddings and returns numpy arrays."""
        raise NotImplementedError()


class ESM2Adapter(BaseProteinModel):
    def embed(self, sequence: str) -> Dict[str, np.ndarray]:
        model, tokenizer = model_manager.get_model_and_tokenizer("esm2")
        if not tokenizer or not HAS_TORCH:
            raise ModelUnavailableError(
                "ESM-2 tokenizer/model unavailable; random mock fallback is disabled."
            )

        inputs = tokenizer(sequence, return_tensors="pt")
        inputs = {k: v.to(model_manager.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            last_hidden = outputs.last_hidden_state[0].cpu().numpy()
            if last_hidden.shape[0] > len(sequence):
                last_hidden = last_hidden[1 : len(sequence) + 1]

            pooled = outputs.pooler_output[0].cpu().numpy() if getattr(outputs, "pooler_output", None) is not None else None
            if pooled is None or len(pooled) == 0:
                pooled = np.mean(last_hidden, axis=0)

        return {"per_residue": last_hidden, "pooled": pooled}


class ProtBERTAdapter(BaseProteinModel):
    def embed(self, sequence: str) -> Dict[str, np.ndarray]:
        model, tokenizer = model_manager.get_model_and_tokenizer("protbert")
        if not tokenizer or not HAS_TORCH:
            raise ModelUnavailableError(
                "ProtBERT tokenizer/model unavailable; random mock fallback is disabled."
            )

        spaced_sequence = " ".join(list(sequence))
        inputs = tokenizer(spaced_sequence, return_tensors="pt")
        inputs = {k: v.to(model_manager.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            last_hidden = outputs.last_hidden_state[0].cpu().numpy()
            if last_hidden.shape[0] > len(sequence):
                last_hidden = last_hidden[1 : len(sequence) + 1]
            pooled = np.mean(last_hidden, axis=0)

        return {"per_residue": last_hidden, "pooled": pooled}


class EmbeddingRegistry:
    def __init__(self):
        self._registry: Dict[str, BaseProteinModel] = {
            "esm2": ESM2Adapter(),
            "protbert": ProtBERTAdapter(),
        }

    def get(self, name: str) -> BaseProteinModel:
        key = name.lower()
        if key not in self._registry:
            raise KeyError(f"Embedding model '{name}' is not registered in PROTEA.")
        return self._registry[key]

    def register(self, name: str, adapter: BaseProteinModel):
        self._registry[name.lower()] = adapter


registry = EmbeddingRegistry()
