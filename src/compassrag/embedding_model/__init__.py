from .base import EmbeddingConfig, BaseEmbeddingModel
from .NVEmbedV2 import NVEmbedV2EmbeddingModel


def _get_embedding_model_class(embedding_model_name: str = "nvidia/NV-Embed-v2"):
    """Return the embedding backend used by the published CompassRAG setup."""
    if "NV-Embed-v2" in embedding_model_name:
        return NVEmbedV2EmbeddingModel
    raise ValueError(
        "CompassRAG supports NV-Embed-v2; "
        f"received {embedding_model_name!r}."
    )
