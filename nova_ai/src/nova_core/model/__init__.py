"""NOVA AI Decoder-Only Transformer Models (PyTorch and Pure-Python engines)."""

from nova_core.model.pure_transformer import PureNovaTransformer

__all__ = ["PureNovaTransformer"]

try:
    from nova_core.model.transformer_torch import NovaTransformer  # noqa: F401

    __all__.append("NovaTransformer")
except ImportError:
    pass
