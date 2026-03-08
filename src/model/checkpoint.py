from pathlib import Path
from typing import Any

import torch
from torch import nn

from .transformer_parser import TransformerParser


def save_transformer_checkpoint(
        checkpoint_path: Path,
        model: nn.Module,
        model_config: dict[str, int | float],
        metrics: dict[str, Any] | None = None):

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'model_type': 'transformer_parser',
        'model_config': model_config,
        'state_dict': model.state_dict(),
        'metrics': metrics or {}
    }
    torch.save(payload, checkpoint_path)


def load_transformer_checkpoint(
        checkpoint_path: Path,
        map_location: str | torch.device = 'cpu'):

    payload = torch.load(checkpoint_path, map_location=map_location)
    model_type = payload.get('model_type')
    if model_type != 'transformer_parser':
        raise ValueError(f'Unsupported model type in checkpoint: {model_type}')

    model_config = payload.get('model_config')
    if model_config is None:
        raise ValueError('Missing model_config in checkpoint payload.')

    model = TransformerParser(**model_config)
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model, payload
