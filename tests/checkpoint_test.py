import tempfile
import unittest
from pathlib import Path

import torch

from src.model.checkpoint import load_transformer_checkpoint, save_transformer_checkpoint
from src.model.transformer_parser import TransformerParser


class CheckpointTest(unittest.TestCase):

    def test_roundtrip(self):
        config = {
            'num_positions': 4,
            'position_feature_dim': 8,
            'output_dim': 10,
            'num_lemmas': 40,
            'model_dim': 16,
            'lemma_embedding_dim': 8,
            'num_heads': 4,
            'num_layers': 1,
            'feedforward_dim': 32,
            'dropout': 0.1
        }
        model = TransformerParser(**config)
        x = torch.randn(2, 32)
        lemma_ids = torch.randint(0, 41, (2, 4))
        logits_before = model(x, lemma_ids)

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / 'model.pt'
            save_transformer_checkpoint(
                checkpoint_path,
                model,
                config,
                metrics={'epoch': 1})

            restored, payload = load_transformer_checkpoint(checkpoint_path)
            logits_after = restored(x, lemma_ids)

        self.assertEqual(logits_before.shape, logits_after.shape)
        self.assertEqual(payload['metrics']['epoch'], 1)


if __name__ == '__main__':
    unittest.main()
