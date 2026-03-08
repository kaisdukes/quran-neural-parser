import unittest

import torch

from src.model.transformer_parser import TransformerParser


class TransformerParserTest(unittest.TestCase):

    def test_forward_shape(self):
        model = TransformerParser(
            num_positions=4,
            position_feature_dim=16,
            output_dim=12,
            num_lemmas=100,
            model_dim=32,
            lemma_embedding_dim=16,
            num_heads=4,
            num_layers=2,
            feedforward_dim=64,
            dropout=0.1)

        x = torch.randn(3, 64)
        lemma_ids = torch.randint(0, 101, (3, 4))
        outputs = model(x, lemma_ids)

        self.assertEqual(outputs.shape, (3, 12))


if __name__ == '__main__':
    unittest.main()
