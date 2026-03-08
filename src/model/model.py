import torch
from torch import nn

from .feature_vector import get_feature_vector_and_lemma_ids
from ..syntax.syntax_graph import SyntaxGraph
from ..parser.stack import Stack
from ..parser.queue import Queue
from ..parser.parser_action import decode_parser_action
from ..lexicography.lemma_service import LemmaService


class Model:
    def __init__(self, parser_model: nn.Module):
        self._parser_model = parser_model
        self._device = next(parser_model.parameters()).device
        self._parser_model.eval()

    def action(
        self,
            lemma_service: LemmaService,
            graph: SyntaxGraph,
            stack: Stack,
            queue: Queue):

        feature_vector, lemma_ids = get_feature_vector_and_lemma_ids(
            lemma_service,
            graph,
            stack,
            queue)

        with torch.no_grad():
            outputs = self._parser_model(
                torch.tensor(
                    feature_vector.values,
                    dtype=torch.float32,
                    device=self._device).unsqueeze(0),
                torch.tensor(
                    lemma_ids,
                    dtype=torch.long,
                    device=self._device).unsqueeze(0))

        action = torch.argmax(outputs, dim=1).item()
        return decode_parser_action(action)
