from typing import List
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import Adam

from .transformer_parser import TransformerParser
from .checkpoint import save_transformer_checkpoint
from .parser_dataset import ParserDataset
from .model import Model
from ..morphology.part_of_speech import PartOfSpeech
from ..lexicography.lemma_service import LemmaService
from ..syntax.syntax_graph import SyntaxGraph
from ..parser.parser import Parser
from ..parser.parser_action import ParserAction, encode_parser_action
from ..parser.action_type import ActionType
from ..parser.elas import Elas


def train_and_test(
        lemma_service: LemmaService,
        train_graphs: List[SyntaxGraph],
        test_graphs: List[SyntaxGraph],
        *,
        checkpoint_path: Path | None = Path('.model/transformer_parser.pt'),
        num_epochs: int = 20,
        f1_threshold: float = 0.86):

    print('Preparing data...')
    training_data = ParserDataset(lemma_service, train_graphs)
    print(f'{len(training_data._feature_vectors)} training examples')

    num_positions = 4
    total_feature_dim = len(training_data._feature_vectors[0])
    if total_feature_dim % num_positions != 0:
        raise ValueError(
            f'Expected feature vector dimension to be divisible by {num_positions}, got {total_feature_dim}.')

    position_feature_dim = total_feature_dim // num_positions
    output_dim = encode_parser_action(ParserAction(ActionType.EMPTY, PartOfSpeech.VERB)) + 1
    num_lemmas = lemma_service.count
    model_dim = 256
    lemma_embedding_dim = 128
    num_heads = 8
    num_layers = 3
    feedforward_dim = 512
    dropout = 0.1
    batch_size = 32
    learning_rate = 0.0003

    data_loader = DataLoader(training_data, batch_size=batch_size, shuffle=True)
    test_graph_count = len(test_graphs)
    if test_graph_count == 0:
        raise ValueError('No test graphs provided.')

    model_config: dict[str, int | float] = {
        'num_positions': num_positions,
        'position_feature_dim': position_feature_dim,
        'output_dim': output_dim,
        'num_lemmas': num_lemmas,
        'model_dim': model_dim,
        'lemma_embedding_dim': lemma_embedding_dim,
        'num_heads': num_heads,
        'num_layers': num_layers,
        'feedforward_dim': feedforward_dim,
        'dropout': dropout
    }

    parser_model = TransformerParser(
        num_positions=num_positions,
        position_feature_dim=position_feature_dim,
        output_dim=output_dim,
        num_lemmas=num_lemmas,
        model_dim=model_dim,
        lemma_embedding_dim=lemma_embedding_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        feedforward_dim=feedforward_dim,
        dropout=dropout)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parser_model = parser_model.to(device)

    loss_function = nn.CrossEntropyLoss()
    optimizer = Adam(parser_model.parameters(), lr=learning_rate)
    best_f1 = 0.0

    # train
    for epoch in range(num_epochs):
        parser_model.train()
        for feature_vector, lemma_ids, label in data_loader:
            feature_vector = feature_vector.to(device)
            lemma_ids = lemma_ids.to(device)
            label = label.to(device)

            # forward pass
            outputs = parser_model(feature_vector, lemma_ids)
            loss = loss_function(outputs, label)

            # backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print('Epoch [{}/{}], Loss: {:.4f}'.format(epoch+1, num_epochs, loss.item()))

        # test
        parser_model.eval()
        elas = Elas()
        model = Model(parser_model)
        for expected_graph in test_graphs:
            output_graph = expected_graph.only_tokens()
            parser = Parser(model, lemma_service, output_graph)
            try:
                parser.parse()
            except Exception as e:
                print(e)
            elas.compare(expected_graph, output_graph)

        print(f'F1 score: {elas.f1_score}')
        if elas.f1_score >= best_f1:
            best_f1 = elas.f1_score
            if checkpoint_path is not None:
                save_transformer_checkpoint(
                    checkpoint_path,
                    parser_model,
                    model_config,
                    metrics={
                        'epoch': epoch + 1,
                        'f1_score': elas.f1_score,
                        'test_graph_count': test_graph_count
                    })
                print(f'Saved checkpoint: {checkpoint_path}')

        if elas.f1_score >= f1_threshold:
            break

    return parser_model, best_f1
