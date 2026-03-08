#!/usr/bin/env python3
from argparse import ArgumentParser
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from src.container import Container
from src.model.checkpoint import load_transformer_checkpoint, save_transformer_checkpoint
from src.model.train import train_and_test
from src.model.transformer_parser import TransformerParser


def split_treebank(graphs, fold: int):
    train_graphs = []
    test_graphs = []
    for i, graph in enumerate(graphs):
        if i % 10 == fold:
            test_graphs.append(graph)
        else:
            train_graphs.append(graph)
    return train_graphs, test_graphs


def run_real_data_dry_run(
        fold: int,
        train_limit: int,
        test_limit: int,
        epochs: int,
        checkpoint_path: Path):

    print('Preparing container (uses local .data cache when available)...')
    container = Container()
    train_graphs, test_graphs = split_treebank(container.syntax_service.graphs, fold)
    train_graphs = train_graphs[:train_limit]
    test_graphs = test_graphs[:test_limit]

    print(f'Using {len(train_graphs)} train graphs and {len(test_graphs)} test graphs.')
    _, best_f1 = train_and_test(
        container.lemma_service,
        train_graphs,
        test_graphs,
        checkpoint_path=checkpoint_path,
        num_epochs=epochs,
        f1_threshold=1.1)

    model, payload = load_transformer_checkpoint(checkpoint_path)
    metrics = payload.get('metrics', {})
    print(f'Checkpoint reloaded: {checkpoint_path}')
    print(f'Best F1 from dry-run: {best_f1:.4f}')
    print(f'Metrics in checkpoint: {metrics}')
    print(f'Loaded model type: {type(model).__name__}')


def run_synthetic_dry_run(
        epochs: int,
        checkpoint_path: Path):

    print('Running synthetic dry-run...')
    num_positions = 4
    position_feature_dim = 16
    output_dim = 12
    num_lemmas = 500
    model_config = {
        'num_positions': num_positions,
        'position_feature_dim': position_feature_dim,
        'output_dim': output_dim,
        'num_lemmas': num_lemmas,
        'model_dim': 64,
        'lemma_embedding_dim': 32,
        'num_heads': 4,
        'num_layers': 2,
        'feedforward_dim': 128,
        'dropout': 0.1
    }

    model = TransformerParser(**model_config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    n = 512
    x = torch.randn(n, num_positions * position_feature_dim)
    lemma_ids = torch.randint(0, num_lemmas + 1, (n, num_positions))
    labels = torch.randint(0, output_dim, (n,))
    train_size = int(0.8 * n)

    train_ds = TensorDataset(x[:train_size], lemma_ids[:train_size], labels[:train_size])
    test_ds = TensorDataset(x[train_size:], lemma_ids[train_size:], labels[train_size:])
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64)

    optimizer = Adam(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_x, batch_lemma_ids, batch_labels in train_loader:
            batch_x = batch_x.to(device)
            batch_lemma_ids = batch_lemma_ids.to(device)
            batch_labels = batch_labels.to(device)

            logits = model(batch_x, batch_lemma_ids)
            loss = loss_fn(logits, batch_labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f'Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f}')

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_x, batch_lemma_ids, batch_labels in test_loader:
            batch_x = batch_x.to(device)
            batch_lemma_ids = batch_lemma_ids.to(device)
            logits = model(batch_x, batch_lemma_ids)
            predictions = torch.argmax(logits, dim=1).cpu()
            correct += int((predictions == batch_labels).sum().item())
            total += batch_labels.shape[0]

    accuracy = correct / total
    save_transformer_checkpoint(
        checkpoint_path,
        model,
        model_config,
        metrics={'synthetic_accuracy': accuracy, 'epochs': epochs})
    restored, payload = load_transformer_checkpoint(checkpoint_path)
    print(f'Synthetic accuracy: {accuracy:.4f}')
    print(f'Checkpoint reloaded: {checkpoint_path}')
    print(f'Loaded model type: {type(restored).__name__}')
    print(f'Metrics in checkpoint: {payload.get("metrics", {})}')


def main():
    parser = ArgumentParser(description='Dry-run training/evaluation for transformer parser.')
    parser.add_argument('--fold', type=int, default=0, help='Fold index for treebank split (0-9).')
    parser.add_argument('--train-limit', type=int, default=200, help='Max train graphs for dry-run.')
    parser.add_argument('--test-limit', type=int, default=60, help='Max test graphs for dry-run.')
    parser.add_argument('--epochs', type=int, default=2, help='Number of epochs for dry-run.')
    parser.add_argument(
        '--checkpoint',
        type=Path,
        default=Path('.model/transformer_parser_dry_run.pt'),
        help='Checkpoint output path.')
    parser.add_argument(
        '--synthetic-fallback',
        action='store_true',
        help='Fallback to synthetic dry-run if real-data flow fails.')
    args = parser.parse_args()

    try:
        run_real_data_dry_run(
            fold=args.fold,
            train_limit=args.train_limit,
            test_limit=args.test_limit,
            epochs=args.epochs,
            checkpoint_path=args.checkpoint)
    except Exception as ex:
        if not args.synthetic_fallback:
            raise
        print(f'Real-data dry-run failed: {ex}')
        run_synthetic_dry_run(args.epochs, args.checkpoint)


if __name__ == '__main__':
    main()
