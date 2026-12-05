"""Independent runner: python -m extensions.train --help."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from survpath.data import Cohort, fit_preprocessing, normalize_expression, read_json, write_json
from survpath.engine import seed_everything, summarize, save_predictions
from survpath.model import SurvPath
from survpath.baselines import build_model
from survpath.survival import survival_nll


def load_patient(cohort, index, state, config, extension, device, rng=None, k=8, radius=512):
    x = torch.tensor(normalize_expression(cohort.expression[index], state), dtype=torch.float32, device=device)[None]
    y = torch.tensor([np.searchsorted(state['edges'], cohort.times[index], side='right')], dtype=torch.long, device=device)
    c = torch.tensor([cohort.censored[index]], dtype=torch.float32, device=device)
    if extension in ('graph', 'rna-baseline'):
        return x, None, y, c, {}
    h, selected = cohort.features(index, config['model']['feature_dim'],
                                  config['max_patches'] if rng is not None else None, rng, True)
    extra = {}
    if extension == 'spatial':
        from .spatial_filter import spatial_neighbors
        coordinates, slide_ids = [], []
        for slide, relative in enumerate(cohort.patients[index]['features']):
            name = Path(relative).stem
            xy = np.load(cohort.root / 'coordinates' / f'{name}.npy', allow_pickle=False)
            feature_count = len(np.load(cohort.path(relative), mmap_mode='r'))
            if xy.shape != (feature_count, 2):
                raise ValueError(f'Coordinates/features do not align: {name}')
            coordinates.append(xy)
            slide_ids.extend([slide] * feature_count)
        xy = np.concatenate(coordinates)[selected]
        slides = np.asarray(slide_ids)[selected]
        extra['neighbors'] = spatial_neighbors(xy, slides, k, radius)
    return x, torch.tensor(h, dtype=torch.float32, device=device)[None], y, c, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extension', choices=['graph', 'noise', 'spatial', 'rna-baseline', 'survpath-baseline'], required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--strength', type=float, default=0.2)
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--rna-std', type=float, default=0.02)
    parser.add_argument('--image-std', type=float, default=0.02)
    parser.add_argument('--patch-drop', type=float, default=0.1)
    parser.add_argument('--consistency-weight', type=float, default=0.1)
    parser.add_argument('--neighbors', type=int, default=8)
    parser.add_argument('--radius', type=float, default=512)
    parser.add_argument('--initial-checkpoint', help='Base SurvPath model.pt for noise/spatial fine-tuning; same split required')
    args = parser.parse_args()
    if args.epochs < 1 or args.fold < 0:
        parser.error('Use positive epochs and a nonnegative fold')
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        parser.error('Choose a fresh output directory')
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    config, cohort = read_json(args.config), Cohort(args.data)
    split = read_json(cohort.root / 'splits' / f'fold_{args.fold}.json')
    lookup = {p['id']: i for i, p in enumerate(cohort.patients)}
    train, validation = ([lookup[name] for name in split[key]] for key in ('train', 'validation'))
    if not train or not validation or len(set(train)) != len(train) or len(set(validation)) != len(validation) or set(train) & set(validation):
        raise ValueError('Invalid patient split')
    device = torch.device(args.device)
    # Training-only fitting is mandatory for all independent extension experiments.
    state = fit_preprocessing(cohort, train, config['model']['bins'], config['normalization'], 'training')
    options = config['model']
    if args.extension == 'graph':
        from .graph_rna import GraphRNA
        model = GraphRNA(len(cohort.genes), cohort.indices, dim=options['dim'], bins=options['bins'],
                         dropout=options['dropout'], strength=args.strength, steps=args.steps)
    elif args.extension == 'rna-baseline':
        model = build_model(cohort, {**config, 'architecture': 'mlp'})
    elif args.extension == 'spatial':
        from .spatial_filter import SpatialSurvPath
        model = SpatialSurvPath(cohort.indices, **options)
    else:
        if args.extension == 'noise':
            from .noise_aware import noise_aware_loss
        model = SurvPath(cohort.indices, **options)
    if args.initial_checkpoint:
        if args.extension not in ('noise', 'spatial'):
            raise ValueError('Initialization is supported only for noise/spatial extensions')
        saved = torch.load(args.initial_checkpoint, map_location='cpu', weights_only=True)
        if saved['genes'] != cohort.genes or saved['pathways'] != cohort.pathways:
            raise ValueError('Checkpoint gene/pathway ordering differs')
        if saved['train_ids'] != split['train'] or saved['validation_ids'] != split['validation']:
            raise ValueError('Checkpoint must use the exact same patient split')
        if saved['preprocessing'].get('bin_scope') != 'training':
            raise ValueError('Use a base checkpoint with training-only preprocessing')
        if saved['config']['model'] != options or saved['config'].get('architecture', 'survpath') != 'survpath':
            raise ValueError('Base checkpoint architecture differs')
        state = saved['preprocessing']
        if args.extension == 'spatial':
            missing, unexpected = model.load_state_dict(saved['model'], strict=False)
            if set(missing) != {'spatial_update.weight'} or unexpected:
                raise ValueError('Unexpected checkpoint keys')
        else:
            model.load_state_dict(saved['model'])
    model.to(device)
    optimizer = torch.optim.RAdam(model.parameters(), lr=config['learning_rate'],
                                  weight_decay=config['weight_decay'], decoupled_weight_decay=True)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'settings.json', {'arguments': vars(args), 'base_config': config,
               'preprocessing': state, 'split': split, 'parameters': sum(p.numel() for p in model.parameters())})
    def patient(index, training=False):
        return load_patient(cohort, index, state, config, args.extension, device,
                            rng if training else None, args.neighbors, args.radius)
    history = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for index in rng.permutation(train):
            x, h, y, c, extra = patient(index, True)
            optimizer.zero_grad(set_to_none=True)
            if args.extension == 'noise':
                loss, _ = noise_aware_loss(model, x, h, y, c, config.get('alpha', 0),
                    args.consistency_weight, args.rna_std, args.image_std, args.patch_drop)
            else:
                loss = survival_nll(model(x, h, **extra)['logits'], y, c, config.get('alpha', 0))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        rows = []
        with torch.no_grad():
            for index in validation:
                x, h, y, c, extra = patient(index)
                prediction = model(x, h, **extra)
                rows.append({'id': cohort.patients[index]['id'], 'time': float(cohort.times[index]),
                    'censored': int(cohort.censored[index]), 'risk': prediction['risk'].item(),
                    'nll': survival_nll(prediction['logits'], y, c, config.get('alpha', 0)).item(),
                    **{f'survival_{j}': v for j, v in enumerate(prediction['survival'][0].tolist())}})
        metrics = summarize(rows)
        history.append({'epoch': epoch + 1, 'training_loss': float(np.mean(losses)), **metrics})
        write_json(output / 'history.json', history)
        # Each epoch is saved, but this runner intentionally does not implement resume.
        torch.save({'model': model.state_dict(), 'arguments': vars(args), 'config': config,
                    'preprocessing': state, 'genes': cohort.genes, 'pathways': cohort.pathways,
                    'train_ids': split['train'], 'validation_ids': split['validation'],
                    'epoch': epoch + 1}, output / 'extension.pt')
        print(history[-1], flush=True)
    save_predictions(output / 'predictions.csv', rows)
    write_json(output / 'metrics.json', {'partition': 'validation', 'independent_test_set': False, **metrics})


if __name__ == '__main__':
    main()
