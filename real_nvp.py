import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import time
import random
import argparse
from tqdm import trange

from metrics import Metrics
from datasets import TwoDDatasets


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim, use_batchnorm=False):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                   nn.Linear(hidden_dim, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CouplingLayer(nn.Module):
    def __init__(self, dim, mask, hidden_dim, use_batchnorm):
        super().__init__()
        self.mask = mask
        self.scale_net = MLP(dim, dim, hidden_dim, use_batchnorm)
        self.shift_net = MLP(dim, dim, hidden_dim, use_batchnorm)

    def forward(self, x):
        x_masked = x * self.mask
        s = self.scale_net(x_masked) * (1 - self.mask)
        t = self.shift_net(x_masked) * (1 - self.mask)
        y = x_masked + (1 - self.mask) * (x * torch.exp(s) + t)
        log_det = s.sum(dim=1)
        return y, log_det

    def inverse(self, y):
        y_masked = y * self.mask
        s = self.scale_net(y_masked) * (1 - self.mask)
        t = self.shift_net(y_masked) * (1 - self.mask)
        x = y_masked + (1 - self.mask) * (y - t) * torch.exp(-s)
        log_det = -s.sum(dim=1)
        return x, log_det


class RealNVP(nn.Module):
    def __init__(self, dim, n_layers, hidden_dim, use_batchnorm):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            mask = torch.tensor([i % 2, (i + 1) % 2], dtype=torch.float32)
            self.layers.append(CouplingLayer(dim, mask, hidden_dim, use_batchnorm))

    def forward(self, x):
        log_det = 0
        for layer in self.layers:
            x, ld = layer(x)
            log_det += ld
        return x, log_det

    def inverse(self, z):
        log_det = 0
        for layer in reversed(self.layers):
            z, ld = layer.inverse(z)
            log_det += ld
        return z, log_det


def compute_mode_coverage(dataset_name, real, gen, r=0.3):
    from sklearn.cluster import KMeans

    real = real if isinstance(real, np.ndarray) else real.cpu().numpy()
    gen = gen if isinstance(gen, np.ndarray) else gen.cpu().numpy()

    if dataset_name == 'concentric_circles':
        real_r = np.linalg.norm(real, axis=1)
        gen_r = np.linalg.norm(gen, axis=1)
        if len(real_r) < 2 or len(gen_r) < 2:
            return 0.0
        km = KMeans(n_clusters=2, random_state=42, n_init=10)
        km.fit(real_r.reshape(-1, 1))
        labels = km.labels_
        inner_label = int(labels[np.argmin(real_r)])
        outer_label = int(labels[np.argmax(real_r)])
        inner_r = real_r[labels == inner_label]
        outer_r = real_r[labels == outer_label]
        if len(inner_r) == 0 or len(outer_r) == 0:
            return 0.0
        il, ih = np.percentile(inner_r, 5), np.percentile(inner_r, 95)
        ol, oh = np.percentile(outer_r, 5), np.percentile(outer_r, 95)
        bw = max(0.05, 0.5 * (ih - il), 0.5 * (oh - ol))
        il -= bw; ih += bw; ol -= bw; oh += bw
        inner_frac_gen = np.sum((gen_r >= il) & (gen_r <= ih)) / len(gen_r)
        outer_frac_gen = np.sum((gen_r >= ol) & (gen_r <= oh)) / len(gen_r)
        inner_frac_real = np.sum((real_r >= il) & (real_r <= ih)) / len(real_r)
        outer_frac_real = np.sum((real_r >= ol) & (real_r <= oh)) / len(real_r)
        inner_ratio = min(inner_frac_gen / max(inner_frac_real, 1e-9), 1.0)
        outer_ratio = min(outer_frac_gen / max(outer_frac_real, 1e-9), 1.0)
        return (inner_ratio + outer_ratio) / 2.0

    if dataset_name == 'gaussian_mixture':
        n_modes = 8
    elif dataset_name == 'two_moons':
        n_modes = 2
    else:
        return 0.0

    if len(real) < n_modes or len(gen) < n_modes:
        return 0.0

    km = KMeans(n_clusters=n_modes, random_state=42, n_init=10)
    km.fit(real)
    centers = km.cluster_centers_
    real_labels = km.labels_

    ratios = []
    for i, c in enumerate(centers):
        real_mode = real[real_labels == i]
        if len(real_mode) < 10:
            continue
        radius = np.percentile(np.linalg.norm(real_mode - c, axis=1), 95)
        if radius < 1e-6:
            continue
        gen_in = np.sum(np.linalg.norm(gen - c, axis=1) < radius)
        frac_gen = gen_in / len(gen)
        frac_real = len(real_mode) / len(real)
        ratio = min(frac_gen / max(frac_real, 1e-9), 1.0)
        ratios.append(ratio)
    if not ratios:
        return 0.0
    return float(np.mean(ratios))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output_dir = 'outputs/realnvp_outputs'
    os.makedirs(output_dir, exist_ok=True)

    datasets_names = ['two_moons', 'gaussian_mixture', 'concentric_circles']
    configs = [
        dict(n_layers=4, hidden_dim=64, use_batchnorm=False, lr=1e-3, n_epochs=150),
        dict(n_layers=6, hidden_dim=64, use_batchnorm=False, lr=1e-3, n_epochs=150),
        dict(n_layers=6, hidden_dim=64, use_batchnorm=False, lr=1e-3, n_epochs=150),
        dict(n_layers=6, hidden_dim=128, use_batchnorm=False, lr=1e-3, n_epochs=150),
        dict(n_layers=6, hidden_dim=128, use_batchnorm=False, lr=1e-3, n_epochs=150),
        dict(n_layers=6, hidden_dim=128, use_batchnorm=True, lr=5e-4, n_epochs=150),
    ]
    batch_size = 256

    datasets = TwoDDatasets(n_samples=10000, random_state=args.seed).create_all_datasets()
    metrics = Metrics(device=device)

    for dataset_name in datasets_names:
        for cfg_id, cfg in enumerate(configs):
            print(f"\n=== RealNVP | {dataset_name} | cfg {cfg_id + 1} | seed {args.seed} ===")
            data = datasets[dataset_name]['data'].to(device)

            model = RealNVP(dim=2, n_layers=cfg['n_layers'],
                            hidden_dim=cfg['hidden_dim'],
                            use_batchnorm=cfg['use_batchnorm']).to(device)
            optimizer = optim.Adam(model.parameters(), lr=cfg['lr'])
            metrics_history = []
            start_time = time.time()

            for epoch in trange(1, cfg['n_epochs'] + 1):
                perm = torch.randperm(data.size(0))
                for i in range(0, data.size(0), batch_size):
                    batch = data[perm[i:i + batch_size]]
                    if batch.size(0) < batch_size:
                        continue
                    z, log_det = model(batch)
                    log_prob = -0.5 * (z ** 2).sum(dim=1)
                    loss = -(log_prob + log_det).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                if epoch % 50 == 0 or epoch == 1:
                    with torch.no_grad():
                        z = torch.randn(1000, 2, device=device)
                        samples, _ = model.inverse(z)
                        samples = samples.detach().cpu().numpy()
                    real_np = data[:1000].cpu().numpy()
                    metric_vals = metrics.compute_all_metrics(
                        real_np, samples, true_distribution=dataset_name)
                    metric_vals['epoch'] = epoch
                    metric_vals['mode_coverage'] = compute_mode_coverage(
                        dataset_name, real_np, samples)
                    metrics_history.append(metric_vals)

                    plt.figure(figsize=(5, 5))
                    plt.scatter(real_np[:, 0], real_np[:, 1], alpha=0.3, label='Real')
                    plt.scatter(samples[:, 0], samples[:, 1], alpha=0.5, label='Generated')
                    plt.legend()
                    plt.title(f"{dataset_name} | cfg {cfg_id + 1} | epoch {epoch}")
                    plt.savefig(f"{output_dir}/{dataset_name}_cfg{cfg_id + 1}_epoch{epoch}.png")
                    plt.close()

            total_time = time.time() - start_time
            df = pd.DataFrame(metrics_history)
            df['dataset'] = dataset_name
            df['config_id'] = cfg_id + 1
            df['seed'] = args.seed
            df['n_layers'] = cfg['n_layers']
            df['hidden_dim'] = cfg['hidden_dim']
            df['use_batchnorm'] = cfg['use_batchnorm']
            df['total_training_time'] = total_time
            df.to_csv(f"{output_dir}/metrics_{dataset_name}_cfg{cfg_id + 1}.csv", index=False)
            print(f"Finished in {total_time:.2f}s")

    print("\nAll RealNVP experiments finished")