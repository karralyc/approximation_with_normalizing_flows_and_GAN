import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import os
import time
import random
import argparse
import matplotlib.pyplot as plt

from metrics import Metrics
from datasets import TwoDDatasets


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CNF(nn.Module):
    def __init__(self, dim, hidden_dim, n_steps=10):
        super().__init__()
        self.dim = dim
        self.n_steps = n_steps
        self.net = nn.Sequential(
            nn.Linear(dim + 1, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, dim))

    def _f(self, z, t):
        t_col = torch.full((z.size(0), 1), float(t),
                           device=z.device, dtype=z.dtype)
        return self.net(torch.cat([z, t_col], dim=1))

    def _divergence(self, z, t, need_grad=True):
        with torch.enable_grad():
            z_req = z.detach().requires_grad_(True)
            fz = self._f(z_req, t)
            div = torch.zeros(z_req.size(0), device=z.device, dtype=z.dtype)
            for i in range(self.dim):
                grad = torch.autograd.grad(
                    fz[:, i].sum(), z_req,
                    retain_graph=True, create_graph=need_grad)[0]
                div = div + grad[:, i]
            if need_grad:
                return fz, div
            return fz.detach(), div.detach()

    def forward(self, x):
        z = x
        log_det = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        dt = 1.0 / self.n_steps
        for i in range(self.n_steps):
            t = i * dt
            f1, d1 = self._divergence(z, t, need_grad=True)
            z_mid = z + 0.5 * dt * f1
            f2, d2 = self._divergence(z_mid, t + 0.5 * dt, need_grad=True)
            z = z + dt * f2
            log_det = log_det + dt * d2
        return z, log_det

    def inverse(self, z):
        x = z
        dt = 1.0 / self.n_steps
        for i in range(self.n_steps):
            t = 1.0 - i * dt
            f1, _ = self._divergence(x, t, need_grad=False)
            x_mid = x - 0.5 * dt * f1
            f2, _ = self._divergence(x_mid, t - 0.5 * dt, need_grad=False)
            x = x - dt * f2
        return x, None


def measure_jacobian_norm(model, X, n_samples=500):
    with torch.enable_grad():
        X = X[:n_samples] if len(X) > n_samples else X
        X = X.detach()
        max_norm = 0.0
        mean_norm = 0.0
        batch = min(128, len(X))
        for i in range(0, len(X), batch):
            xb = X[i:i + batch]
            for t in [0.0, 0.5, 1.0]:
                z_req = xb.detach().requires_grad_(True)
                fz = model._f(z_req, t)
                J = torch.zeros(z_req.size(0), model.dim, model.dim,
                                device=z_req.device)
                for j in range(model.dim):
                    g = torch.autograd.grad(
                        fz[:, j].sum(), z_req,
                        retain_graph=True, create_graph=False)[0]
                    J[:, j, :] = g
                norms = J.reshape(J.size(0), -1).norm(dim=1)
                max_norm = max(max_norm, norms.max().item())
                mean_norm = mean_norm + norms.mean().item()
        return max_norm, mean_norm / 3.0


def train_cnf(train_data, val_data, config, device='cpu', metrics_obj=None,
              measure_jacobian=False):
    if metrics_obj is None:
        metrics_obj = Metrics(device='cpu')

    weight_decay = config.get('weight_decay', 0.0)
    lr = config.get('lr', 1e-3)

    model = CNF(dim=2, hidden_dim=config['hidden_dim'],
                n_steps=config['n_steps']).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr,
                           weight_decay=weight_decay)

    train_data = train_data.to(device)
    batch_size = config.get('batch_size', 256)
    best_w1 = float('inf')
    best_samples = None

    for epoch in range(1, config['n_epochs'] + 1):
        perm = torch.randperm(train_data.size(0))
        for i in range(0, train_data.size(0), batch_size):
            batch = train_data[perm[i:i + batch_size]]
            if batch.size(0) < batch_size:
                continue
            z, log_det = model(batch)
            log_prob = -0.5 * (z ** 2).sum(dim=1)
            loss = -(log_prob + log_det).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch % 50 == 0 or epoch == config['n_epochs']:
            with torch.no_grad():
                z = torch.randn(5000, 2, device=device)
                samples, _ = model.inverse(z)
                samples = samples.detach().cpu().numpy()
            w1 = metrics_obj.compute_w1_distance(
                val_data.numpy(), samples, n_samples=2000)
            if w1 < best_w1:
                best_w1 = w1
                best_samples = samples

    extra = {}
    if measure_jacobian:
        X_val = val_data.to(device).detach()
        max_j, mean_j = measure_jacobian_norm(model, X_val)
        extra['max_jacobian_norm'] = max_j
        extra['mean_jacobian_norm'] = mean_j

    return best_w1, best_samples, extra


CNF_ABLATION_CONFIGS = [
    dict(hidden_dim=64, n_steps=5, lr=1e-3, weight_decay=0.0),
    dict(hidden_dim=64, n_steps=10, lr=1e-3, weight_decay=0.0),
    dict(hidden_dim=128, n_steps=10, lr=1e-3, weight_decay=0.0),
    dict(hidden_dim=128, n_steps=20, lr=1e-3, weight_decay=0.0),
    dict(hidden_dim=128, n_steps=10, lr=1e-3, weight_decay=1e-4),
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_epochs', type=int, default=150)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--n_steps', type=int, default=10)
    parser.add_argument('--sample_size', type=int, default=10000)
    parser.add_argument('--ablation', action='store_true')
    args = parser.parse_args()

    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output_dir = 'outputs/cnf_outputs'
    os.makedirs(output_dir, exist_ok=True)

    datasets_names = ['two_moons', 'gaussian_mixture', 'concentric_circles']
    datasets = TwoDDatasets(n_samples=args.sample_size,
                            random_state=args.seed).create_all_datasets()
    metrics_obj = Metrics(device='cpu', seed=args.seed)

    if args.ablation:
        all_rows = []
        for dataset_name in datasets_names:
            data = datasets[dataset_name]['data']
            n_train = int(0.8 * len(data))
            train_data, val_data = data[:n_train], data[n_train:]
            for cfg_id, cfg in enumerate(CNF_ABLATION_CONFIGS):
                cfg = dict(cfg, n_epochs=args.n_epochs, batch_size=256)
                print(f"\n=== CNF ablation | {dataset_name} | cfg {cfg_id + 1} ===")
                start = time.time()
                w1, samples, extra = train_cnf(
                    train_data, val_data, cfg, device, metrics_obj)
                elapsed = time.time() - start
                m = metrics_obj.compute_all_metrics(
                    val_data.numpy(), samples,
                    true_distribution=dataset_name, n_boot=0)
                m.update(cfg)
                m['dataset'] = dataset_name
                m['config_id'] = cfg_id + 1
                m['time'] = elapsed
                all_rows.append(m)
        pd.DataFrame(all_rows).to_csv(
            f"{output_dir}/ablation_cnf.csv", index=False)
        print(f"Ablation results saved to {output_dir}/ablation_cnf.csv")
    else:
        config = dict(hidden_dim=args.hidden_dim, n_steps=args.n_steps,
                      lr=1e-3, n_epochs=args.n_epochs, batch_size=256,
                      weight_decay=0.0)
        for dataset_name in datasets_names:
            print(f"\n=== CNF | {dataset_name} | seed {args.seed} ===")
            data = datasets[dataset_name]['data']
            n_train = int(0.8 * len(data))
            train_data, val_data = data[:n_train], data[n_train:]

            start = time.time()
            w1, samples, extra = train_cnf(
                train_data, val_data, config, device, metrics_obj,
                measure_jacobian=True)
            total_time = time.time() - start

            metric_vals = metrics_obj.compute_all_metrics(
                val_data.numpy(), samples,
                true_distribution=dataset_name, n_boot=100)
            metric_vals.update(extra)
            metric_vals['dataset'] = dataset_name
            metric_vals['seed'] = args.seed
            metric_vals['total_training_time'] = total_time

            pd.DataFrame([metric_vals]).to_csv(
                f"{output_dir}/metrics_{dataset_name}.csv", index=False)

            plt.figure(figsize=(5, 5))
            plt.scatter(val_data[:, 0], val_data[:, 1], alpha=0.3, label='Real')
            plt.scatter(samples[:, 0], samples[:, 1], alpha=0.5, label='Generated')
            plt.legend()
            plt.title(f"CNF | {dataset_name}")
            plt.savefig(f"{output_dir}/{dataset_name}.png")
            plt.close()

            print(f"W1={metric_vals['W1']:.4f} "
                  f"[{metric_vals['W1_lo']:.4f}, {metric_vals['W1_hi']:.4f}], "
                  f"MMD={metric_vals['MMD_best']:.4f}, "
                  f"KSD={metric_vals['KSD']:.4f}, "
                  f"max‖J‖={metric_vals['max_jacobian_norm']:.3f}")