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


class Hamiltonian(nn.Module):
    def __init__(self, aug_dim, hidden_dim):
        super().__init__()
        self.aug_dim = aug_dim
        self.net = nn.Sequential(
            nn.Linear(2 * aug_dim, hidden_dim), nn.Softplus(),
            nn.Linear(hidden_dim, hidden_dim), nn.Softplus(),
            nn.Linear(hidden_dim, 1))

    def forward(self, q, p):
        return self.net(torch.cat([q, p], dim=1)).squeeze(-1)


class NHF(nn.Module):
    def __init__(self, data_dim, aug_dim=None, hidden_dim=128,
                 n_steps=10, step_size=0.05):
        super().__init__()
        self.data_dim = data_dim
        self.aug_dim = aug_dim if aug_dim is not None else data_dim
        self.n_steps = n_steps
        self.step_size = step_size
        self.H = Hamiltonian(self.aug_dim, hidden_dim)

    def _pad(self, x):
        if self.aug_dim == self.data_dim:
            return x
        pad = torch.zeros(x.size(0), self.aug_dim - self.data_dim,
                          device=x.device, dtype=x.dtype)
        return torch.cat([x, pad], dim=1)

    def _grad_H(self, q, p, need_grad=True):
        with torch.enable_grad():
            q_req = q.detach().requires_grad_(True)
            p_req = p.detach().requires_grad_(True)
            H_val = self.H(q_req, p_req)
            H_sum = H_val.sum()
            dH_dq = torch.autograd.grad(
                H_sum, q_req, create_graph=need_grad, retain_graph=True)[0]
            dH_dp = torch.autograd.grad(
                H_sum, p_req, create_graph=need_grad,
                retain_graph=need_grad)[0]
            if need_grad:
                return dH_dq, dH_dp
            return dH_dq.detach(), dH_dp.detach()

    def _leapfrog(self, q, p, sign=1, need_grad=True):
        h = sign * self.step_size
        for _ in range(self.n_steps):
            dH_dq, _ = self._grad_H(q, p, need_grad=need_grad)
            p = p - 0.5 * h * dH_dq
            _, dH_dp = self._grad_H(q, p, need_grad=need_grad)
            q = q + h * dH_dp
            dH_dq, _ = self._grad_H(q, p, need_grad=need_grad)
            p = p - 0.5 * h * dH_dq
            if not need_grad:
                q = q.detach()
                p = p.detach()
        return q, p

    def forward(self, x, return_momentum=False):
        q_0 = self._pad(x)
        p_0 = torch.randn_like(q_0)
        q_1, p_1 = self._leapfrog(q_0, p_0, sign=1, need_grad=True)
        log_det = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        if return_momentum:
            return q_1, p_1, log_det
        return q_1, log_det

    def inverse(self, z):
        q_1 = self._pad(z)
        p_0 = torch.randn_like(q_1)
        q_0, _ = self._leapfrog(q_1, p_0, sign=-1, need_grad=False)
        return q_0[:, :self.data_dim], None


def train_nhf(train_data, val_data, config, device='cpu', metrics_obj=None):
    if metrics_obj is None:
        metrics_obj = Metrics(device='cpu')

    aug_dim = config.get('aug_dim', 2)
    weight_decay = config.get('weight_decay', 0.0)
    lr = config.get('lr', 1e-3)

    model = NHF(data_dim=2, aug_dim=aug_dim,
                hidden_dim=config['hidden_dim'],
                n_steps=config['n_steps'],
                step_size=config['step_size']).to(device)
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

            q_1, p_1, _ = model(batch, return_momentum=True)
            q_data = q_1[:, :model.data_dim]
            loss = (0.5 * (q_data ** 2).sum(dim=1).mean()
                    + 0.5 * (p_1 ** 2).sum(dim=1).mean())

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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

    return best_w1, best_samples


NHF_ABLATION_CONFIGS = [
    dict(hidden_dim=64, n_steps=5, step_size=0.05, aug_dim=2,
         lr=1e-3, weight_decay=0.0),
    dict(hidden_dim=128, n_steps=10, step_size=0.05, aug_dim=2,
         lr=1e-3, weight_decay=0.0),
    dict(hidden_dim=128, n_steps=10, step_size=0.02, aug_dim=2,
         lr=1e-3, weight_decay=0.0),
    dict(hidden_dim=128, n_steps=10, step_size=0.05, aug_dim=4,
         lr=1e-3, weight_decay=0.0),
    dict(hidden_dim=128, n_steps=10, step_size=0.05, aug_dim=2,
         lr=1e-3, weight_decay=1e-4),
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_epochs', type=int, default=150)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--n_steps', type=int, default=10)
    parser.add_argument('--step_size', type=float, default=0.05)
    parser.add_argument('--aug_dim', type=int, default=2)
    parser.add_argument('--sample_size', type=int, default=10000)
    parser.add_argument('--ablation', action='store_true')
    args = parser.parse_args()

    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output_dir = 'outputs/nhf_outputs'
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
            for cfg_id, cfg in enumerate(NHF_ABLATION_CONFIGS):
                cfg = dict(cfg, n_epochs=args.n_epochs, batch_size=256)
                print(f"\n=== NHF ablation | {dataset_name} | cfg {cfg_id + 1} ===")
                start = time.time()
                w1, samples = train_nhf(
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
            f"{output_dir}/ablation_nhf.csv", index=False)
        print(f"Ablation results saved to {output_dir}/ablation_nhf.csv")
    else:
        config = dict(hidden_dim=args.hidden_dim, n_steps=args.n_steps,
                      step_size=args.step_size, aug_dim=args.aug_dim,
                      lr=1e-3, n_epochs=args.n_epochs, batch_size=256,
                      weight_decay=0.0)
        for dataset_name in datasets_names:
            print(f"\n=== NHF | {dataset_name} | seed {args.seed} ===")
            data = datasets[dataset_name]['data']
            n_train = int(0.8 * len(data))
            train_data, val_data = data[:n_train], data[n_train:]

            start = time.time()
            w1, samples = train_nhf(
                train_data, val_data, config, device, metrics_obj)
            total_time = time.time() - start

            metric_vals = metrics_obj.compute_all_metrics(
                val_data.numpy(), samples,
                true_distribution=dataset_name, n_boot=100)
            metric_vals['dataset'] = dataset_name
            metric_vals['seed'] = args.seed
            metric_vals['total_training_time'] = total_time

            pd.DataFrame([metric_vals]).to_csv(
                f"{output_dir}/metrics_{dataset_name}.csv", index=False)

            plt.figure(figsize=(5, 5))
            plt.scatter(val_data[:, 0], val_data[:, 1], alpha=0.3, label='Real')
            plt.scatter(samples[:, 0], samples[:, 1], alpha=0.5, label='Generated')
            plt.legend()
            plt.title(f"NHF | {dataset_name}")
            plt.savefig(f"{output_dir}/{dataset_name}.png")
            plt.close()

            print(f"W1={metric_vals['W1']:.4f} "
                  f"[{metric_vals['W1_lo']:.4f}, {metric_vals['W1_hi']:.4f}], "
                  f"MMD={metric_vals['MMD_best']:.4f}, "
                  f"KSD={metric_vals['KSD']:.4f}")