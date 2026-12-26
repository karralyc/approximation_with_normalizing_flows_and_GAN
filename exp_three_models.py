import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import argparse
import time

from metrics import Metrics
from datasets import TwoDDatasets
from real_nvp import RealNVP, set_seed, compute_mode_coverage
from cnf_ffjord import train_cnf
from nhf import train_nhf


def train_realnvp(train_data, val_data, n_layers=6, hidden_dim=128,
                  n_epochs=150, metrics_obj=None):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = RealNVP(dim=2, n_layers=n_layers, hidden_dim=hidden_dim,
                    use_batchnorm=False).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    data = train_data.to(device)
    batch_size = 256
    best_w1, best_samples = float('inf'), None
    if metrics_obj is None:
        metrics_obj = Metrics(device='cpu')
    for epoch in range(1, n_epochs + 1):
        perm = torch.randperm(data.size(0))
        for i in range(0, data.size(0), batch_size):
            batch = data[perm[i:i + batch_size]]
            if batch.size(0) < batch_size:
                continue
            z, log_det = model(batch)
            log_prob = -0.5 * (z ** 2).sum(dim=1)
            loss = -(log_prob + log_det).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if epoch % 50 == 0 or epoch == n_epochs:
            with torch.no_grad():
                z = torch.randn(5000, 2, device=device)
                samples, _ = model.inverse(z)
                samples = samples.detach().cpu().numpy()
            w1 = metrics_obj.compute_w1_distance(
                val_data.numpy(), samples, n_samples=2000)
            if w1 < best_w1:
                best_w1, best_samples = w1, samples
    return best_w1, best_samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_epochs', type=int, default=150)
    parser.add_argument('--n_boot', type=int, default=100)
    args = parser.parse_args()
    set_seed(args.seed)

    output_dir = 'outputs/three_models'
    os.makedirs(output_dir, exist_ok=True)
    metrics = Metrics(device='cpu', seed=args.seed)

    datasets = TwoDDatasets(n_samples=10000,
                            random_state=args.seed).create_all_datasets()
    dataset_names = ['gaussian_mixture', 'two_moons', 'concentric_circles']

    results = []

    for dataset_name in dataset_names:
        data = datasets[dataset_name]['data']
        n_train = int(0.8 * len(data))
        train_data, val_data = data[:n_train], data[n_train:]

        for model_name in ['RealNVP', 'CNF', 'NHF']:
            print(f"\n=== {model_name} | {dataset_name} ===")
            start = time.time()
            try:
                if model_name == 'RealNVP':
                    w1, samples = train_realnvp(
                        train_data, val_data, n_epochs=args.n_epochs,
                        metrics_obj=metrics)
                elif model_name == 'CNF':
                    n_steps = 20 if dataset_name == 'gaussian_mixture' else 10
                    cfg = dict(hidden_dim=128, n_steps=n_steps, lr=1e-3,
                               n_epochs=args.n_epochs, batch_size=256,
                               weight_decay=0.0)
                    w1, samples, _ = train_cnf(
                        train_data, val_data, cfg, metrics_obj=metrics)
                elif model_name == 'NHF':
                    cfg = dict(hidden_dim=128, n_steps=10, step_size=0.1,
                               aug_dim=2, lr=1e-3, n_epochs=args.n_epochs,
                               batch_size=256, weight_decay=0.0)
                    w1, samples = train_nhf(
                        train_data, val_data, cfg, metrics_obj=metrics)
                elapsed = time.time() - start

                m = metrics.compute_all_metrics(
                    val_data.numpy(), samples,
                    true_distribution=dataset_name, n_boot=args.n_boot)
                coverage = compute_mode_coverage(
                    dataset_name, val_data.numpy(), samples)
                m['mode_coverage'] = coverage
                m['model'] = model_name
                m['dataset'] = dataset_name
                m['time'] = elapsed
                results.append(m)
                print(f"  W1={m['W1']:.4f} "
                      f"[{m['W1_lo']:.4f}, {m['W1_hi']:.4f}], "
                      f"MMD={m['MMD_best']:.4f}, "
                      f"KSD={m['KSD']:.4f}, "
                      f"cov={coverage:.2f}, time={elapsed:.1f}s")

                plt.figure(figsize=(5, 5))
                plt.scatter(val_data[:, 0], val_data[:, 1],
                            alpha=0.3, label='Real')
                plt.scatter(samples[:, 0], samples[:, 1],
                            alpha=0.5, label='Generated')
                plt.legend()
                plt.title(f"{model_name} | {dataset_name} | cov={coverage:.2f}")
                plt.savefig(f"{output_dir}/{model_name}_{dataset_name}.png")
                plt.close()
            except Exception as e:
                print(f"  FAILED: {e}")
                results.append(dict(
                    model=model_name, dataset=dataset_name,
                    W1=float('nan'), MMD_best=float('nan'),
                    KSD=float('nan'), mode_coverage=float('nan'),
                    time=float('nan')))

    df = pd.DataFrame(results)
    df.to_csv(f"{output_dir}/results.csv", index=False)
    print(df.to_string())