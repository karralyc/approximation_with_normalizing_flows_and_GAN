import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import argparse

from metrics import Metrics
from cnf_ffjord import train_cnf
from nhf import train_nhf
from datasets import TwoDDatasets
from real_nvp import set_seed


def local_w1_per_mode(real, gen, labels, n_modes=2):
    metrics = Metrics(device='cpu')
    result = {}
    for k in range(n_modes):
        mask = (labels == k)
        real_k = real[mask.numpy() if torch.is_tensor(mask) else mask]
        center = real_k.mean(axis=0)
        radius = np.percentile(np.linalg.norm(real_k - center, axis=1), 95)
        gen_k = gen[np.linalg.norm(gen - center, axis=1) <= radius]
        if len(gen_k) < 20:
            result[k] = float('nan')
        else:
            result[k] = metrics.compute_w1_distance(
                real_k, gen_k, n_samples=1000)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_epochs', type=int, default=150)
    parser.add_argument('--n_boot', type=int, default=50)
    args = parser.parse_args()
    set_seed(args.seed)

    output_dir = 'outputs/volume'
    os.makedirs(output_dir, exist_ok=True)
    metrics = Metrics(device='cpu', seed=args.seed)

    ds = TwoDDatasets(n_samples=10000, random_state=args.seed)
    data, labels = ds.create_gaussian_mixture_unequal_vol(
        stds=(0.05, 0.25), weights=(0.5, 0.5), radius=2.0)
    n_train = int(0.8 * len(data))
    train_data, val_data = data[:n_train], data[n_train:]
    val_labels = labels[n_train:]

    results = []
    samples_dict = {}

    print("\n=== CNF ===")
    cfg_cnf = dict(hidden_dim=128, n_steps=10, lr=1e-3,
                   n_epochs=args.n_epochs, batch_size=256,
                   weight_decay=0.0)
    w1_cnf, samples_cnf, _ = train_cnf(
        train_data, val_data, cfg_cnf, metrics_obj=metrics)
    samples_dict['CNF'] = samples_cnf
    local_cnf = local_w1_per_mode(
        val_data.numpy(), samples_cnf, val_labels, n_modes=2)
    m_cnf = metrics.compute_all_metrics(
        val_data.numpy(), samples_cnf,
        true_distribution='gaussian_mixture', n_boot=args.n_boot)
    results.append(dict(
        model='CNF', aug_dim=2,
        w1=m_cnf['W1'],
        local_w1_mode0=local_cnf[0],
        local_w1_mode1=local_cnf[1],
        spread=abs(local_cnf[0] - local_cnf[1]) if not (
            np.isnan(local_cnf[0]) or np.isnan(local_cnf[1])) else float('nan')
    ))

    print("\n=== NHF aug_dim=2 ===")
    cfg_nhf = dict(hidden_dim=128, n_steps=10, step_size=0.1,
                   aug_dim=2, lr=1e-3, n_epochs=args.n_epochs,
                   batch_size=256, weight_decay=0.0)
    w1_nhf, samples_nhf = train_nhf(
        train_data, val_data, cfg_nhf, metrics_obj=metrics)
    samples_dict['NHF_aug2'] = samples_nhf
    local_nhf = local_w1_per_mode(
        val_data.numpy(), samples_nhf, val_labels, n_modes=2)
    m_nhf = metrics.compute_all_metrics(
        val_data.numpy(), samples_nhf,
        true_distribution='gaussian_mixture', n_boot=args.n_boot)
    results.append(dict(
        model='NHF', aug_dim=2,
        w1=m_nhf['W1'],
        local_w1_mode0=local_nhf[0],
        local_w1_mode1=local_nhf[1],
        spread=abs(local_nhf[0] - local_nhf[1]) if not (
            np.isnan(local_nhf[0]) or np.isnan(local_nhf[1])) else float('nan')
    ))

    print("\n=== NHF aug_dim=4 ===")
    cfg_nhf4 = dict(hidden_dim=128, n_steps=10, step_size=0.1,
                    aug_dim=4, lr=1e-3, n_epochs=args.n_epochs,
                    batch_size=256, weight_decay=0.0)
    w1_nhf4, samples_nhf4 = train_nhf(
        train_data, val_data, cfg_nhf4, metrics_obj=metrics)
    samples_dict['NHF_aug4'] = samples_nhf4
    local_nhf4 = local_w1_per_mode(
        val_data.numpy(), samples_nhf4, val_labels, n_modes=2)
    m_nhf4 = metrics.compute_all_metrics(
        val_data.numpy(), samples_nhf4,
        true_distribution='gaussian_mixture', n_boot=args.n_boot)
    results.append(dict(
        model='NHF', aug_dim=4,
        w1=m_nhf4['W1'],
        local_w1_mode0=local_nhf4[0],
        local_w1_mode1=local_nhf4[1],
        spread=abs(local_nhf4[0] - local_nhf4[1]) if not (
            np.isnan(local_nhf4[0]) or np.isnan(local_nhf4[1])) else float('nan')
    ))

    df = pd.DataFrame(results)
    df.to_csv(f"{output_dir}/results.csv", index=False)
    print(df.to_string())

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (name, samples) in zip(axes, samples_dict.items()):
        ax.scatter(val_data[:, 0], val_data[:, 1],
                   alpha=0.3, label='Real')
        ax.scatter(samples[:, 0], samples[:, 1],
                   alpha=0.5, label='Generated')
        ax.set_title(name)
        ax.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/comparison.png")
    plt.close()