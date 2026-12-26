import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import argparse
from sklearn.datasets import make_circles
from sklearn.cluster import KMeans

from metrics import Metrics
from real_nvp import RealNVP, set_seed
from cnf_ffjord import CNF, train_cnf, measure_jacobian_norm
from nhf import NHF, train_nhf
from wgan_gp import Generator, Discriminator, gradient_penalty


def generate_data(noise_level, seed=42, n_samples=10000):
    data, _ = make_circles(n_samples=n_samples, noise=noise_level,
                           factor=0.5, random_state=seed)
    data = data * 1.5
    return torch.tensor(data, dtype=torch.float32)


def compute_coverage(real_data, gen_data):
    real_r = np.linalg.norm(real_data, axis=1)
    gen_r = np.linalg.norm(gen_data, axis=1)
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    kmeans.fit(real_r.reshape(-1, 1))
    labels = kmeans.labels_
    inner_label = int(labels[np.argmin(real_r)])
    outer_label = int(labels[np.argmax(real_r)])
    inner = real_r[labels == inner_label]
    outer = real_r[labels == outer_label]
    if len(inner) == 0 or len(outer) == 0:
        return 0.5
    il, ih = np.percentile(inner, 5), np.percentile(inner, 95)
    ol, oh = np.percentile(outer, 5), np.percentile(outer, 95)
    bw = max(0.05, 0.5 * (ih - il), 0.5 * (oh - ol))
    il -= bw; ih += bw; ol -= bw; oh += bw
    inner_frac_gen = np.sum((gen_r >= il) & (gen_r <= ih)) / len(gen_r)
    outer_frac_gen = np.sum((gen_r >= ol) & (gen_r <= oh)) / len(gen_r)
    inner_frac_real = np.sum((real_r >= il) & (real_r <= ih)) / len(real_r)
    outer_frac_real = np.sum((real_r >= ol) & (real_r <= oh)) / len(real_r)
    inner_ratio = min(inner_frac_gen / max(inner_frac_real, 1e-9), 1.0)
    outer_ratio = min(outer_frac_gen / max(outer_frac_real, 1e-9), 1.0)
    return (inner_ratio + outer_ratio) / 2.0


def train_realnvp(train_data, val_data, n_layers=6, hidden_dim=128,
                  n_epochs=150):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = RealNVP(dim=2, n_layers=n_layers, hidden_dim=hidden_dim,
                    use_batchnorm=False).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    data = train_data.to(device)
    batch_size = 256
    best_w1, best_samples = float('inf'), None
    metrics = Metrics(device='cpu')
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
            w1 = metrics.compute_w1_distance(
                val_data.numpy(), samples, n_samples=2000)
            if w1 < best_w1:
                best_w1, best_samples = w1, samples
    return best_w1, best_samples


WGAN_CONFIGS = [
    dict(latent_dim=16, hidden_dim=64, lr=1e-4, batch_size=128),
    dict(latent_dim=16, hidden_dim=128, lr=1e-4, batch_size=128),
    dict(latent_dim=32, hidden_dim=64, lr=5e-4, batch_size=128),
    dict(latent_dim=32, hidden_dim=128, lr=5e-4, batch_size=128),
]


def train_wgangp(train_data, val_data, config=None, n_epochs=150):
    if config is None:
        config = WGAN_CONFIGS[1]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    latent_dim = config['latent_dim']
    hidden_dim = config['hidden_dim']
    lr = config['lr']
    batch_size = config['batch_size']

    G = Generator(latent_dim, hidden_dim).to(device)
    D = Discriminator(hidden_dim=hidden_dim).to(device)
    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.0, 0.9))
    opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.0, 0.9))
    data = train_data.to(device)
    metrics = Metrics(device='cpu')
    best_w1, best_samples = float('inf'), None

    for epoch in range(1, n_epochs + 1):
        perm = torch.randperm(data.size(0))
        for i in range(0, data.size(0), batch_size):
            real = data[perm[i:i + batch_size]]
            if real.size(0) < batch_size:
                continue
            for _ in range(5):
                z = torch.randn(batch_size, latent_dim, device=device)
                fake = G(z).detach()
                d_real = D(real).mean()
                d_fake = D(fake).mean()
                gp = gradient_penalty(D, real, fake, device=device)
                loss_D = d_fake - d_real + 10 * gp
                opt_D.zero_grad(); loss_D.backward(); opt_D.step()
            z = torch.randn(batch_size, latent_dim, device=device)
            loss_G = -D(G(z)).mean()
            opt_G.zero_grad(); loss_G.backward(); opt_G.step()
        if epoch % 50 == 0 or epoch == n_epochs:
            with torch.no_grad():
                z = torch.randn(5000, latent_dim, device=device)
                samples = G(z).cpu().numpy()
            w1 = metrics.compute_w1_distance(
                val_data.numpy(), samples, n_samples=2000)
            if w1 < best_w1:
                best_w1, best_samples = w1, samples
    return best_w1, best_samples


def train_wgangp_best(train_data, val_data, n_epochs=150):
    best = (float('inf'), None)
    for cfg in WGAN_CONFIGS:
        w1, samples = train_wgangp(
            train_data, val_data, config=cfg, n_epochs=n_epochs)
        if w1 < best[0]:
            best = (w1, samples)
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_epochs', type=int, default=150)
    parser.add_argument('--n_boot', type=int, default=50)
    args = parser.parse_args()
    set_seed(args.seed)

    output_dir = 'outputs/topology'
    os.makedirs(output_dir, exist_ok=True)
    metrics = Metrics(device='cpu', seed=args.seed)

    noise_levels = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    models = ['RealNVP', 'CNF', 'NHF', 'WGAN-GP']
    results = []

    for noise in noise_levels:
        data = generate_data(noise, seed=args.seed)
        n_train = int(0.8 * len(data))
        train_data, val_data = data[:n_train], data[n_train:]

        for model_name in models:
            print(f"\n=== {model_name} | noise={noise} ===")
            try:
                if model_name == 'RealNVP':
                    w1, samples = train_realnvp(
                        train_data, val_data, n_epochs=args.n_epochs)
                    jac_info = {}
                elif model_name == 'CNF':
                    cfg = dict(hidden_dim=128, n_steps=10, lr=1e-3,
                               n_epochs=args.n_epochs, batch_size=256,
                               weight_decay=0.0)
                    w1, samples, jac_info = train_cnf(
                        train_data, val_data, cfg, metrics_obj=metrics,
                        measure_jacobian=True)
                elif model_name == 'NHF':
                    cfg = dict(hidden_dim=128, n_steps=10, step_size=0.1,
                               aug_dim=2, lr=1e-3, n_epochs=args.n_epochs,
                               batch_size=256, weight_decay=0.0)
                    w1, samples = train_nhf(
                        train_data, val_data, cfg, metrics_obj=metrics)
                    jac_info = {}
                elif model_name == 'WGAN-GP':
                    w1, samples = train_wgangp_best(
                        train_data, val_data, n_epochs=args.n_epochs)
                    jac_info = {}

                cov = compute_coverage(val_data.numpy(), samples)
                m = metrics.compute_all_metrics(
                    val_data.numpy(), samples,
                    true_distribution='concentric_circles',
                    n_boot=args.n_boot)
                row = dict(
                    model=model_name, noise=noise, w1=w1,
                    coverage=cov, mmd=m['MMD_best'], ksd=m['KSD'],
                    w1_lo=m.get('W1_lo', float('nan')),
                    w1_hi=m.get('W1_hi', float('nan')),
                )
                row.update(jac_info)
                results.append(row)
                print(f"  W1={w1:.4f} [{row['w1_lo']:.4f}, {row['w1_hi']:.4f}], "
                      f"cov={cov:.2f}, MMD={m['MMD_best']:.4f}")
                if 'max_jacobian_norm' in row:
                    print(f"  max‖J‖={row['max_jacobian_norm']:.3f}")

                plt.figure(figsize=(5, 5))
                plt.scatter(val_data[:, 0], val_data[:, 1],
                            alpha=0.3, label='Real')
                plt.scatter(samples[:, 0], samples[:, 1],
                            alpha=0.5, label='Generated')
                plt.legend()
                plt.title(f"{model_name} | noise={noise} | cov={cov:.2f}")
                plt.savefig(f"{output_dir}/{model_name}_noise_{noise}.png")
                plt.close()
            except Exception as e:
                print(f"  FAILED: {e}")
                results.append(dict(model=model_name, noise=noise,
                                    w1=float('nan'), coverage=float('nan'),
                                    mmd=float('nan'), ksd=float('nan')))

    df = pd.DataFrame(results)
    df.to_csv(f"{output_dir}/results.csv", index=False)
    print(f"\nResults saved to {output_dir}/results.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for model_name in models:
        sub = df[df['model'] == model_name].sort_values('noise')
        if len(sub) > 0:
            axes[0].plot(sub['noise'], sub['coverage'], 'o-', label=model_name)
            axes[1].plot(sub['noise'], sub['w1'], 'o-', label=model_name)
    axes[0].set_xlabel('Noise'); axes[0].set_ylabel('Coverage')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[0].set_title('Coverage vs noise')
    axes[1].set_xlabel('Noise'); axes[1].set_ylabel('W1')
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    axes[1].set_title('W1 vs noise')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/summary_topology.png")
    plt.close()