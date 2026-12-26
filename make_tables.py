"""Автоматическая сборка .tex-таблиц из CSV-результатов."""
import pandas as pd
import numpy as np
import os


def fmt(x, nd=4):
    if pd.isna(x):
        return "---"
    return f"{x:.{nd}f}"


def fmt_ci(val, lo, hi, nd=4):
    if pd.isna(val):
        return "---"
    if pd.isna(lo) or pd.isna(hi):
        return fmt(val, nd)
    return f"{val:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def make_comparison_three_models(csv_path, out_path):
    if not os.path.exists(csv_path):
        print(f"  skip: {csv_path}")
        return
    df = pd.read_csv(csv_path)
    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"\centering")
    lines.append(r"\caption{Сравнение RealNVP, CNF/FFJORD и NHF}")
    lines.append(r"\label{tab:comparison_three_models}")
    lines.append(r"\begin{tabular}{|c|c|c|c|c|c|}")
    lines.append(r"\hline")
    lines.append(r"\textbf{Модель} & \textbf{Распределение} & "
                 r"\textbf{\(W_1\)} & \textbf{MMD} & \textbf{KSD} & "
                 r"\textbf{Покрытие} \\")
    lines.append(r"\hline")
    for _, row in df.iterrows():
        w1 = fmt_ci(row.get('W1', np.nan),
                    row.get('W1_lo', np.nan),
                    row.get('W1_hi', np.nan))
        cov = fmt(row.get('mode_coverage', np.nan), 2)
        lines.append(
            f"{row['model']} & {row['dataset']} & {w1} & "
            f"{fmt(row.get('MMD_best', np.nan))} & "
            f"{fmt(row.get('KSD', np.nan))} & {cov} \\\\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    with open(out_path, 'w') as f:
        f.write("\n".join(lines))
    print(f"  wrote {out_path}")


def make_topology_table(csv_path, out_path):
    if not os.path.exists(csv_path):
        print(f"  skip: {csv_path}")
        return
    df = pd.read_csv(csv_path)
    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"\centering")
    lines.append(r"\caption{Проверка топологического ограничения на кольцах}")
    lines.append(r"\label{tab:topology_constraint}")
    lines.append(r"\begin{tabular}{|c|c|c|c|c|c|}")
    lines.append(r"\hline")
    lines.append(r"\textbf{Модель} & \textbf{\(\sigma\)} & \textbf{\(W_1\)} & "
                 r"\textbf{Покрытие} & \textbf{MMD} & \textbf{max\(\|J\|\)} \\")
    lines.append(r"\hline")
    for _, row in df.iterrows():
        jac = row.get('max_jacobian_norm', np.nan)
        jac_s = fmt(jac, 3) if not pd.isna(jac) else "---"
        lines.append(
            f"{row['model']} & {row['noise']:.2f} & "
            f"{fmt(row.get('w1', np.nan))} & "
            f"{fmt(row.get('coverage', np.nan), 2)} & "
            f"{fmt(row.get('mmd', np.nan))} & {jac_s} \\\\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    with open(out_path, 'w') as f:
        f.write("\n".join(lines))
    print(f"  wrote {out_path}")


def make_volume_table(csv_path, out_path):
    if not os.path.exists(csv_path):
        print(f"  skip: {csv_path}")
        return
    df = pd.read_csv(csv_path)
    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"\centering")
    lines.append(r"\caption{Проверка ограничения сохранения объёма у NHF}")
    lines.append(r"\label{tab:volume_constraint}")
    lines.append(r"\begin{tabular}{|c|c|c|c|c|}")
    lines.append(r"\hline")
    lines.append(r"\textbf{Модель} & \textbf{aug\_dim} & "
                 r"\textbf{\(W_1\)} & \textbf{лок.\ \(W_1\) по модам} & "
                 r"\textbf{разброс} \\")
    lines.append(r"\hline")
    for _, row in df.iterrows():
        local = f"{fmt(row.get('local_w1_mode0', np.nan), 3)} / " \
                f"{fmt(row.get('local_w1_mode1', np.nan), 3)}"
        lines.append(
            f"{row['model']} & {int(row['aug_dim'])} & "
            f"{fmt(row.get('w1', np.nan))} & {local} & "
            f"{fmt(row.get('spread', np.nan))} \\\\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    with open(out_path, 'w') as f:
        f.write("\n".join(lines))
    print(f"  wrote {out_path}")


if __name__ == "__main__":
    os.makedirs('tables', exist_ok=True)

    make_comparison_three_models(
        'outputs/three_models/results.csv',
        'tables/comparison_three_models_table.tex')

    make_topology_table(
        'outputs/topology/results.csv',
        'tables/topology_constraint_table.tex')

    make_volume_table(
        'outputs/volume/results.csv',
        'tables/volume_constraint_table.tex')

    print("Done.")