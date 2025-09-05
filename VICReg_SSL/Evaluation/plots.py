import matplotlib.pyplot as plt
import os
import plotly.express as px
import pandas as pd
from sklearn.metrics import roc_curve, auc, roc_auc_score
from torchvision.transforms import ToTensor

to_tensor = ToTensor()
from pathlib import Path


#####################################################################################
#                                   Help functions
#####################################################################################
# def save_plot(fig, filename="plot", subdir: str = ""):
#     base_dir = os.path.join(os.path.dirname(__file__), "..", "Outputs", "Plots", subdir)
#     base_dir = os.path.abspath(base_dir)
#     os.makedirs(base_dir, exist_ok=True)
#     path = os.path.join(base_dir, f"{filename}.png")
#     fig.savefig(path)
#     print(f"✅ Saved plot to {path}")
#     plt.close(fig)


def save_plot(fig, filename: str = "plot", subdir: str = ""):
    """
    Save a figure under Outputs/Plots/<subdir>/<filename>.png
    """
    base_dir = (Path(__file__).resolve().parent / ".." / "Outputs" / "Plots" / subdir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    out_path = base_dir / f"{filename}.png"
    fig.savefig(out_path)
    plt.close(fig)


#####################################################################################
#                                   Q_1
#####################################################################################
def plot_loss_single_axis(loss_values, name, mode='train', subdir="q1") -> None:
    os.makedirs(os.path.join("Outputs", "Plots", subdir), exist_ok=True)

    x_label = 'Batch Step' if mode == 'train' else 'Epoch'
    x_values = list(range(len(loss_values))) if mode == 'train' else list(range(1, len(loss_values) + 1))

    color_map = {
        'Total Loss': 'steelblue',
        'Invariance Loss': 'darkgreen',
        'Variance Loss': 'darkorange',
        'Covariance Loss': 'crimson'
    }
    color = color_map.get(name, 'blue')

    title = f"{name} Over {x_label}s"

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_values, loss_values, label=mode.capitalize(), color=color, linewidth=2.5,
            marker='o' if len(loss_values) <= 30 else None)

    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(name, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()

    filename = f"{name.replace(' ', '_').lower()}_{mode}"
    save_plot(fig, filename=filename, subdir=subdir)


def plot_eval_loss_plotly(eval_loss, name, subdir="q1") -> None:
    os.makedirs(os.path.join("Outputs", "Plots", subdir), exist_ok=True)

    df = pd.DataFrame({
        'Epoch': list(range(1, len(eval_loss) + 1)),
        'Loss': eval_loss
    })

    fig = px.line(df, x='Epoch', y='Loss', title=f"{name} Over Epochs (Eval)", markers=True)
    filename = f"{name.replace(' ', '_').lower()}_eval.html"
    fig.write_html(os.path.join("Outputs", "Plots", subdir, filename))
    print(f"✅ Saved Plotly eval curve to {filename}")


#####################################################################################
#                                   Q_2
#####################################################################################

def plot_2d_projection(points_2d, labels, label_names, title, filename=None, subdir="q2"):
    fig, ax = plt.subplots(figsize=(8, 6))

    scatter = ax.scatter(points_2d[:, 0], points_2d[:, 1], c=labels, cmap='tab10', s=10, alpha=0.7)
    ax.set_title(title)

    cbar = plt.colorbar(scatter, ticks=range(len(label_names)))
    cbar.ax.set_yticklabels(label_names, va='center')
    cbar.set_label("Class")

    if filename:
        save_plot(fig, filename=filename, subdir=subdir)
    else:
        plt.show()


#####################################################################################
#                                   Q_7
#####################################################################################


def visualize_aggregate_grids(dataset, anchor_indices, neighbors_dict, labels, class_names,
                              k=5, save_dir="q7_aggregate_grid"):
    os.makedirs(os.path.join("Outputs", "Plots", save_dir), exist_ok=True)
    methods = list(neighbors_dict.keys())

    for method in methods:
        for neighbor_type in ['nearest', 'farthest']:
            fig, axs = plt.subplots(len(anchor_indices), k + 1,
                                    figsize=(2.4 * (k + 1), 2.4 * len(anchor_indices)))
            if len(anchor_indices) == 1:
                axs = [axs]  # ensure it's 2D

            for row_idx, anchor_idx in enumerate(anchor_indices):
                anchor_img, anchor_label = dataset[anchor_idx]
                anchor_tensor = to_tensor(anchor_img).permute(1, 2, 0)
                anchor_class_name = class_names[anchor_label]

                axs[row_idx][0].imshow(anchor_tensor)
                axs[row_idx][0].axis("off")
                axs[row_idx][0].set_title(f"Anchor\n({anchor_class_name})", fontsize=10)

                neighbors = neighbors_dict[method][anchor_idx][0 if neighbor_type == 'nearest' else 1]

                for j, neighbor_idx in enumerate(neighbors):
                    img, label = dataset[neighbor_idx]
                    img_tensor = to_tensor(img).permute(1, 2, 0)

                    axs[row_idx][j + 1].imshow(img_tensor)
                    axs[row_idx][j + 1].axis("off")
                    axs[row_idx][j + 1].set_title(
                        f"{'N' if neighbor_type == 'nearest' else 'F'}{j + 1}\n({class_names[label]})",
                        fontsize=9,
                        color='green' if label == anchor_label else 'red'
                    )

            fig.suptitle(f"{method} – {'Nearest' if neighbor_type == 'nearest' else 'Farthest'} Neighbors", fontsize=18)
            filename = f"{method}_{neighbor_type}_aggregate"
            save_plot(fig, filename=filename, subdir=save_dir)


#####################################################################################
#                                   Part two
#####################################################################################


def plot_roc_curve(y_true, scores, label, color='blue'):
    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{label} (AUC = {roc_auc:.2f})", color=color)
    return roc_auc


def plot_anomaly_roc_curves(true_labels, scores_dict, save_path):
    fig = plt.figure(figsize=(8, 6))

    for label, (color, scores) in scores_dict.items():
        fpr, tpr, _ = roc_curve(true_labels, scores)
        auc = roc_auc_score(true_labels, scores)
        plt.plot(fpr, tpr, label=f"{label} (AUC = {auc:.4f})", color=color)
        print(f"✅ {label} AUC: {auc:.4f}")

    plt.title("ROC Curve – Anomaly Detection")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.grid()
    plt.legend()
    plt.tight_layout()

    os.makedirs(save_path, exist_ok=True)
    fig.savefig(os.path.join(save_path, "q2_roc_anomaly.png"))
    plt.close(fig)


#####################################################################################
#                                   Q_2
#####################################################################################
def plot_top_anomalies(imgs_np, indices_dict, filename="top_anomalies", subdir="q3"):
    import matplotlib.pyplot as plt
    fig, axarr = plt.subplots(nrows=2, ncols=7, figsize=(14, 4))
    row_names = list(indices_dict.keys())

    for row, name in enumerate(row_names):
        for col, idx in enumerate(indices_dict[name]):
            axarr[row, col].imshow(imgs_np[idx])
            axarr[row, col].axis("off")
            if col == 0:
                axarr[row, col].set_ylabel(name, fontsize=12)

    plt.suptitle("Top-7 Anomalous Samples – VICReg (Q1) vs No-Gen-Neighbors (Q5)")
    plt.tight_layout()
    save_plot(fig, filename, subdir)
