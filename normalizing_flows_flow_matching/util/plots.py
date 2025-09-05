import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
from matplotlib.colors import Normalize
import matplotlib.patches as patches

def handle_plot_labels(labels):
    LABEL_COLORS = {
        0: 'blue',
        1: 'black',
        2: 'red',
        3: 'yellow',
        4: 'green',
        'inside': 'purple',
        'outside': 'orange'
    }
    return [LABEL_COLORS[int(label)] if isinstance(label, (int, np.integer)) else LABEL_COLORS[label] for label in labels]


def handle_plot_labelss(labels):
    LABEL_COLORS = {
        0: 'blue',
        1: 'black',
        2: 'red',
        3: 'yellow',
        4: 'green'
    }
    # המרה לאינט רגיל (ולא tensor)
    return [LABEL_COLORS[int(label)] for label in labels]

def plot_line_with_annotations(x_vals, y_vals, label, color):
    plt.plot(x_vals, y_vals, label=label, marker='o', linestyle='--', color=color)
    for x, y in zip(x_vals, y_vals):
        offset = 0.01 if y >= 0 else -0.02
        plt.text(x, y + offset, f"{y:.2f}", ha='center', va='bottom', fontsize=9, color=color)

def finalize_plot(title, save_path=None):
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_fm_training_curve(train_losses, save_path=None, title="FM Q1: Training Loss over Epochs"):
    epochs = list(range(1, len(train_losses) + 1))
    plt.figure(figsize=(10, 6))
    plot_line_with_annotations(epochs, train_losses, label="MSE Loss", color="blue")
    finalize_plot(title, save_path)

def plot_nf_training_curves(train_losses, save_path=None, title="Q1: Loss and Logs over Epochs"):
    total_loss, pz_loss, det_jac_loss = zip(*train_losses)
    epochs = list(range(1, len(train_losses) + 1))
    plt.figure(figsize=(10, 6))

    plot_line_with_annotations(epochs, total_loss, label="Loss", color="gold")
    plot_line_with_annotations(epochs, pz_loss, label="-Log(p_z(x))", color="darkorange")
    plot_line_with_annotations(epochs, det_jac_loss, label="Log(Det)", color="crimson")

    finalize_plot(title, save_path)


#############################################################

def draw_trajectory(ax, traj, color, marker='o', linewidth=1.0, alpha=0.8,
                    start_marker='x', end_edgecolor='black'):
    ax.plot(
        traj[:, 0], traj[:, 1],
        color='black',
        linewidth=0.5,
        alpha=0.6,
        zorder=2
    )
    ax.scatter(traj[:, 0], traj[:, 1],
               color=color,
               marker=marker,
               s=20,
               edgecolors='black',
               linewidths=0.3,
               zorder=3,
               alpha=alpha)

    ax.scatter(traj[0, 0], traj[0, 1], color='black', marker=start_marker, s=30, zorder=5)
    ax.scatter(traj[-1, 0], traj[-1, 1], color=color, edgecolor=end_edgecolor, s=50, zorder=6)
def plot_inverse_trajectories_q5_nf(xs, labels, logps, save_path=None, title="Q5: Inverse Trajectories (NF)"):
    n_layers = len(xs)
    n_points = xs[0][1].shape[0]
    times = list(range(n_layers))
    cmap = cm.get_cmap('viridis')
    marker_map = {'inside': '^', 'outside': 'o'}

    fig, ax = plt.subplots(figsize=(7, 7))

    all_x = []
    all_y = []

    for j in range(n_points):
        traj = [z_t[j].detach().cpu().numpy() for _, z_t in xs]
        traj = np.stack(traj, axis=0)
        label = labels[j]
        logp = logps[j].item()

        all_x.extend(traj[:, 0])
        all_y.extend(traj[:, 1])

        for t in range(len(traj)):
            ax.scatter(
                traj[t, 0], traj[t, 1],
                color=cmap(times[t] / max(times)),
                marker=marker_map[label],
                s=30,
                edgecolor='black',
                linewidths=0.3,
                zorder=3
            )

        for t in range(1, len(traj)):
            ax.plot(
                traj[t - 1:t + 1, 0], traj[t - 1:t + 1, 1],
                color='black',
                linewidth=0.5,
                alpha=0.6,
                zorder=2
            )

        ax.text(
            traj[0, 0] + 0.05, traj[0, 1] + 0.05,
            f"log p={logp:.2f}",
            fontsize=8,
            color='black',
            zorder=4
        )

    x_margin = (max(all_x) - min(all_x)) * 0.05
    y_margin = (max(all_y) - min(all_y)) * 0.05
    ax.set_xlim(min(all_x) - x_margin, max(all_x) + x_margin)
    ax.set_ylim(min(all_y) - y_margin, max(all_y) + y_margin)

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.set_aspect('equal', adjustable='box')  # שומר פרופורציות אבל לא כופה גבולות חריגים

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=max(times)))
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label("Layer index")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()

def plot_trajectories_with_labels(zs, labels=None, logps=None,
                                   save_path=None, title="Trajectories",
                                    color_by_class=False,
                                   show_logp=False, cmap_style='viridis'):
    n_points = zs[0][1].shape[0]
    cmap = cm.get_cmap(cmap_style, len(zs))

    if labels is not None:
        colors = handle_plot_labelss(labels)
    else:
        colors = [cmap(0.5)] * n_points

    fig, ax = plt.subplots(figsize=(8, 8))

    draw_olympic_rings_background(ax)

    marker_map = {'inside': '^', 'outside': 'o'}

    for j in range(n_points):
        traj = [z_t[j].detach().cpu().numpy() for _, z_t in zs]
        traj = np.stack(traj, axis=0)

        color = colors[j] if color_by_class or labels else cmap(j / n_points)
        marker = marker_map[labels[j]] if labels and labels[j] in marker_map else 'o'

        draw_trajectory(ax, traj, color=color, marker=marker)

        if show_logp and logps is not None:
            logp = logps[j].item()
            ax.text(
                traj[0, 0] + 0.05, traj[0, 1] + 0.05,
                f"log p={logp:.2f}",
                fontsize=8,
                color='black'
            )

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.axis('equal')
    ax.grid(True, linestyle='--', linewidth=0.5)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()




def plot_sample_scatter(samples, save_path=None, title=None, labels=None):
    plt.figure(figsize=(6, 6))

    if labels is not None:
        colors = handle_plot_labelss(labels)
        scatter = plt.scatter(samples[:, 0], samples[:, 1], c=colors, s=5)
        cbar = plt.colorbar(scatter, ticks=np.unique(labels))
        cbar.set_label("Class")
    else:
        plt.scatter(samples[:, 0], samples[:, 1], s=1)

    plt.axis('equal')
    if title:
        plt.title(title)
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_trajectories(zs, save_path=None, title="Q4: Trajectories of Points Through the Flow"):
    n_layers = len(zs)
    n_points = zs[0][1].shape[0]
    cmap = cm.get_cmap('viridis')

    fig, ax = plt.subplots(figsize=(7, 7))
    draw_olympic_rings_background(ax)

    for j in range(n_points):
        traj = [z_t[j].detach().cpu().numpy() for _, z_t in zs]
        traj = np.stack(traj, axis=0)

        for t in range(1, len(traj)):
            color = cmap(t / (n_layers - 1))
            ax.plot(
                traj[t - 1:t + 1, 0], traj[t - 1:t + 1, 1],
                color=color,
                marker='o',
                markersize=3,
                linewidth=1.5,
                alpha=0.8
            )

        ax.scatter(traj[0, 0], traj[0, 1], color='black', marker='x', s=30)
        ax.scatter(traj[-1, 0], traj[-1, 1], color='red', edgecolor='black', s=50, zorder=5)

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.axis('equal')
    ax.grid(True)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=n_layers - 1))
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label("Layer index")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()




def plot_q1_conditional_olympic(samples, labels, save_path=None):
    colors = handle_plot_labels(labels)

    plt.figure(figsize=(6, 6))
    plt.scatter(
        samples[:, 0], samples[:, 1],
        c=colors,
        s=8,
        edgecolors='black',
        linewidths=0.2
    )
    plt.title("Q1: Conditional Input Points Colored by Class")
    plt.axis('equal')
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


def draw_olympic_rings_background(ax=None, alpha=0.2, linewidth=26):

    if ax is None:
        ax = plt.gca()

    ring_colors = ['blue', 'black', 'red', 'yellow', 'green']
    rings_centers = [(0,  0.47), (-1.26,  0.47), (0.63, -0.69), (1.27, 0.47), (-0.63, -0.69)]

    for center, color in zip(rings_centers, ring_colors):
        ring = patches.Ellipse(
            center,
            width=2 * 0.625,
            height=2 * 1.163,
            edgecolor=color,
            facecolor='none',
            alpha=alpha,
            linewidth=linewidth,
        )
        ax.add_patch(ring)

        ax.plot(center[0], center[1], marker='X', color=color, markersize=4)


def plot_reverse_trajectories_with_labels(zs, labels, save_path=None, title="Q5: Reverse Trajectories"):
    n_points = zs[0][1].shape[0]
    colors = handle_plot_labels(labels)

    fig, ax = plt.subplots(figsize=(7, 7))
    draw_olympic_rings_background(ax=ax)
    ax.set_xlim(-2, 6)
    ax.set_ylim(-3, 3)

    for j in range(n_points):
        traj = [z_t[j].detach().cpu().numpy() for _, z_t in zs]
        traj = np.stack(traj, axis=0)
        color = colors[j]

        ax.plot(traj[:, 0], traj[:, 1], color=color, linewidth=1.5, linestyle='--', alpha=0.8)
        ax.scatter(traj[0, 0], traj[0, 1], color='black', marker='x', s=30)
        ax.scatter(traj[-1, 0], traj[-1, 1], color=color, edgecolor='black', s=50)

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.axis('equal')
    ax.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()



def plot_forward_trajectories_with_labels(zs, labels, save_path=None, title="Q5: Forward Trajectories"):
    n_points = zs[0][1].shape[0]
    colors = handle_plot_labels(labels)

    fig, ax = plt.subplots(figsize=(7, 7))
    draw_olympic_rings_background(ax=ax)
    ax.set_xlim(-2, 6)
    ax.set_ylim(-3, 3)

    for j in range(n_points):
        traj = [z_t[j].detach().cpu().numpy() for _, z_t in zs]
        traj = np.stack(traj, axis=0)
        color = colors[j]

        ax.plot(traj[:, 0], traj[:, 1], color=color, linewidth=1.5, linestyle='-', alpha=0.8)
        ax.scatter(traj[0, 0], traj[0, 1], color='black', marker='x', s=30)
        ax.scatter(traj[-1, 0], traj[-1, 1], color=color, edgecolor='black', s=50)

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.axis('equal')
    ax.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()



def plot_trajectories_per_point(zs, save_dir, title_prefix="Q4: Trajectory"):
    os.makedirs(save_dir, exist_ok=True)
    n_points = zs[0][1].shape[0]
    n_layers = len(zs)
    norm = Normalize(vmin=0, vmax=n_layers - 1)
    cmap = cm.get_cmap('Greys')

    for j in range(n_points):
        traj = [z_t[j].detach().cpu().numpy() for _, z_t in zs]
        traj = np.stack(traj, axis=0)

        fig, ax = plt.subplots(figsize=(4, 4))
        draw_olympic_rings_background(ax)

        for t in range(n_layers):
            color = cmap(norm(t))
            ax.scatter(
                traj[t, 0], traj[t, 1],
                color=color,
                edgecolors='black',
                linewidths=0.5,
                s=35,
                zorder=3
            )

        ax.plot(traj[:, 0], traj[:, 1], color='gray', linewidth=1, alpha=0.6, zorder=2)

        ax.scatter(traj[0, 0], traj[0, 1], color='black', marker='x', s=40, label='Start', zorder=4)
        ax.scatter(traj[-1, 0], traj[-1, 1], color='red', edgecolor='black', s=50, label='End', zorder=5)

        ax.set_title(f"{title_prefix} – Point {j}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.axis('equal')
        ax.grid(True)
        ax.legend()
        plt.tight_layout()

        plt.savefig(f"{save_dir}/point_{j}.png", dpi=300)
        plt.close()




def plot_Q2_conditional_trajectories(zs, labels, save_path=None, title="Trajectories by Class Color"):
    n_points = zs[0][1].shape[0]
    n_steps = len(zs)
    colors = handle_plot_labelss(labels)
    fig, ax = plt.subplots(figsize=(7, 7))
    draw_olympic_rings_background(ax)

    for j in range(n_points):
        traj = [y_t[j].detach().cpu().numpy() for _, y_t in zs]
        traj = np.stack(traj, axis=0)
        color = colors[j]

        ax.plot(traj[:, 0], traj[:, 1], color=color, linewidth=2)

        ax.scatter(traj[:, 0], traj[:, 1], color=color, edgecolors='black', s=30, zorder=3)

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.axis('equal')
    ax.grid(True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()