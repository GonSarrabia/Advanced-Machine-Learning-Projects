import os
import matplotlib.pyplot as plt


def save_plot(fig, filename, subdir="", base_dir="../outputs/plots"):
    dir_path = os.path.abspath(os.path.join(base_dir, subdir))
    os.makedirs(dir_path, exist_ok=True)
    path = os.path.join(dir_path, filename)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_sampled_points(samples, update_idx, tag: str = "", subdir: str = "", policy=None):
    fig = plt.figure(figsize=(6, 6))
    plt.scatter(samples[:, 0], samples[:, 1], s=2, alpha=0.2)

    if policy is not None:
        for i in range(policy.K):
            cur_color = f"C{i}"
            circle = plt.Circle(
                policy.mu[i].cpu(),
                2 * policy.std()[i].cpu().item(),
                color=cur_color,
                fill=False,
                linewidth=2,
            )
            plt.gca().add_patch(circle)
            plt.scatter(*policy.mu[i].cpu(), color=cur_color, s=100, marker="x")

    plt.title(f"Samples at Update {update_idx} {tag}")
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")
    plt.xlim(-10, 10)
    plt.ylim(-10, 10)
    plt.grid()

    filename = f"samples_update_{update_idx}{tag.replace(' ', '_')}.png"
    save_plot(fig, filename, subdir=subdir)


def plot_metric_comparison(logs_5_3, logs_5_4, ylabel, title, filename, subdir=""):
    fig = plt.figure(figsize=(6, 4))
    epochs = range(len(logs_5_3))

    plt.plot(epochs, logs_5_3, label="Q5.3 (Negatives Only)")
    plt.plot(epochs, logs_5_4, label="Q5.4 (Full Reward)")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)

    plt.grid(True, axis='x', which='major', linestyle='-', linewidth=0.5)
    plt.minorticks_on()
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)

    plt.legend()
    plt.tight_layout()
    save_plot(fig, filename, subdir=subdir)
