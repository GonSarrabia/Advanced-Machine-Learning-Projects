import os
import torch
import matplotlib.pyplot as plt
import torchvision


class VAEVisualizer:
    def __init__(self, run_name, base_dir="reconstructions"):
        self.base_dir = base_dir
        self.run_dir = os.path.join(base_dir, run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        self.generated_rows = {"train": [], "test": [], "prior": []}
        self.generated_labels = {"train": [], "test": [], "prior": []}

    def _make_image_grid(self, images, nrow=10, normalize=True):
        if normalize:
            images = (images * 0.5) + 0.5
            images = images.clamp(0, 1)
        grid = torchvision.utils.make_grid(images.cpu(), nrow=nrow, pad_value=1)
        return grid.permute(1, 2, 0)

    def _plot_image_grid(self, images, titles=None, suptitle=None, save_path="grid.png", nrow=10):
        num_images = images.size(0)
        plt.figure(figsize=(1.5 * num_images, 3))
        for i in range(num_images):
            plt.subplot(1, num_images, i + 1)
            plt.imshow(images[i][0].cpu(), cmap='gray')
            if titles:
                plt.title(titles[i], fontsize=8)
            plt.axis("off")
        if suptitle:
            plt.suptitle(suptitle)
        plt.tight_layout()
        plt.savefig(os.path.join(self.run_dir, save_path))
        plt.close()

    def _plot_cumulative_grid(self, rows, labels, set_name, epoch):
        n_rows = len(rows)
        n_cols = rows[0].size(0)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.5 * n_cols, 2.5 * n_rows))
        if n_rows == 1:
            axes = axes[None, :]

        for row_idx, (row_samples, row_label) in enumerate(zip(rows, labels)):
            for col_idx in range(n_cols):
                ax = axes[row_idx][col_idx]
                img = row_samples[col_idx].squeeze(0)
                ax.imshow(img, cmap='gray')
                ax.axis("off")
            axes[row_idx][0].set_title(row_label, loc='left', fontsize=12, pad=10)

        plt.suptitle(f"Cumulative {set_name.capitalize()} Reconstructions", fontsize=16)
        plt.subplots_adjust(hspace=0.4)
        save_path = os.path.join(self.run_dir, f"cumulative_{set_name}_epoch_{epoch}.png")
        plt.savefig(save_path)
        plt.close()

    def plot_train_loss(self, losses):
        plt.plot(losses)
        plt.xlabel("Epoch")
        plt.ylabel("Train Loss")
        plt.title("VAE Training Loss")
        plt.tight_layout()
        plt.savefig(os.path.join(self.run_dir, "train_loss.png"))
        plt.close()

    def plot_reconstructions(self, original_imgs, recon_imgs, epoch, set_name):
        combined = torch.cat([original_imgs, recon_imgs])
        grid = self._make_image_grid(combined, nrow=len(recon_imgs))
        plt.figure(figsize=(15, 3))
        plt.title(f"{set_name.capitalize()} Set Reconstructions - Epoch {epoch}")
        plt.axis("off")
        plt.imshow(grid)
        plt.savefig(os.path.join(self.run_dir, f"{set_name}_recons_epoch{epoch}.png"))
        plt.close()

    def plot_prior_vectors(self, prior_samples, save_path="prior_vector_row.png"):
        fig, axes = plt.subplots(1, 10, figsize=(20, 2))
        for i in range(10):
            vector = prior_samples[i].cpu().numpy()
            axes[i].imshow(vector.reshape(1, -1), aspect='auto', cmap='viridis')
            axes[i].axis('off')
            axes[i].set_title(f'z{i + 1}', fontsize=10)
        plt.suptitle("Prior Latent Vectors (z₁ to z₁₀)", fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(self.run_dir, f"{save_path}.png"))
        plt.close()

    def update_cumulative_grid(self, samples, epoch, set_name, label=None):
        samples = samples.cpu()
        samples = (samples * 0.5) + 0.5
        samples = samples.clamp(0, 1)
        label = label or ("Original" if epoch == 0 else f"Epoch {epoch}")

        self.generated_rows[set_name].append(samples)
        self.generated_labels[set_name].append(label)

        self._plot_cumulative_grid(self.generated_rows[set_name], self.generated_labels[set_name], set_name, epoch)

    def plot_logpx_per_digit_samples(self, images, logpx_values, epoch=None):
        titles = [f"log p(x)\n{v:.2f}" for v in logpx_values]
        filename = f"logpx_per_digit_epoch{epoch}.png" if epoch else "logpx_per_digit.png"
        suptitle = f"Digit-wise log p(x) samples" + (f" - Epoch {epoch}" if epoch else "")
        self._plot_image_grid(images, titles, suptitle, filename)

    def plot_avg_logpx_per_digit(self, digit_logs_train, digit_logs_test):
        import numpy as np
        digits = list(range(10))
        train_means = [np.mean(digit_logs_train[d]) for d in digits]
        test_means = [np.mean(digit_logs_test[d]) for d in digits]
        x = np.arange(len(digits))
        width = 0.35
        plt.figure(figsize=(10, 5))
        plt.bar(x - width / 2, train_means, width, label='Train')
        plt.bar(x + width / 2, test_means, width, label='Test')
        plt.xticks(x, digits)
        plt.ylabel("Average log p(x)")
        plt.xlabel("Digit")
        plt.title("Average Log-likelihood per Digit")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.run_dir, "avg_logpx_per_digit.png"))
        plt.close()

    def plot_overall_logpx_comparison(self, all_train_logs, all_test_logs):
        import numpy as np
        means = [np.mean(all_train_logs), np.mean(all_test_logs)]
        labels = ['Train', 'Test']
        plt.figure(figsize=(5, 4))
        plt.bar(labels, means, color=['blue', 'orange'])
        plt.ylabel("Average log p(x)")
        plt.title("Overall Log-likelihood Comparison")
        plt.tight_layout()
        plt.savefig(os.path.join(self.run_dir, "overall_logpx_comparison.png"))
        plt.close()
