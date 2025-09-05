from config import LATENT_DIMENSION, STD_P
import torch
import math
import numpy as np

class LogProbEvaluator:
    def __init__(self, model):
        self.model = model

    def log_multivariate_normal_pdf(self, x, mu, cov):
        """
        Compute the log PDF of a multivariate normal distribution.

        Args:
            x (Tensor): (..., D) The input points.
            mu (Tensor): (..., D) The mean of the distribution.
            cov (Tensor): (..., D, D) The covariance matrix.

        Returns:
            Tensor: (...,) The log probability density.
        """
        D = x.shape[-1]
        diff = x - mu
        cov_inv = torch.linalg.inv(cov)
        cov_logdet = torch.logdet(cov)

        # Mahalanobis distance:
        # D = (x - mu)^T @ inv(Sigma) @ (x - mu)
        exponent = torch.einsum('...i,...ij,...j->...', diff, cov_inv, diff)

        log_pdf = -0.5 * (D * torch.log(torch.tensor(2 * torch.pi)) + cov_logdet + exponent)
        return log_pdf

    def log_pz(self, z):
        mu = torch.zeros_like(z)
        cov = torch.eye(LATENT_DIMENSION, device=z.device).expand(z.size(0), -1, -1)
        return self.log_multivariate_normal_pdf(z, mu, cov)

    def log_qz(self, z, mu, logvar):
        sigma2 = torch.exp(logvar)
        cov = torch.diag_embed(sigma2)  # shape: (M, D, D)
        mu_exp = mu.expand(z.size(0), -1)
        return self.log_multivariate_normal_pdf(z, mu_exp, cov)

    def log_px_given_z(self, x, recon):
        D = x.size(-1)
        cov = torch.eye(D, device=x.device) * (STD_P ** 2)
        return self.log_multivariate_normal_pdf(x, recon, cov)

    # def estimate_log_px(self, x, mu, logvar, M=1000):
    #     device = x.device
    #
    #     sigma = torch.exp(0.5 * logvar)
    #     eps = torch.randn(M, LATENT_DIMENSION, device=device)
    #     z = mu.unsqueeze(0) + sigma.unsqueeze(0) * eps  # (M, latent_dim)
    #     print("z shape before decode:", z.shape)
    #
    #     recon = self.model.decode(z)
    #     x_flat = x.view(1, -1).expand(M, -1)
    #
    #     log_pz_vals = self.log_pz(z)
    #     log_qz_vals = self.log_qz(z, mu, logvar)
    #     log_pxz_vals = self.log_px_given_z(x_flat, recon)
    #
    #     log_weights = log_pz_vals + log_pxz_vals - log_qz_vals
    #     log_px = torch.logsumexp(log_weights, dim=0) - math.log(M)
    #     return log_px.item()

    def estimate_log_px(self, x, mu, logvar, M=1000):
        device = x.device
        latent_dim = mu.size(1)

        sigma = torch.exp(0.5 * logvar)
        eps = torch.randn(M, latent_dim, device=device)

        mu_exp = mu.expand(M, -1)  # [M, latent_dim]
        sigma_exp = sigma.expand(M, -1)  # [M, latent_dim]
        z = mu_exp + sigma_exp * eps  # [M, latent_dim]

        recon = self.model.decode(z)  # [M, 1, 28, 28]
        recon_flat = recon.view(M, -1)
        x_flat = x.view(1, -1).expand(M, -1)

        log_pz = self.log_pz(z)
        log_qz = self.log_qz(z, mu, logvar)
        log_pxz = self.log_px_given_z(x_flat, recon_flat)

        log_weights = log_pz + log_pxz - log_qz
        log_px = torch.logsumexp(log_weights, dim=0) - math.log(M)
        return log_px.item()



class Q4Evaluator:
    def __init__(self, vae_model, visualizer=None):
        self.model = vae_model
        self.device = next(self.model.parameters()).device
        self.visualizer = visualizer
        self.estimator = LogProbEvaluator(self.model)

    def plot_random_logpx_samples(self, train_samples, test_samples):
        """
        Q4(a): Select 1 image per digit (randomly from train/test), compute log p(x), plot them.
        """
        images_tensor = self._pick_one_per_digit_random(train_samples, test_samples)
        logpx_values = []

        for x in images_tensor:
            x = x.unsqueeze(0)
            with torch.no_grad():
                mu, logvar = self.model.encode(x)
                logpx = self.estimator.estimate_log_px(x, mu, logvar)
            logpx_values.append(logpx)

        if self.visualizer:
            self.visualizer.plot_logpx_per_digit_samples(images_tensor.cpu(), logpx_values)

    def compute_logpx_per_digit(self, samples):
        """
        Compute log p(x) for a list-of-lists (10 digits, each with samples)
        Returns a dict[digit] = list of log p(x)
        """
        results = {}
        for d, images in samples.items():
            logpxs = []
            for img in images:
                if img.dim() == 2:
                    img = img.unsqueeze(0)  # Add channel dim → [1,28,28]
                if img.dim() == 3:
                    img = img.unsqueeze(0)  # Add batch dim → [1,1,28,28]
                x = img.to(self.device)
                with torch.no_grad():
                    mu, logvar = self.model.encode(x)
                    logpx = self.estimator.estimate_log_px(x, mu, logvar)
                logpxs.append(logpx)
            results[d] = logpxs
        return results

    def compute_and_print_logpx_stats(self, train_samples, test_samples):
        """
        Combines Q4(b) + Q4(c)
        """
        train_dict = {d: train_samples[d] for d in range(10)}
        test_dict = {d: test_samples[d] for d in range(10)}

        digit_logpx_train = self.compute_logpx_per_digit(train_dict)
        digit_logpx_test = self.compute_logpx_per_digit(test_dict)

        self._print_logpx_per_digit(digit_logpx_train, digit_logpx_test)
        self._print_overall_logpx(digit_logpx_train, digit_logpx_test)

        if self.visualizer:
            self.visualizer.plot_avg_logpx_per_digit(digit_logpx_train, digit_logpx_test)
            self.visualizer.plot_overall_logpx_comparison(
                self._flatten(digit_logpx_train), self._flatten(digit_logpx_test)
            )

        return digit_logpx_train, digit_logpx_test

    def _print_logpx_per_digit(self, train, test):
        print("=== (b) Average log p(x) per digit ===")
        for d in range(10):
            avg = np.mean(train[d] + test[d])
            print(f"Digit {d}: {avg:.2f}")

    def _print_overall_logpx(self, train, test):
        all_train = self._flatten(train)
        all_test = self._flatten(test)

        avg_train = np.mean(all_train)
        avg_test = np.mean(all_test)

        print("\n=== (c) Overall log p(x) averages ===")
        print(f"Train set: {avg_train:.2f}")
        print(f"Test set:  {avg_test:.2f}")

    def _flatten(self, data_dict):
        return [v for lst in data_dict.values() for v in lst]

    def _pick_one_per_digit_random(self, train_samples, test_samples):
        selected_images = []
        for digit in range(10):
            source = train_samples[digit] if torch.rand(1).item() < 0.5 else test_samples[digit]
            img = source[torch.randint(len(source), (1,)).item()]
            if img.dim() == 2:  # shape [28, 28]
                img = img.unsqueeze(0)  # add channel → [1, 28, 28]
            selected_images.append(img.unsqueeze(0))  # add batch → [1, 1, 28, 28]
        return torch.cat(selected_images, dim=0)  # final shape: [10, 1, 28, 28]