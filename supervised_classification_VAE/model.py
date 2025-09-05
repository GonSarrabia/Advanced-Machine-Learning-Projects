from torch import nn
import torch.nn.functional as F
from amortized import VAETrainer
from utils import DatasetLoader
from LogProbEvaluator import Q4Evaluator
from graphs import VAEVisualizer
from config import *
from LatentOptimizationTrainer import LatentOptimizationTrainer



class ConvVAE(nn.Module):
    def __init__(self, latent_dim=LATENT_DIMENSION):
        super(ConvVAE, self).__init__()

        self.latent_dim = latent_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # (batch_size, 32, 14, 14)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # (batch_size, 64, 7, 7)
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # (batch_size, 128, 4, 4)
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=2)  # (batch_size, 512, 1, 1)
        )

        # Latent space
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, 128)

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=2),  # (batch_size, 128, 2, 2)
            nn.ReLU(),
            nn.ConvTranspose2d(128, 128, kernel_size=3, stride=2, padding=1, output_padding=1),  # (batch_size, 128, 4, 4)
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1),  # (batch_size, 64, 7, 7)
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # (batch_size, 32, 14, 14)
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),  # (batch_size, 1, 28, 28)
        )

    def reparameterize(self, mu, logvar):
        ################# YOUR CODE HERE ######################
        sigma = torch.exp(logvar*0.5)
        epsilon = torch.randn_like(sigma)
        z = mu + sigma * epsilon
        return z
        ########################################################



    def encode(self, x):
        x = self.encoder(x)
        # add average pooling
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)  # Flatten
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar

    def decode(self, z):
        z = self.fc_decode(z)
        z = z.view(z.size(0), 128, 1, 1)
        z = self.decoder(z)
        return z

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar


if __name__ == "__main__":
    vae_model = ConvVAE()
    VAE_dataloader = DatasetLoader(TRAIN_SIZE, BATCH_SIZE, shuffle=True)
    visualizer = VAEVisualizer(run_name="vae_results")


    # For Q1 + Q2 (Amortized VAE)
    trainer = VAETrainer(vae_model, VAE_dataloader, visualizer)
    losses = trainer.train()
    visualizer.plot_train_loss(losses)

    visualizer = VAEVisualizer(run_name="LO1_results")

    # # For Q3 (Latent Optimization) – use this instead of above when needed:
    model = ConvVAE()
    dataloader = DatasetLoader(TRAIN_SIZE, BATCH_SIZE, shuffle=False)
    index_mapping, original_indices = dataloader.get_indices_mapping()
    trainer = LatentOptimizationTrainer(model, dataloader, visualizer)
    train_losses, train_samples,test_samples = trainer.train()
    # losses = trainer.train()
    visualizer.plot_train_loss(losses)

    #Q4
    evaluator = Q4Evaluator(vae_model, visualizer)
    evaluator.plot_random_logpx_samples(train_samples, test_samples)  # (a)
    digit_logpx_train, digit_logpx_test = evaluator.compute_and_print_logpx_stats(train_samples,
                                                                                  test_samples)  # (b)+(c)
