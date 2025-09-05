from tqdm import tqdm
from losses import vae_loss
from utils import get_example_batch_per_class
from config import *


class VAETrainer:
    def __init__(self, model, dataloader, visualizer):
        self.device = DEVICE
        self.model = model.to(self.device)
        self.visualizer = visualizer
        self.dataloader = dataloader
        self._init_data_traningParametrs_visual()

    def train(self):
        train_losses = []
        for epoch in range(NUMBER_OF_EPOCH):
            self.model.train()
            running_loss = 0.0

            for images, _ in tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{NUMBER_OF_EPOCH}"):
                images = images.to(self.device)
                self.optimizer.zero_grad()

                recon_images, mu, logvar = self.model(images)
                loss = vae_loss(recon_images, images, mu, logvar)

                loss.backward()
                self.optimizer.step()
                running_loss += loss.item()

            epoch_loss = running_loss / len(self.train_loader)
            train_losses.append(epoch_loss)

            if (epoch + 1) in SPECIAL_EPOCHS:
                self._visualize(epoch)

        return train_losses

    def _visualize(self, epoch):
        self.model.eval()
        with torch.no_grad():
            # _generate_and_plot_prior
            generated_images = self.model.decode(self.prior_samples)
            self.visualizer.update_cumulative_grid(generated_images, epoch + 1, "prior")
            # _reconstruct_and_plot
            self._reconstruct_dataset(self.train_samples, "train", epoch)
            self._reconstruct_dataset(self.test_samples, "test", epoch)

    def _reconstruct_dataset(self, samples, set_name, epoch):
        recon_images, _, _ = self.model(samples)
        self.visualizer.update_cumulative_grid(recon_images, epoch + 1, set_name)

    def _init_data_traningParametrs_visual(self):
        # dataLoader
        self.train_loader, self.train_dataset, test_loader, self.test_dataset = self.dataloader.get_loaders()
        # training_components
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        # make samples (training+test)
        self.prior_samples = torch.randn(10, self.model.latent_dim).to(self.device)
        self.visualizer.plot_prior_vectors(self.prior_samples)
        self.train_samples, _ = get_example_batch_per_class(self.train_dataset)
        self.test_samples, _ = get_example_batch_per_class(self.test_dataset)
        # visualizations
        self.visualizer.update_cumulative_grid(self.train_samples, 0, "train", label="Original")
        self.visualizer.update_cumulative_grid(self.test_samples, 0, "test", label="Original")