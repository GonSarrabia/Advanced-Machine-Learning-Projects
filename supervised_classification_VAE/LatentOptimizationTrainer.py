from tqdm import tqdm
from losses import vae_loss
from utils import get_example_batch_per_class
from config import *


class LatentOptimizationTrainer:
    def __init__(self, model,dataloader, visualizer):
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
            for batch_idx, (images, _) in tqdm(enumerate(self.train_loader), total=len(self.train_loader),
                                               desc=f"Epoch {epoch + 1}/{NUMBER_OF_EPOCH}"):
                self.optimizer.zero_grad()

                images = images.to(self.device)

                batch_size = images.size(0)
                raw_idx = self.get_raw_indices(batch_idx, batch_size)
                idx = torch.tensor([self.index_mapping[i] for i in raw_idx], device=self.device)

                z = self.model.reparameterize(self.mu[idx],self.r[idx])
                recon = self.model.decode(z)

                loss = vae_loss(recon, images, self.mu[idx], self.r[idx])
                loss.backward()
                self.optimizer.step()
                running_loss += loss.item()

            epoch_loss = running_loss / len(self.train_loader)
            train_losses.append(epoch_loss)

            if (epoch + 1) in SPECIAL_EPOCHS:
                self._visualize(epoch)
        train_samples, _ = get_example_batch_per_class(self.train_dataset, 5)
        test_samples, _ = get_example_batch_per_class(self.test_dataset, 5)

        return train_losses, train_samples,test_samples

    def _visualize(self, epoch):
        self.model.eval()
        with torch.no_grad():
            generated_images = self.model.decode(self.prior_samples)
            self.visualizer.update_cumulative_grid(generated_images, epoch + 1, "prior")

            # index of 10 class-representative samples
            idx = torch.tensor([self.index_mapping[i] for i in self.train_samples_indices], device=self.device)

            # Sample z
            z = self.model.reparameterize(self.mu[idx], self.r[idx])
            recon = self.model.decode(z)

            # Plot reconstructions
            self.visualizer.update_cumulative_grid(recon, epoch + 1, 'train')

    def _init_data_traningParametrs_visual(self):

        # dataLoader
        self.train_loader, self.train_dataset, self.test_loader, self.test_dataset = self.dataloader.get_loaders()
        self.index_mapping, self.original_indices = self.dataloader.get_indices_mapping()

        # initialize parameters
        self.mu = torch.nn.Parameter(torch.randn(TRAIN_SIZE, self.model.latent_dim, device=self.device))
        epsilon = torch.randn(TRAIN_SIZE, LATENT_DIMENSION, device=self.device)
        self.r = torch.nn.Parameter(torch.log(epsilon.pow(2) + 1e-6))

        # training_components
        self.optimizer = torch.optim.Adam([
            {'params': self.model.decoder.parameters(), 'lr': LEARNING_RATE},
            {'params': [self.mu, self.r], 'lr': LEARNING_RATE_LATENT_OPTIMIZED}
        ])

        # make samples (training+test) (Q3)
        self.train_samples, self.train_samples_indices = get_example_batch_per_class(self.train_dataset)
        self.prior_samples = torch.randn(10, self.model.latent_dim).to(self.device)
        self.visualizer.update_cumulative_grid(self.train_samples, 0, "train", label="Original")


    def get_raw_indices(self, batch_idx, batch_size):
        start = batch_idx * self.train_loader.batch_size
        end = start + batch_size
        return self.original_indices[start:end]
