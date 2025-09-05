import torch

def kl_divergence(mu, logvar):
    kl = mu.pow(2) + torch.exp(logvar) - logvar - 1
    kl_per_sample = kl.mean(dim=1)
    return kl_per_sample.mean()


def vae_loss(recon, image, mu, logvar):
    criterion = torch.nn.MSELoss()
    recon_loss = criterion(recon.view(image.size(0), -1), image.view(image.size(0), -1))
    kl = kl_divergence(mu, logvar)
    return recon_loss + kl

