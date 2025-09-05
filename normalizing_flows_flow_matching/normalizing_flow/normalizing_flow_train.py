import torch.nn as nn
from tqdm import tqdm
from util.create_data import *
import torch.distributions as D
from util import config as C

#  compute_log_likelihood
def compute_log_likelihood(flow, x):
    # invert
    z = flow.inverse(x)

    # P_z - under standard Gaussian
    log_p_z = D.Normal(0, 1).log_prob(z).sum(dim=1)

    # jacobian
    log_det = flow.log_det_inv_jacobian(x)
    return log_p_z, log_det


def train_flow_model(flow, dataloader, n_epochs, lr):
    train_losses = []
    optimizer = torch.optim.Adam(flow.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    for epoch in range(n_epochs):
        flow.train()
        running_NLL = running_p_z_loss = running_det_jac_loss = 0.0

        for batch in tqdm(dataloader, desc=f"Epoch {epoch + 1}/{n_epochs}"):
        # for batch in dataloader:

            optimizer.zero_grad()
            x = batch[0].to(C.DEVICE)

            # clac the losses
            neg_log_p_z, neg_log_det = compute_log_likelihood(flow, x)
            neg_log_likelihood = -(neg_log_p_z + neg_log_det)

            # backprop and step
            loss = neg_log_likelihood.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=5.0)
            optimizer.step()

            # adding to the running loss
            running_NLL += loss.item() * x.size(0)
            running_p_z_loss += neg_log_p_z.sum().item()
            running_det_jac_loss += neg_log_det.sum().item()

        scheduler.step()

        avg_loss = running_NLL / len(dataloader.dataset)
        avg_p_z = running_p_z_loss / len(dataloader.dataset)
        avg_det_jac = running_det_jac_loss / len(dataloader.dataset)
        train_losses.append((avg_loss, avg_p_z, avg_det_jac))

        print(
            f"Epoch {epoch + 1}: Avg NLL = {avg_loss:.4f} | Avg -log p(z) = {avg_p_z:.4f} | Avg -log|det| = {avg_det_jac:.4f}")

    return train_losses


def sample_from_flow(flow: nn.Module, n_samples, input_dim):
    z = torch.randn(n_samples, input_dim, device=C.DEVICE)
    flow.eval()
    with torch.no_grad():
        x = flow.forward(z)
    return x

def step_flow(flow, y, t_tensor, dt, reverse):
    v = flow(y, t_tensor)
    if reverse:
        return y - v * dt
    else:
        return y + v * dt