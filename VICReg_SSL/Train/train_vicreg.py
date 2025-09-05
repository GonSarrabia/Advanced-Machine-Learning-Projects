import os
import torch
import torch.nn as nn
from typing import Callable
from tqdm import tqdm

# מודלים
from Models.vicreg_loss import vicreg_loss_objects, vicreg_loss
from Utils.getters import init_new_vicreg_models, get_optimizer, get_loss_parameters_for_question
from Utils.utils import save_losses_to_csv
from Utils.loaders import save_vicreg_checkpoint

import config as C


def train_one_epoch(encoder, projector, dataloader, optimizer, device, loss_fn, loss_parameters):

    encoder.train()
    projector.train()

    train_total_list = []
    train_inv_list = []
    train_var_list = []
    train_cov_list = []

    # for (x1, x2) in tqdm(dataloader):
    for (x1, x2), _ in tqdm(dataloader, desc="Train"):
        optimizer.zero_grad()
        x1 = x1.to(device)
        x2 = x2.to(device)

        # Z=H(E(X)
        z1 = projector(encoder(x1))
        z2 = projector(encoder(x2))

        inv_loss, var_loss, cov_loss = loss_fn(z1, z2)
        loss = vicreg_loss(inv_loss, var_loss, cov_loss, loss_parameters)
        loss.backward()
        optimizer.step()

        train_total_list.append(loss.item())
        train_inv_list.append(inv_loss.item())
        train_var_list.append(var_loss.item())
        train_cov_list.append(cov_loss.item())

    return train_total_list, train_inv_list, train_var_list, train_cov_list


def eval_loss_on_test(encoder, projector, dataloader, device, loss_fn, loss_parameters):
    encoder.eval()
    projector.eval()

    running_total_loss = 0.0
    running_inv_loss = 0.0
    running_var_loss = 0.0
    running_cov_loss = 0.0

    with torch.no_grad():
        for (x1, x2), _ in tqdm(dataloader, desc="Eval"):
            x1 = x1.to(device)
            x2 = x2.to(device)

            z1 = projector(encoder(x1))
            z2 = projector(encoder(x2))

            inv_loss, var_loss, cov_loss = loss_fn(z1, z2)
            loss = vicreg_loss(inv_loss, var_loss, cov_loss, loss_parameters)

            running_total_loss += loss.item()
            running_inv_loss += inv_loss.item()
            running_var_loss += var_loss.item()
            running_cov_loss += cov_loss.item()

    num_batches = len(dataloader)
    return (
        running_total_loss / num_batches,
        running_inv_loss / num_batches,
        running_var_loss / num_batches,
        running_cov_loss / num_batches
    )


def run_training_loop(encoder, projector, optimizer,
                      train_loader, test_loader,
                      loss_fn, loss_parameters,
                      device, epochs, save_path, Q):
    train_losses = [[] for _ in range(4)]
    eval_losses = [[] for _ in range(4)]
    os.makedirs(save_path, exist_ok=True)

    for epoch in range(epochs):
        train_total, train_inv, train_var, train_cov = train_one_epoch(
            encoder, projector, train_loader, optimizer, device, loss_fn, loss_parameters)

        for i, l in enumerate([train_total, train_inv, train_var, train_cov]):
            train_losses[i].extend(l)

        eval_total, eval_inv, eval_var, eval_cov = eval_loss_on_test(
            encoder, projector, test_loader, device, loss_fn, loss_parameters)

        for i, val in enumerate([eval_total, eval_inv, eval_var, eval_cov]):
            eval_losses[i].append(val)

        print(
            f"[Epoch {epoch + 1}/{epochs}] Train Loss: {sum(train_total) / len(train_total):.4f} | Test Loss: {eval_total:.4f}")

        save_vicreg_checkpoint(epoch, encoder, projector, optimizer, save_path, Q)

    save_losses_to_csv(train_losses, eval_losses, C.CSV_DIR)

    return train_losses, eval_losses


def main(train_loader, test_loader, device, Q):
    encoder, projector = init_new_vicreg_models(device)
    loss_parameters = get_loss_parameters_for_question(Q)
    optimizer = get_optimizer(encoder, projector)

    train_losses, eval_losses = run_training_loop(
        encoder, projector, optimizer,
        train_loader, test_loader,
        vicreg_loss_objects, loss_parameters,
        device, C.NUM_EPOCHS, C.CHECKPOINT_DIR, Q
    )

    return encoder, projector, train_losses, eval_losses
