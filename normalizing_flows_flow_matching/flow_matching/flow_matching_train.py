import torch
import torch.nn as nn
from tqdm import tqdm
import torch.distributions as D
from util import config as C


def flow_matching_loss(flow, y_1,class_labels):
    # generate y_0 from gaussian
    y_0 = D.Normal(0.0, 1.0).sample(y_1.shape).to(C.DEVICE)
    # generate t from Uni dist
    t = D.Uniform(0.0, 1.0).sample((y_1.size(0),))
    t = t.unsqueeze(1).to(C.DEVICE)

    # calc v_hat and v_target
    y_t = (1 - t) * y_0 + t * y_1
    v_hat = flow(y_t, t,class_labels)
    v_target = y_1 - y_0

    # MSE
    loss_fn = nn.MSELoss()
    loss = loss_fn(v_hat, v_target)

    return loss


def train_flow_matching_model(flow, dataloader, n_epochs, lr):
    train_losses = []
    optimizer = torch.optim.Adam(flow.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    conditional = flow.use_conditioning

    for epoch in range(n_epochs):
        flow.train()
        running_loss = 0.0
        for batch in tqdm(dataloader, desc=f"Epoch {epoch + 1}/{n_epochs}"):
            optimizer.zero_grad()
            if conditional:
                y_1, class_labels = batch
                y_1 = y_1.to(C.DEVICE)
                class_labels = class_labels.to(C.DEVICE)
            else:
                y_1 = batch[0]
                class_labels = None
            loss = flow_matching_loss(flow, y_1,class_labels)
            running_loss += loss.item() * batch[0].size(0)
            loss.backward()
            optimizer.step()

        scheduler.step()
        epoch_loss = running_loss / len(dataloader.dataset)
        train_losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}: Avg Loss = {epoch_loss:.6f}")
    return train_losses

def forward_flow_matching(flow, n_samples, dt, record_all_steps=False, t_snapshots=None, y_0=None,class_labels=None):
    if y_0 is None:
        y_0 = D.Normal(0.0, 1.0).sample((n_samples, C.INPUT_DIM)).to(C.DEVICE)
    else:
        y_0 = y_0.to(C.DEVICE)

    return run_flow_matching(flow, y_0, dt, revers=False,
                              record_all_steps=record_all_steps,
                              t_snapshots=t_snapshots,
                             class_labels=class_labels)


def reverse_flow_matching(flow, y_final, dt,
                                 record_all_steps=False, t_snapshots=None,class_labels=None):

    return run_flow_matching(flow, y_final, dt, True,
                             record_all_steps=record_all_steps,
                             t_snapshots=t_snapshots,
                             class_labels=class_labels)


def flow_direction(revers):
    if revers:
        return lambda x, y: x - y
    else:
        return lambda x, y: x + y

def _maybe_record(t, y, storage, record_all_steps, t_snapshots):
    if record_all_steps or (t_snapshots and round(t, 3) in t_snapshots):
        storage.append((round(t, 3), y.clone().detach().cpu()))

def run_flow_matching(flow, y, dt, revers, record_all_steps=False, t_snapshots=None,class_labels=None):
    samples_over_time = []
    t = 0.0 if not revers else 1.0
    n_samples = y.shape[0]
    direction_function = flow_direction(revers)

    # Only record initial step if it's not in the loop
    _maybe_record(t, y, samples_over_time, record_all_steps, t_snapshots)

    for _ in range(1, int(1 / dt) + 1):
        t_tensor = torch.full((n_samples, 1), round(t, 6), device=C.DEVICE)
        v = flow(y, t_tensor,class_labels)
        y = direction_function(y, v * dt)

        t = direction_function(t, dt)

        _maybe_record(t, y, samples_over_time, record_all_steps, t_snapshots)

    return samples_over_time
