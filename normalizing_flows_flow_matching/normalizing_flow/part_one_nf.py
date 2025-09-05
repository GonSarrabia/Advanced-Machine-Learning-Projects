import torch
from .normalizing_flow import NormalizingFlow
from .normalizing_flow_train import train_flow_model, sample_from_flow, compute_log_likelihood
from util.plots import *
from util.create_data import prepare_dataloader
from util import config as C

model_path = "../outputs/models/flow_model.pt"

def Q_1():
    print("crating normalize flow model")
    train_loader = prepare_dataloader(
        n_points=C.N_DATA_POINTS,
        batch_size=C.BATCH_SIZE
    )

    flow = NormalizingFlow(
        input_dim=C.INPUT_DIM,
        hidden_dim=C.HIDDEN_DIM,
        n_coupling_layers=C.N_FLOW_LAYERS,
        n_hidden_layers=C.NF_N_HIDDEN_LAYERS
    ).to(C.DEVICE)

    train_losses = train_flow_model(
        flow,
        train_loader,
        n_epochs=C.EPOCHS,
        lr=C.LEARNING_RATE
    )

    save_path = "./outputs/plots/nf/loss_curve.png"
    plot_nf_training_curves(train_losses, save_path=save_path)
    return flow


def Q_2(flow, n_samples=C.N_SAMPLE_VISUALIZATION):
    for i, seed in enumerate(C.RANDOM_SEEDS):
        torch.manual_seed(seed)
        samples = sample_from_flow(flow, n_samples=n_samples,input_dim=C.INPUT_DIM).cpu().numpy()
        save_path = f"outputs/plots/nf/q2_samples_seed_{seed}.png"
        title = f'Generated Samples – Seed {seed}'

        plot_sample_scatter(samples, save_path=save_path, title=title)


def Q_3(flow, n_samples=C.N_SAMPLE_VISUALIZATION, dim_samples=C.INPUT_DIM):
    z = torch.randn(n_samples, dim_samples, device=C.DEVICE)
    zs = [(0, z.clone())]

    for i, layer in enumerate(flow.layers):
        z = layer(z)
        if i in C.Q3_LAYER_INDICES_TO_PLOT:
            zs.append((i, z.clone()))

    for i, z_i in zs:
        samples = z_i.detach().cpu().numpy()
        save_path = f"outputs/plots/nf/q3_layer_{i}.png"
        title = f"Flow Evolution: Layer {i}"

        plot_sample_scatter(samples, save_path=save_path, title=title)


def Q_4(flow, n_samples=10, dim_samples=2):
    z = torch.randn(n_samples, dim_samples, device=C.DEVICE)
    zs = [(0, z.clone())]

    for i, layer in enumerate(flow.layers):
        z = layer(z)
        zs.append((i + 1, z.clone()))

    save_path = "./outputs/plots/nf/q4_trajectories.png"
    title = "Q4: NF – Trajectories Through Layers"
    plot_trajectories_per_point(zs, save_dir=save_path)



def Q_5(flow, samples, labels):
    x = torch.tensor(samples, dtype=torch.float32).to(C.DEVICE)
    log_p_z, log_det = compute_log_likelihood(flow, x)
    log_p = log_p_z + log_det
    xs = [(0, x.clone())]

    for i, layer in enumerate(reversed(flow.layers)):
        x = layer.inverse(x)
        print(f"Layer {i + 1}: min={x.min().item():.2f}, max={x.max().item():.2f}")
        xs.append((i + 1, x.clone()))
    save_path = "./outputs/plots/nf/q5_inverse_trajectories.png"
    title = "Q5: NF – Inverse Trajectories with log_p(x)"

    plot_inverse_trajectories_q5_nf(xs, labels, log_p, save_path=save_path, title=title)


    for label, point, logp in zip(labels, samples, log_p):
        print(f"{label} point {point} → log p(x) = {logp.item():.4f}")


def main(samples, labels):
    flow = Q_1()
    flow = flow.to(C.DEVICE)
    Q_2(flow)
    Q_3(flow)
    Q_4(flow)
    Q_5(flow,samples, labels)
