import torch
from util import config as C
from util.create_data import prepare_dataloader
from util.plots import *
from flow_matching.flow_matching import FlowMatching
from flow_matching.flow_matching_train import train_flow_matching_model, forward_flow_matching, reverse_flow_matching
model_path = "../outputs/models/flowMatching_model.pt"


def Q_1():
    print("crating Flow Matching")
    train_loader = prepare_dataloader(
        n_points=C.N_DATA_POINTS,
        batch_size=C.BATCH_SIZE
    )
    flow = FlowMatching(
        input_dim=C.INPUT_DIM,
        hidden_dim=C.FM_HIDDEN_DIM,
        n_hidden_layers=C.FM_N_HIDDEN_LAYERS
    ).to(C.DEVICE)
    train_losses = train_flow_matching_model(
        flow,
        train_loader,
        n_epochs=C.EPOCHS,
        lr=C.LEARNING_RATE
    )

    save_path = "./outputs/plots/fm/unconditional/loss_curve.png"
    plot_fm_training_curve(train_losses, save_path=save_path)

    return flow


def Q_2(flow):
    samples = forward_flow_matching(
        flow,
        n_samples=C.N_SAMPLE_VISUALIZATION,
        dt=C.FM_DT,
        t_snapshots=C.FM_TIMESTEPS_TO_PLOT
    )

    for t, y in samples:
        sample = y.detach().cpu().numpy()
        save_path = f"outputs/plots/fm/unconditional/q2_samples_t_{t:.1f}.png"
        title = f"Flow Matching Samples – t={t:.1f}"
        plot_sample_scatter(sample, save_path=save_path, title=title)


def Q_3(flow):
    trajectories = forward_flow_matching(
        flow,
        n_samples=C.N_SAMPLE_TRAJECTORIES,
        dt=C.FM_DT,
        record_all_steps=True
    )

    save_path = "outputs/plots/fm/unconditional/q3_trajectories_continuous.png"
    title = "Q3: FM – Continuous Point Trajectories"
    plot_trajectories(
        trajectories,
        save_path=save_path,
        title=title
    )

def Q_4(flow):
    for dt in C.FM_Q4_DT_VARIANTS:
        samples = forward_flow_matching(
            flow,
            n_samples=C.N_SAMPLE_VISUALIZATION,
            dt=dt,
            t_snapshots=[1.0]
        )

        t, y = samples[0]
        sample = y.numpy()

        save_path = f"outputs/plots/fm/unconditional/q4_samples_dt_{dt:.3f}.png"
        title = f"Q4: Flow Samples – Δt={dt:.3f}"
        plot_sample_scatter(sample, save_path=save_path, title=title)


def Q_5(flow, samples, labels):
    y_final = torch.tensor(samples, dtype=torch.float32).to(C.DEVICE)

    reverse_traj = reverse_flow_matching(
        flow=flow,
        y_final=y_final,
        dt=C.FM_DT,
        record_all_steps=True
    )

    save_path = "outputs/plots/fm/unconditional/q5_reverse_trajectories.png"
    title = "Q5: FM – Reverse Flow Trajectories"
    plot_reverse_trajectories_with_labels(
        zs=reverse_traj,
        labels=labels,
        save_path=save_path,
        title=title
    )

    y_0 = reverse_traj[-1][1].to(C.DEVICE)

    forward_traj = forward_flow_matching(
        flow=flow,
        n_samples=y_0.shape[0],
        dt=C.FM_DT,
        record_all_steps=True,
        y_0=y_0
    )
    save_path = "outputs/plots/fm/unconditional/q5_forward_reconstructed.png"
    title = "Q5: FM – Forward Trajectories After Reversal"
    plot_forward_trajectories_with_labels(
        zs=forward_traj,
        labels=labels,
        save_path=save_path,
        title=title
    )

    y1_original = y_final.detach().cpu().numpy()
    y1_recomputed = forward_traj[-1][1].detach().cpu().numpy()

    print("\nOriginal y₁ vs Reconstructed y₁ from forward(reverse(y₁)):\n")
    for label, orig, recon in zip(labels, y1_original, y1_recomputed):
        dist = np.linalg.norm(orig - recon)
        print(f"{label:>7} | orig: {orig} → recon: {recon} | Δ = {dist:.4f}")


def main(samples, labels):
    flow = Q_1()
    Q_2(flow)
    Q_3(flow)
    Q_4(flow)
    Q_5(flow, samples, labels)
