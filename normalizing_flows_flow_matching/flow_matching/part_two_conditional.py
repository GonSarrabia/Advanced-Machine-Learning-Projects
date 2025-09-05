import torch
from util import config as C
from util.create_data import prepare_dataloader,select_one_point_per_class, sample_from_distribution
from util.plots import *
from flow_matching.flow_matching import FlowMatching
from flow_matching.flow_matching_train import train_flow_matching_model, forward_flow_matching

model_path = "../outputs/models/flowMatching_cond_model.pt"


def Q_1():
    train_loader, sampels, labels, int_to_label = prepare_dataloader(
        n_points=C.N_DATA_POINTS,
        batch_size=C.BATCH_SIZE,
        conditional=True
    )
    save_path = "outputs/plots/fm/conditional/q1_conditional_input_plot.png"
    plot_q1_conditional_olympic(sampels, labels, save_path)

    return train_loader, sampels, labels, int_to_label

def train_conditional_flow_matching(train_loader):
    flow = FlowMatching(
        input_dim=C.INPUT_DIM,
        hidden_dim=C.FM_HIDDEN_DIM,
        n_hidden_layers=C.FM_N_HIDDEN_LAYERS,
        n_classes=5
    ).to(C.DEVICE)

    train_losses = train_flow_matching_model(
        flow,
        train_loader,
        n_epochs=C.EPOCHS,
        lr=C.LEARNING_RATE
    )
    return flow,train_losses

def Q_2(flow, samples, labels):
    n_points = 5
    y_0 = sample_from_distribution(n_points, C.INPUT_DIM, "Normal", device=C.DEVICE)
    class_labels = sample_from_distribution(n_points, None, "Categorical", device=C.DEVICE, num_classes=5)

    trajectories = forward_flow_matching(
        flow=flow,
        n_samples=n_points,
        dt=C.FM_DT,
        record_all_steps=True,
        y_0=y_0,
        class_labels=class_labels
    )

    save_path = "outputs/plots/fm/conditional/q2_conditional_trajectories.png"
    title = "Q2: FM Conditional – Class-Colored Trajectories (Random)"
    plot_Q2_conditional_trajectories(trajectories, class_labels, save_path=save_path, title=title)


def Q_3(flow,n_samples = 3000,n_classes = 5):

    y_0 = sample_from_distribution(n_samples, C.INPUT_DIM, dist_type="Normal")
    labels = sample_from_distribution(
        n_samples,
        input_dim=None,
        dist_type="Categorical",
        num_classes=n_classes
        )

    result = forward_flow_matching(
        flow=flow,
        n_samples=n_samples,
        dt=C.FM_DT,
        y_0=y_0,
        class_labels=labels,
        t_snapshots=[1.0]
    )
    _, y_t = result[0]

    save_path = "outputs/plots/fm/conditional/q3_conditional_samples_colored.png"
    plot_sample_scatter(y_t, save_path=save_path, title="Q3: Conditional Sampling – Colored by Class",
                        labels=labels)


def main():
    train_loader, points, labels, int_to_label = Q_1()
    flow,train_losses = train_conditional_flow_matching(train_loader)
    Q_2(flow, points, labels)
    Q_3(flow)