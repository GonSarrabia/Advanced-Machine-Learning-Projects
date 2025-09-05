import Utils.utils as U
import Utils.getters as G
import Utils.loaders as L
from Data.load_data import load_raw_cifar, get_ssl_loaders, get_downstream_loaders, neighbor_loader_from_map, \
    get_cifar10_mnist_loaders
import config as C
from Train.train_vicreg import main as train_vicreg_main
from Evaluation.plots import *
from Evaluation.representation_visualization import *

from Evaluation.linear_probe import run_linear_probing_from_encoder
import Evaluation.retrieval as R
from Train.ablation_neighbors import train_vicreg_q5


def run_q1_plot_training_losses(train_loader, test_loader, device):
    checkpoint_path = "Outputs/Checkpoints/vicreg_Q1_epoch_30.pt"

    encoder, projector, train_losses, eval_losses = L.load_or_train_vicreg(
        checkpoint_path=checkpoint_path,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        q_id="1",
        train_fn=train_vicreg_main
    )

    loss_names = ['Total Loss', 'Invariance Loss', 'Variance Loss', 'Covariance Loss']
    for i, name in enumerate(loss_names):
        plot_loss_single_axis(train_losses[i], name, mode='train')
        plot_eval_loss_plotly(eval_losses[i], name)

    return encoder, projector


def run_q2_tsne_and_pca(reps, labels, class_names):
    # PCA
    pca_representation(reps, labels, class_names)
    # T-SNE
    t_sne_representation(reps, labels, class_names)


def run_q3_linear_probing(encoder, device):
    U.freeze_encoder(encoder)
    run_linear_probing_from_encoder("Q1", device=device, description="Q3: VICReg")


def run_q4_anomaly_detection(train_loader, test_loader, eval_train_loader, eval_test_loader, device, class_names):
    checkpoint_path = "Outputs/Checkpoints/vicreg_Q4_epoch_30.pt"

    encoder_q4, projector_q4, _, _ = L.load_or_train_vicreg(
        checkpoint_path=checkpoint_path,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        q_id="4",
        train_fn=train_vicreg_main
    )

    rep_bank = U.RepresentationBank(device)
    rep_bank.get("Q4_train", encoder_q4, eval_train_loader)
    rep_bank.get("Q4_test", encoder_q4, eval_test_loader)

    U.freeze_encoder(encoder_q4)
    run_linear_probing_from_encoder("Q4", device=device, description="Q4: No Variance Term")

    return encoder_q4, projector_q4


def run_q5_ablation(encoder, projector, device, train_loader, test_loader, eval_train_loader, eval_test_loader):
    """
    Q5 (Bonus): VICReg without generated neighbors (uses real NN based on encoder Q1).
    """
    rep_bank = U.RepresentationBank()

    train_reps, _ = rep_bank.representations["Q1_train_ns"]
    neighbor_map = U.build_neighbor_map(train_reps)
    neighbor_loader = neighbor_loader_from_map(train_loader.dataset.images, neighbor_map,
                                               batch_size=C.BATCH_SIZE, num_workers=C.NUM_WORKERS)

    encoder, projector = G.reset_encode_n_projector(encoder, projector, device)

    checkpoint_path = "Outputs/Checkpoints/vicreg_Q5_epoch_1.pt"
    encoder, projector, _, _ = L.load_or_train_vicreg(
        checkpoint_path=checkpoint_path,
        train_loader=neighbor_loader,
        test_loader=test_loader,
        device=device,
        q_id="5",
        train_fn=train_vicreg_q5
    )

    rep_bank.get("Q5_train", encoder, eval_train_loader)
    rep_bank.get("Q5_test", encoder, eval_test_loader)

    U.freeze_encoder(encoder)
    run_linear_probing_from_encoder("Q5", device=device, description="Q5: VICReg without generated neighbors")

    return encoder, projector


def run_q7_retrieval_evaluation(encoder_names, dataset, k, class_names, rep_suffix="test_ns"):
    rep_bank = U.RepresentationBank()
    representations = {}
    labels = None

    for name in encoder_names:
        key = f"{name}_{rep_suffix}"
        if key not in rep_bank.representations:
            raise KeyError(f"❌ Missing representations: '{key}' not found in RepresentationBank.")
        reps, labs = rep_bank.representations[key]
        representations[name] = reps
        if labels is None:
            labels = labs

    anchor_indices = R.select_class_representatives(labels)

    neighbors_dict = {}
    for name, reps in representations.items():
        neighbors_dict[name] = {}
        for idx in anchor_indices:
            nearest, farthest = R.get_nearest_and_farthest_neighbors(reps, idx, k)
            neighbors_dict[name][idx] = (nearest, farthest)

    print("🖼️ Generating visualizations...")
    visualize_aggregate_grids(
        dataset=dataset,
        anchor_indices=anchor_indices,
        neighbors_dict=neighbors_dict,
        labels=labels,
        class_names=class_names,
        k=k
    )




def main():
    os.makedirs(C.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(C.PLOTS_DIR, exist_ok=True)
    Device = G.get_device()

    rep_bank = U.RepresentationBank(Device)
    rep_bank.representations = L.load_representations_from_file()

    train_raw, test_raw, class_names = load_raw_cifar(C.CIFAR10_ROOT)
    train_loader, test_loader = get_ssl_loaders(train_raw, test_raw, C.BATCH_SIZE, C.NUM_WORKERS)
    eval_train_loader, eval_test_loader = get_downstream_loaders(train_raw, test_raw, C.BATCH_SIZE, C.NUM_WORKERS)

    # q1
    encoder_Q1, Projector_Q1 = run_q1_plot_training_losses(train_loader, test_loader, Device)
    rep_bank.get("Q1_train", encoder_Q1, eval_train_loader)
    rep_bank.get("Q1_test", encoder_Q1, eval_test_loader)
    eval_train_loader_ns, eval_test_loader_ns = get_downstream_loaders(train_raw, test_raw, C.BATCH_SIZE, False)
    rep_bank.get("Q1_train_ns", encoder_Q1, eval_train_loader_ns)
    rep_bank.get("Q1_test_ns", encoder_Q1, eval_test_loader_ns)

    # q2
    test_feats, train_labels = U.RepresentationBank().get("Q1_test")
    run_q2_tsne_and_pca(test_feats, train_labels, class_names)

    # q3
    run_q3_linear_probing(encoder_Q1, Device)

    # q4
    encoder_Q4, projector = run_q4_anomaly_detection(train_loader, test_loader, eval_train_loader,
                                                     eval_test_loader, Device, class_names)

    # q5
    encoder_Q5, projector_Q5 = run_q5_ablation(encoder_Q1, Projector_Q1, Device, train_loader, test_loader,
                                               eval_train_loader, eval_test_loader)
    rep_bank.get("Q5_train_ns", encoder_Q5, eval_train_loader_ns)
    rep_bank.get("Q5_test_ns", encoder_Q5, eval_test_loader_ns)
    L.save_representations_to_file(rep_bank.representations)

    # q7
    run_q7_retrieval_evaluation(encoder_names=["Q1", "Q5"], dataset=train_raw, k=5, class_names=class_names,
                                rep_suffix="train_ns"
                                )
    cifar10_mnist_train_loader, cifar10_mnist_test_loader = get_cifar10_mnist_loaders(train_raw, test_raw,
                                                                                      root_mnist=C.MNIST_ROOT,
                                                                                      batch_size=C.BATCH_SIZE,
                                                                                      num_workers=C.NUM_WORKERS)

    rep_bank.get("Q1_train_anomaly", encoder_Q1, cifar10_mnist_train_loader)
    rep_bank.get("Q1_test_anomaly", encoder_Q1, cifar10_mnist_test_loader)
    # rep_bank.get("Q5_train_anomaly", encoder_Q5, cifar10_mnist_train_loader)
    rep_bank.get("Q5_test_anomaly", encoder_Q5, cifar10_mnist_test_loader)

    L.save_representations_to_file(rep_bank.representations)


if __name__ == "__main__":
    main()
