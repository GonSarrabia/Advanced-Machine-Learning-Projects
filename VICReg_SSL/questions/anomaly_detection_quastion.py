import torch

from Utils.utils import RepresentationBank
from Utils.getters import get_device
import Utils.utils as U
from Evaluation.plots import *

from torchvision.datasets import MNIST
from torchvision.datasets import CIFAR10

from PIL import Image
import config as C
import numpy as np


# def sanity_check_anomaly_scores(scores_dict, true_labels):
#     scores_q1 = scores_dict["Q1"]
#     scores_q5 = scores_dict["Q5"]
#
#     # ודא שה-labelים הם רק 0 ו-1
#     print("🔍 Unique labels:", np.unique(true_labels))
#
#     # מספר דוגמאות מכל סוג
#     num_normal = (true_labels == 0).sum()
#     num_anomalies = (true_labels == 1).sum()
#     print(f"🟢 Normal (CIFAR10): {num_normal} | 🔴 Anomalous (MNIST): {num_anomalies}")
#
#     # תצוגת התפלגות ניקוד ל-Q1
#     plt.hist(scores_q1[true_labels == 0], bins=50, alpha=0.6, label="Q1 - CIFAR10")
#     plt.hist(scores_q1[true_labels == 1], bins=50, alpha=0.6, label="Q1 - MNIST")
#     plt.title("Inverse Density Score Distribution (Q1)")
#     plt.legend()
#     plt.show()
#
#     # תצוגת התפלגות ניקוד ל-Q5
#     plt.hist(scores_q5[true_labels == 0], bins=50, alpha=0.6, label="Q5 - CIFAR10")
#     plt.hist(scores_q5[true_labels == 1], bins=50, alpha=0.6, label="Q5 - MNIST")
#     plt.title("Inverse Density Score Distribution (Q5)")
#     plt.legend()
#     plt.show()
#
#     # דוגמאות קונקרטיות
#     print("\n📌 First 10 labels:", true_labels[:10])
#     print("Q1 scores:", scores_q1[:10])
#     print("Q5 scores:", scores_q5[:10])
#
#     print("✅ scores_q1.shape:", scores_q1.shape)
#     print("✅ true_labels.shape:", true_labels.shape)
#
#     from sklearn.metrics import roc_auc_score
#     print("📊 AUC Q1:", roc_auc_score(true_labels, scores_q1))
#     print("📊 AUC Q5:", roc_auc_score(true_labels, scores_q5))


def run_q1_anomaly_detection(rep_bank, device, k=2):
    train_reps, _ = rep_bank.get("Q1_train_anomaly")
    test_reps_vicreg, labels_q1 = rep_bank.get("Q1_test_anomaly")
    test_reps_q5, labels_q5 = rep_bank.get("Q5_test_anomaly")

    assert torch.equal(labels_q1, labels_q5), "❌ Label mismatch between Q1 and Q5"
    true_labels = labels_q1.numpy()

    print("Computing kNN inverse-density scores")
    scores_q1 = U.compute_inverse_density_scores(train_reps, test_reps_vicreg, k=k)

    scores_q5 = U.compute_inverse_density_scores(train_reps, test_reps_q5, k=k)

    return {"Q1": scores_q1, "Q5": scores_q5}, true_labels


def run_q2_roc_auc_evaluation(rep_bank, save_path=os.path.join("Outputs", "Plots", "q2")):
    q1_train, _ = rep_bank.get("Q1_train_anomaly")
    q1_test, labels = rep_bank.get("Q1_test_anomaly")
    q5_test, _ = rep_bank.get("Q5_test_anomaly")

    scores_q1 = U.compute_inverse_density_scores(q1_train, q1_test)
    scores_q5 = U.compute_inverse_density_scores(q1_train, q5_test)

    scores = {
        "VICReg": ("blue", scores_q1),
        "No Gen Neighbors": ("green", scores_q5)
    }

    plot_anomaly_roc_curves(labels.numpy(), scores, save_path)


def run_q3_anomaly_qualitative(cifar_test, mnist_test, rep_bank):
    imgs_cifar = np.asarray(cifar_test.data)
    imgs_mnist = preprocess_mnist_images(mnist_test)
    all_imgs = np.concatenate([imgs_cifar, imgs_mnist], axis=0)
    # print(f"✅ CIFAR shape: {imgs_cifar.shape}, MNIST shape: {imgs_mnist.shape}")
    # print(f"✅ all_imgs.shape: {all_imgs.shape}")

    required_keys = [
        "Q1_train", "Q1_test_anomaly",
        "Q5_train", "Q5_test_anomaly"
    ]
    for key in required_keys:
        if key not in rep_bank.representations:
            raise KeyError(f"❌ Missing required representation: '{key}'")

    results = {}
    for name in ("Q1", "Q5"):
        train_key = f"{name}_train"
        test_key = f"{name}_test_anomaly"

        train_reps, _ = rep_bank.representations[train_key]
        test_reps, _ = rep_bank.representations[test_key]

        print(f"✅ Using: {test_key} shape = {test_reps.shape}, {train_key} shape = {train_reps.shape}")
        scores = U.compute_inverse_density_scores(train_reps, test_reps)
        k = 7
        top_k_indices = np.argsort(scores)[-k:][::-1]
        results[name] = top_k_indices


    plot_top_anomalies(all_imgs, results, filename="top_anomalies", subdir="q3")


def preprocess_mnist_images(mnist_ds: MNIST):
    resized = []
    for img in mnist_ds.data:
        pil = Image.fromarray(img.numpy(), mode="L")
        pil = pil.resize((32, 32)).convert("RGB")
        resized.append(np.asarray(pil))
    return np.stack(resized)  # shape: [N,32,32,3]


def main():
    device = get_device()
    rep_bank = U.RepresentationBank(device)

    scores_dict, true_labels = run_q1_anomaly_detection(rep_bank, device)
    # sanity_check_anomaly_scores(scores_dict, true_labels)

    run_q2_roc_auc_evaluation(rep_bank)
    # ✅ Q3 – Load images from CIFAR10 and MNIST
    cifar_test = CIFAR10(root=C.CIFAR10_ROOT, train=False, download=True)
    mnist_test = MNIST(root=C.MNIST_ROOT, train=False, download=True)
    run_q3_anomaly_qualitative(cifar_test, mnist_test, rep_bank=rep_bank)


if __name__ == "__main__":
    main()
