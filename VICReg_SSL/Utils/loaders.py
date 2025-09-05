from Utils.getters import init_new_vicreg_models, get_device
import torch
import pandas as pd
import os


####################################################################################################################
#                                           load functions
####################################################################################################################
def load_vicreg_models(checkpoint_path, device='cuda'):
    # encoder = Encoder(D=128, device=device)
    # projector = Projector(D=128, proj_dim=512)

    encoder, projector = init_new_vicreg_models(get_device())

    checkpoint = torch.load(checkpoint_path, map_location=device)

    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    projector.load_state_dict(checkpoint['projector_state_dict'])

    encoder.eval()
    projector.eval()

    print("✅ Loaded encoder and projector successfully.")
    return encoder, projector


def load_losses_from_csv(loss_dir: str):
    train_csv = os.path.join(loss_dir, "vicreg_train_losses.csv")
    eval_csv = os.path.join(loss_dir, "vicreg_eval_losses.csv")

    if not (os.path.exists(train_csv) and os.path.exists(eval_csv)):
        print(f"ℹ️  Loss CSVs not found in {loss_dir}")
        return None, None

    df_train = pd.read_csv(train_csv)
    df_eval = pd.read_csv(eval_csv)

    train_losses = [
        df_train["train_total_loss"].tolist(),
        df_train["train_invariance_loss"].tolist(),
        df_train["train_variance_loss"].tolist(),
        df_train["train_covariance_loss"].tolist(),
    ]
    eval_losses = [
        df_eval["eval_total_loss"].tolist(),
        df_eval["eval_invariance_loss"].tolist(),
        df_eval["eval_variance_loss"].tolist(),
        df_eval["eval_covariance_loss"].tolist(),
    ]
    print(f"✅ Loaded loss curves from {loss_dir}")
    return train_losses, eval_losses


def load_or_train_vicreg(checkpoint_path: str, train_loader, test_loader, device, q_id: str, train_fn):
    if os.path.exists(checkpoint_path):
        print(f"📂 Checkpoint for {q_id} found at: {checkpoint_path}")
        encoder, projector = load_vicreg_models(checkpoint_path, device=device)
        loss_dir = "Outputs/LossCSV/q1"
        train_losses, eval_losses = load_losses_from_csv(loss_dir)
    else:
        print(f'🚀 No checkpoint found for {q_id} . Training VICReg from scratch...')
        encoder, projector, train_losses, eval_losses = train_fn(train_loader, test_loader, device, q_id)

    return encoder, projector, train_losses, eval_losses


def save_vicreg_checkpoint(epoch, encoder, projector, optimizer, save_path, Q):
    checkpoint = {
        'epoch': epoch + 1,
        'encoder_state_dict': encoder.state_dict(),
        'projector_state_dict': projector.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }
    filename = f"vicreg_Q{Q}_epoch_{epoch + 1}.pt"
    torch.save(checkpoint, os.path.join(save_path, filename))


def save_representations_to_file(representations: dict, base_dir="Outputs/Reps"):

    os.makedirs(base_dir, exist_ok=True)
    for name, (features, labels) in representations.items():
        torch.save(features, os.path.join(base_dir, f"{name}_features.pt"))
        torch.save(labels, os.path.join(base_dir, f"{name}_labels.pt"))
    print(f"✅ Saved all representations to: {base_dir}")


def load_representations_from_file(base_dir="Outputs/Reps"):
    rep_dict = {}
    for fname in os.listdir(base_dir):
        if fname.endswith("_features.pt"):
            name = fname.replace("_features.pt", "")
            features = torch.load(os.path.join(base_dir, fname))
            labels_path = os.path.join(base_dir, f"{name}_labels.pt")
            if os.path.exists(labels_path):
                labels = torch.load(labels_path)
                rep_dict[name] = (features, labels)
    print(f"📂 Loaded {len(rep_dict)} representation sets from: {base_dir}")
    return rep_dict
