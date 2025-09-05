import torch
from tqdm import tqdm
import faiss
import os
import pandas as pd

####################################################################################################################
#                                           util function
####################################################################################################################

class RepresentationBank:
    _instance = None
    def __new__(cls, device=None):
        if cls._instance is None:
            assert device is not None, "Device must be provided on first initialization"
            cls._instance = super(RepresentationBank, cls).__new__(cls)
            cls._instance._init(device)
        return cls._instance

    def _init(self, device):
        self.device = device
        self.representations = {}

    def get(self, encoder_name, encoder=None, dataloader=None):
        if encoder_name not in self.representations:
            print(f"Extracting representations for {encoder_name} ...")
            features, labels = get_encoder_representations(encoder, dataloader, self.device)
            self.representations[encoder_name] = (features, labels)
        else:
            print(f"Using cached representations for {encoder_name}")
        return self.representations[encoder_name]


def get_encoder_representations(encoder, dataloader, device):
    encoder.eval()
    all_reps, all_labels = [], []

    pbar = tqdm(dataloader, desc="Extracting encoder representations")
    with torch.no_grad():
        for x, y in pbar:
            reps = encoder(x.to(device))
            all_reps.append(reps.cpu())
            all_labels.append(y.cpu())

    return torch.cat(all_reps), torch.cat(all_labels)


def freeze_encoder(encoder):
    for param in encoder.parameters():
        param.requires_grad = False


def build_neighbor_map(all_reps, k=3):
    all_reps_np = all_reps.numpy().astype('float32')

    index = faiss.IndexFlatL2(all_reps_np.shape[1])
    index.add(all_reps_np)
    _, indices = index.search(all_reps_np, k + 1)

    neighbor_map = []
    for i, neighbors in enumerate(indices):
        filtered = [n for n in neighbors if n != i]
        neighbor_map.append(filtered[:k])

    return neighbor_map


def save_losses_to_csv(train_losses, eval_losses, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    df_train = pd.DataFrame({
        "train_total_loss": train_losses[0],
        "train_invariance_loss": train_losses[1],
        "train_variance_loss": train_losses[2],
        "train_covariance_loss": train_losses[3],
    })
    df_train.to_csv(os.path.join(save_dir, "vicreg_train_losses.csv"), index_label="batch")

    df_eval = pd.DataFrame({
        "eval_total_loss": eval_losses[0],
        "eval_invariance_loss": eval_losses[1],
        "eval_variance_loss": eval_losses[2],
        "eval_covariance_loss": eval_losses[3],
    })
    df_eval.to_csv(os.path.join(save_dir, "vicreg_eval_losses.csv"), index_label="epoch")




#####################################################################################
#                                   Part two
#####################################################################################

def compute_inverse_density_scores(train_reps, test_reps, k=2):
    index = faiss.IndexFlatL2(train_reps.shape[1])
    index.add(train_reps.numpy().astype("float32"))
    dists, _ = index.search(test_reps.numpy().astype("float32"), k)
    scores = dists.mean(axis=1)
    return scores
