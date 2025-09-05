import os
import torch
from gmm import GMM, generate_data
import config as C

MODEL_DIR = 'outputs/models'


def save_gmm_model(model, name: str):
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, f'{name}.pth')
    torch.save(model.state_dict(), path)


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "outputs", "models")

def load_gmm_model(name: str, K=5, dim=2, device='cpu'):
    # path = os.path.join(MODEL_DIR, f"{name}.pth")
    # if not os.path.exists(path):
    #     raise FileNotFoundError(f"❌ GMM model file not found: {path}")
    model = GMM(K=K, dim=dim).to(device)
    # model.load_state_dict(torch.load(path, map_location=device))
    return model


def init_fresh_gmm():
    model = load_gmm_model(name="gmm_model", K=C.NUM_GAUSSIANS, dim=C.DIM, device=C.DEVICE)
    data = generate_data(C.SAMPLE_SIZE, C.MEANS, C.STDS, C.RATIOS)
    return model, data