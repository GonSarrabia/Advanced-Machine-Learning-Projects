import torch
from Models.models import Encoder, Projector
import config as C

####################################################################################################################
#                                                   getters
####################################################################################################################
def init_new_vicreg_models(device):
    encoder = Encoder(D=C.ENCODER_DIM, device=device).to(device)
    projector = Projector(D=C.ENCODER_DIM, proj_dim=C.PROJECTION_DIM).to(device)
    return encoder, projector


def reset_encode_n_projector(encoder, projector, device):
    del encoder
    del projector
    torch.cuda.empty_cache()
    encoder, projector = init_new_vicreg_models(device)
    return encoder, projector


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_optimizer(encoder, projector):
    return torch.optim.Adam([{'params': encoder.parameters()},{'params': projector.parameters()}],
                             lr=C.LEARNING_RATE, betas=C.BETAS, weight_decay=C.WEIGHT_DECAY)

def get_optimizer_single(model):
    return torch.optim.Adam(
        [{'params': model.parameters()}],
        lr=C.LEARNING_RATE,
        betas=C.BETAS,
        weight_decay=C.WEIGHT_DECAY
    )


def get_loss_parameters_for_question(Q):
    if Q == "1":
        return C.LOSS_PARAMETERS
    elif Q == "4":
        return [C.LAMBDA_INVARIANCE, 0, C.NU_COVARIANCE]
    else:
        raise ValueError(f"Unsupported Q value: {Q}")