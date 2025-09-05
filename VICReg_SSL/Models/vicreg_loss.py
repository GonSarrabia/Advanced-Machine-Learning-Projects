import torch
import config as C


def invariance_loss(Z1, Z2):
    return torch.mean((Z1 - Z2) ** 2)


def variance_loss(z, gamma=C.GAMMA_STD_THRESHOLD, eps=C.EPSILON_STD):
    std = torch.sqrt(z.var(dim=0) + eps)
    loss = torch.mean(torch.relu(gamma - std))
    return loss


# חישוב מטריצת הקו-וריאציה
def compute_covariance_matrix(z):
    z_t = z - z.mean(dim=0)
    N = z.size(0)
    cov = (z_t.T @ z_t) / (N - 1)
    return cov


def covariance_loss(z):
    cov = compute_covariance_matrix(z)
    cov_no_diag = cov - torch.diag(torch.diag(cov))
    # loss = (cov_no_diag ** 2).mean()
    loss = (cov_no_diag ** 2).sum() / z.size(1)
    return loss


def vicreg_loss_objects(Z1, Z2):
    inv_loss = invariance_loss(Z1, Z2)
    var_loss = variance_loss(Z1) + variance_loss(Z2)
    cov_loss = covariance_loss(Z1) + covariance_loss(Z2)
    return inv_loss, var_loss, cov_loss


def vicreg_loss(inv_loss, var_loss, cov_loss, loss_parameters):
    lambda_ = loss_parameters[0]
    mu = loss_parameters[1]
    nu = loss_parameters[2]
    loss = lambda_ * inv_loss + mu * var_loss + nu * cov_loss
    return loss
