from Models.vicreg_loss import vicreg_loss_objects,vicreg_loss
import config as C
from Utils.loaders import save_vicreg_checkpoint
from Utils.getters import init_new_vicreg_models
import torch
from tqdm import tqdm

def train_vicreg_q5(train_loader, test_loader, device, q_id):
    encoder, projector = init_new_vicreg_models(device)
    optimizer = torch.optim.Adam(encoder.parameters(),lr=C.LEARNING_RATE,betas=C.BETAS,weight_decay=C.WEIGHT_DECAY)
    # optimizer = torch.optim.Adam([{'params': encoder.parameters()}],lr=C.LEARNING_RATE, betas=C.BETAS, weight_decay=C.WEIGHT_DECAY)


    print(">> Training VICReg Q5 for 1 epoch...")
    train_total_list = train_encoder_only_one_epoch(encoder, train_loader, optimizer,device, C.LOSS_PARAMETERS)

    save_vicreg_checkpoint(0, encoder, projector, optimizer, C.CHECKPOINT_DIR, q_id)

    print(f">> Q5 training completed. Mean loss: {sum(train_total_list)/len(train_total_list):.4f}")
    return encoder, projector, None, None



def train_encoder_only_one_epoch(encoder, dataloader, optimizer, device, loss_parameters):
    encoder.train()
    total_losses = []

    for (x1, x2), _ in tqdm(dataloader,desc="Train Q5 Encoder"):
        x1, x2 = x1.to(device), x2.to(device)

        z1 = encoder(x1)
        z2 = encoder(x2)

        inv, var, cov = vicreg_loss_objects(z1, z2)
        loss = vicreg_loss(inv, var, cov, loss_parameters)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_losses.append(loss.item())

    return total_losses

# def train_encoder_only_one_epoch(encoder, projector, dataloader, optimizer, device, loss_parameters):
#     encoder.train()
#     projector.train()
#     total_losses = []
#
#     for (x1, x2), _ in tqdm(dataloader, desc="Train Q5 Encoder"):
#         x1, x2 = x1.to(device), x2.to(device)
#
#         # הפקה דרך encoder ואז projector
#         y1, y2 = encoder(x1), encoder(x2)
#         z1, z2 = projector(y1), projector(y2)
#
#         inv, var, cov = vicreg_loss_objects(z1, z2)
#         loss = vicreg_loss(inv, var, cov, loss_parameters)
#
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#
#         total_losses.append(loss.item())
#
#     return total_losses