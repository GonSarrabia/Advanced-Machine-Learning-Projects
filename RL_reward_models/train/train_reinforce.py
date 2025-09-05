from gmm import GMM, single_mode_reward, plot_policy
import torch
import config as C
from loss.reinforce_loss import compute_reinforce_loss
from plots.plot_utils import plot_sampled_points
import copy
import torch.nn.functional as F


def optimize_policy(policy: GMM, data, log_probs_old, rewards, num_epochs, optimizer, epsilon, use_ppo,
                    use_negative_only: bool, batch_size=3,
                    prob_log=None, std_log=None, reward_log=None):
    policy.train()
    N = data.shape[0]

    for epoch in range(num_epochs):
        # Shuffle
        indices = torch.randperm(N)
        data_shuffled = data[indices]
        log_probs_old_shuffled = log_probs_old[indices]
        rewards_shuffled = rewards[indices]

        # Mini-batch loop
        for start in range(0, N, batch_size):
            end = start + batch_size
            batch_data = data_shuffled[start:end]
            batch_log_probs_old = log_probs_old_shuffled[start:end]
            batch_rewards = rewards_shuffled[start:end]

            optimizer.zero_grad()
            log_probs_new = policy.log_prob(batch_data)
            loss = compute_reinforce_loss(
                log_probs_new, batch_log_probs_old, batch_rewards,
                epsilon, use_ppo, use_negative_only
            )
            loss.backward()
            optimizer.step()

        # Epoch-level logging
        if prob_log is not None:
            with torch.no_grad():
                samples = policy.sample(2000)
                prob_log.append(F.softmax(policy.logits, dim=0)[0].item())
                std_log.append(policy.std()[0].item())
                reward_log.append(single_mode_reward(samples).mean().item())


def run_training_loop(init_model, num_updates, use_ppo, use_negative_only, plot_subdir: str):
    plot_updates = C.PLOT_UPDATES_NO_PPO
    pi_0 = copy.deepcopy(init_model)

    # Logs per epoch
    prob_log, std_log, reward_log = [], [], []

    with torch.no_grad():
        samples = pi_0.sample(2000)
        plot_sampled_points(samples.cpu(), update_idx=0,
                            subdir=plot_subdir, policy=pi_0)

    for update in range(num_updates):
        # Sample from π₀
        y_samples = pi_0.sample(10)
        reward = single_mode_reward(y_samples).detach()
        log_pai_0_y = pi_0.log_prob(y_samples).detach()

        # New trainable copy πθ
        pi_theta = copy.deepcopy(pi_0)
        optimizer = torch.optim.Adam(params=pi_theta.parameters(), lr=C.LEARNING_RATE)

        # Optimize over 100 epochs (logs per epoch)
        optimize_policy(
            pi_theta, y_samples, log_pai_0_y, reward,
            C.EPOCHS_PER_UPDATE, optimizer,
            C.CLIP_EPSILON, use_ppo, use_negative_only,
            prob_log=prob_log, std_log=std_log, reward_log=reward_log
        )

        # Update base policy
        pi_0 = pi_theta

        # Plot policy samples at selected updates
        if update in plot_updates:
            with torch.no_grad():
                samples = pi_theta.sample(2000)
                plot_sampled_points(samples.cpu(), update_idx=update, subdir=plot_subdir, policy=pi_theta)

    return prob_log, std_log, reward_log
