import torch

# reward_shift going to be zero for each subsection except 5.6
def process_rewards(raw_rewards, use_negative_only, reward_shift=3.0):
    if use_negative_only:
        return (raw_rewards < 0).float() * -1.0
    return raw_rewards + reward_shift


def compute_importance_weights(log_probs_new, log_probs_old):
    # Since log π = log_probs, we compute:
    # w_i = exp(log πθ(y_i) - log π₀(y_i))
    return torch.exp(log_probs_new - log_probs_old)


def apply_ppo_clipping(weights, rewards, epsilon):
    clipped_weights = weights.clone()
    pos_mask = rewards > 0
    neg_mask = rewards < 0
    clipped_weights[pos_mask] = torch.minimum(weights[pos_mask], torch.tensor(1 + epsilon, device=weights.device))
    clipped_weights[neg_mask] = torch.maximum(weights[neg_mask], torch.tensor(1 - epsilon, device=weights.device))
    return clipped_weights


def compute_reinforce_loss(log_probs_new, log_probs_old, raw_rewards, epsilon,
                           use_ppo, use_negative_only, reward_shift=0.0):
    # Step 1: clac rewards
    rewards = process_rewards(raw_rewards, use_negative_only, reward_shift)
    # Step 2:  w_i = πθ(y_i)/π₀(y_i)
    weights = compute_importance_weights(log_probs_new, log_probs_old)
    # Step 3: apply PPO if needed
    if use_ppo:
        weights = apply_ppo_clipping(weights, raw_rewards, epsilon)
    # Step 4: L(θ) = - (1/N) * Σ_i [w_i * r_i]
    loss = -(weights * rewards).mean()
    return loss
