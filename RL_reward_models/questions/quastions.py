from questions.q5_3_negative_only import question_5_3
from questions.q5_4_full_reward import question_5_4
from q5_5_no_ppo import question_5_5
from q5_6_reward_shaping import question_5_6
from plots.plot_utils import plot_metric_comparison

if __name__ == '__main__':
    # prob_log_5_3, std_log_5_3, reward_log_5_3 = question_5_3()
    #
    # prob_log_5_4, std_log_5_4, reward_log_5_4 = question_5_4()
    #
    # plot_metric_comparison(prob_log_5_3, prob_log_5_4,
    #                        "Central Gaussian Prob",
    #                        "Probabilities of Central Gaussian",
    #                        "q5_compare_probs.png",
    #                        subdir="q5_4")
    #
    # plot_metric_comparison(std_log_5_3, std_log_5_4,
    #                        "Central Gaussian Std",
    #                        "Std of Central Gaussian",
    #                        "q5_compare_std.png",
    #                        subdir="q5_4")
    #
    # plot_metric_comparison(reward_log_5_3, reward_log_5_4,
    #                        "Expected Reward",
    #                        "Expected Reward per Update",
    #                        "q5_compare_rewards.png",
    #                        subdir="q5_4")

    # question_5_5()
    question_5_6()