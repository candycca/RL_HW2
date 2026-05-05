"""
Training script for Q-learning vs SARSA on Cliff Walking.

Usage:
    python src/train.py
    python src/train.py --episodes 1000 --alpha 0.1 --gamma 0.9 --epsilon 0.1 --seed 42
"""

import sys
import os
import argparse
import numpy as np

# 讓 Python 能找到同目錄下的模組
sys.path.insert(0, os.path.dirname(__file__))

from env    import CliffWalkingEnv
from agents import QLearningAgent, SARSAAgent
from utils  import (
    get_greedy_path,
    plot_reward_curves,
    plot_policy,
    plot_cliff_frequency,
    print_stability_summary,
)


# ======================================================================= #
#  訓練函式
# ======================================================================= #

def train_qlearning(env: CliffWalkingEnv, agent: QLearningAgent, n_episodes: int):
    """
    Q-learning 訓練迴圈。
    Returns:
        rewards (list[float]):  每回合總獎勵
        cliff_counts (list[int]): 每回合掉崖次數
    """
    rewards      = []
    cliff_counts = []

    for ep in range(n_episodes):
        state        = env.reset()
        total_reward = 0
        n_cliffs     = 0
        done         = False

        while not done:
            action                     = agent.choose_action(state)
            next_state, reward, done   = env.step(action)
            agent.update(state, action, reward, next_state, done)

            if reward == -100:
                n_cliffs += 1
            total_reward += reward
            state         = next_state

        rewards.append(total_reward)
        cliff_counts.append(n_cliffs)

        if (ep + 1) % 100 == 0:
            avg = np.mean(rewards[-100:])
            print(f"  [Q-learning] Episode {ep+1:4d} | Avg Reward (last 100): {avg:7.1f}")

    return rewards, cliff_counts


def train_sarsa(env: CliffWalkingEnv, agent: SARSAAgent, n_episodes: int):
    """
    SARSA 訓練迴圈（On-policy：提前選好下一動作再更新）。
    Returns:
        rewards (list[float]):  每回合總獎勵
        cliff_counts (list[int]): 每回合掉崖次數
    """
    rewards      = []
    cliff_counts = []

    for ep in range(n_episodes):
        state        = env.reset()
        action       = agent.choose_action(state)   # ← 提前選第一個動作
        total_reward = 0
        n_cliffs     = 0
        done         = False

        while not done:
            next_state, reward, done   = env.step(action)
            next_action                = agent.choose_action(next_state)
            agent.update(state, action, reward, next_state, next_action, done)

            if reward == -100:
                n_cliffs += 1
            total_reward += reward
            state         = next_state
            action        = next_action

        rewards.append(total_reward)
        cliff_counts.append(n_cliffs)

        if (ep + 1) % 100 == 0:
            avg = np.mean(rewards[-100:])
            print(f"  [SARSA     ] Episode {ep+1:4d} | Avg Reward (last 100): {avg:7.1f}")

    return rewards, cliff_counts


# ======================================================================= #
#  主程式
# ======================================================================= #

def parse_args():
    parser = argparse.ArgumentParser(description="Q-learning vs SARSA on Cliff Walking")
    parser.add_argument("--episodes", type=int,   default=500,  help="訓練回合數")
    parser.add_argument("--alpha",    type=float, default=0.1,  help="學習率")
    parser.add_argument("--gamma",    type=float, default=0.9,  help="折扣因子")
    parser.add_argument("--epsilon",  type=float, default=0.1,  help="探索率 ε")
    parser.add_argument("--window",   type=int,   default=50,   help="移動平均視窗")
    parser.add_argument("--seed",     type=int,   default=42,   help="隨機種子")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 50)
    print("  Cliff Walking: Q-learning vs SARSA")
    print("=" * 50)
    print(f"  Episodes : {args.episodes}")
    print(f"  α (alpha): {args.alpha}")
    print(f"  γ (gamma): {args.gamma}")
    print(f"  ε (eps)  : {args.epsilon}")
    print(f"  Seed     : {args.seed}")
    print("=" * 50)

    env = CliffWalkingEnv()

    # ── Q-learning ──────────────────────────────────────────────────── #
    print("\n[Phase 1] Training Q-learning...")
    ql_agent = QLearningAgent(
        n_states  = env.n_states,
        n_actions = env.n_actions,
        alpha     = args.alpha,
        gamma     = args.gamma,
        epsilon   = args.epsilon,
        seed      = args.seed,
    )
    ql_rewards, ql_cliffs = train_qlearning(env, ql_agent, args.episodes)

    # ── SARSA ────────────────────────────────────────────────────────── #
    print("\n[Phase 2] Training SARSA...")
    sarsa_agent = SARSAAgent(
        n_states  = env.n_states,
        n_actions = env.n_actions,
        alpha     = args.alpha,
        gamma     = args.gamma,
        epsilon   = args.epsilon,
        seed      = args.seed,
    )
    sarsa_rewards, sarsa_cliffs = train_sarsa(env, sarsa_agent, args.episodes)

    # ── 統計摘要 ────────────────────────────────────────────────────── #
    print_stability_summary(ql_rewards, sarsa_rewards, last_n=100)

    # ── 繪圖輸出 ────────────────────────────────────────────────────── #
    print("[Phase 3] Generating plots...")

    # 萃取訓練後的貪婪最佳路徑
    ql_path    = get_greedy_path(
        ql_agent.Q,
        rows=env.ROWS, cols=env.COLS,
        cliff_cells=env.cliff_cells,
        start_pos=env.start_pos,
        goal_pos=env.goal_pos,
    )
    sarsa_path = get_greedy_path(
        sarsa_agent.Q,
        rows=env.ROWS, cols=env.COLS,
        cliff_cells=env.cliff_cells,
        start_pos=env.start_pos,
        goal_pos=env.goal_pos,
    )
    print(f"  Q-learning greedy path length : {len(ql_path)} steps")
    print(f"  SARSA      greedy path length : {len(sarsa_path)} steps")

    plot_reward_curves(
        ql_rewards, sarsa_rewards,
        window=args.window,
        filename="reward_curve.png",
    )

    plot_policy(
        ql_agent.Q,
        rows=env.ROWS, cols=env.COLS,
        cliff_cells=env.cliff_cells,
        start_pos=env.start_pos,
        goal_pos=env.goal_pos,
        path=ql_path,
        title=f"Q-learning Learned Policy (ε={args.epsilon}, α={args.alpha}, γ={args.gamma})",
        filename="policy_qlearning.png",
    )

    plot_policy(
        sarsa_agent.Q,
        rows=env.ROWS, cols=env.COLS,
        cliff_cells=env.cliff_cells,
        start_pos=env.start_pos,
        goal_pos=env.goal_pos,
        path=sarsa_path,
        title=f"SARSA Learned Policy (ε={args.epsilon}, α={args.alpha}, γ={args.gamma})",
        filename="policy_sarsa.png",
    )

    plot_cliff_frequency(
        ql_cliffs, sarsa_cliffs,
        window=args.window,
        filename="cliff_frequency.png",
    )

    # ── 文字視覺化最終策略 ──────────────────────────────────────────── #
    print("\n[Q-learning Final Policy]")
    env.render(Q=ql_agent.Q, title="Q-learning Final Policy")

    print("[SARSA Final Policy]")
    env.render(Q=sarsa_agent.Q, title="SARSA Final Policy")

    print("\n✓ All done! Results saved to results/")


if __name__ == "__main__":
    main()
