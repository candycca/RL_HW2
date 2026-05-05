"""
RL Agents: Q-learning (Off-policy) & SARSA (On-policy)
"""

import numpy as np


class BaseAgent:
    """共用基礎類別：Q 表初始化與 ε-greedy 動作選擇。"""

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.9,
        epsilon: float = 0.1,
        seed: int = None,
    ):
        self.n_states  = n_states
        self.n_actions = n_actions
        self.alpha     = alpha    # 學習率
        self.gamma     = gamma    # 折扣因子
        self.epsilon   = epsilon  # 探索率

        self.Q = np.zeros((n_states, n_actions))
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    #  ε-greedy 動作選擇
    # ------------------------------------------------------------------ #
    def choose_action(self, state: int) -> int:
        """
        ε-greedy 策略：
          - 以 ε 機率隨機探索
          - 以 1-ε 機率選取 Q 值最大的動作（ties broken randomly）
        """
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        else:
            # argmax with random tie-breaking
            q_vals = self.Q[state]
            max_q  = np.max(q_vals)
            best_actions = np.where(q_vals == max_q)[0]
            return int(self.rng.choice(best_actions))

    def update(self, *args, **kwargs):
        raise NotImplementedError


# ======================================================================= #
#  Q-learning（Off-policy TD Control）
# ======================================================================= #
class QLearningAgent(BaseAgent):
    """
    Q-learning 更新公式：
      Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') - Q(s,a)]

    Off-policy：目標值使用 max Q(s',·)，與行為策略（ε-greedy）無關。
    """

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> float:
        """
        Returns:
            td_error (float): 本步 TD 誤差，供外部記錄使用。
        """
        best_next = 0.0 if done else float(np.max(self.Q[next_state]))
        td_target = reward + self.gamma * best_next
        td_error  = td_target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error
        return td_error


# ======================================================================= #
#  SARSA（On-policy TD Control）
# ======================================================================= #
class SARSAAgent(BaseAgent):
    """
    SARSA 更新公式：
      Q(s,a) ← Q(s,a) + α [r + γ Q(s',a') - Q(s,a)]

    On-policy：目標值使用實際執行的下一動作 a'（ε-greedy 選出）。
    """

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        next_action: int,
        done: bool,
    ) -> float:
        """
        Returns:
            td_error (float): 本步 TD 誤差。
        """
        next_q    = 0.0 if done else float(self.Q[next_state, next_action])
        td_target = reward + self.gamma * next_q
        td_error  = td_target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error
        return td_error
