"""
Cliff Walking Environment
4x12 grid, start=(3,0), goal=(3,11), cliff=(3,1~10)
Actions: 0=Up, 1=Down, 2=Left, 3=Right
"""

import numpy as np


class CliffWalkingEnv:
    """
    Cliff Walking 環境
    - 網格大小：4 rows × 12 cols
    - 起點：(3, 0)；終點：(3, 11)
    - 懸崖：(3, 1) ~ (3, 10)
    - 動作：0=上, 1=下, 2=左, 3=右
    """

    ROWS = 4
    COLS = 12
    ACTION_UP    = 0
    ACTION_DOWN  = 1
    ACTION_LEFT  = 2
    ACTION_RIGHT = 3
    N_ACTIONS = 4

    ACTION_SYMBOLS = {0: '↑', 1: '↓', 2: '←', 3: '→'}

    def __init__(self):
        self.n_states  = self.ROWS * self.COLS
        self.n_actions = self.N_ACTIONS

        self.start_pos = (3, 0)
        self.goal_pos  = (3, 11)
        # 懸崖：第 3 列第 1~10 欄
        self.cliff_cells = {(3, c) for c in range(1, 11)}

        self.agent_pos = self.start_pos

    # ------------------------------------------------------------------ #
    #  座標轉換
    # ------------------------------------------------------------------ #
    def pos_to_state(self, row: int, col: int) -> int:
        return row * self.COLS + col

    def state_to_pos(self, state: int):
        return divmod(state, self.COLS)  # (row, col)

    # ------------------------------------------------------------------ #
    #  環境介面
    # ------------------------------------------------------------------ #
    def reset(self) -> int:
        """重置環境，回傳初始狀態編號。"""
        self.agent_pos = self.start_pos
        return self.pos_to_state(*self.agent_pos)

    def step(self, action: int):
        """
        執行動作。
        Returns:
            next_state (int), reward (int), done (bool)
        """
        row, col = self.agent_pos

        # 計算下一格座標（不超出邊界）
        if action == self.ACTION_UP:
            next_row, next_col = max(row - 1, 0), col
        elif action == self.ACTION_DOWN:
            next_row, next_col = min(row + 1, self.ROWS - 1), col
        elif action == self.ACTION_LEFT:
            next_row, next_col = row, max(col - 1, 0)
        elif action == self.ACTION_RIGHT:
            next_row, next_col = row, min(col + 1, self.COLS - 1)
        else:
            raise ValueError(f"Invalid action: {action}")

        self.agent_pos = (next_row, next_col)

        # 判斷獎勵與終止條件
        if self.agent_pos in self.cliff_cells:
            # 掉入懸崖：重大懲罰，重置到起點，回合繼續
            reward = -100
            self.agent_pos = self.start_pos
            done = False
        elif self.agent_pos == self.goal_pos:
            # 到達終點
            reward = -1
            done = True
        else:
            # 普通移動
            reward = -1
            done = False

        next_state = self.pos_to_state(*self.agent_pos)
        return next_state, reward, done

    # ------------------------------------------------------------------ #
    #  視覺化
    # ------------------------------------------------------------------ #
    def render(self, Q: np.ndarray = None, title: str = "Cliff Walking"):
        """
        文字視覺化網格。
        若提供 Q 表，顯示每格的貪婪最優動作箭頭。
        """
        print(f"\n{'='*36}")
        print(f"  {title}")
        print(f"{'='*36}")

        for r in range(self.ROWS):
            row_str = ""
            for c in range(self.COLS):
                pos = (r, c)
                state = self.pos_to_state(r, c)

                if pos == self.agent_pos:
                    cell = " A "
                elif pos == self.goal_pos:
                    cell = " G "
                elif pos == self.start_pos:
                    cell = " S "
                elif pos in self.cliff_cells:
                    cell = " X "
                elif Q is not None:
                    best_action = np.argmax(Q[state])
                    cell = f" {self.ACTION_SYMBOLS[best_action]} "
                else:
                    cell = " . "

                row_str += cell
            print(f"|{row_str}|")

        print(f"{'='*36}")
        print("  S=Start  G=Goal  X=Cliff  A=Agent")
        print()
