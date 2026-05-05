"""
Plotting utilities for RL experiment results.
  - get_greedy_path():     從 Q 表萃取貪婪最佳路徑
  - plot_reward_curves():  累積獎勵曲線（含移動平均）
  - plot_policy():         策略箭頭視覺化熱圖（含最佳路徑疊加）
  - plot_cliff_frequency():掉崖次數曲線（可選）
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # 無視窗後端（適合腳本輸出圖片）
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def _ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def moving_average(data: np.ndarray, window: int) -> np.ndarray:
    """計算移動平均（valid mode，回傳長度 = len(data)-window+1）。"""
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="valid")


# ------------------------------------------------------------------ #
#  累積獎勵曲線
# ------------------------------------------------------------------ #
def plot_reward_curves(
    ql_rewards: list,
    sarsa_rewards: list,
    window: int = 50,
    save: bool = True,
    filename: str = "reward_curve.png",
):
    """
    繪製 Q-learning 與 SARSA 的每回合總獎勵曲線。

    Args:
        ql_rewards:    Q-learning 每回合總獎勵列表
        sarsa_rewards: SARSA 每回合總獎勵列表
        window:        移動平均視窗大小
        save:          是否儲存圖片
        filename:      輸出檔名（存於 results/）
    """
    _ensure_results_dir()

    ql_arr    = np.array(ql_rewards)
    sarsa_arr = np.array(sarsa_rewards)
    episodes  = np.arange(1, len(ql_arr) + 1)

    ql_ma    = moving_average(ql_arr,    window)
    sarsa_ma = moving_average(sarsa_arr, window)
    ma_x     = np.arange(window, len(ql_arr) + 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    # 原始曲線（半透明）
    ax.plot(episodes, ql_arr,    color="#e94560", alpha=0.25, linewidth=0.8, label="_nolegend_")
    ax.plot(episodes, sarsa_arr, color="#0f9b8e", alpha=0.25, linewidth=0.8, label="_nolegend_")

    # 移動平均曲線
    ax.plot(ma_x, ql_ma,    color="#e94560", linewidth=2.2,
            label=f"Q-learning  (MA-{window})")
    ax.plot(ma_x, sarsa_ma, color="#0f9b8e", linewidth=2.2,
            label=f"SARSA  (MA-{window})")

    ax.set_xlabel("Episode", color="#cccccc", fontsize=12)
    ax.set_ylabel("Total Reward per Episode", color="#cccccc", fontsize=12)
    ax.set_title("Q-learning vs SARSA — Reward Curves", color="#ffffff", fontsize=14, fontweight="bold")
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444466")

    legend = ax.legend(fontsize=11, facecolor="#222244", edgecolor="#555577", labelcolor="#eeeeee")
    ax.grid(color="#2a2a4a", linewidth=0.5, linestyle="--")

    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, filename)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[utils] Saved reward curve → {path}")
    plt.close()


# ------------------------------------------------------------------ #
#  貪婪路徑萃取
# ------------------------------------------------------------------ #
def get_greedy_path(
    Q: np.ndarray,
    rows: int = 4,
    cols: int = 12,
    cliff_cells: set = None,
    start_pos: tuple = (3, 0),
    goal_pos: tuple  = (3, 11),
    max_steps: int = 200,
) -> list:
    """
    從起點依貪婪策略（argmax Q）走到終點，回傳經過的 (row, col) 列表。
    若遇到懸崖或超過 max_steps 步仍未到達，提前終止並回傳已走過的路徑。

    Returns:
        path: list of (row, col) tuples，包含起點但不一定包含終點（若未到達）
    """
    if cliff_cells is None:
        cliff_cells = {(3, c) for c in range(1, 11)}

    ACTION_DELTA = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}  # 上下左右

    pos  = start_pos
    path = [pos]

    for _ in range(max_steps):
        if pos == goal_pos:
            break
        r, c   = pos
        state  = r * cols + c
        best_a = int(np.argmax(Q[state]))
        dr, dc = ACTION_DELTA[best_a]
        next_r = max(0, min(rows - 1, r + dr))
        next_c = max(0, min(cols - 1, c + dc))
        next_pos = (next_r, next_c)

        # 掉懸崖 → 終止（不把懸崖加入路徑）
        if next_pos in cliff_cells:
            break
        # 原地踏步（策略循環）→ 終止
        if next_pos == pos:
            break

        pos = next_pos
        path.append(pos)

    return path


# ------------------------------------------------------------------ #
#  策略箭頭視覺化
# ------------------------------------------------------------------ #
def plot_policy(
    Q: np.ndarray,
    rows: int = 4,
    cols: int = 12,
    cliff_cells: set = None,
    start_pos: tuple = (3, 0),
    goal_pos: tuple  = (3, 11),
    path: list = None,
    title: str = "Learned Policy",
    save: bool = True,
    filename: str = "policy.png",
):
    """
    繪製策略箭頭圖：每格顯示貪婪最優動作箭頭，懸崖 / 起點 / 終點以顏色標示。

    Args:
        path: 由 get_greedy_path() 回傳的 (row, col) 列表。
              若提供，會以金色高亮格子 + 連線繪製最佳路徑。
    """
    _ensure_results_dir()

    ACTION_ARROWS = {0: (0, 0.4), 1: (0, -0.4), 2: (-0.4, 0), 3: (0.4, 0)}
    # ↑ matplotlib arrow: (dx, dy) in data coordinates (y-axis inverted below)

    if cliff_cells is None:
        cliff_cells = {(3, c) for c in range(1, 11)}

    # 背景色矩陣
    bg = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            pos = (r, c)
            if pos in cliff_cells:
                bg[r, c] = 1   # 懸崖 → 紅
            elif pos == start_pos:
                bg[r, c] = 2   # 起點 → 綠
            elif pos == goal_pos:
                bg[r, c] = 3   # 終點 → 藍

    cmap = ListedColormap(["#1e2a3a", "#c0392b", "#27ae60", "#2980b9"])

    fig, ax = plt.subplots(figsize=(13, 5))
    fig.patch.set_facecolor("#0f0f1a")
    ax.imshow(bg, cmap=cmap, vmin=0, vmax=3, origin="upper", alpha=0.85)

    # 格線
    for x in np.arange(-0.5, cols, 1):
        ax.axvline(x, color="#555577", linewidth=0.6)
    for y in np.arange(-0.5, rows, 1):
        ax.axhline(y, color="#555577", linewidth=0.6)

    # 箭頭
    for r in range(rows):
        for c in range(cols):
            pos = (r, c)
            if pos in cliff_cells:
                ax.text(c, r, "✕", ha="center", va="center",
                        color="#ff8888", fontsize=14, fontweight="bold")
                continue
            if pos == goal_pos:
                ax.text(c, r, "G", ha="center", va="center",
                        color="#ffffff", fontsize=13, fontweight="bold")
                continue
            if pos == start_pos:
                ax.text(c, r, "S", ha="center", va="center",
                        color="#ffffff", fontsize=13, fontweight="bold")
                continue

            state  = r * cols + c
            best_a = int(np.argmax(Q[state]))
            dx, dy = ACTION_ARROWS[best_a]
            # imshow 的 y 軸從上往下，上方為 row 0，所以 dy 要反號
            ax.annotate(
                "",
                xy=(c + dx, r - dy),
                xytext=(c, r),
                arrowprops=dict(
                    arrowstyle="->",
                    color="#e0e0ff",
                    lw=1.5,
                ),
            )

    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticklabels(range(cols), color="#aaaaaa", fontsize=8)
    ax.set_yticklabels(range(rows), color="#aaaaaa", fontsize=8)
    ax.set_title(title, color="#ffffff", fontsize=14, fontweight="bold", pad=12)

    # ── 最佳路徑疊加 ────────────────────────────────────────────── #
    if path:
        path_set = set(path)
        # 1. 高亮格子背景（金色半透明方塊）
        for (pr, pc) in path:
            if (pr, pc) in cliff_cells:
                continue
            rect = plt.Rectangle(
                (pc - 0.48, pr - 0.48), 0.96, 0.96,
                linewidth=0,
                facecolor="#f39c12",
                alpha=0.30,
                zorder=2,
            )
            ax.add_patch(rect)

        # 2. 路徑連線（粗橘色實線）
        path_cols = [pc for (_, pc) in path]
        path_rows = [pr for (pr, _) in path]
        ax.plot(
            path_cols, path_rows,
            color="#f39c12",
            linewidth=3.0,
            alpha=0.85,
            zorder=3,
            solid_capstyle="round",
            solid_joinstyle="round",
        )

        # 3. 每個路徑節點畫小圓點
        ax.scatter(
            path_cols, path_rows,
            color="#ffe082",
            s=40,
            zorder=4,
            linewidths=0,
        )

    patches = [
        mpatches.Patch(color="#c0392b", label="Cliff"),
        mpatches.Patch(color="#27ae60", label="Start"),
        mpatches.Patch(color="#2980b9", label="Goal"),
    ]
    if path:
        patches.append(
            mpatches.Patch(color="#f39c12", alpha=0.8, label="Greedy Path")
        )
    ax.legend(handles=patches, loc="upper right",
              facecolor="#1a1a2e", edgecolor="#555577", labelcolor="#dddddd",
              fontsize=10)

    plt.tight_layout()
    if save:
        out_path = os.path.join(RESULTS_DIR, filename)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"[utils] Saved policy map  → {out_path}")
    plt.close()


# ------------------------------------------------------------------ #
#  掉崖頻率曲線（可選）
# ------------------------------------------------------------------ #
def plot_cliff_frequency(
    ql_cliffs: list,
    sarsa_cliffs: list,
    window: int = 50,
    save: bool = True,
    filename: str = "cliff_frequency.png",
):
    """繪製每回合掉入懸崖次數的移動平均曲線。"""
    _ensure_results_dir()

    ql_arr    = np.array(ql_cliffs,    dtype=float)
    sarsa_arr = np.array(sarsa_cliffs, dtype=float)

    ql_ma    = moving_average(ql_arr,    window)
    sarsa_ma = moving_average(sarsa_arr, window)
    ma_x     = np.arange(window, len(ql_arr) + 1)

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    ax.plot(ma_x, ql_ma,    color="#e94560", linewidth=2, label=f"Q-learning  (MA-{window})")
    ax.plot(ma_x, sarsa_ma, color="#0f9b8e", linewidth=2, label=f"SARSA  (MA-{window})")

    ax.set_xlabel("Episode", color="#cccccc", fontsize=12)
    ax.set_ylabel("Cliff Falls per Episode", color="#cccccc", fontsize=12)
    ax.set_title("Cliff Falls — Q-learning vs SARSA", color="#ffffff", fontsize=14, fontweight="bold")
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444466")
    ax.legend(fontsize=11, facecolor="#222244", edgecolor="#555577", labelcolor="#eeeeee")
    ax.grid(color="#2a2a4a", linewidth=0.5, linestyle="--")

    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, filename)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[utils] Saved cliff freq  → {path}")
    plt.close()


# ------------------------------------------------------------------ #
#  穩定性統計摘要
# ------------------------------------------------------------------ #
def print_stability_summary(
    ql_rewards: list,
    sarsa_rewards: list,
    last_n: int = 100,
):
    """印出最後 last_n 回合的均值與標準差。"""
    ql_tail    = np.array(ql_rewards[-last_n:])
    sarsa_tail = np.array(sarsa_rewards[-last_n:])

    print(f"\n{'─'*45}")
    print(f"  Stability Summary (last {last_n} episodes)")
    print(f"{'─'*45}")
    print(f"  {'':20s} {'Mean':>10s}  {'Std':>10s}")
    print(f"  {'Q-learning':20s} {ql_tail.mean():>10.2f}  {ql_tail.std():>10.2f}")
    print(f"  {'SARSA':20s} {sarsa_tail.mean():>10.2f}  {sarsa_tail.std():>10.2f}")
    print(f"{'─'*45}\n")
