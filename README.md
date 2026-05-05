# 強化學習作業二：Q-learning vs SARSA on Cliff Walking

## 快速開始

### 環境需求

```bash
pip install numpy matplotlib
```

### 執行訓練

```bash
# 預設參數（500 回合）
python src/train.py

# 自訂參數（1000 回合）
python src/train.py --episodes 1000 --alpha 0.1 --gamma 0.9 --epsilon 0.1 --seed 42
```

### 輸出

訓練完成後，`results/` 目錄下會產生以下圖表：

| 檔案 | 說明 |
|------|------|
| `reward_curve.png`    | Q-learning vs SARSA 累積獎勵曲線（含移動平均） |
| `policy_qlearning.png`| Q-learning 最終策略箭頭圖 |
| `policy_sarsa.png`    | SARSA 最終策略箭頭圖 |
| `cliff_frequency.png` | 每回合掉入懸崖次數曲線 |

---

## 專案結構

```
RL_HW2/
├── spec/
│   └── implementation_plan.md   # 實作規劃
├── src/
│   ├── env.py                   # Cliff Walking 環境
│   ├── agents.py                # Q-learning & SARSA 代理
│   ├── train.py                 # 訓練主程式（入口）
│   └── utils.py                 # 繪圖與統計工具
├── results/                     # 自動產生的圖表
├── report/
│   └── report.md                # 結果分析報告
├── task.md                      # 作業需求
└── README.md
```

---

## 演算法說明

### Q-learning（Off-policy）

$$Q(s,a) \leftarrow Q(s,a) + \alpha \bigl[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\bigr]$$

- 更新目標為下一狀態的**最大 Q 值**，與實際採取的動作無關
- 傾向學習最優策略，但訓練期間可能頻繁掉崖

### SARSA（On-policy）

$$Q(s,a) \leftarrow Q(s,a) + \alpha \bigl[r + \gamma Q(s',a') - Q(s,a)\bigr]$$

- 更新目標為實際採取的下一動作 $a'$
- 受 ε-greedy 探索影響，傾向學習保守、遠離懸崖的路線

---

## 超參數

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `--episodes` | 500 | 訓練回合數 |
| `--alpha`    | 0.1 | 學習率 α |
| `--gamma`    | 0.9 | 折扣因子 γ |
| `--epsilon`  | 0.1 | ε-greedy 探索率 |
| `--window`   | 50  | 移動平均視窗 |
| `--seed`     | 42  | 隨機種子 |
