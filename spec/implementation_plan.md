# 強化學習作業二：Q-learning vs SARSA 實作規劃

## 一、專案目標

在 Cliff Walking 環境中，分別實作 **Q-learning（Off-policy）** 與 **SARSA（On-policy）** 兩種 TD 控制演算法，比較其學習行為、收斂特性與最終策略，並撰寫完整的分析報告。

---

## 二、目錄結構規劃

```
RL_HW2/
├── spec/
│   └── implementation_plan.md   # 本規劃文件
├── src/
│   ├── env.py                   # Cliff Walking 環境
│   ├── agents.py                # Q-learning & SARSA 代理
│   ├── train.py                 # 訓練主程式
│   └── utils.py                 # 工具函式（繪圖、記錄）
├── results/
│   ├── reward_curve.png         # 累積獎勵曲線
│   ├── policy_qlearning.png     # Q-learning 學習路徑視覺化
│   └── policy_sarsa.png         # SARSA 學習路徑視覺化
├── report/
│   └── report.md                # 結果分析與理論討論報告
├── task.md
└── README.md
```

---

## 三、環境實作（`src/env.py`）

### 3.1 Cliff Walking 環境規格

| 參數 | 值 |
|------|----|
| 網格大小 | 4 × 12（共 48 個狀態） |
| 起點 | (3, 0)（左下角） |
| 終點 | (3, 11)（右下角） |
| 懸崖區域 | (3, 1) ~ (3, 10) |
| 動作空間 | 上(0)、下(1)、左(2)、右(3) |

### 3.2 獎勵機制

```
每移動一步    → reward = -1
掉入懸崖      → reward = -100，agent 重置到起點，回合繼續
到達終點      → reward = -1，回合結束（done = True）
```

### 3.3 介面設計

```python
class CliffWalkingEnv:
    def reset() -> state: int        # 重置環境，回傳初始狀態編號
    def step(action) -> (next_state, reward, done)
    def render(Q=None)               # 視覺化格子世界與最佳策略箭頭
    def state_to_pos(state)          # 狀態編號 → (row, col)
    def pos_to_state(row, col)       # (row, col) → 狀態編號
```

---

## 四、演算法實作（`src/agents.py`）

### 4.1 共用基礎類別

```python
class BaseAgent:
    def __init__(self, n_states, n_actions, alpha, gamma, epsilon):
        self.Q = np.zeros((n_states, n_actions))  # 初始化 Q 表
    
    def choose_action(state) -> action   # ε-greedy 策略
    def update(...)                       # 各演算法自行實作
```

### 4.2 Q-learning（Off-policy TD Control）

**更新公式：**
$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$

**行為邏輯：**
- 選擇動作：ε-greedy（帶有隨機探索）
- 更新目標：下一狀態的**貪婪最大值**（無論實際採取哪個動作）
- 本質上學習的是**最優策略**，獨立於行為策略

```python
class QLearningAgent(BaseAgent):
    def update(self, state, action, reward, next_state, done):
        best_next = np.max(self.Q[next_state]) if not done else 0
        td_target = reward + self.gamma * best_next
        self.Q[state, action] += self.alpha * (td_target - self.Q[state, action])
```

### 4.3 SARSA（On-policy TD Control）

**更新公式：**
$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma Q(s', a') - Q(s, a) \right]$$

**行為邏輯：**
- 選擇動作：ε-greedy
- 更新目標：下一狀態的**實際下一動作** a'（用 ε-greedy 選出）
- 學習的是在**當前行為策略**下的 Q 值

```python
class SARSAAgent(BaseAgent):
    def update(self, state, action, reward, next_state, next_action, done):
        next_q = self.Q[next_state, next_action] if not done else 0
        td_target = reward + self.gamma * next_q
        self.Q[state, action] += self.alpha * (td_target - self.Q[state, action])
```

---

## 五、訓練流程（`src/train.py`）

### 5.1 超參數設定

| 參數 | 值 |
|------|----|
| ε（探索率） | 0.1 |
| α（學習率） | 0.1 |
| γ（折扣因子） | 0.9 |
| 訓練回合數 | 500（可設為 1000 以觀察更完整收斂） |

### 5.2 Q-learning 訓練迴圈

```
for episode in range(n_episodes):
    s = env.reset()
    total_reward = 0
    while not done:
        a = agent.choose_action(s)
        s', r, done = env.step(a)
        agent.update(s, a, r, s', done)
        s = s'
        total_reward += r
    record reward
```

### 5.3 SARSA 訓練迴圈

```
for episode in range(n_episodes):
    s = env.reset()
    a = agent.choose_action(s)   # ← 提前選好第一個動作
    total_reward = 0
    while not done:
        s', r, done = env.step(a)
        a' = agent.choose_action(s')
        agent.update(s, a, r, s', a', done)
        s, a = s', a'
        total_reward += r
    record reward
```

---

## 六、結果分析規劃（`src/utils.py` + `results/`）

### 6.1 累積獎勵曲線

- X 軸：回合數（Episodes）
- Y 軸：每回合總獎勵（Total Reward）
- 使用**移動平均（window=10 or 50）**平滑曲線
- 兩條曲線（Q-learning / SARSA）繪於同一圖中比較

### 6.2 策略路徑視覺化

- 以**箭頭熱圖**標示每個格子的貪婪最優動作
- 高亮顯示懸崖（紅色）、起點（綠色）、終點（藍色）
- 分別輸出 Q-learning 與 SARSA 的策略圖

### 6.3 穩定性指標

- 計算最後 100 回合的獎勵**標準差**
- 記錄「掉入懸崖次數 / 回合」隨訓練進展的變化

---

## 七、理論比較與預期結果

| 面向 | Q-learning | SARSA |
|------|-----------|-------|
| 更新策略 | Off-policy（max Q） | On-policy（實際 a'） |
| 預期路徑 | 沿懸崖邊緣（最優但風險高） | 遠離懸崖（保守但安全） |
| 收斂速度 | 較快（直接學最優） | 較慢（受探索干擾） |
| 訓練穩定性 | 較低（時常掉崖） | 較高（主動迴避懸崖） |
| 最終策略品質（無探索時） | 理論最優 | 次優但實用 |

---

## 八、報告大綱（`report/report.md`）

1. **引言**：問題描述與實驗目標
2. **環境說明**：Cliff Walking 設定
3. **演算法介紹**：Q-learning 與 SARSA 理論推導
4. **實驗設定**：超參數表格
5. **結果分析**
   - 累積獎勵曲線（附圖）
   - 策略路徑視覺化（附圖）
   - 穩定性數據
6. **討論**：Off-policy vs On-policy 行為差異原因
7. **結論**：選擇建議

---

## 九、開發優先順序

- [ ] `src/env.py`：實作 CliffWalkingEnv
- [ ] `src/agents.py`：實作 QLearningAgent & SARSAAgent
- [ ] `src/train.py`：執行訓練並記錄數據
- [ ] `src/utils.py`：繪製獎勵曲線與策略圖
- [ ] `results/`：輸出所有圖表
- [ ] `report/report.md`：撰寫完整分析報告
- [ ] `README.md`：說明執行方式
