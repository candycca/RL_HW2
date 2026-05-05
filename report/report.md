# 強化學習作業二報告：Q-learning vs SARSA on Cliff Walking

## 一、引言

本實驗在 Cliff Walking 環境中分別實作 **Q-learning（Off-policy）** 與 **SARSA（On-policy）** 兩種 TD 控制演算法，透過相同環境與超參數設定，比較其學習行為、收斂特性與最終策略差異。

---

## 二、環境說明

| 參數 | 值 |
|------|-----|
| 網格大小 | 4 × 12（共 48 個狀態） |
| 起點 | (row=3, col=0)，左下角 |
| 終點 | (row=3, col=11)，右下角 |
| 懸崖 | row=3, col=1～10 |
| 動作空間 | 上 / 下 / 左 / 右（共 4 種） |
| 每步獎勵 | −1 |
| 掉入懸崖 | −100，重置到起點，回合繼續 |
| 到達終點 | −1，回合結束 |

---

## 三、演算法介紹

### 3.1 Q-learning（Off-policy TD Control）

**更新公式：**

$$Q(s,a) \leftarrow Q(s,a) + \alpha \bigl[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\bigr]$$

Q-learning 屬於**離策略（Off-policy）**方法。其更新目標為下一狀態所有可能動作中的最大 Q 值，與實際行為策略（ε-greedy）所選擇的動作無關。這使得 Q-learning 能夠直接估計**最優動作價值函數** $Q^*$，即使代理人在訓練期間仍在探索。

**訓練迴圈（SARS）：**

```
for each episode:
    s ← env.reset()
    while not done:
        a ← ε-greedy(Q, s)
        s', r, done ← env.step(a)
        Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)]
        s ← s'
```

---

### 3.2 SARSA（On-policy TD Control）

**更新公式：**

$$Q(s,a) \leftarrow Q(s,a) + \alpha \bigl[r + \gamma Q(s',a') - Q(s,a)\bigr]$$

SARSA 屬於**同策略（On-policy）**方法。其更新目標使用實際採取的下一動作 $a'$（由 ε-greedy 選出），因此 Q 值估計反映了**當前行為策略**（含探索）的影響，而非理論最優策略。

**訓練迴圈（SARSA）：**

```
for each episode:
    s ← env.reset()
    a ← ε-greedy(Q, s)          ← 提前選好第一個動作
    while not done:
        s', r, done ← env.step(a)
        a' ← ε-greedy(Q, s')
        Q(s,a) ← Q(s,a) + α [r + γ Q(s',a') − Q(s,a)]
        s, a ← s', a'
```

---

## 四、實驗設定

| 參數 | 值 |
|------|-----|
| 訓練回合數 | 500 |
| 學習率 α | 0.1 |
| 折扣因子 γ | 0.9 |
| 探索率 ε | 0.1（固定） |
| Q 表初始值 | 0 |
| 隨機種子 | 42 |

---

## 五、結果分析

### 5.1 累積獎勵曲線

![Reward Curve](../results/reward_curve.png)

**觀察：**

- 兩者在前 100 回合均處於快速探索階段，平均獎勵約 −150。
- **Q-learning** 收斂至平均約 **−43.4**（最後 100 回合），但波動較大（σ ≈ 54.4）。
- **SARSA** 收斂至平均約 **−25.4**（最後 100 回合），且波動較小（σ ≈ 23.7）。

SARSA 的累積獎勵在訓練中後期明顯高於（較少負值） Q-learning，主要原因在於 SARSA 在學習過程中主動避開懸崖，而 Q-learning 在探索期間仍會頻繁掉崖（每次 −100）。

---

### 5.2 策略路徑視覺化

**Q-learning 最終策略：**

![Q-learning Policy](../results/policy_qlearning.png)

```
| ←  ↑  →  →  →  →  ↑  →  →  →  ↓  ↓ |
| →  →  →  →  →  ↓  ↓  →  →  →  ↓  ↓ |
| →  →  →  →  →  →  →  →  →  →  →  ↓ |
| S  X  X  X  X  X  X  X  X  X  X  G |
```

Q-learning 學習到**沿懸崖邊緣（第 2 列）行走**的最短路徑，總獎勵約 −13（理論最優）。

---

**SARSA 最終策略：**

![SARSA Policy](../results/policy_sarsa.png)

```
| →  →  →  →  →  →  →  →  →  →  ↓  ↓ |
| ↑  →  →  →  →  →  →  →  →  →  →  ↓ |
| ↑  ↑  ←  ↑  →  ↑  →  →  ↑  ↑  →  ↓ |
| S  X  X  X  X  X  X  X  X  X  X  G |
```

SARSA 學習到**繞上方（第 0～1 列）行走**的保守路徑，總獎勵約 −17，但避開了訓練期間因 ε-greedy 探索意外掉崖的風險。

---

### 5.3 掉崖頻率

![Cliff Frequency](../results/cliff_frequency.png)

| 指標（最後 100 回合） | Q-learning | SARSA |
|----------------------|-----------|-------|
| 平均總獎勵 | −43.4 | **−25.4** |
| 獎勵標準差 | 54.4 | **23.7** |

Q-learning 掉崖次數顯著多於 SARSA，即使訓練後期仍有明顯波動，這是因為 ε-greedy 探索有 10% 機率隨機選擇動作，而 Q-learning 的最優路徑沿懸崖邊緣行走，一旦探索就會掉崖（−100）。

---

## 六、理論討論：Off-policy vs On-policy

| 面向 | Q-learning（Off-policy） | SARSA（On-policy） |
|------|--------------------------|-------------------|
| 更新目標 | `max Q(s', a')` 最大值 | `Q(s', a')` 實際 a' |
| 學習目標 | 最優策略 Q* | 當前行為策略下的 Q |
| 最終策略（貪婪） | 沿懸崖邊緣（最短路，≈ −13） | 繞遠路（更安全，≈ −17） |
| 訓練期均值 | 較低（頻繁掉崖 −100） | 較高（主動避開懸崖） |
| 穩定性（σ） | 高（54.4） | 低（23.7） |

**為什麼 SARSA 在訓練時表現更好，Q-learning 貪婪策略卻更優？**

- Q-learning 學習的是「如果純粹貪婪地走，最優路徑是什麼」，這條路緊貼懸崖；但實際訓練時 ε-greedy 會隨機探索，一旦偏移就掉崖。
- SARSA 學習的是「在 ε-greedy 策略下，哪條路最安全」，因此它學會走遠離懸崖的路——即使那條路不是理論最短路。

這個現象完美體現了 **On-policy vs Off-policy** 的核心差異：SARSA 估計的是**行為策略的價值**，而 Q-learning 估計的是**最優策略的價值**。

---

## 七、結論

| 問題 | 答案 |
|------|------|
| 哪種方法**收斂較快**？ | Q-learning 的 Q* 估計理論上更直接，但在 Cliff Walking 中因掉崖而在前期收斂較慢；整體兩者收斂速度相近，約在 200～300 回合後趨於穩定。 |
| 哪種方法**較穩定**？ | **SARSA** 穩定性更高（σ ≈ 23.7 vs 54.4），因為它的策略遠離懸崖，受隨機探索影響較小。 |
| 何時選擇 **Q-learning**？ | 當目標是求得**理論最優策略**、且測試時會關閉探索（ε=0）時，Q-learning 更適合。 |
| 何時選擇 **SARSA**？ | 當訓練與部署使用**相同的行為策略**（包含探索），或環境中「試錯成本極高」時，SARSA 更安全實用。 |
