# IPL Score Prediction — ML Model Documentation

## Table of Contents

1. [Overview](#1-overview)
2. [Dataset](#2-dataset)
3. [Feature Engineering](#3-feature-engineering)
4. [Algorithm](#4-algorithm)
5. [Training Pipeline](#5-training-pipeline)
6. [Auto-Retraining](#6-auto-retraining)
7. [Persistence](#7-persistence)
8. [Score Floor Constraint](#8-score-floor-constraint)
9. [1st Innings Prediction](#9-1st-innings-prediction)
10. [2nd Innings Prediction](#10-2nd-innings-prediction)
11. [Trained Coefficients](#11-trained-coefficients)
12. [Accuracy](#12-accuracy)
13. [Limitations](#13-limitations)
14. [How to Retrain Manually](#14-how-to-retrain-manually)

---

## 1. Overview

The model predicts the **final first-innings score** of an IPL T20 match given the state of the match at any point after the 5th over. It is a live, in-process model — there is no Python runtime or external ML library at inference time. Everything from training to prediction runs in pure JavaScript inside the Node.js server.

| Property | Value |
|---|---|
| Task | Regression — predict final score (runs) |
| Innings supported | 1st innings (score projection) and 2nd innings (chase analysis) |
| Algorithm | Ordinary Least Squares (OLS) Linear Regression |
| Implementation | Pure JavaScript, `ml/model.js` |
| Solver | Gaussian elimination with partial pivoting |
| Persistence | `ml/model-state.json` |

For **1st innings**, the model outputs a projected final total along with a ±5% confidence band and the current run rate.

For **2nd innings**, the same regression is used, but the output is augmented with chase context: runs needed, required run rate, and a win/loss verdict.

---

## 2. Dataset

**File:** `Init/data/ipl.csv`  
**Rows:** 76,014  
**Columns:** 15  
**Date range:** IPL 2008–2017

Each row represents the **match state after a single delivery** (ball-by-ball snapshot), not an aggregate per over. The final first-innings score of the match (`total`) is repeated on every row for that match, making it the regression target.

### Column Reference

| Column | Type | Description |
|---|---|---|
| `mid` | int | Unique match identifier |
| `date` | string / Date | Match date (YYYY-MM-DD) |
| `venue` | string | Stadium name |
| `bat_team` | string | Batting team name |
| `bowl_team` | string | Bowling team name |
| `batsman` | string | Name of the current striker |
| `bowler` | string | Name of the current bowler |
| `runs` | int | Total runs scored by the batting team at this point |
| `wickets` | int | Total wickets lost at this point (0–10) |
| `overs` | float | Overs completed, in decimal notation (e.g. 14.3 = 14 overs and 3 balls) |
| `runs_last_5` | int | Runs scored in the previous 5 overs |
| `wickets_last_5` | int | Wickets lost in the previous 5 overs |
| `striker` | int | Runs scored by the current striker in this innings (at this delivery) |
| `non-striker` | int | Runs scored by the non-striker in this innings (at this delivery) |
| `total` | int | **Target variable** — the final first-innings score for this match |

### Sample Rows

```
mid,date,venue,bat_team,bowl_team,batsman,bowler,runs,wickets,overs,runs_last_5,wickets_last_5,striker,non-striker,total
1,2008-04-18,M Chinnaswamy Stadium,Kolkata Knight Riders,Royal Challengers Bangalore,SC Ganguly,P Kumar,1,0,0.1,1,0,0,0,222
1,2008-04-18,M Chinnaswamy Stadium,Kolkata Knight Riders,Royal Challengers Bangalore,BB McCullum,P Kumar,1,0,0.2,1,0,0,0,222
1,2008-04-18,M Chinnaswamy Stadium,Kolkata Knight Riders,Royal Challengers Bangalore,BB McCullum,P Kumar,2,0,0.2,2,0,0,0,222
```

The first IPL match (mid=1) was played on 2008-04-18 at M Chinnaswamy Stadium. KKR batted first and finished on 222. Each row is a delivery snapshot of that innings.

---

## 3. Feature Engineering

### Features Used (5 inputs)

The model uses exactly **5 numerical features** as inputs. These are present on every row in the MongoDB `matches` collection (mirroring `ipl.csv`) and are available in real time during a live match:

| Feature | Column | Why it matters |
|---|---|---|
| `runs` | `runs` | The current score encodes batting momentum and partially determines the floor of any prediction. |
| `wickets` | `wickets` | Each wicket lost reduces batting resources; losing quick wickets typically depresses the final total. |
| `overs` | `overs` | Tells the model how far through the innings we are. More overs remaining means more scoring opportunity. |
| `runs_last_5` | `runs_last_5` | A momentum signal — recent scoring rate is often a better predictor of future pace than the cumulative rate. |
| `wickets_last_5` | `wickets_last_5` | Recent pressure from the bowling side; a cluster of recent wickets signals a batting collapse. |

### Features Excluded

The original Jupyter notebook (`Init/First Innings Score Prediction - IPL.ipynb`) explicitly drops several columns before training:

| Excluded Column | Reason |
|---|---|
| `mid` | Match identifier — no predictive signal |
| `venue` | Stadium — would require one-hot encoding; dropped for simplicity |
| `bat_team` | Team name — categorical; dropped for simplicity |
| `bowl_team` | Team name — categorical; dropped for simplicity |
| `batsman` | Individual player — too sparse, not stable across seasons |
| `bowler` | Individual player — too sparse, not stable across seasons |
| `striker` | Individual runs — essentially the same information as `runs` at a finer granularity |
| `non-striker` | Individual runs — same reason as `striker` |
| `date` | Date — no linear relationship with score; era effects are out of scope |

The correlation heatmap in the notebook confirms that `runs`, `wickets`, `overs`, `runs_last_5`, and `wickets_last_5` are the most correlated with `total`.

### Training Filter: Overs ≥ 5

Rows where `overs < 5` are excluded from training (and predictions at fewer than 5 overs are blocked in the UI). The rationale:

- In the first 5 overs of a T20 match (the "powerplay"), fielding restrictions apply and the game state is highly volatile.
- A linear model trained on these early-over rows would be heavily skewed by the low run counts (0–30) relative to typical totals (140–200).
- Predictions made with fewer than 5 overs are statistically unreliable; the confidence interval would be too wide to be useful.

---

## 4. Algorithm

### Ordinary Least Squares (OLS) Linear Regression

The model fits a linear equation:

```
total = β₀ + β₁·runs + β₂·wickets + β₃·overs + β₄·runs_last_5 + β₅·wickets_last_5
```

where β = [β₀, β₁, β₂, β₃, β₄, β₅] is the coefficient vector to be learned.

### Normal Equations

For a dataset of *n* observations with feature matrix **X** (size n×6, with a leading column of 1s for the intercept) and target vector **y** (length n), OLS minimises the sum of squared residuals:

```
minimise  ‖Xβ − y‖²
```

The unique minimum-norm solution satisfies the **normal equations**:

```
(XᵀX) β = Xᵀy
```

This is a 6×6 linear system. Solving it gives the optimal coefficients.

### Building XᵀX and Xᵀy in a Single Pass

Rather than materialising the full n×6 matrix **X** (which would require storing all rows in memory twice), the implementation accumulates the 6×6 matrix **XᵀX** and the length-6 vector **Xᵀy** in a single streaming pass over the data:

```js
for (const row of rows) {
    const x = [1, row.runs, row.wickets, row.overs, row.runs_last_5, row.wickets_last_5];
    const y = row.total;
    for (let a = 0; a < 6; a++) {
        Xty[a] += x[a] * y;
        for (let b = 0; b < 6; b++) XtX[a][b] += x[a] * x[b];
    }
}
```

This is O(n·p²) in time and O(p²) in space — suitable for tens of thousands of rows.

### Gaussian Elimination with Partial Pivoting

Once **XᵀX** and **Xᵀy** are assembled, the system is solved using **Gauss-Jordan elimination** on the augmented matrix `[XᵀX | Xᵀy]`.

**Step 1 — Augmented matrix.** Append **Xᵀy** as the last column of **XᵀX**:

```
[XᵀX | Xᵀy]   (6 × 7 matrix)
```

**Step 2 — Forward elimination with partial pivoting.** For each column `col` from 0 to 5:

1. Find the row in `[col, 5]` with the largest absolute value in column `col` (the **pivot row**).
2. Swap the pivot row with row `col`. Partial pivoting reduces numerical instability from near-zero pivots.
3. Divide the entire pivot row by the pivot element to make the leading entry 1.
4. Subtract multiples of the pivot row from **all** other rows to zero out column `col` everywhere except row `col`.

After this step the augmented matrix is in **reduced row echelon form** (identity on the left, solution on the right).

**Step 3 — Read out solution.** The last column of the reduced matrix is the solution vector β = [β₀ … β₅].

```
β = aug[:, 6]   after Gauss-Jordan elimination
```

The solver handles near-singular columns (pivot < 1×10⁻¹²) by skipping — this guards against degenerate input but should not occur with a properly populated dataset.

---

## 5. Training Pipeline

The `train(MatchModel)` function in `ml/model.js` executes the following steps:

### Step 1 — Query MongoDB

```js
const rows = await MatchModel
    .find({ overs: { $gte: 5 } })
    .select("runs wickets overs runs_last_5 wickets_last_5 total")
    .lean();
```

- Only rows with `overs >= 5` are fetched (early powerplay rows excluded).
- `.select(...)` limits the projection to the 6 fields needed; `.lean()` returns plain JS objects, not Mongoose documents, for speed.

### Step 2 — Accumulate XᵀX and Xᵀy

A single pass over `rows` builds the 6×6 matrix and length-6 vector as described in §4.

### Step 3 — Solve via Gaussian Elimination

`gaussianElimination(XtX, Xty)` returns the coefficient vector β.

### Step 4 — Update In-Memory State

```js
state.coefficients  = { intercept, runs, wickets, overs, runs_last_5, wickets_last_5 };
state.trainedOnRows = rows.length;
state.lastTrainedAt = new Date().toISOString();
state.ready         = true;
```

### Step 5 — Persist to Disk

`saveState()` serialises the state object to `ml/model-state.json` using `fs.writeFileSync`. This is a synchronous write that completes before `train()` returns.

### Why overs ≥ 5?

Rows from the first 5 overs are excluded because:
- The powerplay creates atypical scoring patterns (batting-friendly fielding restrictions).
- A linear fit on < 5 over data produces wide, noisy extrapolations.
- The UI also blocks predictions before 5 overs, so there is no use case for sub-5-over training data.

---

## 6. Auto-Retraining

### Mechanism

```js
async function checkAndRetrain(MatchModel) {
    const currentCount = await MatchModel.countDocuments();
    const delta        = currentCount - state.trainedOnRows;
    if (delta >= RETRAIN_THRESHOLD) {   // RETRAIN_THRESHOLD = 500
        await train(MatchModel);
    }
}
```

`checkAndRetrain` compares the current row count in MongoDB against `state.trainedOnRows` (the count at the last training run). If the collection has grown by **500 or more rows**, a full retrain is triggered.

### When Is It Called?

`checkAndRetrain` is called in the `/matches/rate` route **after every prediction that receives a rating of 3 or higher**:

```js
// In Index.js — POST /matches/rate
if (ratingOk && r >= 3) {
    await Match.create({ ... });          // insert new row
    await model.checkAndRetrain(Match);   // maybe retrain
}
```

Ratings below 3 are noted but do not add rows to the database, so they do not contribute toward the 500-row threshold.

### Non-Blocking Execution

At server startup, if a saved model exists, `checkAndRetrain` is called in the background:

```js
model.checkAndRetrain(Match).catch(e =>
    console.error("[model] Background retrain error:", e.message)
);
```

The `.catch()` ensures a retraining failure is logged but does not crash the server. Training runs asynchronously (it is an `async` function), so the server continues accepting requests while training proceeds.

### Why 500 rows?

500 is a practical balance:
- Enough new data to meaningfully shift the coefficients.
- Not so small that retraining triggers on every few new predictions (each retrain queries and processes tens of thousands of rows).

---

## 7. Persistence

### File: `ml/model-state.json`

After every successful training run the model state is written to disk:

```json
{
  "coefficients": {
    "intercept":       165.51175030801525,
    "runs":            0.9737975185764852,
    "wickets":        -4.5145322662167295,
    "overs":          -6.488762882590031,
    "runs_last_5":    -0.018288696396933868,
    "wickets_last_5": -1.5177225848512723
  },
  "trainedOnRows": 56709,
  "lastTrainedAt": "2026-12-13T10:25:50.471Z"
}
```

| Field | Description |
|---|---|
| `coefficients` | The 6 OLS coefficients — intercept plus one per feature |
| `trainedOnRows` | Number of MongoDB rows used in the last training run; used to compute the delta for auto-retraining |
| `lastTrainedAt` | ISO 8601 timestamp of the last training run |

### Loading at Startup

At the bottom of `ml/model.js`, `loadState()` runs **synchronously at module load time** (before any route is registered):

```js
loadState();   // called at module level
```

If `model-state.json` exists and contains valid coefficients, the model is immediately `ready = true` without waiting for a database query. This means the server can start serving predictions within milliseconds of boot, even if the MongoDB query that trains a fresh model would take seconds.

If the file is absent or corrupted, `loadState()` returns `false` and `main()` falls through to `model.train(Match)`, which performs a full training run.

---

## 8. Score Floor Constraint

### Why It Is Needed

A regression model is not aware of the physical reality that **the final score of an innings cannot be less than the score already on the board**. Without a floor, the model could theoretically predict a final total lower than the current runs — for example, predicting "120" when the team has already scored 135. That is physically impossible.

### How It Is Enforced

```js
const floored = Math.max(raw, runs);

let score = Math.round(floored);
let low   = Math.max(Math.round(floored * 0.95), runs);
let high  = Math.round(floored * 1.05);
```

- `raw` — the unconstrained linear model output.
- `floored` — `Math.max(raw, runs)` ensures the central prediction is never below the current score.
- `low` — the lower bound of the confidence band is additionally clamped to `runs`. A confidence interval below what is already scored is physically meaningless.
- `high` — the upper bound is **not** clamped from below (a team can always score more than the current total).

For the 2nd innings, the upper bound is additionally capped at `target` when the model predicts the chasing team will reach or exceed the target, since the innings ends the moment the target is achieved:

```js
result.high = Math.min(high, target);
```

---

## 9. 1st Innings Prediction

### Inputs

| Input | Type | Description |
|---|---|---|
| `runs` | number | Current total runs |
| `wickets` | number | Current wickets fallen |
| `overs` | number | Overs completed (decimal) |
| `runsLast5` | number | Runs in the last 5 overs |
| `wicketsLast5` | number | Wickets in the last 5 overs |
| `innings` | number | Fixed at `1` |

### Computation

```
raw   = intercept
      + β_runs            × runs
      + β_wickets         × wickets
      + β_overs           × overs
      + β_runs_last_5     × runsLast5
      + β_wickets_last_5  × wicketsLast5

score = round(max(raw, runs))
low   = max(round(raw × 0.95), runs)
high  = round(raw × 1.05)
crr   = runs / overs
```

### Outputs

| Field | Description |
|---|---|
| `score` | Projected final total (central estimate) |
| `low` | Lower bound — 5% below the central estimate (floored to `runs`) |
| `high` | Upper bound — 5% above the central estimate |
| `crr` | Current run rate (runs / overs), shown to 2 decimal places |
| `innings` | `1` |

### Confidence Band

The ±5% band (`low` to `high`) is a simple symmetric interval around the central prediction. It does not represent a formal statistical confidence interval (e.g. a 95% CI derived from residual variance); it is a heuristic display range to communicate uncertainty to the user.

---

## 10. 2nd Innings Prediction

For the 2nd innings, the same regression model and score computation applies, but the route also accepts a `target` and enriches the output with chase context.

### Additional Inputs

| Input | Type | Description |
|---|---|---|
| `innings` | number | `2` |
| `target` | number | The 1st innings total the chasing team needs to exceed |

### Chase Context Computation

```
runsNeeded = target - runs
ballsLeft  = max(0, (20 - overs) × 6)
rrr        = (runsNeeded / ballsLeft) × 6   [if ballsLeft > 0, else "—"]
```

### Verdict Logic

| Condition | Verdict |
|---|---|
| `runsNeeded ≤ 0` | `"Target already reached"` |
| `score ≥ target` | `"On track to win"` |
| `score < target` | `"Projected to fall short by {target − score}"` |

When the verdict is "On track to win", the confidence band's upper bound is capped at `target` (the innings ends when the target is reached).

### Additional Outputs

| Field | Description |
|---|---|
| `target` | The chase target |
| `runsNeeded` | Runs still required (`max(0, target − runs)`) |
| `rrr` | Required run rate per over |
| `verdict` | Chase verdict string |

---

## 11. Trained Coefficients

The coefficients below are from the current `ml/model-state.json`, trained on **56,709 rows** (last trained 2026-12-13):

```json
{
  "intercept":       165.512,
  "runs":            0.974,
  "wickets":        -4.515,
  "overs":          -6.489,
  "runs_last_5":    -0.018,
  "wickets_last_5": -1.518
}
```

### Interpretation

| Coefficient | Value | Interpretation |
|---|---|---|
| `intercept` | +165.5 | Baseline projected total when all features are zero — roughly the average IPL score, used as a prior. |
| `runs` | +0.974 | Each additional run already scored adds ~1 run to the projected total. This is close to 1.0 by design: a team on 100 is expected to end ~100 runs higher than a team on 0, all else equal. |
| `wickets` | −4.515 | Each wicket lost reduces the projected total by ~4.5 runs. Losing a wicket costs batting resources. |
| `overs` | −6.489 | Each additional over elapsed *reduces* the prediction by ~6.5 runs. This is counter-intuitive at first glance — but remember the model already knows the current score. More overs elapsed means fewer overs remain to score, so the marginal contribution of "having an additional over gone" is negative when runs is held constant. In practice, as overs and runs both increase together, `runs` dominates and the prediction rises. |
| `runs_last_5` | −0.018 | Very small negative effect. After controlling for `runs`, an unusually high scoring rate in the last 5 overs does not substantially change the projected total (the runs are already counted in `runs`). |
| `wickets_last_5` | −1.518 | A recent cluster of wickets reduces the projection by ~1.5 runs per wicket. This is a momentum signal on top of the cumulative wickets effect. |

---

## 12. Accuracy

### Notebook Example (from `Init/First Innings Score Prediction - IPL.ipynb`)

The notebook demonstrates a prediction for a **Mumbai Indians innings** at **14.1 overs**:

| State | Value |
|---|---|
| Team | Mumbai Indians |
| Overs | 14.1 |
| Runs | 136 |
| Wickets | 4 |
| **Predicted total** | **187** |
| **Actual total** | **186** |
| **Error** | **0.5%** |

This single-example error of 0.5% is illustrative, not a formal evaluation metric. No test-set RMSE or MAE is computed in the notebook.

---

## 13. Limitations

### Linear Model Assumptions

OLS assumes a linear relationship between features and the target. Cricket score dynamics are nonlinear:
- Scoring rate accelerates sharply in the last 4–5 overs (the "death overs").
- Wicket impact is not constant — losing the 9th wicket matters far less than losing the 4th.
- A linear model cannot capture these interactions without explicit feature engineering.

### No Player or Bowler Features

Individual batting and bowling quality is excluded entirely. A team with MS Dhoni at the crease on 10 not out at over 14 is very different from one with its tail-ender in the same position, but the model treats both identically. This is a deliberate simplification for portability.

### Training Data: 2008–2017 Only

The dataset covers IPL seasons 1–10. Since 2017:
- Batting techniques and boundary-hitting frequency have increased.
- Average T20 scores have risen by approximately 10–15 runs.
- New teams (e.g., Lucknow Super Giants, Gujarat Titans) are not represented.

Predictions for post-2017 matches may systematically underestimate scores.

### T20 Format Only

The model is calibrated on IPL T20 data (20 overs per side). It is not suitable for ODIs (50 overs) or Test cricket.

### No Venue or Pitch Effect

Different pitches and grounds produce very different scores. The model treats all venues identically.

---

## 14. How to Retrain Manually

### Full Reseed from CSV

If you want to reload the original IPL 2008–2017 data from scratch:

```bash
node Init/seedDB.js
```

Then restart the server:

```bash
node Index.js
```

On startup the server will detect no saved state (or an outdated one) and trigger `model.train(Match)` automatically.

### Incremental Retrain via Rated Predictions

The model retrains automatically once **500 new rows** accumulate in the `matches` collection since the last training run. Each prediction rated **3 or higher** by a user adds one row. You do not need to restart the server — the retrain runs in the background after the 500th qualifying rating.

To monitor the current model state, authenticated users can call:

```
GET /api/model-info
```

Response:

```json
{
  "ready": true,
  "trainedOnRows": 56709,
  "lastTrainedAt": "2026-12-13T10:25:50.471Z",
  "retrainAt": 57209,
  "coefficients": { ... }
}
```

`retrainAt` is `trainedOnRows + 500` — the collection size at which the next automatic retrain will fire.
