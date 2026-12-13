/**
 * ml/model.js
 *
 * Self-contained Linear Regression model for IPL first-innings score prediction.
 *
 * Features used (all numeric, from the Match collection):
 *   runs, wickets, overs, runs_last_5, wickets_last_5
 * Target: total (final first-innings score for that match)
 *
 * Training:
 *   - Runs OLS (Ordinary Least Squares) via normal equations entirely in JS —
 *     no Python, no external ML library needed.
 *   - Trains once at startup from every row in the Match collection where overs >= 5.
 *   - Retrains automatically whenever the collection grows by RETRAIN_THRESHOLD rows
 *     since the last training run.
 *   - Persists the trained coefficients and the row-count snapshot to
 *     ml/model-state.json so a server restart picks up the last-trained state
 *     immediately without waiting for a full retrain.
 */

"use strict";

const fs   = require("fs");
const path = require("path");

const STATE_FILE       = path.join(__dirname, "model-state.json");
const RETRAIN_THRESHOLD = 500;   // retrain when collection grows by this many rows
const MIN_OVERS        = 5;      // rows with fewer overs are excluded from training

// ── In-memory model state ─────────────────────────────────────────────────────

const state = {
    coefficients: null,   // { intercept, runs, wickets, overs, runs_last_5, wickets_last_5 }
    trainedOnRows: 0,     // how many DB rows were used in the last training run
    lastTrainedAt: null,  // ISO timestamp
    ready: false,
};

// ── Persistence ───────────────────────────────────────────────────────────────

function saveState() {
    try {
        fs.writeFileSync(STATE_FILE, JSON.stringify({
            coefficients:  state.coefficients,
            trainedOnRows: state.trainedOnRows,
            lastTrainedAt: state.lastTrainedAt,
        }, null, 2));
    } catch (e) {
        console.error("[model] Could not save model state:", e.message);
    }
}

function loadState() {
    try {
        if (!fs.existsSync(STATE_FILE)) return false;
        const saved = JSON.parse(fs.readFileSync(STATE_FILE, "utf8"));
        if (!saved.coefficients) return false;
        state.coefficients  = saved.coefficients;
        state.trainedOnRows = saved.trainedOnRows || 0;
        state.lastTrainedAt = saved.lastTrainedAt || null;
        state.ready         = true;
        console.log(
            `[model] Loaded saved coefficients (trained on ${state.trainedOnRows} rows, ` +
            `last trained ${state.lastTrainedAt}).`
        );
        return true;
    } catch (e) {
        console.error("[model] Could not load model state:", e.message);
        return false;
    }
}

// ── OLS solver ────────────────────────────────────────────────────────────────

/**
 * Solves a system of linear equations A·x = b using Gaussian elimination
 * with partial pivoting. A is p×p, b is length-p.
 * Returns the solution vector x of length p.
 */
function gaussianElimination(A, b) {
    const p   = b.length;
    // Build augmented matrix [A | b]
    const aug = A.map((row, i) => [...row, b[i]]);

    for (let col = 0; col < p; col++) {
        // Partial pivot — find row with largest absolute value in this column
        let maxRow = col;
        for (let r = col + 1; r < p; r++) {
            if (Math.abs(aug[r][col]) > Math.abs(aug[maxRow][col])) maxRow = r;
        }
        [aug[col], aug[maxRow]] = [aug[maxRow], aug[col]];

        const pivot = aug[col][col];
        if (Math.abs(pivot) < 1e-12) continue; // singular or near-singular column

        for (let c = col; c <= p; c++) aug[col][c] /= pivot;

        for (let r = 0; r < p; r++) {
            if (r === col) continue;
            const factor = aug[r][col];
            for (let c = col; c <= p; c++) aug[r][c] -= factor * aug[col][c];
        }
    }

    return aug.map(row => row[p]);
}

/**
 * Fits OLS on the given rows array.
 * Each row must have: { runs, wickets, overs, runs_last_5, wickets_last_5, total }
 *
 * Features (p = 6): [1, runs, wickets, overs, runs_last_5, wickets_last_5]
 * Target           : total
 *
 * Returns coefficients object or throws if fewer than p rows are provided.
 */
function fitOLS(rows) {
    const p = 6;
    if (rows.length < p) throw new Error(`Need at least ${p} rows to train.`);

    // Accumulate X^T X (p×p) and X^T y (p) in a single pass — O(n·p²)
    const XtX = Array.from({ length: p }, () => new Array(p).fill(0));
    const Xty = new Array(p).fill(0);

    for (const row of rows) {
        const x = [
            1,
            row.runs,
            row.wickets,
            row.overs,
            row.runs_last_5,
            row.wickets_last_5,
        ];
        const y = row.total;
        for (let a = 0; a < p; a++) {
            Xty[a] += x[a] * y;
            for (let b = 0; b < p; b++) XtX[a][b] += x[a] * x[b];
        }
    }

    const beta = gaussianElimination(XtX, Xty);

    return {
        intercept:       beta[0],
        runs:            beta[1],
        wickets:         beta[2],
        overs:           beta[3],
        runs_last_5:     beta[4],
        wickets_last_5:  beta[5],
    };
}

// ── Public API ────────────────────────────────────────────────────────────────

/**
 * Trains (or retrains) the model from the Match collection.
 * Pass the Mongoose Match model as `MatchModel`.
 * Returns true on success, false on failure.
 */
async function train(MatchModel) {
    try {
        console.log("[model] Fetching training data from MongoDB …");
        const rows = await MatchModel
            .find({ overs: { $gte: MIN_OVERS } })
            .select("runs wickets overs runs_last_5 wickets_last_5 total")
            .lean();

        if (rows.length < 6) {
            console.warn("[model] Not enough rows to train (need at least 6).");
            return false;
        }

        console.log(`[model] Training on ${rows.length} rows …`);
        const coefficients = fitOLS(rows);

        state.coefficients  = coefficients;
        state.trainedOnRows = rows.length;
        state.lastTrainedAt = new Date().toISOString();
        state.ready         = true;

        saveState();

        console.log("[model] Training complete.");
        console.log("[model] Coefficients:", JSON.stringify(coefficients, null, 2));
        return true;
    } catch (e) {
        console.error("[model] Training failed:", e.message);
        return false;
    }
}

/**
 * Call this after every new row is inserted into the Match collection.
 * Retrains when the collection has grown by RETRAIN_THRESHOLD rows since last training.
 * Pass the Mongoose Match model as `MatchModel`.
 */
async function checkAndRetrain(MatchModel) {
    try {
        const currentCount = await MatchModel.countDocuments();
        const delta        = currentCount - state.trainedOnRows;

        if (delta >= RETRAIN_THRESHOLD) {
            console.log(
                `[model] Collection grew by ${delta} rows since last training ` +
                `(threshold: ${RETRAIN_THRESHOLD}). Retraining …`
            );
            await train(MatchModel);
        }
    } catch (e) {
        console.error("[model] checkAndRetrain error:", e.message);
    }
}

/**
 * Returns a score prediction given the current innings state.
 *
 * For 1st innings: predicts the final total. Floor-clamped to `runs` so the
 *   prediction never goes below what is already on the board.
 *
 * For 2nd innings: same model, but also returns chase context (runs needed,
 *   required run rate, win/lose/on-track verdict). Floor-clamped to `runs`.
 *   The predicted final score is also capped at `target - 1` only when it
 *   would exceed the target, because the innings ends the moment the target
 *   is reached — in that case we return the target as the ceiling instead.
 *
 * Throws if the model has not been trained yet.
 */
function predict(runs, wickets, overs, runsLast5, wicketsLast5, innings = 1, target = null) {
    if (!state.ready || !state.coefficients) {
        throw new Error("Model is not ready. Training may still be in progress.");
    }

    const c   = state.coefficients;
    const raw =
        c.intercept +
        c.runs            * runs +
        c.wickets         * wickets +
        c.overs           * overs +
        c.runs_last_5     * runsLast5 +
        c.wickets_last_5  * wicketsLast5;

    // ── Floor: prediction can never be below what is already scored ──────────
    const floored = Math.max(raw, runs);

    let score = Math.round(floored);
    let low   = Math.max(Math.round(floored * 0.95), runs);
    let high  = Math.round(floored * 1.05);
    const crr = overs > 0 ? (runs / overs).toFixed(2) : "0.00";

    const result = { score, low, high, crr, innings };

    // ── 2nd innings: chase context ────────────────────────────────────────────
    if (innings === 2 && target !== null && target > 0) {
        const runsNeeded = target - runs;
        const ballsLeft  = Math.max(0, (20 - overs) * 6);
        const rrr        = ballsLeft > 0
            ? ((runsNeeded / ballsLeft) * 6).toFixed(2)
            : "—";

        // If model predicts the team will reach/pass the target, say "on track"
        // If model predicts they fall short, show deficit
        let verdict;
        if (runsNeeded <= 0) {
            verdict = "Target already reached";
        } else if (score >= target) {
            verdict = "On track to win";
            // Cap the range ceiling at target (innings ends when target is hit)
            result.high = Math.min(high, target);
        } else {
            const deficit = target - score;
            verdict = `Projected to fall short by ${deficit}`;
        }

        result.target     = target;
        result.runsNeeded = Math.max(0, runsNeeded);
        result.rrr        = rrr;
        result.verdict    = verdict;
    }

    return result;
}

/** Returns a snapshot of the current model state (for display/debugging). */
function getModelInfo() {
    return {
        ready:          state.ready,
        trainedOnRows:  state.trainedOnRows,
        lastTrainedAt:  state.lastTrainedAt,
        retrainAt:      state.trainedOnRows + RETRAIN_THRESHOLD,
        coefficients:   state.coefficients,
    };
}

/** Loads persisted state at module load time (sync, before anything else). */
loadState();

module.exports = { train, predict, checkAndRetrain, getModelInfo };
