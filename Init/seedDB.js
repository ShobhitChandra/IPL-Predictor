/**
 * seedDB.js
 * Reads Init/data/ipl.csv and bulk-inserts all records into MongoDB.
 *
 * Usage (from project root):
 *   node Init/seedDB.js
 *
 * Set MONGODB_URI in .env or pass it as an environment variable.
 */

require("dotenv").config({ path: require("path").join(__dirname, "../.env") });

const fs        = require("fs");
const path      = require("path");
const readline  = require("readline");
const mongoose  = require("mongoose");
const Match     = require("../models/match.js");

/**
 * Parse a single CSV line respecting double-quoted fields that may contain commas.
 * Returns an array of unquoted string values.
 */
function parseCsvLine(line) {
    const fields = [];
    let current  = "";
    let inQuotes = false;

    for (let i = 0; i < line.length; i++) {
        const ch = line[i];
        if (ch === '"') {
            // doubled quote inside quoted field → literal quote
            if (inQuotes && line[i + 1] === '"') {
                current += '"';
                i++;
            } else {
                inQuotes = !inQuotes;
            }
        } else if (ch === "," && !inQuotes) {
            fields.push(current);
            current = "";
        } else {
            current += ch;
        }
    }
    fields.push(current);
    return fields;
}

const CSV_PATH  = path.join(__dirname, "data", "ipl.csv");
const BATCH     = 1000;   // insert in batches to avoid memory spikes
const DB_URL    = process.env.MONGODB_URI;

if (!DB_URL) {
    console.error("MONGODB_URI is not set. Add it to .env or export it.");
    process.exit(1);
}

// ---------- helpers ----------

function parseRow(headers, values) {
    const obj = {};
    headers.forEach((h, i) => { obj[h] = values[i]; });

    return {
        mid:            parseInt(obj.mid, 10),
        date:           new Date(obj.date),
        venue:          obj.venue,
        bat_team:       obj.bat_team,
        bowl_team:      obj.bowl_team,
        batsman:        obj.batsman,
        bowler:         obj.bowler,
        runs:           parseInt(obj.runs, 10),
        wickets:        parseInt(obj.wickets, 10),
        overs:          parseFloat(obj.overs),
        runs_last_5:    parseInt(obj.runs_last_5, 10),
        wickets_last_5: parseInt(obj.wickets_last_5, 10),
        striker:        parseInt(obj.striker, 10),
        non_striker:    parseInt(obj["non-striker"], 10),   // CSV key has a hyphen
        total:          parseInt(obj.total, 10),
    };
}

async function flush(batch) {
    if (batch.length === 0) return;
    await Match.insertMany(batch, { ordered: false });
}

// ---------- main ----------

async function seed() {
    console.log("Connecting to MongoDB …");
    await mongoose.connect(DB_URL);
    console.log("Connected.");

    // Drop existing match data so re-runs are idempotent
    const dropped = await Match.deleteMany({});
    console.log(`Cleared ${dropped.deletedCount} existing match records.`);

    const rl = readline.createInterface({
        input: fs.createReadStream(CSV_PATH),
        crlfDelay: Infinity,
    });

    let headers   = null;
    let batch     = [];
    let total     = 0;
    let skipped   = 0;

    for await (const line of rl) {
        if (!headers) {
            headers = parseCsvLine(line);
            continue;
        }

        const values = parseCsvLine(line);
        if (values.length !== headers.length) {
            skipped++;
            continue;
        }

        try {
            batch.push(parseRow(headers, values));
        } catch (e) {
            skipped++;
            continue;
        }

        if (batch.length >= BATCH) {
            await flush(batch);
            total += batch.length;
            process.stdout.write(`\r  Inserted ${total} records …`);
            batch = [];
        }
    }

    // flush remainder
    if (batch.length) {
        await flush(batch);
        total += batch.length;
    }

    console.log(`\nDone. Inserted ${total} records. Skipped ${skipped} malformed rows.`);
    await mongoose.disconnect();
}

seed().catch(err => {
    console.error("Seed failed:", err.message);
    process.exit(1);
});
