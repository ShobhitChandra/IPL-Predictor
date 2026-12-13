const mongoose = require("mongoose");
const { Schema } = mongoose;

// Mirrors the columns in Init/data/ipl.csv
const matchSchema = new Schema({
    mid: {
        type: Number,
        required: true,
        index: true,
    },
    date: {
        type: Date,
        required: true,
    },
    venue: {
        type: String,
        required: true,
        trim: true,
    },
    bat_team: {
        type: String,
        required: true,
        trim: true,
    },
    bowl_team: {
        type: String,
        required: true,
        trim: true,
    },
    batsman: {
        type: String,
        required: true,
        trim: true,
    },
    bowler: {
        type: String,
        required: true,
        trim: true,
    },
    runs: {
        type: Number,
        required: true,
        min: 0,
    },
    wickets: {
        type: Number,
        required: true,
        min: 0,
        max: 10,
    },
    overs: {
        type: Number,
        required: true,
        min: 0,
    },
    runs_last_5: {
        type: Number,
        required: true,
        min: 0,
    },
    wickets_last_5: {
        type: Number,
        required: true,
        min: 0,
        max: 10,
    },
    striker: {
        type: Number,
        required: true,
    },
    non_striker: {       // CSV column "non-striker" mapped to non_striker (hyphens not valid in JS keys)
        type: Number,
        required: true,
    },
    total: {
        type: Number,
        required: true,
        min: 0,
    },
}, { timestamps: true });

// Compound index for common query patterns (match id + over progression)
matchSchema.index({ mid: 1, overs: 1 });
// Index for team-based lookups
matchSchema.index({ bat_team: 1, bowl_team: 1 });

const Match = mongoose.model("Match", matchSchema);
module.exports = Match;
