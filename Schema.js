const Joi = require('joi');

module.exports.reviewSchema = Joi.object({
    review: Joi.object({
        author: Joi.string().required(),
        rating: Joi.number().required().min(0).max(5),
        comment: Joi.string().required(),
    }).required()
});

// Validates a single IPL delivery record (matches the Match Mongoose model / ipl.csv columns)
module.exports.matchSchema = Joi.object({
    mid:            Joi.number().integer().positive().required(),
    date:           Joi.date().iso().required(),
    venue:          Joi.string().trim().required(),
    bat_team:       Joi.string().trim().required(),
    bowl_team:      Joi.string().trim().required(),
    batsman:        Joi.string().trim().required(),
    bowler:         Joi.string().trim().required(),
    runs:           Joi.number().integer().min(0).required(),
    wickets:        Joi.number().integer().min(0).max(10).required(),
    overs:          Joi.number().min(0).required(),
    runs_last_5:    Joi.number().integer().min(0).required(),
    wickets_last_5: Joi.number().integer().min(0).max(10).required(),
    striker:        Joi.number().integer().min(0).required(),
    non_striker:    Joi.number().integer().min(0).required(),   // "non-striker" in CSV
    total:          Joi.number().integer().min(0).required(),
});

// Validates query parameters for the GET /api/matches route
module.exports.matchQuerySchema = Joi.object({
    bat_team:  Joi.string().trim(),
    bowl_team: Joi.string().trim(),
    venue:     Joi.string().trim(),
    mid:       Joi.number().integer().positive(),
    page:      Joi.number().integer().min(1).default(1),
    limit:     Joi.number().integer().min(1).max(500).default(50),
});
