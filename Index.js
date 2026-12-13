require("dotenv").config();

const express    = require("express");
const app        = express();
const mongoose   = require("mongoose");
const methodOverride = require("method-override");
const path       = require("path");
const ejsMate    = require("ejs-mate");
const ExpressError   = require("./utils/ExpressError.js");
const { matchQuerySchema } = require("./Schema.js");
const Match      = require("./models/match.js");
const model      = require("./ml/model.js");   // ← live-trained model
const session    = require("express-session");
const MongoStore = require("connect-mongo").default;
const flash      = require("connect-flash");
const passport   = require("passport");
const LocalStrategy = require("passport-local");
const User       = require("./models/user.js");

// ── Database ──────────────────────────────────────────────────────────────────

const dbURL = process.env.MONGODB_URI;

const store = MongoStore.create({
    mongoUrl: dbURL,
    crypto: { secret: process.env.SECRET },
    touchAfter: 24 * 3600,
});

store.on("error", (error) => {
    console.log("Error in MONGO session store", error);
});

// ── Session & flash ───────────────────────────────────────────────────────────

const sessionOption = {
    store,
    secret: process.env.SECRET,
    resave: false,
    saveUninitialized: true,
    cookie: {
        expires: Date.now() + 15 * 60 * 1000,
        maxAge:  15 * 60 * 1000,
        httpOnly: true,
    },
};

app.use(session(sessionOption));
app.use(flash());

// ── Passport ──────────────────────────────────────────────────────────────────

app.use(passport.initialize());
app.use(passport.session());

passport.use(new LocalStrategy({
    usernameField: "user[username]",
    passwordField: "user[password]",
}, User.authenticate()));

passport.serializeUser(User.serializeUser());
passport.deserializeUser(User.deserializeUser());

// ── Locals ────────────────────────────────────────────────────────────────────

app.use((req, res, next) => {
    res.locals.sucess   = req.flash("sucess");
    res.locals.error    = req.flash("error");
    res.locals.currUser = req.user;
    next();
});

// ── View engine & static ──────────────────────────────────────────────────────

app.set("view engine", "ejs");
app.set("views", path.join(__dirname, "views"));
app.use(express.static(path.join(__dirname, "public")));
app.use(methodOverride("_method"));
app.use(express.urlencoded({ extended: true }));
app.use(express.json());
app.engine("ejs", ejsMate);

// ── Auth middleware ───────────────────────────────────────────────────────────

const isLoggedIn = (req, res, next) => {
    if (req.isAuthenticated()) return next();
    req.session.returnTo = req.originalUrl;
    req.flash("error", "You must be logged in to access that page.");
    res.redirect("/login");
};

// ── Public routes ─────────────────────────────────────────────────────────────

app.get("/", (req, res) => {
    res.render("home", {
        pageClass: "landing-shell",
        pageTitle: "IPL Predictor | ML match analysis",
    });
});

app.get("/login", (req, res) => {
    if (req.isAuthenticated()) return res.redirect("/matches");
    res.render("users/login", {
        pageClass: "auth-shell",
        pageTitle: "Log in | IPL Predictor",
    });
});

app.post("/login", (req, res, next) => {
    passport.authenticate("local", (err, user, info) => {
        if (err) return next(err);
        if (!user) {
            req.flash("error", (info && info.message) || "Invalid username or password.");
            return res.redirect("/login");
        }
        req.login(user, (loginErr) => {
            if (loginErr) return next(loginErr);
            req.flash("sucess", `Welcome back, ${user.username}!`);
            const redirectTo = req.session.returnTo || "/matches";
            delete req.session.returnTo;
            res.redirect(redirectTo);
        });
    })(req, res, next);
});

app.get("/signup", (req, res) => {
    if (req.isAuthenticated()) return res.redirect("/matches");
    res.render("users/signup", {
        pageClass: "auth-shell",
        pageTitle: "Sign up | IPL Predictor",
    });
});

app.post("/signup", async (req, res, next) => {
    try {
        const { email, username, password } = req.body.user;
        const user       = new User({ email, username });
        const registered = await User.register(user, password);
        req.login(registered, (err) => {
            if (err) return next(err);
            req.flash("sucess", `Welcome to IPL Predictor, ${registered.username}!`);
            res.redirect("/matches");
        });
    } catch (e) {
        req.flash("error", e.message);
        res.redirect("/signup");
    }
});

app.get("/logout", (req, res, next) => {
    req.logout((err) => {
        if (err) return next(err);
        req.flash("sucess", "You have been logged out.");
        res.redirect("/");
    });
});

// ── Protected: match input form ───────────────────────────────────────────────

app.get("/matches", isLoggedIn, (req, res) => {
    res.render("matches/index", {
        pageClass: "matches-shell",
        pageTitle: "Match center | IPL Predictor",
        modelInfo: model.getModelInfo(),
    });
});

// ── Protected: run prediction ─────────────────────────────────────────────────

app.post("/matches/predict", isLoggedIn, (req, res) => {
    const { bat_team, bowl_team, venue,
            runs, wickets, overs,
            runs_last_5, wickets_last_5,
            innings, target } = req.body;

    const r       = parseFloat(runs)           || 0;
    const w       = parseFloat(wickets)        || 0;
    const o       = parseFloat(overs)          || 0;
    const r5      = parseFloat(runs_last_5)    || 0;
    const w5      = parseFloat(wickets_last_5) || 0;
    const inn     = parseInt(innings, 10) === 2 ? 2 : 1;
    const tgt     = inn === 2 ? (parseInt(target, 10) || null) : null;

    if (!bat_team || !bowl_team || !venue || o < 5) {
        req.flash("error", "Please fill in all fields. Minimum 5 overs required.");
        return res.redirect("/matches");
    }
    if (bat_team === bowl_team) {
        req.flash("error", "Batting and bowling teams must be different.");
        return res.redirect("/matches");
    }
    if (inn === 2 && (!tgt || tgt <= r)) {
        req.flash("error", "For 2nd innings, enter a valid target that is greater than the current runs.");
        return res.redirect("/matches");
    }

    let result;
    try {
        result = model.predict(r, w, o, r5, w5, inn, tgt);
    } catch (e) {
        req.flash("error", "Model is not ready yet — training may still be running. Try again in a moment.");
        return res.redirect("/matches");
    }

    res.render("matches/prediction", {
        pageClass:  "prediction-shell",
        pageTitle:  `Score forecast | IPL Predictor`,
        prediction: {
            bat_team, bowl_team, venue,
            runs: r, wickets: w, overs: o,
            runs_last_5: r5, wickets_last_5: w5,
            innings: inn, target: tgt,
            ...result,
        },
        modelInfo: model.getModelInfo(),
    });
});

// ── Protected: rate prediction & conditionally save to DB ────────────────────

app.post("/matches/rate", isLoggedIn, async (req, res) => {
    try {
        const { bat_team, bowl_team, venue,
                runs, wickets, overs,
                runs_last_5, wickets_last_5,
                predicted_score, rating } = req.body;

        const r       = parseInt(rating, 10);
        const ratingOk = !isNaN(r) && r >= 1 && r <= 5;

        if (ratingOk && r >= 3) {
            const latest = await Match.findOne().sort({ mid: -1 }).lean();
            const newMid = latest ? latest.mid + 1 : 99000;

            await Match.create({
                mid:            newMid,
                date:           new Date(),
                venue,
                bat_team,
                bowl_team,
                batsman:        "Unknown",
                bowler:         "Unknown",
                runs:           parseFloat(runs)           || 0,
                wickets:        parseFloat(wickets)        || 0,
                overs:          parseFloat(overs)          || 0,
                runs_last_5:    parseFloat(runs_last_5)    || 0,
                wickets_last_5: parseFloat(wickets_last_5) || 0,
                striker:        0,
                non_striker:    0,
                total:          parseInt(predicted_score, 10) || 0,
            });

            // Check whether this new insertion triggers a retrain
            await model.checkAndRetrain(Match);

            req.flash("sucess",
                `Thanks! Rating of ${r}/5 saved — match data added to the database.`);
        } else if (ratingOk) {
            req.flash("sucess",
                `Rating of ${r}/5 noted. Ratings of 3 or above are saved to the database.`);
        } else {
            req.flash("error", "Invalid rating value.");
        }

        res.redirect("/matches");
    } catch (err) {
        console.error(err);
        req.flash("error", "Something went wrong saving your rating.");
        res.redirect("/matches");
    }
});

// ── API: model info (protected) ───────────────────────────────────────────────

app.get("/api/model-info", isLoggedIn, (req, res) => {
    res.json(model.getModelInfo());
});

// ── API: match data (protected) ───────────────────────────────────────────────

app.get("/api/matches", isLoggedIn, async (req, res, next) => {
    try {
        const { error, value } = matchQuerySchema.validate(req.query, { abortEarly: false });
        if (error) {
            return next(new ExpressError(400, error.details.map(d => d.message).join(", ")));
        }

        const { bat_team, bowl_team, venue, mid, page, limit } = value;
        const filter = {};
        if (bat_team)  filter.bat_team  = { $regex: new RegExp(bat_team,  "i") };
        if (bowl_team) filter.bowl_team = { $regex: new RegExp(bowl_team, "i") };
        if (venue)     filter.venue     = { $regex: new RegExp(venue,     "i") };
        if (mid)       filter.mid       = mid;

        const skip = (page - 1) * limit;
        const [data, total] = await Promise.all([
            Match.find(filter).sort({ mid: 1, overs: 1 }).skip(skip).limit(limit).lean(),
            Match.countDocuments(filter),
        ]);

        res.json({ total, page, limit, pages: Math.ceil(total / limit), data });
    } catch (err) {
        next(err);
    }
});

app.get("/api/matches/teams", isLoggedIn, async (req, res, next) => {
    try {
        const teams = await Match.distinct("bat_team");
        res.json({ teams: teams.sort() });
    } catch (err) {
        next(err);
    }
});

app.get("/api/matches/:mid", isLoggedIn, async (req, res, next) => {
    try {
        const mid = parseInt(req.params.mid, 10);
        if (isNaN(mid)) return next(new ExpressError(400, "Match id must be a number"));
        const deliveries = await Match.find({ mid }).sort({ overs: 1 }).lean();
        if (!deliveries.length)
            return next(new ExpressError(404, `No match found with id ${mid}`));
        res.json({ mid, total_deliveries: deliveries.length, data: deliveries });
    } catch (err) {
        next(err);
    }
});

// ── Boot: connect DB, wait for session store, train model, then listen ────────

async function main() {
    await mongoose.connect(dbURL);
    console.log("MongoDB connected.");

    // Wait for the MongoStore to finish its own connection before accepting
    // requests — in Express 5, an unready store causes session middleware to
    // throw synchronously, which makes every route return 404.
    await store.clientP;
    console.log("Session store ready.");

    const info = model.getModelInfo();
    if (info.ready) {
        model.checkAndRetrain(Match).catch(e =>
            console.error("[model] Background retrain error:", e.message)
        );
    } else {
        model.train(Match).catch(e =>
            console.error("[model] Initial train error:", e.message)
        );
    }

    app.listen(8080, () => {
        console.log("App is listening on port 8080");
    });
}

main().catch(err => console.error("Boot error:", err));
