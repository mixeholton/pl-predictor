"""Predictions for La Liga, Bundesliga, Serie A, Ligue 1 and the Danish Superliga.

Same goals model, markets, strong picks and track record as the Premier League page (build.py),
fed only by football-data.co.uk. What the other leagues don't have:
  * no Fantasy Premier League data, so no team news, goalscorers, squads or line-up check;
  * the Superliga file has results and closing odds only: no xG, shots, corners or cards,
    so only the result and goal markets are predicted there.
Writes out/data_<league>.json and predictions_log_<league>.json, then out/results.json
(graded predictions of every league, used by the bet log and the cloud job).

Usage: python leagues.py [--offline]
"""
import csv
import difflib
import io
import unicodedata
import json
import math
import os
import re
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

import build as B
from data import read_fd_csv
from fetch import RAW, UA
from markets import goal_markets, halftime_markets, halftime_share
from model import DixonColes

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
UK = ZoneInfo("Europe/London")   # football-data.co.uk times are UK local time
FD = "https://www.football-data.co.uk"
SEASONS = ["2425", "2526", "2627"]
CURRENT = "2627"
# openfootball (public domain, CC0): the whole season's fixture list, for matches beyond the few days
# football-data's fixtures file covers. Kickoff times are often missing far ahead ("time TBC").
OPENFOOTBALL = "https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/{}.json"
OF_CODE = {"SP1": "es.1", "D1": "de.1", "I1": "it.1", "F1": "fr.1"}
OF_TZ = {"SP1": "Europe/Madrid", "D1": "Europe/Berlin", "I1": "Europe/Rome", "F1": "Europe/Paris"}
ROUNDS_AHEAD = 2
# openfootball club name (accents removed, lower case) -> football-data name
OF_NAMES = {
    # La Liga
    "athletic club": "Ath Bilbao", "ca osasuna": "Osasuna", "club atletico de madrid": "Ath Madrid", "deportivo alaves": "Alaves",
    "elche cf": "Elche", "fc barcelona": "Barcelona", "getafe cf": "Getafe", "levante ud": "Levante", "malaga cf": "Malaga",
    "rc celta de vigo": "Celta", "rc deportivo la coruna": "La Coruna", "rcd espanyol de barcelona": "Espanol",
    "rayo vallecano de madrid": "Vallecano", "real betis balompie": "Betis", "real madrid cf": "Real Madrid",
    "real racing club de santander": "Santander", "real sociedad de futbol": "Sociedad", "sevilla fc": "Sevilla",
    "valencia cf": "Valencia", "villarreal cf": "Villarreal", "real oviedo": "Oviedo", "girona fc": "Girona",
    "rcd mallorca": "Mallorca", "ud las palmas": "Las Palmas", "cd leganes": "Leganes", "real valladolid cf": "Valladolid",
    # Bundesliga
    "1. fc koln": "FC Koln", "1. fc union berlin": "Union Berlin", "1. fsv mainz 05": "Mainz", "bayer 04 leverkusen": "Leverkusen",
    "borussia dortmund": "Dortmund", "borussia monchengladbach": "M'gladbach", "eintracht frankfurt": "Ein Frankfurt",
    "fc augsburg": "Augsburg", "fc bayern munchen": "Bayern Munich", "fc schalke 04": "Schalke 04", "hamburger sv": "Hamburg",
    "rb leipzig": "RB Leipzig", "sc freiburg": "Freiburg", "sc paderborn 07": "Paderborn", "sv 07 elversberg": "Elversberg",
    "sv werder bremen": "Werder Bremen", "tsg 1899 hoffenheim": "Hoffenheim", "vfb stuttgart": "Stuttgart",
    "vfl wolfsburg": "Wolfsburg", "1. fc heidenheim 1846": "Heidenheim", "fc st. pauli": "St Pauli", "vfl bochum 1848": "Bochum",
    "holstein kiel": "Holstein Kiel",
    # Serie A
    "ac milan": "Milan", "ac monza": "Monza", "acf fiorentina": "Fiorentina", "as roma": "Roma", "atalanta bc": "Atalanta",
    "bologna fc 1909": "Bologna", "cagliari calcio": "Cagliari", "como 1907": "Como", "fc internazionale milano": "Inter",
    "frosinone calcio": "Frosinone", "genoa cfc": "Genoa", "juventus fc": "Juventus", "parma calcio 1913": "Parma",
    "ss lazio": "Lazio", "ssc napoli": "Napoli", "torino fc": "Torino", "us lecce": "Lecce", "us sassuolo calcio": "Sassuolo",
    "udinese calcio": "Udinese", "venezia fc": "Venezia", "hellas verona fc": "Verona", "empoli fc": "Empoli", "pisa sc": "Pisa",
    "us cremonese": "Cremonese",
    # Ligue 1
    "aj auxerre": "Auxerre", "as monaco fc": "Monaco", "angers sco": "Angers", "es troyes ac": "Troyes", "fc lorient": "Lorient",
    "le havre ac": "Le Havre", "le mans fc": "Le Mans", "lille osc": "Lille", "ogc nice": "Nice", "olympique lyonnais": "Lyon",
    "olympique de marseille": "Marseille", "paris fc": "Paris FC", "paris saint-germain fc": "Paris SG",
    "rc strasbourg alsace": "Strasbourg", "racing club de lens": "Lens", "stade brestois 29": "Brest",
    "stade rennais fc 1901": "Rennes", "toulouse fc": "Toulouse", "fc nantes": "Nantes", "as saint-etienne": "St Etienne",
    "montpellier hsc": "Montpellier", "stade de reims": "Reims", "fc metz": "Metz",
}

LEAGUES = {
    "laliga": {"name": "La Liga", "country": "Spain", "code": "SP1",
               "oddset": "https://danskespil.dk/oddset/sports/competition/16752/fodbold/spanien/spanien-la-liga/matches"},
    "bundesliga": {"name": "Bundesliga", "country": "Germany", "code": "D1", "oddset": None},
    "seriea": {"name": "Serie A", "country": "Italy", "code": "I1",
               "oddset": "https://danskespil.dk/oddset/sports/competition/17167/fodbold/italien/italien-serie-a/matches"},
    "ligue1": {"name": "Ligue 1", "country": "France", "code": "F1", "oddset": None},
    "superliga": {"name": "Superliga", "country": "Denmark", "code": "DNK",
                  "oddset": "https://danskespil.dk/oddset/sports/competition/23746/fodbold/danmark/danmark-superligaen/matches"},
}


# ----------------------------------------------------------------------- fetching
def fetch(url, name, refresh, offline):
    path = os.path.join(RAW, name)
    if offline or (os.path.exists(path) and not refresh):
        return path if os.path.exists(path) else None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                body = r.read()
            if len(body) > 200:
                with open(path, "wb") as fh:
                    fh.write(body)
                print(f"  fetched {name} ({len(body) // 1024} KB)")
            break
        except Exception as e:   # keep the previous copy
            if attempt == 2:
                print(f"  ! could not fetch {name}: {e}")
            time.sleep(2)
    return path if os.path.exists(path) else None


def fetch_all(offline):
    os.makedirs(RAW, exist_ok=True)
    for key, L in LEAGUES.items():
        if L["code"] == "DNK":
            fetch(f"{FD}/new/DNK.csv", "DNK.csv", True, offline)
        else:
            for s in SEASONS:
                fetch(f"{FD}/mmz4281/{s}/{L['code']}.csv", f"{L['code']}_{s}.csv", s == CURRENT, offline)
            fetch(OPENFOOTBALL.format(OF_CODE[L["code"]]), f"of_{L['code']}.json", True, offline)
    fetch(f"{FD}/fixtures.csv", "fd_fixtures.csv", True, offline)
    fetch(f"{FD}/new_league_fixtures.csv", "fd_new_fixtures.csv", True, offline)


def _f(x):
    try:
        return float(x) if x not in ("", None) else None
    except ValueError:
        return None


def uk_time(date, t):
    d = datetime.strptime(date, "%d/%m/%Y" if len(date.split("/")[-1]) == 4 else "%d/%m/%y")
    hh, mm = (int(x) for x in (t or "15:00").split(":")[:2])
    return d.replace(hour=hh, minute=mm, tzinfo=UK).astimezone(timezone.utc)


def load_matches(L):
    if L["code"] != "DNK":
        out = []
        for s in SEASONS:
            p = os.path.join(RAW, f"{L['code']}_{s}.csv")
            if os.path.exists(p):
                out += read_fd_csv(f"{L['code']}_{s}.csv", s, "E0")   # "E0" = top flight for the model
        return out
    out = []
    p = os.path.join(RAW, "DNK.csv")
    with open(p, encoding="utf-8-sig", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            if not r.get("Home") or r.get("HG") in ("", None):
                continue
            a, b = r["Season"].split("/")
            season = a[2:] + b[2:]
            if season not in SEASONS:
                continue
            odds = next(((h, d, x) for h, d, x in [(_f(r.get(pre + "H")), _f(r.get(pre + "D")), _f(r.get(pre + "A")))
                                                    for pre in ("AvgC", "PSC", "B365C")] if h and d and x), None)
            out.append({"season": season, "div": "E0", "kickoff": uk_time(r["Date"], r.get("Time")),
                        "home": r["Home"].strip(), "away": r["Away"].strip(), "hg": int(r["HG"]), "ag": int(r["AG"]),
                        "hxg": None, "axg": None, "hs": None, "as": None, "hst": None, "ast": None,
                        "odds": odds, "odds_pre": odds, "ou25": None, "hthg": None, "htag": None,
                        "hc": None, "ac": None, "hcards": None, "acards": None, "referee": None,
                        "src": "football-data.co.uk"})
    return out


def plain(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().strip()


def map_name(name, teams):
    """openfootball club name -> football-data name (explicit table, then a fuzzy match)."""
    n = plain(name)
    if n in OF_NAMES and OF_NAMES[n] in teams:
        return OF_NAMES[n]
    stop = {"fc", "cf", "ac", "as", "sc", "sv", "us", "ss", "ssc", "cd", "ud", "rc", "rcd", "ogc", "afc", "calcio", "club", "de", "1.", "real"}
    core = " ".join(w for w in re.split(r"[\s-]+", n) if w not in stop and not w.isdigit())
    best = max(teams, key=lambda t: difflib.SequenceMatcher(None, core, plain(t)).ratio(), default=None)
    if best and difflib.SequenceMatcher(None, core, plain(best)).ratio() >= 0.6:
        return best
    return None


def load_openfootball(L, teams, now):
    """Upcoming matches from openfootball's full season list: [{home, away, kickoff, round, tbc}]."""
    p = os.path.join(RAW, f"of_{L['code']}.json")
    if L["code"] not in OF_CODE or not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as fh:
        ms = json.load(fh).get("matches", [])
    tz = ZoneInfo(OF_TZ[L["code"]])
    out, unknown = [], set()
    for m in ms:
        if m.get("score"):
            continue
        h, a = map_name(m["team1"], teams), map_name(m["team2"], teams)
        if not h or not a:
            unknown |= {x for x, y in ((m["team1"], h), (m["team2"], a)) if not y}
            continue
        d = datetime.strptime(m["date"], "%Y-%m-%d")
        t = m.get("time")
        if t:
            hh, mm = (int(x) for x in t.split(":")[:2])
            ko, tbc = d.replace(hour=hh, minute=mm, tzinfo=tz).astimezone(timezone.utc), False
        else:   # time not set yet: noon local, marked with :59 seconds so the page shows "time TBC"
            ko, tbc = d.replace(hour=12, minute=0, second=59, tzinfo=tz).astimezone(timezone.utc), True
        if ko <= now:
            continue
        rnd = re.search(r"(\d+)", m.get("round", ""))
        out.append({"home": h, "away": a, "kickoff": ko, "round": int(rnd.group(1)) if rnd else None, "tbc": tbc})
    if unknown:
        print(f"  ! {L['name']}: no name match for {sorted(unknown)}")
    return sorted(out, key=lambda f: f["kickoff"])


def merge_fixtures(fd, of, now):
    """The next ROUNDS_AHEAD rounds from openfootball, with football-data's exact times and odds where it has them."""
    rounds = sorted({f["round"] for f in of if f["round"] is not None})[:ROUNDS_AHEAD]
    by_pair = {(f["home"], f["away"]): f for f in of}
    out, seen = [], set()
    for f in fd:   # football-data first: exact kickoff and bookmaker odds
        o = by_pair.get((f["home"], f["away"]))
        out.append({**f, "round": o["round"] if o else None, "tbc": False})
        seen.add((f["home"], f["away"]))
    for f in of:
        if f["round"] in rounds and (f["home"], f["away"]) not in seen:
            out.append({**f, "odds": None, "ou25": None})
            seen.add((f["home"], f["away"]))
    return sorted(out, key=lambda f: f["kickoff"])


def load_fixtures(L, now):
    rows = []
    if L["code"] == "DNK":
        p = os.path.join(RAW, "fd_new_fixtures.csv")
        if os.path.exists(p):
            with open(p, encoding="utf-8-sig", errors="replace", newline="") as fh:
                rows = [{"home": r["Home"].strip(), "away": r["Away"].strip(), "date": r["Date"], "time": r.get("Time"),
                         "odds": (_f(r.get("AvgH")), _f(r.get("AvgD")), _f(r.get("AvgA"))), "ou25": None}
                        for r in csv.DictReader(fh) if r.get("Country") == L["country"]]
    else:
        p = os.path.join(RAW, "fd_fixtures.csv")
        if os.path.exists(p):
            with open(p, encoding="utf-8-sig", errors="replace", newline="") as fh:
                rows = [{"home": r["HomeTeam"].strip(), "away": r["AwayTeam"].strip(), "date": r["Date"], "time": r.get("Time"),
                         "odds": (_f(r.get("AvgH")), _f(r.get("AvgD")), _f(r.get("AvgA"))),
                         "ou25": (_f(r.get("Avg>2.5")), _f(r.get("Avg<2.5")))}
                        for r in csv.DictReader(fh) if r.get("Div") == L["code"]]
    out = []
    for r in rows:
        ko = uk_time(r["date"], r["time"])
        if ko <= now:
            continue
        odds = r["odds"] if all(r["odds"]) else None
        ou = r["ou25"] if r["ou25"] and all(r["ou25"]) else None
        out.append({"home": r["home"], "away": r["away"], "kickoff": ko, "odds": odds, "ou25": ou})
    return sorted(out, key=lambda f: f["kickoff"])


# ----------------------------------------------------------------------- markets
def side_models(allm, ref):
    side = {"ht_share": halftime_share(allm, ref) if any(m.get("hthg") is not None for m in allm) else 0.44}
    for k, (hk, ak, ref_eff) in {"corners": ("hc", "ac", False), "cards": ("hcards", "acards", False), "sot": ("hst", "ast", False)}.items():
        try:
            ms = [m for m in allm if m.get(hk) is not None and m["kickoff"] < ref]
            side[k] = B.CountModel(hk, ak).fit(allm, ref, referee_effect=ref_eff) if len(ms) >= 100 else None
        except Exception:   # not enough data in this league
            side[k] = None
    return side


def markets_for(pr, h, a, side, ou25=None):
    def cm(key, lines, team_lines):
        mdl = side.get(key)
        if not mdl:
            return None
        try:
            return B.count_markets(mdl.predict(h, a), lines, team_lines)
        except Exception:
            return None
    return {
        "goals": goal_markets(pr["M"], pr["lh"], pr["la"], ou25),
        "halftime": halftime_markets(pr["lh"], pr["la"], side["ht_share"]),
        "corners": cm("corners", B.CORNER_LINES, B.CORNER_TEAM_LINES),
        "cards": cm("cards", B.CARD_LINES, B.CARD_TEAM_LINES),
        "sot": cm("sot", B.SOT_LINES, B.SOT_TEAM_LINES),
        "referee": None, "referee_known": False,
    }


# ----------------------------------------------------------------------- helpers
def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def fixture_id(key, f):
    return f"{key}-{f['kickoff']:%Y%m%d}-{slug(f['home'])}-{slug(f['away'])}"


def short_name(t):
    words = re.sub(r"[^A-Za-z ]", "", t).split()
    return (words[0][:3] if len(words) == 1 else "".join(w[0] for w in words[:3])).upper() or t[:3].upper()


def matchday(cur, h, a):
    n = lambda t: sum(1 for m in cur if t in (m["home"], m["away"]))
    return max(n(h), n(a)) + 1


def fit_models(allm, promoted, ref):
    mod = DixonColes(promoted=promoted, **B.SETTINGS).fit(allm, ref)
    long_mod = DixonColes(promoted=promoted, **{**B.SETTINGS, "half_life": B.LONG_HL}).fit(allm, ref)
    usual = {t: (long_mod.att[t], long_mod.dfn[t]) for t in long_mod.teams}
    short_mod = DixonColes(promoted=promoted, prior_ratings=usual, **{**B.SETTINGS, "half_life": B.SHORT_HL, "prior_sd": 0.25}).fit(allm, ref)
    return mod, {"short": short_mod, "model": mod, "long": long_mod}


# ----------------------------------------------------------------------- backtest
def backtest(allm, cur, promoted):
    rows = []
    cur = sorted(cur, key=lambda m: m["kickoff"])
    if not cur:
        return rows
    start = cur[0]["kickoff"] + timedelta(days=21)   # the first weeks use only last season's ratings
    blocks, i = [], 0
    while i < len(cur):
        b0 = cur[i]["kickoff"]
        blk = [m for m in cur[i:] if m["kickoff"] < b0 + timedelta(days=7)]
        i += len(blk)
        if b0 >= start:
            blocks.append((b0, blk))
    for wk, (b0, blk) in enumerate(blocks, 1):
        mod = DixonColes(promoted=promoted, **B.SETTINGS).fit(allm, b0)
        side = side_models(allm, b0)
        for m in blk:
            h, a = m["home"], m["away"]
            if h not in mod.att or a not in mod.att:
                continue
            pr_model = B.predict(mod, h, a)
            pr, used = B.blended(mod, pr_model, m.get("odds_pre"), h, a)
            calls = B.pick_calls(pr, h, a)
            mk_all = markets_for(pr, h, a, side)
            o = B.result_idx(m["hg"], m["ag"])
            mk = B.market_probs(m.get("odds"))
            top, actual = calls["call_score"]["s"], f"{m['hg']}-{m['ag']}"
            rows.append({
                "gw": wk, "kickoff": B.iso(m["kickoff"]), "home": h, "away": a,
                "probs": [B.r3(x) for x in pr["p"]], "pick_score": top, "top3": [s["s"] for s in pr["scores"][:3]],
                "actual": actual, "outcome": o, "correct": int(np.argmax(pr["p"])) == o,
                "exact": top == actual, "most_likely_exact": pr["scores"][0]["s"] == actual,
                "safe": calls["safe"], "safe_hit": B._safe_hit(calls["safe"], h, o) if calls["safe"] else None,
                "in_top3": actual in [s["s"] for s in pr["scores"][:3]],
                "rps": B.r3(B.rps(pr["p"], o)), "market": [B.r3(x) for x in mk] if mk else None,
                "market_correct": (int(np.argmax(mk)) == o) if mk else None, "market_rps": B.r3(B.rps(mk, o)) if mk else None,
                "p_actual_outcome": B.r3(pr["p"][o]), "blend": used, "model_probs": [B.r3(x) for x in pr_model["p"]],
                "model_correct": int(np.argmax(pr_model["p"])) == o, "model_rps": B.r3(B.rps(pr_model["p"], o)),
                "provisional": False, "markets": B.market_backtest_row(m, pr, mk_all, h, a),
            })
    return rows


def strong_record_league(bt):
    """This season's hit rate of each kind of strong pick (no tuning season for these leagues)."""
    out = []
    for rule in B.STRONG_RULES:
        k, cut = rule["key"], rule["min_p"]
        rows = []
        for r in bt:
            p = r["probs"]
            if k == "result":
                rows.append((max(p), int(np.argmax(p)) == r["outcome"]))
            elif k == "dc":
                fav_home = p[0] >= p[2]
                rows.append(((p[0] + p[1]) if fav_home else (p[2] + p[1]), r["outcome"] in ((0, 1) if fav_home else (1, 2))))
            else:
                x = r.get("markets", {}).get("more_" + k)
                if x:
                    rows.append((max(x["p"], 1 - x["p"]), (x["p"] >= 0.5) == x["y"]))
        sel = [hit for p, hit in rows if p >= cut]
        out.append({**rule, "this_n": len(sel), "this_hits": int(sum(sel)), "this_of": len(rows),
                    "last_n": None, "last_hits": None, "last_of": None})
    return out


# ----------------------------------------------------------------------- one league
def build_league(key, L, now, oddset):
    allm = [m for m in load_matches(L)]
    if not allm:
        print(f"  ! {L['name']}: no results file, skipped")
        return None
    cur = [m for m in allm if m["season"] == CURRENT]
    last = {m["home"] for m in allm if m["season"] == SEASONS[-2]}
    fixtures = load_fixtures(L, now)
    season_teams = {m["home"] for m in cur} | {m["away"] for m in cur}
    fixtures = merge_fixtures(fixtures, load_openfootball(L, season_teams, now), now)
    teams = sorted(season_teams | {f["home"] for f in fixtures} | {f["away"] for f in fixtures})
    promoted = set(teams) - last
    mod, mods = fit_models(allm, promoted, now)
    side = side_models(allm, now)
    forms = {t: B.team_form(cur, t, mods) for t in teams if t in mod.att}
    short = {t: short_name(t) for t in teams}
    oddset_events = oddset.get("events", {})

    out_fx = []
    for fx in fixtures:
        h, a = fx["home"], fx["away"]
        if h not in mod.att or a not in mod.att:
            continue
        base_l, mod_l = mods["long"].rates(h, a), mod.rates(h, a)
        pr_model = B.predict(mod, h, a)
        pr, used = B.blended(mod, pr_model, fx["odds"], h, a)
        mk = B.market_probs(fx["odds"])
        f = {
            "fpl_id": fixture_id(key, fx), "gw": fx.get("round") or matchday(cur, h, a), "kickoff": B.iso(fx["kickoff"]), "started": False,
            "time_tbc": bool(fx.get("tbc")),
            "home": h, "away": a, "home_full": h, "away_full": a, "home_short": short[h], "away_short": short[a],
            "probs": [B.r3(x) for x in pr["p"]], "xg": [B.r3(pr["lh"]), B.r3(pr["la"])],
            "model_probs": [B.r3(x) for x in pr_model["p"]], "model_xg": [B.r3(pr_model["lh"]), B.r3(pr_model["la"])],
            "blend_used": used, "blend_model_weight": B.BLEND_MODEL_WEIGHT,
            "scores": pr["scores"], "grid": pr["grid"], "over25": B.r3(pr["over25"]), "btts": B.r3(pr["btts"]),
            "waterfall": {
                "home": {"usual": B.r3(base_l[0]), "form": B.r3(mod_l[0] - base_l[0]), "own_absences": 0.0, "opp_absences": 0.0,
                         "market": B.r3(pr["lh"] - pr_model["lh"]), "final": B.r3(pr["lh"])},
                "away": {"usual": B.r3(base_l[1]), "form": B.r3(mod_l[1] - base_l[1]), "own_absences": 0.0, "opp_absences": 0.0,
                         "market": B.r3(pr["la"] - pr_model["la"]), "final": B.r3(pr["la"])},
            },
            "absences": {s: {"players": [], "fringe": [], "attack_mult": 1.0, "concede_mult": 1.0} for s in ("home", "away")},
            "form": {"home": forms[h], "away": forms[a]},
            "h2h": B.head_to_head(allm, h, a),
            "market": [B.r3(x) for x in mk] if mk else None, "market_odds": fx["odds"],
        }
        f["calls"] = B.pick_calls(pr, h, a)
        f["markets"] = markets_for(pr, h, a, side, fx["ou25"])
        for k, (hk, ak) in {"sot_form": ("hst", "ast"), "corner_form": ("hc", "ac"), "card_form": ("hcards", "acards")}.items():
            f["markets"][k] = {"home": B.team_count_form(cur, h, hk, ak), "away": B.team_count_form(cur, a, hk, ak)}
        f["scorers"] = None
        f["squad"] = None
        f["lineup_base_xg"] = None
        f["picks"] = B.quick_picks(f)
        f["strong"] = B.strong_picks(f)
        for sp in f["strong"]:
            sp["early"] = sp["key"] in ("result", "dc") and not used
        f["odds_as_of"] = None
        ev = oddset_events.get(f"{h}|{a}")
        f["oddset"] = dict(ev) if ev else None
        f["verdict"] = B.verdict(f)
        out_fx.append(f)

    bt = backtest(allm, cur, promoted)
    by_gw = {}
    for r in bt:
        by_gw.setdefault(r["gw"], []).append(r)
    log_path = os.path.join(HERE, f"predictions_log_{key}.json")
    log = json.load(open(log_path, encoding="utf-8")) if os.path.exists(log_path) else {}
    log = B.update_log(log, out_fx, {"current": cur}, now)
    with open(log_path, "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=1)
    live = sorted([e for e in log.values() if e["result"]], key=lambda e: e["kickoff"], reverse=True)
    ratings = sorted([{"team": t, "short": short[t], "attack": B.r3(math.exp(mod.mu + mod.att[t])), "concede": B.r3(math.exp(mod.mu + mod.dfn[t])),
                       "net": forms[t]["level"]["model"], "level_tag": forms[t]["level_tag"], "level_delta": forms[t]["level_delta"]}
                      for t in teams if t in forms], key=lambda r: -r["net"])
    has_stats = side.get("corners") is not None
    last_match = max((m["kickoff"] for m in cur), default=None)
    data = {
        "league": {"key": key, "name": L["name"], "country": L["country"], "has_news": False, "has_stats": has_stats,
                   "has_xg": any(m.get("hxg") is not None for m in cur)},
        "generated_at": B.iso(now),
        "data_as_of": {"results_csv_fetched": B.iso(now), "results_csv_last_match": B.iso(last_match) if last_match else None,
                       "fpl_fetched": None, "odds_fetched": B.iso(now), "odds_updated": None, "fpl_results_added": [],
                       "oddset_url": L.get("oddset") or (oddset.get("competitions") or {}).get(key),
                       "oddset_checked": max((f["oddset"]["checked_at"] for f in out_fx if f.get("oddset") and f["oddset"].get("checked_at")), default=None),
                       "oddset_notes": (oddset.get("notes") or {}).get(key, []) if isinstance(oddset.get("notes"), dict) else []},
        "current_gw": max((f["gw"] for f in out_fx), default=0),
        "gameweeks": sorted({f["gw"] for f in out_fx}),
        "short": short, "full": {t: t for t in teams},
        "model": {"version": B.MODEL_VERSION, **B.SETTINGS, "long_half_life": B.LONG_HL, "short_half_life": B.SHORT_HL,
                  "home_advantage": B.r3(math.exp(mod.home_adv)), "rho": B.r3(mod.rho), "avg_goals": B.r3(math.exp(mod.mu)),
                  "matches_used": mod.n_matches, "promoted": sorted(promoted), "blend_model_weight": B.BLEND_MODEL_WEIGHT,
                  "ht_share": B.r3(side["ht_share"]),
                  "corners_avg": B.r3(side["corners"].league_mean) if side.get("corners") else None,
                  "cards_avg": B.r3(side["cards"].league_mean) if side.get("cards") else None,
                  "sot_avg": B.r3(side["sot"].league_mean) if side.get("sot") else None,
                  "referees_rated": 0, "data_experiments": [], "squad_tests": [], "odds_timing": None},
        "table": B.league_table(cur, teams),
        "ratings": ratings,
        "in_form": [],
        "fixtures": out_fx,
        "track": {
            "backtest": bt[::-1], "backtest_summary": B.summarize_track(bt), "markets_summary": B.summarize_markets(bt),
            "strong_record": strong_record_league(bt), "scorers_summary": None,
            "backtest_by_gw": [{"gw": g, **B.summarize_track(rs)} for g, rs in sorted(by_gw.items())],
            "live": live, "live_pending": sorted([e for e in log.values() if not e["result"]], key=lambda e: e["kickoff"]),
            "live_summary": B.summarize_track([{**e, **e["result"], "market": None, "outcome": e["result"]["outcome"]} for e in live]) if live else None,
        },
        "sources": [{"name": "football-data.co.uk", "url": "https://www.football-data.co.uk/data.php",
                     "what": f"{L['name']} results{', xG, shots, corners, cards' if has_stats else ''} and bookmaker odds, plus the next few days' fixtures with kickoff times and odds. Free CSV downloads.",
                     "fetched": B.iso(now)}] + ([{"name": "openfootball (public domain, CC0)", "url": "https://github.com/openfootball/football.json",
                     "what": "The full season's fixture list, for the coming rounds beyond the next few days. Kickoff times far ahead are often not set yet (shown as time TBC).",
                     "fetched": B.iso(now)}] if L["code"] in OF_CODE else []),
    }
    with open(os.path.join(OUT, f"data_{key}.json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
    s = data["track"]["backtest_summary"]
    print(f"{L['name']}: {len(out_fx)} fixtures, {sum(len(f['strong']) for f in out_fx)} strong picks. "
          f"Backtest {s['correct']}/{s['n']} right, RPS {s['rps']} (bookmakers {s['market_rps']})." if s else f"{L['name']}: {len(out_fx)} fixtures")
    return data


def write_results():
    """Graded predictions of every league in one small file, keyed by fixture id (for the bet log)."""
    res = {}
    paths = [os.path.join(HERE, "predictions_log.json")] + [os.path.join(HERE, f"predictions_log_{k}.json") for k in LEAGUES]
    for p in paths:
        if not os.path.exists(p):
            continue
        for k, e in json.load(open(p, encoding="utf-8")).items():
            if e.get("result"):
                res[str(e.get("fpl_id", k))] = {"home": e["home"], "away": e["away"], "kickoff": e["kickoff"], "result": e["result"]}
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"results.json: {len(res)} graded predictions")


def main():
    offline = "--offline" in sys.argv
    if not offline:
        print("Fetching league data...")
    fetch_all(offline)
    now = datetime.now(timezone.utc)
    oddset = B.load_oddset()
    os.makedirs(OUT, exist_ok=True)
    for key, L in LEAGUES.items():
        try:
            build_league(key, L, now, oddset)
        except Exception as e:   # one league failing must not stop the others
            print(f"  ! {L['name']} failed: {e}")
    write_results()
    B.copy_to_folders(extra=[f"data_{k}.json" for k in LEAGUES] + ["results.json"])


if __name__ == "__main__":
    main()
