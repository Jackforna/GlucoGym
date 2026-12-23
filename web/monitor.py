"""
Local glucose monitor: reads the current glucose from LibreLinkUp and shows it in a web page.

The page also has a meal form: it suggests a bolus with the standard bolus calculator and, for
comparison, with the GlucoGym PPO agent (see bolus.py), and can save the meal to data/events.csv.
A third page logs the two things that happen between meals: an insulin correction (or the evening
basal) and the sugar taken for a low. Everything the page writes goes into the same data/events.csv
with the same columns as a hand-typed row, so the training scripts read it without any conversion.

On top of that it forecasts (see forecast.py). Every reading is turned into two to three hours of
predicted glucose, drawn dashed to the right of "now" on the chart. The meal form uses it to show
three ways of dosing the same meal, each with the peak and the low it is predicted to lead to. And
the page speaks first: when the forecast says glucose is going to fall below 75 or climb over 200,
a banner suggests the sugar or the insulin before it happens, which the threshold alarms cannot do
because by the time they fire it is already too late to act in time.

Usage:
    python monitor.py            # real data from LibreLinkUp, open http://localhost:8000
    python monitor.py --demo     # simulated data, to try the page without an account
    python monitor.py --port 8080

Credentials go in a .env file in the project folder (excluded from git):
    LLU_EMAIL=your_follower_account@example.com
    LLU_PASSWORD=your_password
    LLU_REGION=eu        # optional, found automatically after the first login

LibreLinkUp has no official public API: this uses the same unofficial endpoints as the LibreLinkUp
app and open-source projects such as Nightscout. Abbott can change them at any time.
Research tool only: not for treatment decisions.

The monitor only needs the Python standard library; the agent suggestion also needs the project
packages (stable_baselines3), otherwise only the standard calculator is shown. The password never leaves this program: the page only
receives glucose values. The server listens on this computer only, unless --host is changed.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import glucogym.bolus as bolus

# monitor.html sits beside this file; data/ and .env are at the repository root above it
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAGE = os.path.join(HERE, "monitor.html")
EVENTS = os.path.join(ROOT, "data", "events.csv")
ALARMS = os.path.join(ROOT, "data", "alarms.json")
POLL_SECONDS = 60          # LibreLinkUp updates about once a minute: no point asking more often

# Trend arrows as returned by LibreLinkUp
TRENDS = {1: "falling fast", 2: "falling", 3: "stable", 4: "rising", 5: "rising fast"}


def load_env(path=os.path.join(ROOT, ".env")):
    # Minimal .env reader: KEY=value lines, comments with #
    env = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if "=" in line:
                    key, value = line.split("=", 1)
                    env[key.strip()] = value.strip().strip('"').strip("'")
    return {**env, **{k: v for k, v in os.environ.items() if k.startswith("LLU_")}}


class LibreLinkUp:
    def __init__(self, email, password, region=None, version="4.16.0"):
        self.email, self.password = email, password
        self.base = f"https://api-{region}.libreview.io" if region else "https://api.libreview.io"
        self.version = version
        self.token, self.token_expires, self.account_id, self.patient_id = None, 0, None, None

    def _request(self, path, body=None):
        headers = {
            "product": "llu.android", "version": self.version,
            "Accept": "application/json", "Content-Type": "application/json",
            "Cache-Control": "no-cache", "User-Agent": "Mozilla/5.0",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
            headers["Account-Id"] = self.account_id
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, headers=headers,
                                     method="POST" if body is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"LibreLinkUp answered HTTP {e.code} on {path}") from None

    def login(self):
        self.token = None
        res = self._request("/llu/auth/login", {"email": self.email, "password": self.password})
        data = res.get("data") or {}
        if data.get("redirect"):
            # The account lives in another region: log in again there
            self.base = f"https://api-{data['region']}.libreview.io"
            print(f"Account region: {data['region']} (add LLU_REGION={data['region']} to .env to skip this step)")
            return self.login()
        if res.get("status") == 4:
            raise RuntimeError("LibreLinkUp asks to accept new terms: open the LibreLinkUp app, accept, then retry")
        if res.get("status") != 0 or "authTicket" not in data:
            raise RuntimeError("Login failed: check LLU_EMAIL and LLU_PASSWORD in .env")
        self.token = data["authTicket"]["token"]
        self.token_expires = data["authTicket"].get("expires", time.time() + 3600)
        # Newer API versions require the SHA-256 of the user id in every request
        self.account_id = hashlib.sha256(data["user"]["id"].encode()).hexdigest()

    def graph(self):
        if not self.token or time.time() > self.token_expires - 300:
            self.login()
        if not self.patient_id:
            conns = self._request("/llu/connections").get("data") or []
            if not conns:
                raise RuntimeError("No connections: share your Libre data with this LibreLinkUp account first")
            self.patient_id = conns[0]["patientId"]
        return self._request(f"/llu/connections/{self.patient_id}/graph")["data"]


def parse_reading(m):
    # FactoryTimestamp is UTC: converted to this computer's local time
    t = datetime.strptime(m["FactoryTimestamp"], "%m/%d/%Y %I:%M:%S %p").replace(tzinfo=timezone.utc)
    return {"t": t.astimezone().isoformat(timespec="minutes"), "mgdl": float(m["ValueInMgPerDl"])}


def demo_data():
    # Plausible fake day: a smooth curve with two meals, readings every 5 minutes for 12 hours
    now = datetime.now().astimezone().replace(second=0, microsecond=0)
    points = []
    for i in range(144, -1, -1):
        t = now - timedelta(minutes=5 * i)
        h = t.hour + t.minute / 60
        g = 120 + 15 * math.sin(h / 3)
        for meal_hour, rise in ((13.5, 90), (20.3, 60)):
            dt = (h - meal_hour) % 24
            if dt < 5:
                g += rise * (dt / 1.2) * math.exp(1 - dt / 1.2)
        points.append({"t": t.isoformat(timespec="minutes"), "mgdl": round(g + random.gauss(0, 3))})
    last, prev = points[-1]["mgdl"], points[-4]["mgdl"]
    rate = (last - prev) / 15
    trend = 1 if rate < -2 else 2 if rate < -1 else 3 if rate <= 1 else 4 if rate <= 2 else 5
    return points, {**points[-1], "trend": trend}


EVENTS_LOCK = threading.Lock()       # one writer at a time on data/events.csv


def row_rev(row):
    # Fingerprint of a row: an edit is saved only if the row has not changed since the page read it
    return hashlib.sha1(json.dumps(row, sort_keys=True).encode()).hexdigest()[:12]


def read_rows():
    if not os.path.exists(EVENTS):
        return []
    with open(EVENTS, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(rows):
    # Written to a temporary file first, then swapped in: the log is never left half-written
    tmp = EVENTS + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EVENT_COLUMNS, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, EVENTS)


def read_events(since):
    # Meals and boluses from the local event log, to mark them on the chart
    out = []
    for i, row in enumerate(read_rows()):
        try:
            t = datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M").astimezone()
        except (KeyError, ValueError):
            continue
        if t < since or row.get("type") not in ("meal", "bolus", "sugar"):
            continue
        out.append({"id": i, "t": t.isoformat(timespec="minutes"), "type": row["type"],
                    "name": row.get("name", ""), "meal_id": row.get("meal_id") or "",
                    "insulin_U": row.get("insulin_U") or None,
                    **{k: row.get(k) or None for k in ("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g")}})
    return out


EVENT_COLUMNS = ["timestamp", "type", "meal_id", "name", "carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g",
                 "insulin_U", "insulin_type", "glucose_mgdl", "source", "notes"]


def log_meal(req):
    # Appends the meal and the insulin actually taken to data/events.csv (the log used for the LSTM)
    now = datetime.now().replace(second=0, microsecond=0)
    t = now + timedelta(minutes=int(req.get("minutes_to_meal") or 0))
    name = req.get("name") or "meal"
    meal_id = f"{t:%Y-%m-%d}_{name}"
    macros = {k: f"{float(req.get(k) or 0):g}" for k in ("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g")}
    rows = []
    dose = float(req.get("insulin_U") or 0)
    if dose > 0:
        rows.append({"timestamp": f"{now:%Y-%m-%d %H:%M}", "type": "bolus", "meal_id": meal_id,
                     "name": "prebolus" if t > now else "meal bolus", "insulin_U": f"{dose:g}",
                     "insulin_type": "rapid", "glucose_mgdl": req.get("glucose_mgdl") or "",
                     "source": "manual", "notes": "logged from the monitor page"})
    rows.append({"timestamp": f"{t:%Y-%m-%d %H:%M}", "type": "meal", "meal_id": meal_id, "name": name,
                 **macros, "glucose_mgdl": "" if dose > 0 else (req.get("glucose_mgdl") or ""),
                 "source": req.get("source") or "manual",
                 "notes": req.get("notes") or "logged from the monitor page"})
    with EVENTS_LOCK:
        new = not os.path.exists(EVENTS)
        os.makedirs(os.path.dirname(EVENTS), exist_ok=True)
        with open(EVENTS, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=EVENT_COLUMNS, lineterminator="\n")
            if new:
                w.writeheader()
            w.writerows(rows)
    return {"saved": len(rows), "meal_id": meal_id}


SUGAR_NAMES = {"hypo treatment", "snack", "sugar"}


def log_correction(req):
    """Appends one correction to data/events.csv: insulin (rapid or basal) or sugar.

    Same log and same columns as the meals, so a correction entered here is indistinguishable from
    one typed into the file by hand and is picked up by the training scripts without any conversion.
    """
    kind = (req.get("kind") or "").strip()
    if kind not in ("insulin", "sugar"):
        raise ValueError("A correction is either insulin or sugar")
    now = datetime.now().replace(second=0, microsecond=0)
    stamp = _timestamp(req["timestamp"]) if req.get("timestamp") else f"{now:%Y-%m-%d %H:%M}"
    when = datetime.strptime(stamp, "%Y-%m-%d %H:%M")
    if when > now + timedelta(minutes=5):
        raise ValueError("A correction cannot be logged in the future")
    if when < now - timedelta(days=7):
        raise ValueError("That time is more than a week ago: check the date")
    row = {"timestamp": stamp, "glucose_mgdl": _number(req.get("glucose_mgdl"), "glucose", 600),
           "source": "manual", "notes": (req.get("notes") or "").replace("\n", " ").strip()}

    if kind == "insulin":
        dose = _number(req.get("insulin_U"), "insulin", 50)
        if not dose or float(dose) <= 0:
            raise ValueError("Enter how many units you took")
        basal = (req.get("insulin_type") or "rapid") == "long"
        row.update({"type": "basal" if basal else "bolus", "name": "basal" if basal else "correction",
                    "insulin_U": dose, "insulin_type": "long" if basal else "rapid"})
    else:
        carbs = _number(req.get("carbs_g"), "carbohydrates", 300)
        if not carbs or float(carbs) <= 0:
            raise ValueError("Enter how many grams of carbohydrates you took")
        sugars = _number(req.get("sugars_g"), "sugars", 300) or carbs
        if float(sugars) > float(carbs):
            raise ValueError("Sugars cannot be more than the carbohydrates")
        name = (req.get("name") or "hypo treatment").strip()
        row.update({"type": "sugar", "name": name if name in SUGAR_NAMES else "hypo treatment",
                    "carbs_g": carbs, "sugars_g": sugars})

    with EVENTS_LOCK:
        new_file = not os.path.exists(EVENTS)
        os.makedirs(os.path.dirname(EVENTS), exist_ok=True)
        with open(EVENTS, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=EVENT_COLUMNS, lineterminator="\n", extrasaction="ignore")
            if new_file:
                w.writeheader()
            w.writerow(row)
    return {"saved": 1, "line": ", ".join(str(row.get(k, "")) for k in EVENT_COLUMNS if row.get(k, ""))}


MEAL_FIELDS = ["timestamp", "name", "carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g", "source", "notes"]


def get_meal(row_id):
    # A meal with the boluses linked to it by meal_id. Clicking a bolus opens the meal it belongs to.
    rows = read_rows()
    if not 0 <= row_id < len(rows):
        raise ValueError("Event not found: the log may have changed, reload the page")
    row = rows[row_id]
    if row["type"] == "bolus" and row.get("meal_id"):
        meals = [i for i, r in enumerate(rows) if r["type"] == "meal" and r.get("meal_id") == row["meal_id"]]
        if meals:
            row_id, row = meals[0], rows[meals[0]]
    if row["type"] != "meal":
        raise ValueError("This event is not linked to a meal")
    boluses = [{"id": i, "rev": row_rev(r), "timestamp": r["timestamp"], "name": r.get("name", ""),
                "insulin_U": r.get("insulin_U", "")}
               for i, r in enumerate(rows) if r["type"] == "bolus" and r.get("meal_id") and r["meal_id"] == row.get("meal_id")]
    return {"meal": {"id": row_id, "rev": row_rev(row), "meal_id": row.get("meal_id", ""),
                     **{k: row.get(k, "") for k in MEAL_FIELDS}},
            "boluses": boluses}


def _number(value, name, hi):
    if value in ("", None):
        return ""
    v = float(value)
    if not 0 <= v <= hi:
        raise ValueError(f"{name} must be between 0 and {hi}")
    return f"{v:g}"


def _timestamp(value):
    return datetime.strptime(value.replace("T", " ")[:16], "%Y-%m-%d %H:%M").strftime("%Y-%m-%d %H:%M")


def update_meal(req):
    with EVENTS_LOCK:
        rows = read_rows()
        m = req["meal"]
        changes = [(m, "meal")] + [(b, "bolus") for b in req.get("boluses", [])]
        for item, kind in changes:
            i = int(item["id"])
            if not 0 <= i < len(rows) or rows[i]["type"] != kind or row_rev(rows[i]) != item["rev"]:
                raise ValueError("The log changed after the page was opened: go back and open the meal again")
        meal = rows[int(m["id"])]
        meal["timestamp"] = _timestamp(m["timestamp"])
        meal["name"] = (m.get("name") or meal["name"]).strip()
        for k, hi in (("carbs_g", 500), ("sugars_g", 500), ("protein_g", 300), ("fat_g", 300), ("fiber_g", 100)):
            meal[k] = _number(m.get(k), k, hi)
        if meal["carbs_g"] and meal["sugars_g"] and float(meal["sugars_g"]) > float(meal["carbs_g"]):
            raise ValueError("Sugars cannot be more than the carbohydrates")
        meal["source"] = m.get("source") or meal.get("source", "")
        meal["notes"] = (m.get("notes") or "").replace("\n", " ").strip()
        for b in req.get("boluses", []):
            r = rows[int(b["id"])]
            r["timestamp"] = _timestamp(b["timestamp"])
            r["insulin_U"] = _number(b.get("insulin_U"), "insulin", 50)
        write_rows(rows)
    return {"saved": True}


ALARM_DEFAULTS = {
    "urgent_low": {"on": True, "value": 55}, "low": {"on": True, "value": 70},
    "high": {"on": True, "value": 250}, "falling_fast": {"on": True}, "rising_fast": {"on": False},
    "signal_loss": {"on": True, "value": 20}, "repeat_min": 15, "sound": True,
}


def load_alarms():
    a = json.loads(json.dumps(ALARM_DEFAULTS))
    if os.path.exists(ALARMS):
        with open(ALARMS, encoding="utf-8") as f:
            saved = json.load(f)
        for k, v in saved.items():
            if k in a:
                a[k] = {**a[k], **v} if isinstance(a[k], dict) else v
    return a


def save_alarms(req):
    a = load_alarms()
    limits = {"urgent_low": (40, 70), "low": (55, 100), "high": (140, 400), "signal_loss": (10, 120)}
    for k in a:
        if k not in req:
            continue
        if isinstance(a[k], dict):
            a[k]["on"] = bool(req[k].get("on", a[k]["on"]))
            if "value" in a[k] and "value" in req[k]:
                lo, hi = limits[k]
                v = float(req[k]["value"])
                if not lo <= v <= hi:
                    raise ValueError(f"{k.replace('_', ' ')}: the value must be between {lo} and {hi}")
                a[k]["value"] = v
        elif k == "repeat_min":
            a[k] = int(min(120, max(5, float(req[k]))))
        else:
            a[k] = bool(req[k])
    if a["urgent_low"]["value"] >= a["low"]["value"]:
        raise ValueError("The urgent low must be below the low alarm")
    os.makedirs(os.path.dirname(ALARMS), exist_ok=True)
    with open(ALARMS, "w", encoding="utf-8") as f:
        json.dump(a, f, indent=2)
    return a


class Monitor:
    def __init__(self, client=None):
        self.client = client
        self.lock = threading.Lock()
        self.cache, self.cache_time, self.error = None, 0, None

    def get(self):
        with self.lock:
            if self.cache and time.time() - self.cache_time < POLL_SECONDS:
                return self.cache
            try:
                if self.client is None:
                    points, current = demo_data()
                    source = "demo"
                else:
                    data = self.client.graph()
                    points = sorted((parse_reading(m) for m in data.get("graphData", [])), key=lambda p: p["t"])
                    m = data["connection"]["glucoseMeasurement"]
                    current = {**parse_reading(m), "trend": m.get("TrendArrow", 3)}
                    if not points or points[-1]["t"] < current["t"]:
                        points.append({"t": current["t"], "mgdl": current["mgdl"]})
                    source = "LibreLinkUp"
                since = datetime.now().astimezone() - timedelta(hours=12)
                self.cache = {"source": source, "current": {**current, "trend_text": TRENDS.get(current["trend"], "")},
                              "points": points, "events": read_events(since),
                              "fetched": datetime.now().astimezone().isoformat(timespec="seconds"), "error": None}
                self.cache_time = time.time()
            except Exception as e:      # the page keeps showing the last data, with the error
                print(f"Error: {e}")
                if self.client:
                    self.client.token = None
                self.cache = {**(self.cache or {"points": [], "events": [], "current": None}), "error": str(e)}
                self.cache_time = time.time()
            return self.cache


def make_handler(monitor):
    class Handler(BaseHTTPRequestHandler):
        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/api/advice":
                    data = monitor.get()
                    since = datetime.now().astimezone() - timedelta(hours=24)
                    self._json(bolus.advice(req, data.get("current"), data.get("points", []),
                                            read_events(since), int(req.get("minutes_to_meal") or 0),
                                            bool(req.get("exercise_soon"))))
                elif self.path == "/api/settings":
                    self._json(bolus.save_settings(req))
                elif self.path == "/api/log":
                    self._json(log_meal(req))
                    monitor.cache_time = 0       # show the new events on the chart right away
                elif self.path == "/api/meal":
                    self._json(update_meal(req))
                    monitor.cache_time = 0
                elif self.path == "/api/correction":
                    self._json(log_correction(req))
                elif self.path == "/api/alarms":
                    self._json(save_alarms(req))
                else:
                    self.send_error(404)
            except (ValueError, KeyError, TypeError) as e:
                self._json({"error": str(e)}, 400)

        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            if url.path == "/api/settings":
                self._json(bolus.load_settings())
                return
            if url.path == "/api/alarms":
                self._json(load_alarms())
                return
            if url.path == "/api/calibration":
                # Only what is already on disk. Fitting takes about ten seconds and would stall
                # the page; `python -m glucogym.calibration` is what keeps the file current.
                from glucogym.calibration import MAX_AGE_H, cached
                saved = cached()
                live = {"refitting": _fitting["busy"], "fit_error": _fitting["last_error"]}
                if saved:
                    saved = {**saved, "age_h": round((time.time() - saved.get("fitted_at", 0)) / 3600, 1),
                             "stale": (time.time() - saved.get("fitted_at", 0)) / 3600 >= MAX_AGE_H,
                             **live}
                self._json(saved or {"missing": True, **live})
                return
            if url.path == "/api/meal":
                try:
                    self._json(get_meal(int(urllib.parse.parse_qs(url.query)["id"][0])))
                except (ValueError, KeyError) as e:
                    self._json({"error": str(e)}, 400)
                return
            if self.path == "/api/glucose":
                data = monitor.get()
                # The forecast of doing nothing, and the advice that follows from it: computed at
                # every poll so the page can warn before glucose crosses a threshold, not after
                try:
                    import glucogym.forecast as forecast
                    since = datetime.now().astimezone() - timedelta(hours=24)
                    watch = forecast.watch(data.get("current"), data.get("points", []),
                                           read_events(since), bolus.load_settings())
                    if watch:
                        data = {**data, "watch": watch}
                except Exception as e:
                    data = {**data, "watch": {"error": str(e)}}
                body, ctype = json.dumps(data).encode(), "application/json"
            elif self.path in ("/", "/index.html"):
                with open(PAGE, "rb") as f:
                    body, ctype = f.read(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass                         # keep the terminal quiet

    return Handler


# Whether a fit is running right now, so the page can say so instead of showing a stale number
# as if it were current. Written by the one thread below and read by the request handlers.
_fitting = {"busy": False, "last_error": None, "runs": 0}


def _calibration_loop(interval_s=900.0):
    """Keep data/calibration.json current, off the request path.

    The ratios only follow the user if something refits them, and until now nothing did: calibrate()
    was reachable only by running the module by hand, so a page left open served the same numbers
    for as long as it ran. The fitting itself takes ten to fifteen seconds and imports torch, which
    is why it must not happen inside a request -- the first meal logged after a restart would stall
    the page. A daemon thread instead: calibrate() is already a no-op unless the log changed or the
    cache aged past MAX_AGE_H, so this loop costs nothing on the runs where there is nothing to do.
    An exception here must never take the server down, so it is caught, remembered for the page,
    and tried again at the next tick.
    """
    from glucogym.calibration import calibrate
    while True:
        try:
            _fitting["busy"] = True
            calibrate()
            _fitting["last_error"] = None
            _fitting["runs"] += 1
        except Exception as e:                       # a failed fit is not a reason to stop serving
            _fitting["last_error"] = f"{type(e).__name__}: {e}"
            print(f"  calibration: {_fitting['last_error']}")
        finally:
            _fitting["busy"] = False
        time.sleep(interval_s)


def main():
    parser = argparse.ArgumentParser(description="Local glucose monitor connected to LibreLinkUp")
    parser.add_argument("--demo", action="store_true", help="simulated data, no account needed")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1",
                        help="0.0.0.0 to open the page from other devices on the same network")
    parser.add_argument("--no-calibrate", action="store_true",
                        help="do not refit the carb ratios in the background")
    parser.add_argument("--calibrate-every", type=float, default=15.0,
                        help="minutes between checks that the ratios are still current")
    args = parser.parse_args()

    client = None
    if not args.demo:
        env = load_env()
        if not env.get("LLU_EMAIL") or not env.get("LLU_PASSWORD"):
            raise SystemExit("Put LLU_EMAIL and LLU_PASSWORD in a .env file (see the top of monitor.py), "
                             "or use --demo")
        client = LibreLinkUp(env["LLU_EMAIL"], env["LLU_PASSWORD"], env.get("LLU_REGION"),
                             env.get("LLU_VERSION", "4.16.0"))

    if not args.no_calibrate:
        threading.Thread(target=_calibration_loop, args=(args.calibrate_every * 60,),
                         daemon=True).start()     # daemon: Ctrl+C must not wait for a fit to end

    server = ThreadingHTTPServer((args.host, args.port), make_handler(Monitor(client)))
    print(f"Glucose monitor running: open http://localhost:{args.port}  (Ctrl+C to stop)")
    if not args.no_calibrate:
        print(f"  carb ratios refitted in the background, checked every "
              f"{args.calibrate_every:g} min")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
