"""
Keeps data/garmin up to date from the Garmin Connect Personal API, instead of exporting by hand.

    python garmin_sync.py --check                 does the key work, and what comes back
    python garmin_sync.py --days 30               fetch the last 30 days and write the files
    python garmin_sync.py --dump-raw out.json     save one raw answer, to read the real field names

Garmin reopened its developer program on 21 October 2026 with a Personal tier: free, one person,
their own data, no application to file. The key is generated in Garmin Connect's settings and
exchanged for an OAuth2 token; Activity, Health and Women's Health are included, Courses, Training
and Golf are not. Delivery is PULL ONLY, so this script asks; nothing is pushed to it.

Two things this cannot do, and it is better to know them before relying on it.

It is not real time. The Libre 3 sends a value to the phone every minute, which is why monitor.py
can poll LibreLinkUp every 60 seconds and hold a reading a minute old. A watch syncs to the phone in
bursts and the phone to Garmin when it gets round to it, so a workout can take minutes or hours to
appear. Asking more often than hourly only burns quota.

It has not been run against the real API. There were no credentials where it was written, so the
request layer is structured but UNVERIFIED: the endpoint paths in ENDPOINTS and the field names in
the three mappings below are what the documentation describes, not what a real answer was seen to
contain. Run --check first, then --dump-raw, and fix the mappings against what actually arrives.
Everything downstream of the mappings is certain, because it was written against load_garmin.py.

How it fits in: the files written here carry the names and the field spellings of the BULK EXPORT,
which is what load_garmin.py reads (`*sleepData.json`, `UDSFile_*.json`,
`*summarizedActivities.json`). The API answers in a different shape, so each record is translated
back into export shape. That way load_garmin.py, finetune_residual.py and every correlation already
built keep working untouched, and this file is the only place that knows the API exists.
"""

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

# data/ is at the repository root, one folder above data_io/
ROOT = Path(__file__).resolve().parent.parent
GARMIN_DIR = ROOT / "data" / "garmin"
# The key lives outside the repository: data/ is gitignored and this one is public.
CREDENTIALS = ROOT / "data" / "garmin_api.json"
TOKEN_CACHE = ROOT / "data" / "garmin_token.json"

API = "https://apis.garmin.com"
TOKEN_URL = "https://connectapi.garmin.com/oauth-service/oauth/token"
# UNVERIFIED: confirm these against the Personal API documentation before trusting a silent result.
ENDPOINTS = {
    "dailies": "/wellness-api/rest/dailies",
    "sleeps": "/wellness-api/rest/sleeps",
    "activities": "/wellness-api/rest/activities",
}
MAX_RANGE_DAYS = 24          # the wellness endpoints refuse a window wider than about this
KJ_PER_KCAL = 4.1868         # load_garmin.py divides activity energy by this, so write kilojoules


class GarminConnect:
    """The Personal API, with the token cached so a run does not ask for a new one every time."""

    def __init__(self, api_key=None, secret=None):
        self.api_key = api_key or os.environ.get("GARMIN_API_KEY")
        self.secret = secret or os.environ.get("GARMIN_API_SECRET")
        if not self.api_key and CREDENTIALS.exists():
            saved = json.loads(CREDENTIALS.read_text(encoding="utf-8"))
            self.api_key = saved.get("api_key")
            self.secret = saved.get("secret")
        if not self.api_key:
            raise SystemExit(
                f"No API key. Put it in {CREDENTIALS} as "
                '{"api_key": "...", "secret": "..."} or set GARMIN_API_KEY. '
                "Never commit it: this repository is public."
            )
        self.token = None

    # -- authentication ---------------------------------------------------
    def _cached_token(self):
        if not TOKEN_CACHE.exists():
            return None
        try:
            saved = json.loads(TOKEN_CACHE.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return None
        if saved.get("expires_at", 0) > datetime.now(timezone.utc).timestamp() + 60:
            return saved.get("access_token")
        return None

    def authenticate(self):
        """Exchange the Personal API key for an OAuth2 access token. The key is never sent to the
        data endpoints: only the token it buys is."""
        self.token = self._cached_token()
        if self.token:
            return self.token
        body = urllib.parse.urlencode({
            "grant_type": "client_credentials",
            "client_id": self.api_key,
            **({"client_secret": self.secret} if self.secret else {}),
        }).encode()
        req = urllib.request.Request(TOKEN_URL, data=body, method="POST", headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                answer = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise SystemExit(f"Garmin refused the key ({e.code}): {e.read().decode()[:300]}")
        self.token = answer.get("access_token")
        if not self.token:
            raise SystemExit(f"No access_token in the answer: {str(answer)[:300]}")
        TOKEN_CACHE.parent.mkdir(parents=True, exist_ok=True)
        TOKEN_CACHE.write_text(json.dumps({
            "access_token": self.token,
            "expires_at": datetime.now(timezone.utc).timestamp() + float(answer.get("expires_in", 3600)),
        }), encoding="utf-8")
        TOKEN_CACHE.chmod(0o600)
        return self.token

    # -- data -------------------------------------------------------------
    def get(self, what, start, end):
        """One window of one endpoint. Times are whole seconds, as the wellness endpoints want."""
        if not self.token:
            self.authenticate()
        query = urllib.parse.urlencode({
            "uploadStartTimeInSeconds": int(start.timestamp()),
            "uploadEndTimeInSeconds": int(end.timestamp()),
        })
        req = urllib.request.Request(f"{API}{ENDPOINTS[what]}?{query}", headers={
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode() or "[]")
        except urllib.error.HTTPError as e:
            detail = e.read().decode()[:300]
            if e.code == 401:
                raise SystemExit("Garmin rejected the token. Delete data/garmin_token.json and retry.")
            raise SystemExit(f"{what} failed ({e.code}): {detail}")

    def fetch(self, what, days):
        """Every record of one endpoint over `days`, walked in windows the API will accept."""
        end = datetime.now(timezone.utc)
        out, cursor = [], end - timedelta(days=days)
        while cursor < end:
            stop = min(cursor + timedelta(days=MAX_RANGE_DAYS), end)
            batch = self.get(what, cursor, stop)
            out.extend(batch if isinstance(batch, list) else [batch])
            cursor = stop
        return out


# -- translation: API shape -> bulk-export shape ---------------------------
# Only the keys load_garmin.py actually reads are produced. The LEFT side is what the export calls
# the field and is certain; the RIGHT side is the API's name for it and is the part to check with
# --dump-raw. A field that is missing comes out as None, which every loader already tolerates.

def sleep_to_export(r):
    return {
        "calendarDate": r.get("calendarDate"),
        "deepSleepSeconds": r.get("deepSleepDurationInSeconds"),
        "lightSleepSeconds": r.get("lightSleepDurationInSeconds"),
        "remSleepSeconds": r.get("remSleepInSeconds") or r.get("remSleepDurationInSeconds"),
        "awakeSleepSeconds": r.get("awakeDurationInSeconds"),
        "sleepScores": {"overallScore": ((r.get("sleepScores") or {}).get("overall") or {}).get("value")
                        if isinstance(r.get("sleepScores"), dict) else None},
        "avgSleepStress": r.get("averageSleepStress") or r.get("avgSleepStress"),
        "averageRespiration": r.get("averageRespirationValue") or r.get("averageRespiration"),
        "sleepEndTimestampGMT": _iso(r.get("startTimeInSeconds"), r.get("durationInSeconds")),
    }


def daily_to_export(r):
    stress_avg, stress_max = r.get("averageStressLevel"), r.get("maxStressLevel")
    return {
        "calendarDate": r.get("calendarDate"),
        # load_daily walks allDayStress.aggregatorList looking for type TOTAL, so it is rebuilt here
        "allDayStress": {"aggregatorList": [{"type": "TOTAL",
                                             "averageStressLevel": stress_avg,
                                             "maxStressLevel": stress_max}]},
        "bodyBattery": {"bodyBatteryStatList": [
            {"bodyBatteryStatType": "HIGHEST", "statsValue": r.get("bodyBatteryChargedValue")},
            {"bodyBatteryStatType": "LOWEST", "statsValue": r.get("bodyBatteryDrainedValue")},
        ]},
        "restingHeartRate": r.get("restingHeartRateInBeatsPerMinute") or r.get("restingHeartRate"),
        "totalSteps": r.get("steps"),
        "activeKilocalories": r.get("activeKilocalories"),
        "totalKilocalories": r.get("activeKilocalories", 0) + (r.get("bmrKilocalories") or 0),
        "moderateIntensityMinutes": r.get("moderateIntensityDurationInSeconds", 0) / 60 or None,
        "vigorousIntensityMinutes": r.get("vigorousIntensityDurationInSeconds", 0) / 60 or None,
    }


def activity_to_export(r):
    start_s = r.get("startTimeInSeconds")
    offset = r.get("startTimeOffsetInSeconds") or 0
    kcal = r.get("activeKilocalories") or 0
    return {
        # load_activities reads startTimeLocal as milliseconds already shifted to local time
        "startTimeLocal": int((start_s + offset) * 1000) if start_s else None,
        "duration": int((r.get("durationInSeconds") or 0) * 1000),
        "activityType": r.get("activityType"),
        "name": r.get("activityName") or r.get("activityType"),
        "avgHr": r.get("averageHeartRateInBeatsPerMinute"),
        "maxHr": r.get("maxHeartRateInBeatsPerMinute"),
        # the export stores energy in kilojoules and load_activities divides by 4.1868, so the
        # kilocalories the API gives have to be multiplied back or every workout reads 4x too small
        "calories": kcal * KJ_PER_KCAL,
        "aerobicTrainingEffect": r.get("aerobicTrainingEffect"),
        "anaerobicTrainingEffect": r.get("anaerobicTrainingEffect"),
    }


def _iso(start_s, duration_s):
    if not start_s:
        return None
    end = datetime.fromtimestamp(start_s + (duration_s or 0), tz=timezone.utc)
    return end.strftime("%Y-%m-%dT%H:%M:%S.0")


def write(folder, sleeps, dailies, activities):
    """Write the three files under the names load_garmin.py globs for."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d")
    written = []
    for name, rows in ((f"api_{stamp}_sleepData.json", sleeps),
                       (f"UDSFile_api_{stamp}.json", dailies),
                       (f"api_{stamp}_summarizedActivities.json", activities)):
        if not rows:
            continue
        path = folder / name
        path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        written.append((path, len(rows)))
    return written


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", type=int, default=30, help="how far back to fetch")
    p.add_argument("--out", default=str(GARMIN_DIR))
    p.add_argument("--check", action="store_true", help="only test the key and show what arrives")
    p.add_argument("--dump-raw", help="save one raw answer to this file and stop")
    args = p.parse_args()

    api = GarminConnect()
    api.authenticate()
    print("Token obtained.\n")

    if args.dump_raw:
        end = datetime.now(timezone.utc)
        raw = {what: api.get(what, end - timedelta(days=7), end) for what in ENDPOINTS}
        Path(args.dump_raw).write_text(json.dumps(raw, indent=1), encoding="utf-8")
        print(f"Raw answers written to {args.dump_raw}. Compare their field names with the three "
              f"mappings in this file and correct the right-hand side where they differ.")
        return

    raw = {what: api.fetch(what, args.days) for what in ENDPOINTS}
    for what, rows in raw.items():
        print(f"  {what:12s} {len(rows):4d} records")
    if args.check:
        for what, rows in raw.items():
            if rows:
                print(f"\n  first {what} record has keys:\n    {sorted(rows[0])}")
        return

    written = write(args.out, [sleep_to_export(r) for r in raw["sleeps"]],
                    [daily_to_export(r) for r in raw["dailies"]],
                    [activity_to_export(r) for r in raw["activities"]])
    for path, n in written:
        print(f"  wrote {n:4d} records to {path}")
    if not written:
        print("  nothing to write: the API returned no records for that window")
        return

    # The point of the translation is that load_garmin.py keeps working, so check that it does
    try:
        from data_io.load_garmin import load_activities, load_daily, load_sleep
        for label, frame in (("sleep", load_sleep(args.out)), ("daily", load_daily(args.out)),
                             ("activities", load_activities(args.out))):
            print(f"  load_garmin reads {len(frame):4d} rows of {label}")
    except Exception as e:                                    # noqa: BLE001
        print(f"  load_garmin could not read what was written: {e}")
        print("  the mappings in this file need correcting against --dump-raw")


if __name__ == "__main__":
    main()
