"""Backfill recent hourly history so the hourly forecast works immediately.

The hourly model needs the last 25 complete hours for a location. A new device
has none, so this fills past hours from the Open-Meteo air-quality API — the
same pollutant set and units (µg/m³) the model was trained on.

Only hours *before* the first live reading for each device/location are filled,
so real sensor data is never overwritten or mixed.

Usage:
    .venv/bin/python seed_history.py                 # all 4 locations, 48 h
    .venv/bin/python seed_history.py --city Tungi --hours 72
"""
import argparse, os, sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

DB_PATH = os.environ.get('ATMOS_DB_PATH', 'atmos_live.db')
TZ = ZoneInfo('Asia/Dhaka')
POLLUTANTS = ['pm2_5', 'pm10', 'carbon_monoxide', 'nitrogen_dioxide', 'sulphur_dioxide', 'ozone']
# Same coordinates as the training notebook (CELL 2 — CITY_COORDS)
CITY_COORDS = {'Dhaka': (23.8103, 90.4125), 'Azimpur': (23.7290, 90.3860),
               'Paltan': (23.7330, 90.4150), 'Tungi': (23.8950, 90.4040)}


def fetch_hourly(lat, lon, hours):
    days = min(92, hours // 24 + 1)
    r = requests.get('https://air-quality-api.open-meteo.com/v1/air-quality', timeout=30, params={
        'latitude': lat, 'longitude': lon, 'hourly': ','.join(POLLUTANTS),
        'past_days': days, 'forecast_days': 1, 'timezone': 'Asia/Dhaka',
    })
    r.raise_for_status()
    return r.json()['hourly']


def seed(conn, device_id, city, hours):
    now_hour = datetime.now(TZ).replace(minute=0, second=0, microsecond=0)
    start_ts = now_hour.timestamp() - hours * 3600
    (earliest,) = conn.execute('SELECT MIN(ts) FROM samples WHERE device_id=? AND location=?',
                               (device_id, city)).fetchone()
    # Only fill hours before anything already stored (live readings or an earlier seed).
    end_ts = min(now_hour.timestamp(), earliest // 3600 * 3600) if earliest else now_hour.timestamp()
    # samples is UNIQUE(device_id, ts) without location, so give each city its own
    # second within the hour; the API averages per hour, so this has no effect.
    offset = list(CITY_COORDS).index(city)

    h = fetch_hourly(*CITY_COORDS[city], hours)
    rows = []
    for i, t in enumerate(h['time']):
        ts = datetime.fromisoformat(t).replace(tzinfo=TZ).timestamp()
        vals = [h[p][i] for p in POLLUTANTS]
        if start_ts <= ts < end_ts and all(v is not None for v in vals):
            rows.append((device_id, city, ts + offset, *vals))
    cur = conn.executemany('INSERT OR IGNORE INTO samples VALUES(?,?,?,?,?,?,?,?,?)', rows)
    conn.commit()
    print(f'{city:8s}: {cur.rowcount} hours added '
          f'({datetime.fromtimestamp(start_ts, TZ):%b %d %H:%M} → {datetime.fromtimestamp(end_ts, TZ):%b %d %H:%M})')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='device1')
    ap.add_argument('--city', choices=list(CITY_COORDS), help='default: all locations')
    ap.add_argument('--hours', type=int, default=48)
    a = ap.parse_args()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("CREATE TABLE IF NOT EXISTS samples(device_id TEXT, location TEXT, ts REAL, pm2_5 REAL, pm10 REAL, carbon_monoxide REAL, nitrogen_dioxide REAL, sulphur_dioxide REAL, ozone REAL, UNIQUE(device_id, ts))")
    for city in ([a.city] if a.city else CITY_COORDS):
        seed(conn, a.device, city, a.hours)
