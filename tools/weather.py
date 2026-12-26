"""오늘 하루의 전 세계 기온을 모아 today.json을 만든다.
지구본 색과 도시: NOAA GFS. 도시의 "지금": 가까운 공항 관측(METAR), 없으면 예보 모델.
사용: python weather.py 출력파일   (필요: numpy, eccodes)"""
import sys, os, json, base64, gzip, csv, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np, eccodes

B = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.%s/%02d/atmos/gfs.t%02dz.pgrb2.0p25.f%03d'
H = timedelta(hours=1)

def get(url, rng=None):
    for k in range(4):
        try:
            r = urllib.request.Request(url, headers={'Range': rng} if rng else {})
            with urllib.request.urlopen(r, timeout=40) as f: return f.read()
        except Exception:
            if k == 3: raise
            time.sleep(2 * k + 1)

def url(run, h): return B % (run.strftime('%Y%m%d'), run.hour, run.hour, h)

def fields(run, h, names):
    """필요한 항목만 잘라 받는다. 결과: 위도 -90~90, 경도 -180~179.75 (0.25도)"""
    u = url(run, h); L = [l.split(':') for l in get(u + '.idx').decode().splitlines()]; out = []
    for n in names:
        i = next(i for i, l in enumerate(L) if ':'.join(l[3:5]) == n)
        end = next((int(l[1]) - 1 for l in L[i:] if int(l[1]) > int(L[i][1])), '')
        g = eccodes.codes_new_from_message(get(u, f'bytes={L[i][1]}-{end}'))
        a = eccodes.codes_get_values(g).reshape(721, 1440); eccodes.codes_release(g)
        out.append(np.roll(a[::-1], 720, 1).astype('f4'))
    return out

def es(T): return 6.112 * np.exp(17.62 * T / (243.12 + T))
def tw(T, Td, P):
    e = es(np.minimum(Td, T)); lo = np.minimum(Td, T) - 1.; hi = T + 0.
    for _ in range(14):
        m = (lo + hi) / 2; c = es(m) - 6.65e-4 * P * (T - m) > e; hi = np.where(c, m, hi); lo = np.where(c, lo, m)
    return (lo + hi) / 2
def crit(T): return np.interp(T, [40, 44.04, 47.48, 50.57, 60], [30.58, 27.82, 27.12, 25.75, 21.6])
def margin(T, Td, P): return crit(T) - tw(T, Td, P)

def airports(C, now):
    """도시 번호 -> 35km 안, 높이 차 150m 이내 공항에서 90분 안에 잰 기온"""
    L = gzip.decompress(get('https://aviationweather.gov/data/cache/metars.cache.csv.gz')).decode('utf8', 'replace').splitlines()
    k = next(i for i, l in enumerate(L) if l.startswith('raw_text')); P = []
    for r in csv.DictReader(L[k:]):
        try:
            age = (now - datetime.fromisoformat(r['observation_time'].replace('Z', '+00:00'))).total_seconds()
            if -600 < age < 5400: P.append([float(r[n]) for n in ('latitude', 'longitude', 'elevation_m', 'temp_c')])
        except (ValueError, TypeError, KeyError): pass
    A = np.array(P); o = {}
    for i, c in enumerate(C):
        la, lo, el = map(float, c[2:5]); d = 111 * np.hypot(A[:, 0] - la, (A[:, 1] - lo) * np.cos(np.radians(la)))
        d = np.where(abs(A[:, 2] - el) < 150, d, 1e9); j = d.argmin()
        if d[j] < 35: o[i] = A[j, 3]
    return o

def main(dst):
    now = datetime.now(timezone.utc); t0 = now.replace(minute=0, second=0, microsecond=0)
    run = t0.replace(hour=t0.hour // 6 * 6)
    for _ in range(6):                       # 끝까지 올라온 가장 최근 발표
        try: urllib.request.urlopen(url(run, 36) + '.idx', timeout=20).close(); break
        except Exception: run -= 6 * H
    else: sys.exit('no recent GFS run')
    hrs = [t0 + k * H for k in range(-24, 25)]
    def src(t):                              # 지난 시각은 그때 발표의 첫 몇 시간, 앞으로는 최신 예보
        c = min(run, t.replace(hour=t.hour // 6 * 6)); return c, round((t - c) / H)
    P, Z, LD = fields(run, 6, ['PRES:surface', 'HGT:surface', 'LAND:surface'])

    # 1.5도 격자(주변 3x3 평균)
    I = np.arange(121) * 6; J = np.arange(240) * 6
    def small(a): return sum(a[np.clip(I + i, 0, 720)][:, (J + j) % 1440] for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9
    # 도시: 가장 가까운 육지 칸, 해발 차이는 100m당 0.65도로 보정
    C = [l.split(',') for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cities.csv'), encoding='utf8').read().splitlines() if l]
    ci, cj, dz = [], [], []
    for *_, la, lo, el in C:
        la, lo, el = float(la), float(lo), float(el); y, x = (la + 90) * 4, (lo + 180) * 4; k = max(np.cos(np.radians(la)), .02)
        cand = [(np.hypot(i - y, (j - x) * k), i, j % 1440) for i in range(max(0, int(y) - 1), min(720, int(y) + 2) + 1) for j in range(int(x) - 1, int(x) + 3)]
        land = [c for c in cand if LD[c[1], c[2]] >= .5 and c[0] < 1.6]; _, i, j = min(land or cand)
        ci.append(i); cj.append(j); dz.append((Z[i, j] - el) * .0065 if land else 0)
    ci, cj, dz = map(np.array, (ci, cj, dz))
    def job(t):
        T, D = fields(*src(t), ['TMP:2 m above ground', 'DPT:2 m above ground']); T = T - 273.15; D = D - 273.15
        return small(T), small(D), T[ci, cj] + dz, D[ci, cj] + dz
    with ThreadPoolExecutor(12) as ex: R = list(ex.map(job, hrs))
    gT, gD, cT, cD = [np.array(x) for x in zip(*R)]

    # 경도로 정한 그곳 시간의 오늘 0시~24시만 쓴다
    def day(lon):
        o = np.round(np.asarray(lon) / 15).astype(int); s = -((t0.hour + o) % 24)
        k = np.arange(-24, 25)[:, None]; return (k >= s) & (k < s + 24)
    def stat(T, D, P, m):
        A = np.where(m, T, np.nan); M = np.where(m, margin(T, D, P), np.nan)
        return np.nanmax(A, 0), np.nanmean(A, 0), np.nanmin(A, 0), np.nanmin(M, 0)
    lonG = np.arange(240) * 1.5 - 180
    G = np.array(stat(gT, gD, small(P)[None] / 100, day(lonG)[:, None, :]))
    S = np.array(stat(cT, cD, P[ci, cj][None] / 100, day([float(c[3]) for c in C])))
    if not (np.isfinite(G).all() and np.isfinite(S).all() and G[0].max() < 65 and G[2].min() > -95): sys.exit('bad values')
    w = np.cos(np.radians(np.arange(121) * 1.5 - 90)); mean = float((G[1].mean(1) * w).sum() / w.sum())
    V = np.c_[S.T, cT[24]]
    try: obs = airports(C, now)
    except Exception as e: obs = {}; print('no airport data:', type(e).__name__)
    for i, v in obs.items():
        if abs(v - V[i, 4]) < 12: V[i, 4] = v; V[i, 0] = max(V[i, 0], v); V[i, 2] = min(V[i, 2], v)
    print('airports', len(obs))
    o = {'t': now.strftime('%Y-%m-%dT%H:%MZ'), 'run': run.strftime('%Y-%m-%dT%HZ'), 'mean': round(mean, 1),
         'c': np.round(V, 1).tolist(),
         'g': base64.b64encode(np.round(G * 10).astype('<i2').tobytes()).decode()}
    json.dump(o, open(dst, 'w'), separators=(',', ':'))
    print(o['t'], 'run', o['run'], 'mean', o['mean'], 'range', G[2].min().round(1), G[0].max().round(1), 'cities', len(C))

if __name__ == '__main__': main(sys.argv[1])
