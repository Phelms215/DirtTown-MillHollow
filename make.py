#!/usr/bin/env python3
"""Writes the map Mill Hollow: a flat wooded valley between two mountains, with a swampy hollow in the middle and nothing built on it.
python3 make.py: writes mod/sites/mill_hollow/ (terrain.png and mill_hollow.toml) and preview.png, and checks both. The same numbers every time."""
import math, os, struct, sys, zlib
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = np.random.default_rng(41)
N, BASE, HIGH = 768, 12.0, 150.0                                    # m each way, a point a metre; the field's height; what white in the picture adds
X, Z = np.meshgrid(np.arange(N) + .5, np.arange(N) + .5)
ease = lambda t: (lambda c: c * c * (3 - 2 * c))(np.clip(t, 0, 1))

def noise(size, seed, stretch=1.0):                                 # smooth, about -1..1; size in m
    r = np.random.default_rng(seed); n = int(N / size) + 4; g = r.uniform(-1, 1, (n, n + int(N * stretch / size)))
    u, v = X / size * stretch, Z / size; i, j = u.astype(int), v.astype(int); a, b = ease(u - i), ease(v - j)
    return (g[j, i] * (1 - a) + g[j, i + 1] * a) * (1 - b) + (g[j + 1, i] * (1 - a) + g[j + 1, i + 1] * a) * b

# ---- the ground
mid = 384 + 22 * np.sin(Z / 768 * 5 + .5)                           # the middle of the valley
wide = 152 + 12 * np.sin(Z / 90 + 1) - 70 * ease((150 - Z) / 150)
off = np.abs(X - mid) - wide
up = np.clip(off / 222, 0, 1); west = X < mid
tall = np.where(west, 100, 90) * (1 + .13 * noise(150, 5))
hill = tall * (.35 * up ** 2 + .65 * ease(up * .93 + .02)) * 1.0
hill += up * (1.15 - up) * 20 * noise(95, 7, .45) + np.clip(up * 3, 0, 1) * (2.4 * noise(34, 8) + .4 * noise(12, 9))
hill = np.maximum(hill, 0)
SWAMP = (408, 372)
floor = 3 + .0045 * np.hypot((X - SWAMP[0]) * .7, Z - SWAMP[1]) + .16 * noise(85, 11) + .05 * noise(26, 12) + 20 * ease((140 - Z) / 140)
sx, sz = X - SWAMP[0], Z - SWAMP[1]; turn = np.arctan2(sz, sx)
edge = 40 * (1 + .22 * np.sin(2 * turn + .6) + .13 * np.sin(3 * turn + 2) + .07 * np.sin(5 * turn)); far = np.hypot(sx, sz * .82) / edge
wetness = ease((1.12 - far) / .55)
high = floor + hill - 1.05 * wetness + .22 * noise(9, 14) * wetness
LEVEL = 14.55                                                       # the water in the swamp
SURE = BASE + high

# ---- where things are
ROAD = [(330, 768), (330, 744), (330, 716)]                          # only the way in: it stops where the woods begin
OPEN = (330, 690, 30, 26)                                           # the clearing at its end: middle, half sizes. Room for what a company has brought
IRON = [(222, 312), (219, 322), (221, 332), (224, 340), (222, 348)]; IRON_R, IRON_DEEP = 6, 3      # ironstone at the foot of the west mountain: open to see, and easy to get at
GOLD = [(592, 118), (599, 123), (603, 131), (610, 136), (614, 143)]; GOLD_R, GOLD_DEEP = 1, 2.5      # a thin vein in a crag up the east mountain, far from the road
LOT = (330, 440, 440, 550)                                          # x0, x1, z0, z1: not marked on the map, only checked: flat ground beside the swamp for something big
def to_road(x, z):
    d = np.full(np.shape(x), 1e9)
    for (a, b), (c, e) in zip(ROAD, ROAD[1:]):
        t = np.clip(((x - a) * (c - a) + (z - b) * (e - b)) / ((c - a) ** 2 + (e - b) ** 2), 0, 1); d = np.minimum(d, np.hypot(x - a - t * (c - a), z - b - t * (e - b)))
    return d
gx, gz = np.gradient(SURE, axis=1), np.gradient(SURE, axis=0); slope = np.degrees(np.arctan(np.hypot(gx, gz)))
at = lambda a, x, z: a[min(int(z), N - 1), min(int(x), N - 1)]

# ---- trees: thick everywhere, thinner in a few glades
glade = noise(60, 21) * .6 + noise(23, 22) * .4
trees = []; cells = {}
def free(x, z, r):
    i, j = int(x // 4), int(z // 4); k = 3
    return all((x - a) ** 2 + (z - b) ** 2 > r * r for p in range(i - k, i + k + 1) for q in range(j - k, j + k + 1) for a, b in cells.get((p, q), ()))
dist = to_road(X, Z); depth = LEVEL - SURE
for x, z in R.uniform(3, N - 3, (90000, 2)):
    s, g, wet = at(slope, x, z), at(glade, x, z), at(wetness, x, z) if at(far, x, z) < 1.3 else 0
    if at(dist, x, z) < 10 or s > 43 or np.hypot((x - OPEN[0]) / OPEN[2], (z - OPEN[1]) / OPEN[3]) < 1 or at(depth, x, z) > .22: continue
    r = 5.6 + (3.6 if g > .33 else 0) + (2.6 if wet > .3 else 0) + .7 * R.random()
    if not free(x, z, r): continue
    cells.setdefault((int(x // 4), int(z // 4)), []).append((x, z)); u = R.random()
    kind = ("birch" if u < .72 else "pine") if wet > .15 else "pine" if u < (.86 if at(hill, x, z) > 12 else .5) else "oak" if u > .8 else "birch"
    size = {"pine": R.uniform(.82, 1.32), "birch": R.uniform(.8, 1.2), "oak": R.uniform(.8, 1.15)}[kind] * (.78 if wet > .3 else 1)
    trees.append((x, z, kind, size))

# ---- the rows
rows = []; row = lambda s: rows.append("  " + s); num = lambda v: ("%.2f" % v).rstrip("0").rstrip(".")
def dots(p): return "[" + ", ".join(f"[{num(x)}, {num(z)}, 0]" for x, z in p) + "]"
def stroke(tool, extra, p, r, hard, group): row(f'{{ tool = "{tool}", {extra}x = {num(p[0][0])}, z = {num(p[0][1])}, radius = {num(r)}, hardness = {hard}, points = {dots(p)}, group = "{group}" }},')
say = lambda s: rows.append(f"\n  # ---- {s}")
LAYERS = [("dirt", 7.15), ("gravel", 2), ("dirt", 2.5), ("topsoil", .35)]      # from the bottom up: gravel lies three metres down
say("The size of the map, what it is made of, and the mountains (terrain.png, a point a metre, black 0 m and white %g m over the field)" % HIGH)
row(f'{{ tool = "site_rect", rect = [0, 0, {N}, {N}] }},')
row('{ tool = "site_set", kind = "layers", materials = [' + ", ".join(f'"{m}"' for m, _ in LAYERS) + f'], thicknesses = {[t for _, t in LAYERS]}, densities = {[1.0] * len(LAYERS)}, moistures = {[0] * len(LAYERS)} }},')
row('{ tool = "site_set", kind = "weather", season = "summer", wetness = 0 },')
row(f'{{ tool = "heightmap", id = "row:3", at = [{N // 2}, {N // 2}], sx = {N}, sz = {N}, file = "terrain.png", low = 0, high = {HIGH:g} }},')
row(f'{{ tool = "vegetation", kinds = ["grass"], x = {N // 2}, z = {N // 2}, radius = 560, hardness = 1, slope_max_deg = 45, points = [[{N // 2}, {N // 2}, 0]], group = "Grass" }},')
say("Rock where the mountains are steepest, and stones below it")
steep = np.argwhere((slope > 37) & (X > 12) & (X < N - 12) & (Z > 12) & (Z < N - 12)); R.shuffle(steep); crags = []
for z, x in steep:
    if len(crags) < 46 and all(math.hypot(x - a, z - b) > 26 for a, b in crags): crags.append((float(x), float(z)))
for x, z in crags: stroke("paint", 'material = "rock", thickness = 2.5, density = 1, ', [(x + dx, z + dz) for dx, dz in ((0, 0), (3, 5), (-2, -6))], R.uniform(4, 8), .7, "Rock")
for i, (x, z) in enumerate(crags[:24]):
    s = 1 if x < 384 else -1
    row(f'{{ tool = "rock_brush", x = {num(x + 16 * s)}, z = {num(z)}, half = [0.5, 0.5, 0.5], seed = {900 + i}, radius = 9, hardness = 0.4, strength = 0.08, size_on = true, half_min = 0.25, half_max = 1.1, sink = [0.4, 0.8], moss = 0.4, group = "Stones" }},')
say(f"{len(trees)} trees")
for i, (x, z, k, s) in enumerate(trees): row(f'{{ tool = "tree", x = {num(x)}, z = {num(z)}, species = "{k}", scale = {num(s)}, seed = {i + 1}, group = "Trees" }},')
row('{ tool = "forest_floor", x = 384, z = 384, radius = 0, hardness = 0.5, material = "duff", spacing = 7.2, vary = 0.3, scale = 10, octaves = 2, density = 0.7, hummock_radius = 0.5, hummock_height = 0.12, hummock_fraction = 0.02, '
    'rise_height = 0.1, rise_edge = 0.2, rise_shore = 4, rise_vary = 0.5, rise_scale = 2, road_fade = 6, topsoil = 0.35, scrub = "scrub", scrub_on = 0.4, scrub_band = 0.5, heath = "heath", floor_on = 0.7, floor_band = 0.3, '
    'rocks = 40, rock_half_min = 0.2, rock_half_max = 0.6, rock_sink = [0.4, 0.9], rock_moss = [0.4, 0.8], seed = 7743, slope_max_deg = 40 },')
say(f"The swamp: a hollow a good metre deep, clay under a soft bed, and shallow water up to {LEVEL} m")
wet = [(float(x), float(z)) for z in range(300, 450, 6) for x in range(370, 520, 6) if at(far, x, z) < 1]
stroke("paint", 'material = "clay", thickness = 1.2, density = 1, ', wet, 7, 1, "Swamp")
stroke("paint", 'material = "duff", thickness = 0.5, density = 0.4, ', wet, 6.5, .8, "Swamp")
rim = [(SWAMP[0] + math.cos(a) * f, SWAMP[1] + math.sin(a) * f / .82) for a in np.linspace(0, 2 * math.pi, 60, False) for f in [40 * (1 + .22 * math.sin(2 * a + .6) + .13 * math.sin(3 * a + 2) + .07 * math.sin(5 * a)) * .97]]
stroke("vegetation", 'kinds = ["ditch"], ', rim, 7, .6, "Swamp")
SWAMPROW = (f'{{ tool = "swamp", x = {SWAMP[0]}, z = {SWAMP[1]}, radius = 50, hardness = 0.6, height = {LEVEL}, basin = 0, shore = 0.4, material = "duff", thickness = 0.5, density = 0.4, tussock_radius = 0.5, tussock_height = 0.4, '
            'tussock_fraction = 0.16, sedge = "ditch", sedge_depth = 0.3, scrub = "scrub", seed = 12, group = "Swamp" },')
row(SWAMPROW)
say("The way in from the south: the road of the outside world, and it stops there")
row(f'{{ tool = "road", id = "edit:0", layers = "paved", grade = false, width = 8, margin = 4, smooth = 25, firm = false, points = {[list(p) for p in ROAD]}, group = "Road" }},')
say("Where you start, and the station. Nothing else stands on the map")
row(f'{{ tool = "spawn", machine = "avatar", x = {OPEN[0]}, z = {OPEN[1] + 8}, yaw_deg = 0, group = "Crew" }},')
row(f'{{ tool = "attachment", name = "forward_station", x = {OPEN[0] - 14}, z = {OPEN[1] + 6}, yaw_deg = 90, group = "Station" }},')
say("Ore. Last, so that every row above keeps its number. paint swaps the ground for it, down to `thickness` metres")
stroke("paint", f'material = "rusty_ore", thickness = {IRON_DEEP}, density = 1, ', IRON, IRON_R, .8, "Ore")
stroke("paint", 'material = "rock", thickness = 3.5, density = 1, ', GOLD, 5.5, .7, "Ore")
stroke("paint", f'material = "gold_ore", thickness = {GOLD_DEEP}, density = 1, ', GOLD, GOLD_R, 1, "Ore")

out = 'name = "Mill Hollow"\n# A flat valley between two mountains, thick with trees, and a swampy hollow in the middle. Empty: nothing is built on it. 768 x 768 m. The gold ore comes with this mod (mod.toml), everything else is from the game itself.\n'
out += '# Written by make.py. x and z are metres on the map, y is height. The valley floor lies at about 15 m.\n\nrecipe = [\n' + "\n".join(rows) + "\n]\n"
out += f'''
[site]
byline = "A wooded valley with a swamp in the middle. Clear it, drain it, build on it"
cells = 512
cell_size = 0.25
base = 0.0
materials = ["sand", "gravel", "clay", "dirt", "topsoil", "duff", "moraine", "snow", "ice", "rock", "concrete", "asphalt", "gold_ore", "quartz_gravel", "rusty_ore", "blue_ore_2"]
layers = [
{chr(10).join(f'  {{ material = "{m}", thickness = {t}, density = 1 }},' for m, t in LAYERS)}
]

[field]
spacing = 8
height = {BASE:g}

[avatar]
position = [{OPEN[0]}.0, {OPEN[1] + 8}.0]
yaw = 0
'''
D = "mod/sites/mill_hollow/"; open(D + "mill_hollow.toml", "w").write(out)
def png(file, a, deep):                                             # a: rows of bytes
    chunk = lambda n, b: struct.pack(">I", len(b)) + n + b + struct.pack(">I", zlib.crc32(n + b)); h, w = a.shape[:2]
    open(file, "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", w, h, 16 if deep else 8, 0 if deep else 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + r.tobytes() for r in a), 9)) + chunk(b"IEND", b""))
png(D + "terrain.png", np.round(high / HIGH * 65535).astype(">u2"), True)

# ---- the check, and the picture
bad = 0
def check(ok, what):
    global bad; bad += not ok; print("  ok   " if ok else "  WRONG", what)
import tomllib; d = tomllib.load(open(D + "mill_hollow.toml", "rb"))
def said(tool, *keys): return [tuple(r.get(k) for k in keys) for r in d["recipe"] if r["tool"] == tool]      # what the file says, row by row
def size(file):                                                     # of a grey picture of 16 bits
    b = open(file, "rb").read(26) if os.path.isfile(file) else b""; return struct.unpack(">2I", b[16:24]) if b[:8] == b"\x89PNG\r\n\x1a\n" and b[24:] == b"\x10\0" else None
lot = SURE[LOT[2]:LOT[3], LOT[0]:LOT[1]]; valley = off < 0; dry = valley & (Z > 160)
check(high.min() >= 0 and high.max() < HIGH, f"heights {SURE.min():.1f} to {SURE.max():.1f} m, inside the picture's range")
check(slope.max() < 50, f"steepest {slope.max():.0f} degrees; {100 * (slope > 41).mean():.1f}% over 41")
check(np.percentile(slope[dry], 95) < 4, f"valley floor south of z = 160: 95% under {np.percentile(slope[dry], 95):.1f} degrees")
check(np.ptp(lot) < .9, f"the lot, {LOT[1] - LOT[0]} x {LOT[3] - LOT[2]} m, is level to {np.ptp(lot):.2f} m, {lot.mean():.2f} m high")
water = (depth > 0) & (far < 1.4); check(water.sum() > 1500, f"open water {water.sum()} m2, {depth[water].mean():.2f} m deep on average, {depth[water].max():.2f} at most")
check(not ((depth > 0) & (far >= 1.4)).any(), "nothing else on the map lies lower than that water")
n = np.array([(t[0], t[1]) for t in trees]); onlot = ((n[:, 0] > LOT[0]) & (n[:, 0] < LOT[1]) & (n[:, 1] > LOT[2]) & (n[:, 1] < LOT[3])).sum()
check(7000 < len(trees) < 14000, f"{len(trees)} trees, {len(trees) / 58.98:.0f} a hectare (the game's Valley has 71), {onlot} on the lot")
check(max(abs(np.diff([at(SURE, *(min(v, 767) for v in p)) for p in ROAD]))) < 2, "the road climbs gently")
check(abs(sum(t for _, t in LAYERS) - BASE) < 1e-9 and d["avatar"]["position"] == [OPEN[0], OPEN[1] + 8], "layers and avatar agree")
pictures = said("heightmap", "file", "at", "sx", "sz", "low", "high")
check(pictures == [("terrain.png", [N // 2, N // 2], N, N, 0, HIGH)] and size(D + pictures[0][0]) == (N, N), f"the file has the mountains, from a picture of {N} x {N} points beside it")
check(said("swamp", "x", "z", "height") == [(*SWAMP, LEVEL)], f"the file has the swamp at {SWAMP[0]}, {SWAMP[1]} with its water at {LEVEL} m")
check(said("road", "points", "width") == [([list(p) for p in ROAD], 8)], "the file has the road, from the edge to the woods")
check(said("spawn", "machine", "x", "z", "yaw_deg") == [("avatar", *d["avatar"]["position"], d["avatar"]["yaw"])], "the file puts you down where [avatar] says, and no machine")
check(said("attachment", "name", "x", "z", "yaw_deg") == [("forward_station", OPEN[0] - 14, OPEN[1] + 6, 90)] and not said("machine"), "the file has the station in the clearing, and nothing else that stands there")
check(said("tree", "x", "z", "species", "scale", "seed") == [(float(num(x)), float(num(z)), k, float(num(s)), i + 1) for i, (x, z, k, s) in enumerate(trees)], f"the file has all {len(trees)} trees, each as it was planned")
sites, known = tomllib.load(open("mod/mod.toml", "rb"))["site_edit"], d["site"]["materials"]
brought = [m["name"] for e in sites for m in tomllib.loads(e["append"])["material"]]
check(len(known) <= 16 and len(set(known)) == len(known) and brought == ["gold_ore"] and all(r["material"] in known for r in d["recipe"] if r["tool"] == "paint"), f"{len(known)} materials, no more than the game takes; gold_ore comes with mod.toml, and every painted one is in the list")
for name, p, r, deep, price in (("iron", IRON, IRON_R, IRON_DEEP, 200), ("gold", GOLD, GOLD_R, GOLD_DEEP, tomllib.loads(sites[0]["append"])["material"][0]["price"])):
    m2 = 2 * r * sum(math.dist(a, b) for a, b in zip(p, p[1:])) + math.pi * r * r; s = [at(slope, x, z) for x, z in p]
    check(max(s) < 32 and min(at(far, x, z) for x, z in p) > 1.5, f"{name}: about {m2 * deep:.0f} m3, {m2 * deep * 3:.0f} t, worth {m2 * deep * 3 * price / 1000:.0f} thousand at most, on a slope of up to {max(s):.0f} degrees, {min(at(SURE, x, z) for x, z in p):.0f} to {max(at(SURE, x, z) for x, z in p):.0f} m high")
img = np.zeros((N, N, 3)) + (104, 134, 66); img *= np.clip(1 - .55 * gx - .35 * gz, .4, 1.5)[..., None]
for x, z, k, s in trees: c = {"pine": (38, 84, 46), "birch": (150, 176, 88), "oak": (74, 120, 44)}[k]; q = 2; img[max(int(z) - q, 0):int(z) + q + 1, max(int(x) - q, 0):int(x) + q + 1] = np.array(c) * np.clip(1 - .55 * at(gx, x, z) - .35 * at(gz, x, z), .4, 1.5)
img[(dist < 4)] = (62, 62, 66); img[water] = (62, 112, 160)
for p, r, c in ((IRON, IRON_R, (168, 69, 33)), (GOLD, 4, (240, 190, 40))):
    for a, b in zip(p, p[1:]):
        for t in np.linspace(0, 1, 12): x, z = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t; img[np.hypot(X - x, Z - z) < r] = c
for x0, x1, z0, z1 in (LOT,): img[z0, x0:x1] = img[z1, x0:x1] = img[z0:z1, x0] = img[z0:z1, x1] = (255, 236, 150)
png("preview.png", np.clip(img, 0, 255).astype(np.uint8), False)
sys.exit(bool(bad))
