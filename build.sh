#!/bin/bash
# Makes the map and checks it (make.py), and packs build/MillHollow-<version>.zip, with the same thing unpacked beside it. Needs python3 with numpy.
set -e; cd "$(dirname "$0")"
python3 make.py
rm -rf build; mkdir -p build/mill_hollow; cp -r mod/* build/mill_hollow/; cp LICENSE build/mill_hollow/mill_hollow_license.txt
python3 - <<'P'
import os, tomllib, zipfile
out = 'build/MillHollow-%s.zip' % tomllib.load(open('mod/mod.toml', 'rb'))['version']
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for d, _, files in sorted(os.walk('build/mill_hollow')):
        for f in sorted(files): z.write(os.path.join(d, f), os.path.relpath(os.path.join(d, f), 'build'))
print('packed', out)
P
