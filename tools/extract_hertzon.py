"""Extract top-metal polygons and lumped ports of a planar Hertzon design into hertzon-mom geometry JSON (metres).

Usage: python tools/extract_hertzon.py PROJECT.hzn DESIGN_NAME OUT.json
Only rectangles and polylines in the plane of the topmost conductor are taken; the ground is assumed infinite.
"""
import json
import sys
# needs Hertzon importable (pip install -e path/to/hertzon)
from hertzon.model.expr import Evaluator
from shapely.geometry import Polygon, box, mapping
from shapely.ops import unary_union
proj, name, out = sys.argv[1:4]
s = json.load(open(proj)); d = [x for x in s['designs'] if x['name'] == name][0]
ev = Evaluator(d['variables'])
h = ev.length(d['variables']['h']) if 'h' in d['variables'] else None
shapes, z_of = {}, {}
for o in d['objects']:
    c = o['history'][0]; p = c['props']
    if c['kind'] == 'CreateRectangle' and p.get('Axis') == 'Z':
        x, y, z = ev.point(p['Position']); sx, sy = ev.length(p['XSize']), ev.length(p['YSize'])
        shapes[o['name']] = box(min(x, x+sx), min(y, y+sy), max(x, x+sx), max(y, y+sy)); z_of[o['name']] = z
    elif c['kind'] == 'CreatePolyline':
        pts = ev.points(p['Points']); shapes[o['name']] = Polygon([(a, b) for a, b, _ in pts]); z_of[o['name']] = pts[0][2]
consumed = set()
for o in d['objects']:
    if o['name'] not in shapes: continue
    for op in o['history'][1:]:
        if op.get('suppressed'): continue
        tools = [t.strip() for t in op['props'].get('Tools', '').split(',') if t.strip()]
        if op['kind'] == 'Unite':
            shapes[o['name']] = unary_union([shapes[o['name']]] + [shapes[t] for t in tools])
        elif op['kind'] == 'Subtract':
            for t in tools: shapes[o['name']] = shapes[o['name']].difference(shapes[t])
        if op['props'].get('KeepOriginals', 'False') != 'True': consumed |= set(tools)
cond = set()
for b in d['boundaries']:
    if b['kind'] in ('Perfect E', 'Finite Conductivity'): cond |= set(b['objects'])
zs = max(z_of[n] for n in shapes if n in cond)
metal = unary_union([shapes[n] for n in shapes if n in cond and n not in consumed and abs(z_of[n] - zs) < 1e-9])
ports = []
for e in d['excitations']:
    if e['kind'] != 'Lumped Port': continue
    a = ev.points(e['props']['IntegrationLine'])[0]
    sheet = [o for o in d['objects'] if o['name'] == e['objects'][0]][0]['history'][0]['props']
    ax = sheet['Axis']; w = ev.length(sheet['YSize'] if ax == 'X' else sheet['XSize'])
    ports.append({'name': e['name'], 'ref': [a[0], a[1]], 'axis': ax, 'width': w})
geoms = list(metal.geoms) if metal.geom_type == 'MultiPolygon' else [metal]
json.dump({'h': zs, 'polys': [mapping(g) for g in geoms], 'ports': ports}, open(out, 'w'))
print(name, 'h', zs, 'polys', len(geoms), 'area', metal.area, 'bounds', metal.bounds, 'ports', ports)
