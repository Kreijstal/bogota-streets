"""Regrade the mapped turns at the Calle 150 pedestrian overpass."""

from collections import defaultdict
import xml.etree.ElementTree as ET

import numpy as np

from busway_layout import replace_faces
from cad_footbridge import clear_end_post, old_supports, rise_fraction
from footbridge_landings import (
    BRIDGE, CURB, DECK, ROAD, SUPPORT, TERRAIN, WALK, add_deck, add_old_approach,
    add_pier, deck_strip, fences, legacy_tail, limit_grid, normals,
)
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import PLAN, Paint, normal2, path_data, unit
from roadside_fixtures import SurfaceIndex, read_glb

TILE = '5_-17'
MARKER = 'calle150Switchbacks'
SPAN = '1343301646'
APPROACHES = (('1370009580', '1370009581', .97), ('1370009578', '1370009579', 1.16))


def survey(osm, project, offset):
    root = ET.parse(osm).getroot()
    ids = {SPAN, *(key for bridge, exit_way, _ in APPROACHES for key in (bridge, exit_way))}
    ways = {w.get('id'): [n.get('ref') for n in w.findall('nd')]
            for w in root.findall('way') if w.get('id') in ids}
    refs = {ref for way in ways.values() for ref in way}
    nodes = {n.get('id'): np.asarray(project((float(n.get('lon')), float(n.get('lat'))))) - offset
             for n in root.findall('node') if n.get('id') in refs}
    for way, exit_way, width in APPROACHES:
        path = ways[way]
        span = ways[SPAN] if ways[SPAN][0] == path[0] else ways[SPAN][::-1]
        if span[0] != path[0] or path[-1] != ways[exit_way][0]:
            raise ValueError(f'Calle 150 approach {way} changed endpoints')
        yield way, np.array([nodes[ref] for ref in path]), nodes[span[1]], width


def ramp_sections(path, top, bottom, width, previous):
    # Every second segment is a level turning platform. Distribute the drop
    # over the four east flights and the two west flights by actual run.
    lengths = path_data(path)[1]
    run = sum(lengths[::2] - 1.8)
    slope = (top - bottom) / run
    if not 0 < slope < .11:
        raise ValueError('Unexpected grade at Calle 150')
    coords, levels = [path[0]], [top]
    for i, (a, b, length) in enumerate(zip(path, path[1:], lengths)):
        flight = i % 2 == 0
        count = int(np.ceil(length / 2.4)) if flight else 1
        start = levels[-1]
        for s in np.linspace(0., length, count + 1)[1:]:
            coords.append(a + (b - a) * (s / length))
            drop = slope * (length - 1.8) * rise_fraction(s, length) if flight else 0.
            levels.append(start - drop)
    coords = np.array(coords)
    across = normals(coords)
    across[0] = normal2(unit(path[0] - previous))
    widths = np.full(len(coords), width)
    widths[0] = 1.65
    return deck_strip(coords, levels, widths, across), slope


def repair_calle150_footbridge(path, osm, size, project, dem, add_accessor, write_glb):
    doc, raw = read_glb(path)
    if MARKER in doc.get('extras', {}):
        return 0, 0
    offset = np.array([int(n) * size for n in TILE.split('_')])
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    parts = doc['meshes'][node['mesh']]['primitives']
    materials = {m['name']: i for i, m in enumerate(doc['materials'])}
    surfaces = {key: SurfaceIndex() for key in {*ROAD, *TERRAIN, *WALK, DECK}}
    source = []
    for part in parts:
        name = doc['materials'][part['material']]['name']
        if name not in surfaces and name not in BRIDGE:
            continue
        v, i = mesh_arrays(doc, raw, part, scale, origin)
        if name in surfaces:
            surfaces[name].add(v[i, :3])
        if name in BRIDGE:
            source.append((part, name, v[i]))
    for surface in surfaces.values():
        surface.finalize()

    def terrain(point):
        return dem(*(point + offset))

    def level(point):
        return terrain(point) + 5.6

    def roads(point):
        return any(len(surfaces[key].heights(point)) for key in ROAD)

    cuts, supports = defaultdict(list), defaultdict(list)
    paint = Paint()
    report = {}
    spans = []
    for wid, line, previous, width in survey(osm, project, offset):
        spans.append((line[0], unit(previous - line[0])))
        if wid == '1370009578':
            # The last cross-span column sits in the lowered east flight.
            # Move its bearing into the open space between the inner flights.
            axis = unit(previous - line[0])
            existing = np.array([153.56, 342.63])
            shift = axis * -3.1
            moved = existing + shift
            if roads(moved) or not len(surfaces[DECK].heights(moved)):
                raise ValueError('Missing Calle 150 bearing seat')
            for _, name, faces in source:
                if name not in (SUPPORT, CURB):
                    continue
                relative = faces[:, :, PLAN] - existing
                selected = (abs(relative @ axis).max(axis=1) < .53)
                selected &= abs(relative @ normal2(axis)).max(axis=1) < 1.56
                selected &= faces[:, :, 1].max(axis=1) > level(existing) - .85
                if name == CURB:
                    selected &= faces[:, :, 1].max(axis=1) < level(existing) - .12
                faces[selected, :, 0] += shift[0]
                faces[selected, :, 2] += shift[1]
                faces[selected, :, 1] += terrain(moved) - terrain(existing)
        for a, b in zip(line, line[1:]):
            direction = unit(b - a)
            start = a if np.array_equal(a, line[0]) else a - direction * 1.88
            end = b if np.array_equal(b, line[-1]) else b + direction * 1.88
            add_old_approach(cuts, np.array([start, end]), (level(start), level(end)), 1.85)
        legacy_tail(cuts, line[-1], unit(line[-1] - line[-2]), level(line[-1]), terrain)
        old_supports(supports, line, level)
        clear_end_post(supports, line[-1], level(line[-1]))
        top = max(surfaces[DECK].heights(line[0]))
        bottom = max(y for key in WALK for y in surfaces[key].heights(line[-1])) + .012
        sections, grade = ramp_sections(line, top, bottom, width, previous)
        if any(roads(p[PLAN]) for p in sections[-1]):
            raise ValueError(f'Calle 150 approach {wid} reaches traffic')
        add_deck(paint, sections)
        fences(paint, sections)
        for row in sections[3:-2:4]:
            center = row.mean(axis=0)
            p = center[PLAN]
            if not any(roads(p + d) for d in ((0., 0.), (.35, 0.), (-.35, 0.), (0., .35), (0., -.35))):
                add_pier(paint, p, terrain(p), center[1] - .15, material=CURB)
        report[wid] = {'landing': line[-1].tolist(), 'maximumGrade': round(float(grade), 4)}

    data = bytearray(raw)
    draws = len(parts)
    delta = 0
    pier_cuts = defaultdict(list)
    limit_grid(cuts, pier_cuts)
    limit_grid(supports, pier_cuts)
    for part, name, faces in source:
        allowed = np.ones(len(faces), dtype=bool)
        # Keep the existing cross-span, including its railings over the
        # descending east return. Both paths overlap in plan at this point.
        for anchor, direction in spans:
            rel = faces[:, :, PLAN] - anchor
            along = rel @ direction
            across = rel @ normal2(direction)
            on_span = (along.min(axis=1) > -.055) & (along.max(axis=1) < 21.)
            on_span &= abs(across).max(axis=1) < 1.77
            if name != DECK:
                on_span &= np.ptp(across, axis=1) < .20
            allowed[on_span] = False
        keep = replace_faces(faces, pier_cuts if name in (CURB, SUPPORT) else cuts, allowed)
        if keep is None:
            if name not in (SUPPORT, CURB):
                continue
            keep = list(faces)
        delta += len(keep) - len(faces)
        if keep:
            append_geometry(doc, data, part, np.asarray(keep).reshape(-1, 8), origin, scale, add_accessor)
        else:
            parts.remove(part)
    for name, faces in paint.parts.items():
        part = {'material': materials[name], 'mode': 4}
        append_geometry(doc, data, part, np.concatenate(faces), origin, scale, add_accessor)
        parts.append(part)
        delta += len(faces)
    doc.setdefault('extras', {})[MARKER] = report
    write_glb(path, doc, compact_views(doc, data))
    return delta, len(parts) - draws
