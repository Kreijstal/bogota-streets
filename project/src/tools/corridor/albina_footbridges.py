"""Fit the two short Canal Albina crossings to their mapped bank footways."""

from collections import defaultdict
import xml.etree.ElementTree as ET

import numpy as np

from busway_layout import replace_faces
from footbridge_landings import BRIDGE, CURB, ROAD, SUPPORT, WALK, add_deck, add_old_approach, deck_strip, fences
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import PLAN, Paint, normal2, unit
from roadside_fixtures import SurfaceIndex, read_glb

TILE = '-7_7'
MARKER = 'albinaBankCrossings'
# The order follows each bridge's OSM node order, including both bank paths.
CROSSINGS = {
    '1014152134': ('1014152135', '1014152133'),
    '691825094': ('691825092', '691825093'),
}
WATER = 'water.channel'


def bank_paths(osm, project, offset):
    root = ET.parse(osm).getroot()
    ids = set(CROSSINGS).union(*CROSSINGS.values())
    ways = {w.get('id'): [n.get('ref') for n in w.findall('nd')]
            for w in root.findall('way') if w.get('id') in ids}
    refs = {ref for way in ways.values() for ref in way}
    nodes = {n.get('id'): np.asarray(project((float(n.get('lon')), float(n.get('lat'))))) - offset
             for n in root.findall('node') if n.get('id') in refs}
    for bridge, (left, right) in CROSSINGS.items():
        a, b = ways[bridge]
        if ways[left][-1] != a or ways[right][0] != b:
            raise ValueError(f'Canal Albina footways no longer meet {bridge}')
        yield bridge, np.array([nodes[ways[left][-2]], nodes[a], nodes[b], nodes[ways[right][1]]])


def bridge_faces(faces, material, a, b, dem):
    """Match the original 5.6 m deck, its 14 m extensions and octagonal supports."""
    direction = unit(b - a)
    length = np.linalg.norm(b - a)
    rel = faces[:, :, PLAN] - a
    along = rel @ direction
    side = np.abs(rel @ normal2(direction))
    fits = (side.max(axis=1) < 1.77) & (along.min(axis=1) > -14.05) & (along.max(axis=1) < length + 14.05)
    for i in np.flatnonzero(fits):
        height = np.array([y - dem((x, z)) for x, y, z in faces[i, :, :3]])
        run = np.maximum(0., np.maximum(-along[i], along[i] - length))
        profile = 5.6 - run * ((5.6 - .34) / 14.)
        if material == SUPPORT:
            seats = [0., length]
            if length >= 10:
                seats.append(min(9., length / 2))
            if side[i].max() < .39 and any(abs(along[i] - seat).max() < .39 for seat in seats):
                continue
        # The source placed concrete beam caps on the central pier only.
        depth = .79 if material == CURB and run.max() < .06 else .47
        fits[i] = np.all((height >= profile - depth) & (height <= profile + 1.36))
    return fits


def crossing(paint, cuts, bridge, path, surfaces, terrain):
    first, a, b, last = path
    axis = unit(b - a)
    normal = normal2(axis)
    length = np.linalg.norm(b - a)
    width = 1.65
    # Stay on the mapped footway and stop as soon as the full deck width is
    # dry and the center meets a sidewalk. A bank edge may sit inside the span.
    def seat(start, end):
        for d in np.arange(.35, np.linalg.norm(end - start), .10):
            point = start + unit(end - start) * d
            levels = [y for key in WALK for y in surfaces[key].heights(point)]
            if not levels:
                continue
            if any(len(surfaces[key].heights(point + normal * side))
                   for side in np.linspace(-width, width, 11) for key in (*ROAD, WATER)):
                continue
            return point, max(levels) + .014
        raise ValueError(f'No clear sidewalk landing for Canal Albina bridge {bridge}')

    start, y0 = seat(a, first)
    end, y1 = seat(b, last)
    run = np.linalg.norm(end - start)
    # Clear the modeled concrete canal walls and the water across the full width.
    crest = max(y0, y1)
    wet = []
    for s in np.linspace(.0, run, int(run * 5) + 1):
        for side in np.linspace(-width, width, 7):
            point = start + s / run * (end - start) + side * normal
            for y in surfaces[WATER].heights(point):
                wet.append(s)
                crest = max(crest, y + .30)
            for y in surfaces[CURB].heights(point):
                if abs(y - terrain(point)) < .65:
                    crest = max(crest, y + .025)
    if not wet:
        raise ValueError(f'Canal Albina water absent under bridge {bridge}')
    # A shallow parabolic crown keeps the low canal span on both banks.
    distances = np.linspace(0., run, int(np.ceil(run / 1.7)) + 1)
    t = distances / run
    rise = max(.09, crest - min(y0, y1))
    heights = y0 * (1 - t) + y1 * t + 4 * rise * t * (1 - t)
    grade = np.max(abs(np.diff(heights) / np.diff(distances)))
    if grade > .10 or length > run:
        raise ValueError(f'Unexpected Canal Albina crossing geometry for {bridge}')
    points = start + t[:, None] * (end - start)
    sections = deck_strip(points, heights, np.full(len(points), width))
    # Open only the crest of the canal wall where it would pierce the deck.
    # Keep the lower portion of the wall as the bank seat for the slab.
    add_old_approach(cuts, points, heights, width, depth=.08, rise=.28)
    add_deck(paint, sections)
    fences(paint, sections)
    for left, right in (sections[0], sections[-1]):
        base = np.array([0., .38, 0.])
        face = (left, right, right - base, left - base)
        paint.quad(CURB, *face)
        paint.quad(CURB, *reversed(face))
    return {'landings': [start.tolist(), end.tolist()], 'maximumGrade': round(float(grade), 4)}


def repair_albina_footbridges(path, osm, size, project, dem, add_accessor, write_glb):
    doc, raw = read_glb(path)
    if MARKER in doc.get('extras', {}):
        return 0, 0
    offset = np.array([int(n) * size for n in TILE.split('_')])
    paths = dict(bank_paths(osm, project, offset))
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    parts = doc['meshes'][node['mesh']]['primitives']
    materials = {m['name']: i for i, m in enumerate(doc['materials'])}
    surfaces = {key: SurfaceIndex() for key in {*ROAD, *WALK, WATER, CURB}}
    data = bytearray(raw)
    draws = len(parts)
    delta = 0

    def terrain(point):
        return dem(*(point + offset))

    for part in parts[:]:
        material = doc['materials'][part['material']]['name']
        if material not in surfaces and material not in BRIDGE:
            continue
        vertices, ids = mesh_arrays(doc, raw, part, scale, origin)
        faces = vertices[ids]
        if material in BRIDGE:
            retired = np.zeros(len(faces), dtype=bool)
            for line in paths.values():
                retired |= bridge_faces(faces, material, line[1], line[2], terrain)
            if retired.any():
                delta -= int(retired.sum())
                faces = faces[~retired]
                if not len(faces):
                    parts.remove(part)
                    continue
                append_geometry(doc, data, part, faces.reshape(-1, 8), origin, scale, add_accessor)
        if material in surfaces:
            surfaces[material].add(faces[:, :, :3])
    for surface in surfaces.values():
        surface.finalize()
    paint = Paint()
    cuts = defaultdict(list)
    report = {way: crossing(paint, cuts, way, line, surfaces, terrain) for way, line in paths.items()}
    for part in parts[:]:
        if part['material'] != materials[CURB]:
            continue
        vertices, ids = mesh_arrays(doc, data, part, scale, origin)
        faces = vertices[ids]
        kept = replace_faces(faces, cuts, np.ones(len(faces), dtype=bool))
        if kept is not None:
            delta += len(kept) - len(faces)
            append_geometry(doc, data, part, np.asarray(kept).reshape(-1, 8), origin, scale, add_accessor)
    for material, faces in paint.parts.items():
        part = {'material': materials[material], 'mode': 4}
        append_geometry(doc, data, part, np.asarray(faces).reshape(-1, 8), origin, scale, add_accessor)
        parts.append(part)
        delta += len(faces)
    doc.setdefault('extras', {})[MARKER] = report
    write_glb(path, doc, compact_views(doc, data))
    return delta, len(parts) - draws
