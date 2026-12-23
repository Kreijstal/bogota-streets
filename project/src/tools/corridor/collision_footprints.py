"""Build static collision from surveyed outlines and rendered wall sections."""
from collections import defaultdict
import ctypes as C
from ctypes.util import find_library
import importlib.util
import math
from pathlib import Path


class PlanarGeometry:
    def __init__(self):
        name = find_library('geos_c')
        if not name:
            raise RuntimeError('Building collision compilation needs GEOS 3.10 or newer')
        self.lib = C.CDLL(name)
        ptr, integer, number, unsigned = C.c_void_p, C.c_int, C.c_double, C.c_uint
        functions = {
            'initGEOS': (None, ptr, ptr), 'GEOSWKTReader_create': (ptr,),
            'GEOSWKTReader_read': (ptr, ptr, C.c_char_p), 'GEOSGeom_destroy': (None, ptr),
            'GEOSMakeValid': (ptr, ptr), 'GEOSDifference': (ptr, ptr, ptr),
            'GEOSIntersection': (ptr, ptr, ptr), 'GEOSUnion': (ptr, ptr, ptr),
            'GEOSUnaryUnion': (ptr, ptr), 'GEOSisEmpty': (C.c_byte, ptr),
            'GEOSArea': (integer, ptr, C.POINTER(number)), 'GEOSGeomTypeId': (integer, ptr),
            'GEOSGetNumGeometries': (integer, ptr), 'GEOSGetGeometryN': (ptr, ptr, integer),
            'GEOSGetNumInteriorRings': (integer, ptr), 'GEOSGetExteriorRing': (ptr, ptr),
            'GEOSConstrainedDelaunayTriangulation': (ptr, ptr), 'GEOSGeom_getCoordSeq': (ptr, ptr),
            'GEOSCoordSeq_getSize': (integer, ptr, C.POINTER(unsigned)),
            'GEOSCoordSeq_getXY': (integer, ptr, unsigned, C.POINTER(number), C.POINTER(number)),
            'GEOSPolygonize': (ptr, C.POINTER(ptr), unsigned),
            'GEOSPointOnSurface': (ptr, ptr), 'GEOSContains': (C.c_byte, ptr, ptr),
        }
        for symbol, (result, *arguments) in functions.items():
            function = getattr(self.lib, symbol)
            function.restype = result
            function.argtypes = arguments
        self.lib.initGEOS(None, None)
        self.reader = self.lib.GEOSWKTReader_create()

    def read(self, text):
        geometry = self.lib.GEOSWKTReader_read(self.reader, text.encode())
        if not geometry:
            raise ValueError(f'Cannot parse planar geometry: {text[:120]}')
        return geometry

    def polygon(self, outline, holes=()):
        coordinates = []
        for vertices in (outline, *holes):
            closed = list(vertices)
            if closed[0] != closed[-1]:
                closed.append(closed[0])
            coordinates.append('(' + ','.join(f'{x:.7f} {z:.7f}' for x, z in closed) + ')')
        raw = self.read('POLYGON(' + ','.join(coordinates) + ')')
        fixed = self.lib.GEOSMakeValid(raw)
        self.lib.GEOSGeom_destroy(raw)
        if not fixed:
            raise ValueError('Unable to build a valid polygon')
        return fixed

    def area(self, geometry):
        result = C.c_double()
        if not self.lib.GEOSArea(geometry, C.byref(result)):
            raise ValueError('Unable to measure collision polygon')
        return result.value

    def polygons(self, geometry):
        kind = self.lib.GEOSGeomTypeId(geometry)
        if self.lib.GEOSisEmpty(geometry):
            return
        if kind == 3:
            yield geometry
        elif kind in (6, 7):
            for i in range(self.lib.GEOSGetNumGeometries(geometry)):
                yield from self.polygons(self.lib.GEOSGetGeometryN(geometry, i))

    def outline(self, geometry):
        seq = self.lib.GEOSGeom_getCoordSeq(self.lib.GEOSGetExteriorRing(geometry))
        count, x, z = C.c_uint(), C.c_double(), C.c_double()
        self.lib.GEOSCoordSeq_getSize(seq, C.byref(count))
        points = []
        for i in range(count.value - 1):
            self.lib.GEOSCoordSeq_getXY(seq, i, C.byref(x), C.byref(z))
            points.append((x.value, z.value))
        return points

    def convex_parts(self, geometry):
        for polygon in self.polygons(geometry):
            outline = convex_outline(self.outline(polygon))
            if outline and not self.lib.GEOSGetNumInteriorRings(polygon):
                yield outline
                continue
            split = self.lib.GEOSConstrainedDelaunayTriangulation(polygon)
            if not split:
                raise ValueError('Unable to partition a nonconvex building')
            try:
                for part in self.polygons(split):
                    if self.area(part) > .0001:
                        outline = convex_outline(self.outline(part))
                        if outline:
                            yield outline
            finally:
                self.lib.GEOSGeom_destroy(split)


def convex_outline(points):
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
    clean = [point for i, point in enumerate(points) if abs(turn(points[i-1], point, points[(i+1) % len(points)])) > 1e-8]
    if len(clean) < 3:
        return None
    turns = [turn(clean[i-1], point, clean[(i+1) % len(clean)]) for i, point in enumerate(clean)]
    if all(value > 0 for value in turns):
        return clean
    if all(value < 0 for value in turns):
        return list(reversed(clean))
    return None


def polygon_area(points):
    return abs(sum(a[0]*b[1] - b[0]*a[1] for a,b in zip(points,points[1:]+points[:1]))) * .5


def compact_parts(parts):
    """Merge neighboring triangles whenever their union is still convex."""
    parts = [list(map(tuple, part)) for part in parts]
    while True:
        edges = defaultdict(list)
        for i, part in enumerate(parts):
            for a,b in zip(part,part[1:]+part[:1]):
                edges[tuple(sorted((a,b)))].append(i)
        merged, removed = [], set()
        for neighbors in edges.values():
            if len(neighbors) != 2 or any(i in removed for i in neighbors):
                continue
            i,j = neighbors
            points = sorted(set(parts[i] + parts[j]))
            def half(points):
                boundary = []
                for p in points:
                    while len(boundary)>=2:
                        a,b = boundary[-2:]
                        if (b[0]-a[0])*(p[1]-a[1]) > (b[1]-a[1])*(p[0]-a[0]) + 1e-10:
                            break
                        boundary.pop()
                    boundary.append(p)
                return boundary[:-1]
            hull = half(points) + half(reversed(points))
            if abs(polygon_area(hull) - polygon_area(parts[i]) - polygon_area(parts[j])) > .00001:
                continue
            merged.append(hull)
            removed.update((i,j))
        if not merged:
            return parts
        parts = [part for i,part in enumerate(parts) if i not in removed] + merged


def rectangle(min_x, min_z, max_x, max_z):
    return [(min_x,min_z),(max_x,min_z),(max_x,max_z),(min_x,max_z)]


def tile_origin(tile, size):
    return tuple(int(part) * size for part in tile.split('_'))


class SurveyedCollision:
    def __init__(self, source, frame, tiles, legacy_core):
        spec = importlib.util.spec_from_file_location('survey_collision', source / 'src/prep/corridor/build_candelaria_tiles.py')
        survey = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(survey)
        survey.ROOT = source
        survey.TARGET_TILES = {tile: {'osm': f'osm/candelaria_{tile}.osm'} for tile in sorted(tiles)}
        self.survey = survey
        self.nodes, self.ways, self.relations = survey.load_merged_osm(frame)
        self.size = frame['tileMeters']
        self.geometry = PlanarGeometry()
        self.tiles = set(tiles)
        self.legacy = self.geometry.polygon(rectangle(legacy_core[0],legacy_core[2],legacy_core[1],legacy_core[3]))
        self.audit = []

    def rings(self, feature):
        kind, rest = feature.removeprefix('osm-')[0], feature.removeprefix('osm-')[1:]
        if kind == 'w':
            refs, tags = self.ways[rest]
            return [(self.nodes[ref][0],self.nodes[ref][1]) for ref in refs if ref in self.nodes], [], tags
        rid, _, suffix = rest.partition('_')
        members, tags = self.relations[rid]
        def rings_for(role):
            return self.survey.stitch_rings([ref for kind,ref,side in members if kind=='way' and side==role], self.ways,self.nodes)
        return rings_for('outer')[int(suffix or '0')], rings_for('inner'), tags

    def apply(self, tile, physics):
        geom = self.geometry
        destroy = geom.lib.GEOSGeom_destroy
        x, z = tile_origin(tile, self.size)
        for collider in physics:
            if collider['kind'] != 'building':
                continue
            if collider['feature'] == 'osm-w58868750' and collider.get('footprintParts'):
                # The modeled rotunda authors its plinth and separate column footprints.
                continue
            outline, holes, tags = self.rings(collider['feature'])
            outline = self.survey.clean_ring(outline,.15)
            holes = [h for ring in holes if len(h := self.survey.clean_ring(ring,.15))>=3 and abs(self.survey.poly_signed_area(h))>=4]
            if len(outline)<3:
                raise ValueError(f"Missing surveyed outline for {collider['id']}")
            shell=geom.polygon(outline)
            # Include only holes belonging to this outer member of the OSM relation.
            contained=[]
            for h in holes:
                hp=geom.polygon(h); point=geom.lib.GEOSPointOnSurface(hp)
                if geom.lib.GEOSContains(shell,point): contained.append(h)
                destroy(point); destroy(hp)
            shape=geom.polygon(outline,contained) if contained else shell
            if contained: destroy(shell)
            lo_x,hi_x=min(a for a,_ in outline),max(a for a,_ in outline)
            lo_z,hi_z=min(b for _,b in outline),max(b for _,b in outline)
            ix0,ix1=math.floor(lo_x/self.size),math.floor(hi_x/self.size)
            iz0,iz1=math.floor(lo_z/self.size),math.floor(hi_z/self.size)
            missing=[]
            for i in range(ix0,ix1+1):
                for j in range(iz0,iz1+1):
                    if f'{i}_{j}' not in self.tiles: missing.append((i,j))
            for i,j in missing:
                void=geom.polygon(rectangle(i*self.size,j*self.size,(i+1)*self.size,(j+1)*self.size))
                clipped=geom.lib.GEOSDifference(shape,void); destroy(shape); destroy(void); shape=clipped
            # Clip collider ownership at the same rectangle as the original map's visuals.
            outside=geom.lib.GEOSDifference(shape,self.legacy); destroy(shape); shape=outside
            cx,cy,cz=collider['localCenter']; hx,hy,hz=collider['halfExtents']
            box=geom.polygon(rectangle(x+cx-hx,z+cz-hz,x+cx+hx,z+cz+hz))
            shared=geom.lib.GEOSIntersection(shape,box)
            old_empty=max(0.,geom.area(box)-geom.area(shared))
            destroy(shared); destroy(box)
            parts=compact_parts(list(geom.convex_parts(shape)))
            parts=[convex_outline([(round(wx-x,3),round(wz-z,3)) for wx,wz in part]) for part in parts]
            destroy(shape)
            parts=[part for part in parts if part]
            # The shipped rotunda uses a replacement model at a different Y datum.
            if collider['feature'] == 'osm-w58868750':
                parts = []
            collider.pop('footprintXZ', None)
            collider['footprintParts']=parts
            self.audit.append({'tile':tile,'id':collider['id'],'name':tags.get('name'), 'worldXZ':[round(x+cx,2),round(z+cz,2)],'oldBoxOutsideFootprintM2':round(old_empty,2),'convexParts':len(parts)})
