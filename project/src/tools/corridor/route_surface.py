"""Repair isolated gaps in the paved surface under the surveyed route."""
import math
import re
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np

from clean_mesh import packed_array
from collision_footprints import PlanarGeometry
from intersection_surfaces import area, bins, intersection, remove_covered, road_masks
from roadside_fixtures import read_glb, SurfaceIndex

HALF_LANE = 1.57
SHARED_PAVEMENT = ((124., -1620., 55.), (2269., -4682., 47.))
OSM_LANE = re.compile(r'-way-(\d+)(?:-rev)?-\d+$')
PLAN = [0, 2]
ROUTE_ALIGNMENT = math.cos(math.radians(30))


class RouteSurfaceSurvey:
    """Use mapped, directed carriageways to distinguish grade-separated routes."""

    def __init__(self, osm, packets, size):
        sections = defaultdict(list)
        for tile, packet in packets.items():
            path = osm / f'candelaria_{tile}.osm'
            lanes = [(lane, match[1]) for lane in packet['lanes']
                     if lane['kind'] in ('bus-lane', 'traffic-lane') and (match := OSM_LANE.search(lane['id']))]
            if not lanes or not path.is_file():
                continue
            ways = {way.get('id'): {tag.get('k'): tag.get('v') for tag in way.findall('tag')}
                    for way in ET.parse(path).getroot().findall('way')}
            offset = np.array([int(value) * size for value in tile.split('_')])
            for lane, way in lanes:
                tags = ways.get(way)
                if tags is None:
                    continue
                layer = tags.get('layer', '0')
                separated = (any(tags.get(key, 'no') not in ('no', '0', 'false') for key in ('bridge', 'tunnel'))
                             or (layer.lstrip('-').isdigit() and int(layer) != 0))
                count = tags.get('lanes', '')
                count = max(1, int(count)) if count.isdecimal() else 1
                # The bus lane is the mapped carriageway axis. The other
                # traffic lanes already carry their individual lateral offsets.
                half_width = 1.9 * count if lane['kind'] == 'bus-lane' else 1.7
                points = np.asarray(lane['localCenterline'])[:, PLAN] + offset
                for start, end in zip(points, points[1:]):
                    delta = end - start
                    length = np.linalg.norm(delta)
                    if length < .2:
                        continue
                    row = (start, delta / length, length, half_width, separated)
                    for key in bins(np.minimum(start, end) - half_width, np.maximum(start, end) + half_width):
                        sections[key].append(row)
        self.sections = {key: tuple(map(np.asarray, zip(*rows))) for key, rows in sections.items()}

    def permits_ground_fill(self, a, b):
        middle = (a[PLAN] + b[PLAN]) / 2
        nearby = self.sections.get(next(bins(middle, middle)))
        if nearby is None:
            return True
        start, axis, length, half_width, separated = nearby
        direction = b[PLAN] - a[PLAN]
        distance = np.linalg.norm(direction)
        if distance < .2:
            return True
        offset = middle - start
        along = np.clip(np.sum(offset * axis, axis=1), 0, length)
        lateral = np.linalg.norm(offset - along[:, None] * axis, axis=1)
        matches = (axis @ direction >= ROUTE_ALIGNMENT * distance) & (lateral <= half_width)
        return not np.any(matches & separated) or np.any(matches & ~separated)


def footprint_sections(tracks, packets, size, *, shared_pavement=False, osm=None):
    by_tile = defaultdict(list)
    survey = RouteSurfaceSurvey(osm, packets, size) if osm is not None and not shared_pavement else None
    for track in tracks:
        centers = np.asarray(track[:,1:4], dtype=float)
        tangents = np.gradient(centers[:, [0,2]], axis=0)
        lengths = np.linalg.norm(tangents, axis=1)
        normal = tangents[:, [1,0]] * (1.,-1.) / np.maximum(lengths[:,None], .01)
        for i, (a, b) in enumerate(zip(track, track[1:])):
            kinds = {a[4], b[4]}
            elevated = 'bridge.join' in kinds and kinds <= {'bridge.join','bridge.deck'}
            excluded = kinds & {'legacy', 'unmapped', 'bridge.deck', 'bridge.join'}
            if shared_pavement:
                if excluded or not any(math.hypot((a[1] + b[1]) / 2 - x, (a[3] + b[3]) / 2 - z) < radius
                                       for x, z, radius in SHARED_PAVEMENT):
                    continue
            elif not elevated and ('ground' not in kinds or excluded):
                continue
            j = i + 1
            station = float(a[0])
            p, q = centers[i], centers[j]
            n, m = normal[i], normal[j]
            if np.linalg.norm(q-p) < .20 or np.linalg.norm(n-m) > .88:
                continue
            if not elevated and survey is not None and not survey.permits_ground_fill(p, q):
                continue
            half_width = 2.12 if shared_pavement else HALF_LANE
            quad = np.asarray([p+np.array((n[0],0,n[1]))*half_width,
                               q+np.array((m[0],0,m[1]))*half_width,
                               q-np.array((m[0],0,m[1]))*half_width,
                               p-np.array((n[0],0,n[1]))*half_width])
            lo,hi = quad.min(axis=0),quad.max(axis=0)
            for x in range(math.floor(lo[0]/size),math.floor(hi[0]/size)+1):
                for z in range(math.floor(lo[2]/size),math.floor(hi[2]/size)+1):
                    tile = f'{x}_{z}'
                    if tile in packets:
                        local = quad - (x*size,0,z*size)
                        by_tile[tile].append((station, local.tolist(), elevated))
    return by_tile


def fix_route_gaps(path, sections, size, add_accessor, write_glb, *, repair='route'):
    if repair == 'deck':
        sections = [section for section in sections if section[2]]
    if not sections:
        return 0, 0
    doc,data=read_glb(path)
    key = {'route': 'routeGapFaces', 'deck': 'rejoinedDeckFaces', 'lane': 'sharedBuswayFaces', 'continuous': 'repairedLaneGaps'}[repair]
    if doc.get('extras', {}).get(key):
        return 0, 0
    node=doc['nodes'][0]
    origin=np.asarray(node['translation'])
    scale=np.asarray(node['scale'])
    mesh=doc['meshes'][node['mesh']]
    before_paved=[]
    terrain=SurfaceIndex()
    keep = {'road.busway', 'bridge.deck', 'ground.pavement'}
    if repair != 'lane':
        keep |= {'road.trunk', 'road.asphalt'}
    for primitive in mesh['primitives']:
        kind=doc['materials'][primitive['material']]['name']
        if kind not in keep:
            continue
        pos=packed_array(doc,data,primitive['attributes']['POSITION'])*scale+origin
        idx=packed_array(doc,data,primitive['indices']).reshape(-1,3)
        faces=pos[idx]
        if kind=='ground.pavement':
            terrain.add(faces)
        else:
            before_paved.append(faces)
    if not before_paved:
        return 0, 0
    terrain.finalize()
    cutters,grid=road_masks(np.concatenate(before_paved),-.18,.20)
    block=np.asarray([[1,0,0,0],[-1,0,0,size],[0,0,1,0],[0,0,-1,size]],dtype=float)
    geos=PlanarGeometry()
    built=defaultdict(list)
    for station,corners,elevated in sections:
        corners=np.asarray(corners,dtype=float)
        for point in corners:
            # Stay above the existing surveyed terrain through changes of slope.
            heights=terrain.heights(point[[0,2]])
            surface = max((h for h in heights if abs(h-point[1])<.44),default=point[1]-.12)
            point[1] = max(point[1] + (.024 if repair == 'lane' else 0.), surface + .11)
        v=np.column_stack([corners, np.tile([0.,1.,0.],(4,1)),
                           np.array([[0,station/9],[0,(station+4)/9],
                                     [1,(station+4)/9],[1,station/9]])])
        added=[]
        for corners in (v[[0,1,2]],v[[0,2,3]]):
            poly=intersection(list(corners),block)
            if len(poly)<3:
                continue
            for i in range(1,len(poly)-1):
                face=np.asarray([poly[0],poly[i],poly[i+1]])
                if not elevated and not len(terrain.heights(face[:,[0,2]].mean(axis=0))):
                    continue
                n=np.cross(face[1,:3]-face[0,:3],face[2,:3]-face[0,:3])
                if abs(n[1])<.001:
                    continue
                if n[1]<0:
                    face=face[[0,2,1]]
                    n=-n
                face[:,3:6]=n/np.linalg.norm(n)
                shape=face[:,[0,2]]
                lo,hi=shape.min(axis=0),shape.max(axis=0)
                y0,y1=face[:,1].min(),face[:,1].max()
                ids={k for cell in bins(lo,hi) for k in grid.get(cell,())}
                covered=[]
                for k in sorted(ids):
                    ll,hh,low,high,planes=cutters[k]
                    if np.any(hh<lo) or np.any(ll>hi) or low-.20>y1 or high+.21<y0:
                        continue
                    fragment=intersection(face,planes)
                    if len(fragment)>=3 and area(fragment)>.008:
                        covered.append(fragment)
                pieces=remove_covered(geos,face,covered) if covered else None
                if pieces is None:
                    added.append(face)
                else:
                    added.extend(t for t in pieces if area(t)>.004)
        if added:
            built['bridge.deck' if elevated else 'road.busway'].extend(added)
            # The opposite direction can share a short merge. Clip any later
            # patch against this one too instead of piling up another face.
            additions,tile_grid=road_masks(np.asarray(added)[:,:,:3],-.04,.04)
            for cell,indices in tile_grid.items():
                grid[cell].update(i+len(cutters) for i in indices)
            cutters.extend(additions)
    if not built:
        return 0,0
    payload=bytearray(data)
    for name, faces in built.items():
        attrs=np.concatenate(faces)
        point=np.ascontiguousarray((attrs[:,:3]-origin)/scale,dtype=np.float32)
        normal=np.ascontiguousarray(attrs[:,3:6],dtype=np.float32)
        uv=np.ascontiguousarray(attrs[:,6:8],dtype=np.float32)
        mat=next((i for i,m in enumerate(doc['materials']) if m['name']==name),None)
        if mat is None:
            mat=len(doc['materials'])
            doc['materials'].append({'name':name,'pbrMetallicRoughness':{'baseColorFactor':[.37,.37,.37,1],
                                                                     'metallicFactor':0,'roughnessFactor':.9}})
        attributes={
            'POSITION':add_accessor(doc,payload,point,5126,len(point),'VEC3',34962,
                                    [point.min(axis=0).tolist(),point.max(axis=0).tolist()]),
            'NORMAL':add_accessor(doc,payload,normal,5126,len(normal),'VEC3',34962),
            'TEXCOORD_0':add_accessor(doc,payload,uv,5126,len(uv),'VEC2',34962),
        }
        idx=np.arange(len(point),dtype=np.uint16 if len(point)<=65536 else np.uint32)
        index=add_accessor(doc,payload,idx,5123 if idx.itemsize==2 else 5125,len(idx),'SCALAR',34963)
        mesh['primitives'].append({'attributes':attributes,'indices':index,'material':mat,'mode':4})
    face_count=sum(map(len,built.values()))
    doc.setdefault('extras', {})[key] = face_count
    write_glb(path,doc,payload)
    return face_count,len(built)
