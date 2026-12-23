"""Constrain the original map's building boxes to visible ground-floor models."""
import argparse
import ctypes as C
import json
from pathlib import Path

import numpy as np

from collision_footprints import PlanarGeometry, compact_parts, convex_outline, rectangle
from pack_tiles import read_glb, write_json


def glb_array(doc, blob, index):
    accessor = doc['accessors'][index]
    view = doc['bufferViews'][accessor['bufferView']]
    dtype = np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[accessor['componentType']])
    width = {'SCALAR':1,'VEC3':3}[accessor['type']]
    offset = view.get('byteOffset',0) + accessor.get('byteOffset',0)
    stride = view.get('byteStride',width*dtype.itemsize)
    return np.ndarray((accessor['count'],width), dtype, blob, offset, (stride,dtype.itemsize))


def building_sections(assets, height=1.35):
    segments = set()
    for file in sorted((assets/'chunks/t0').glob('*.glb')):
        doc, blob = read_glb(file)
        for node in doc['nodes']:
            if node.get('extras',{}).get('group') != 'buildings' or 'mesh' not in node:
                continue
            if set(node).intersection(('rotation','matrix','children')):
                raise ValueError(f'Legacy building mesh requires baking to world coordinates: {file}')
            transform = np.array(node.get('scale',(1.,1.,1.)))
            translation = np.array(node.get('translation',(0.,0.,0.)))
            for primitive in doc['meshes'][node['mesh']]['primitives']:
                positions = glb_array(doc,blob,primitive['attributes']['POSITION'])*transform + translation
                faces = positions[glb_array(doc,blob,primitive['indices']).reshape(-1,3)]
                candidates = faces[(faces[:,:,1].min(axis=1)<height)&(faces[:,:,1].max(axis=1)>height)]
                for face in candidates:
                    intersections = []
                    for p,q in zip(face,np.roll(face,-1,axis=0)):
                        if (p[1]<=height)==(q[1]<=height):
                            continue
                        f=(height-p[1])/(q[1]-p[1]); point=p+f*(q-p)
                        intersections.append((round(float(point[0]),2),round(float(point[2]),2)))
                    if len(intersections)==2 and intersections[0]!=intersections[1]:
                        segments.add(tuple(sorted(intersections)))
    return sorted(segments)


def box_outline(node):
    x,_,z = node['translation']
    sx,_,sz = node['scale']
    _,j,_,w = node.get('rotation',(0,0,0,1))
    cs,sn=1-2*j*j,2*j*w
    return [(x+px*cs+pz*sn,z-px*sn+pz*cs) for px,pz in rectangle(-sx,-sz,sx,sz)]


def bounds(points):
    return min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points), max(p[1] for p in points)


def intersects(a,b):
    return a[0]<=b[2] and b[0]<=a[2] and a[1]<=b[3] and b[1]<=a[3]


def compile_legacy(assets):
    geom=PlanarGeometry(); G=geom.lib; destroy=G.GEOSGeom_destroy
    segments=building_sections(assets)
    linework=geom.read('MULTILINESTRING('+','.join(f'({a} {b},{c} {d})' for ((a,b),(c,d)) in segments)+')')
    noded=G.GEOSUnaryUnion(linework); destroy(linework)
    areas=G.GEOSPolygonize((C.c_void_p*1)(noded),1); destroy(noded)
    polygons=[(bounds(geom.outline(polygon)),polygon) for polygon in geom.polygons(areas)]
    edges=[(bounds((a,b)),a,b) for a,b in segments]
    scene,_=read_glb(assets/'world.glb')
    output, audit=[],[]
    for node in scene['nodes']:
        if node.get('name')!='building' or node.get('extras',{}).get('data')!='physics':
            continue
        center=node['translation']; outline=box_outline(node); border=bounds(outline)
        old=geom.polygon(outline); supports=[]
        for extent,polygon in polygons:
            if not intersects(border,extent): continue
            region=G.GEOSIntersection(old,polygon)
            if geom.area(region)>.04: supports.append(region)
            else: destroy(region)
        # A clipped facade may not form a closed ring in the exported meshes.
        # Keep its measured wall section as a thin collider instead of the original box.
        if not supports:
            for extent,a,b in edges:
                if not intersects(border,extent): continue
                dx,dz=b[0]-a[0],b[1]-a[1]; norm=(dx*dx+dz*dz)**.5
                if norm<.04: continue
                nx,nz=dz*.035/norm,-dx*.035/norm
                strip=geom.polygon([(a[0]+nx,a[1]+nz),(b[0]+nx,b[1]+nz),(b[0]-nx,b[1]-nz),(a[0]-nx,a[1]-nz)])
                region=G.GEOSIntersection(old,strip); destroy(strip)
                if geom.area(region)>.0005: supports.append(region)
                else: destroy(region)
        visible_area=0.; parts=[]
        if supports:
            union=supports[0]
            for next_shape in supports[1:]:
                joined=G.GEOSUnion(union,next_shape); destroy(union); destroy(next_shape); union=joined
            visible_area=geom.area(union)
            parts=compact_parts(list(geom.convex_parts(union)))
            destroy(union)
        parts=[convex_outline([(round(a,3),round(b,3)) for a,b in part]) for part in parts]
        key=[round(value,5) for value in center]
        output.append({'position':key,'footprintParts':[part for part in parts if part]})
        audit.append({'position':key,'oldBoxOutsideModelM2':round(max(0,geom.area(old)-visible_area),2),'convexParts':sum(part is not None for part in parts)})
        destroy(old)
    destroy(areas)
    return output,audit,len(segments),len(polygons)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('assets', type=Path)
    parser.add_argument('world_meta_output', type=Path)
    parser.add_argument('audit_output', type=Path)
    args=parser.parse_args()
    parts, audit, segments, polygons=compile_legacy(args.assets)
    meta=json.loads((args.assets/'world_meta.json').read_bytes())
    meta['legacyBuildingFootprints']=parts
    write_json(args.world_meta_output,meta)
    write_json(args.audit_output,audit)
    print(len(parts),'legacy building boxes',segments,'rendered wall segments',polygons,'closed render sections')
    print(sum(not row['footprintParts'] for row in parts),'legacy boxes without model support')
