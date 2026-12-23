"""Move standalone bridge piers out of surveyed travel lanes when a new footing fits."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from clean_mesh import packed_array
from roadside_fixtures import read_glb, SurfaceIndex


def segments(lanes):
    endpoints = []
    for lane in lanes:
        points = np.asarray(lane['localCenterline'],dtype=float)
        if lane['kind'] not in ('traffic-lane','bus-lane') or len(points)<2:
            continue
        endpoints.extend(zip(points,points[1:]))
    if not endpoints:
        endpoints=np.empty((0,2,3))
    return np.asarray(endpoints,dtype=float)


def shift_piers(path, driven_lanes, surveyed, write_glb):
    driven = segments(driven_lanes)
    if not len(driven):
        return 0
    doc,data=read_glb(path)
    if doc.get('extras',{}).get('refittedPiers'):
        return 0
    node=doc['nodes'][0]
    origin=np.asarray(node['translation'])
    scale=np.asarray(node['scale'])
    mesh=doc['meshes'][node['mesh']]
    payload=bytearray(data)
    pavement=SurfaceIndex()
    terrain=SurfaceIndex()
    for part in mesh['primitives']:
        name = doc['materials'][part['material']]['name']
        if name in ('bridge.deck', 'bridge.footdeck', 'ground.pavement'):
            xyz=packed_array(doc,payload,part['attributes']['POSITION'])*scale+origin
            ix=packed_array(doc,payload,part['indices']).reshape(-1,3)
            (terrain if name == 'ground.pavement' else pavement).add(xyz[ix])
    if not pavement.bins:
        return 0
    pavement.finalize()
    terrain.finalize()
    others = segments(surveyed)
    occupied=np.concatenate((driven,others))
    starts = occupied[:,0]
    d = occupied[:,1]-starts
    run = np.sum(d[:,[0,2]]**2,axis=1)
    radius = np.sqrt(run) / 2
    tree=cKDTree((starts+d*.5)[:,[0,2]])
    max_radius=radius.max()

    def nearest(point, limit):
        ids=np.asarray(tree.query_ball_point(point[[0,2]], max_radius+limit),dtype=int)
        if not len(ids):
            return ids,[]
        within=abs(starts[ids,1]-point[1])<4
        ids=ids[within]
        u=np.clip(np.sum((point-starts[ids])[:,[0,2]]*d[ids][:,[0,2]],axis=1)/np.maximum(run[ids],.01),0,1)
        dist=np.linalg.norm((starts[ids]+u[:,None]*d[ids]-point)[:,[0,2]],axis=1)
        mask=dist<limit
        return ids[mask],dist[mask]

    lateral_offsets = (.55, .8, 1.04, 1.35, 1.7, 2.1, 2.5, 3.2, 4., 4.7, 5.5, 6.3, 7.5, 9.)
    offsets = [(lateral * side, longitudinal) for lateral in lateral_offsets for side in (-1, 1)
               for longitudinal in (0., -3., 3., -6., 6., -9., 9., -14., 14., -19., 19.)]
    offsets.sort(key=lambda pair: pair[0]**2 + pair[1]**2)
    placed = []
    moved=0
    for part in mesh['primitives']:
        if doc['materials'][part['material']]['name']!='road.separator':
            continue
        accessor=part['attributes']['POSITION']
        raw=packed_array(doc,payload,accessor)
        pos=raw*scale+origin
        index=packed_array(doc,payload,part['indices']).reshape(-1,3)
        keys,inverse=np.unique(np.rint(pos*100).astype(np.int32),axis=0,return_inverse=True)
        face=inverse[index]
        row,col=face.ravel(),np.roll(face,-1,axis=1).ravel()
        _, labels=connected_components(coo_matrix((np.ones(len(row),dtype=bool),(row,col)),
                                                 shape=(len(keys),len(keys))),directed=False)
        component=labels[inverse]
        low=np.full((labels.max()+1,3),np.inf)
        high=np.full_like(low,-np.inf)
        np.minimum.at(low,component,pos)
        np.maximum.at(high,component,pos)
        dimensions=high-low
        tall=(dimensions[:,1]>1.45)&(dimensions[:,1]<13)
        compact=((dimensions[:,[0,2]]>.21)&(dimensions[:,[0,2]]<3.6)).all(axis=1)
        horizontal=(dimensions[:,[0,2]]<3.8).all(axis=1)
        relocated = np.zeros(len(low),dtype=bool)
        for k in np.flatnonzero(tall & compact):
            if relocated[k]:
                continue
            middle=(low[k]+high[k])/2
            foot=middle.copy()
            nearby,dist=nearest(foot,3.)
            route_ids=nearby[nearby<len(driven)]
            if not len(route_ids):
                continue
            reference=route_ids[int(np.argmin(dist[nearby<len(driven)]))]
            column_radius = max(dimensions[k, [0, 2]]) / 2
            if min(dist[nearby < len(driven)]) > 1.48 + column_radius:
                continue
            if low[k,1] < starts[reference,1]-1.8 or low[k,1] > starts[reference,1]+2.7:
                continue
            heights=pavement.heights(middle[[0,2]])
            decks=[h for h in heights if .04<h-high[k,1]<2.55]
            if not decks:
                continue
            along=d[reference,[0,2]]
            normal=along[::-1]*[1,-1]/max(np.linalg.norm(along), .01)
            # Other material islands in the same cylinder include the clipped
            # footing from the earlier clearance pass.
            same=horizontal & (abs((low+high)[:,[0,2]]/2-middle[[0,2]])<.08).all(axis=1)
            same &= ~relocated & (high[:,1] <= high[k,1]+.11)&(low[:,1]>=low[k,1]-2.0)
            tangent = along / np.linalg.norm(along)
            for lateral, longitudinal in offsets:
                shift = normal * lateral + tangent * longitudinal
                target = middle + [shift[0], 0., shift[1]]
                point = target[[0, 2]]
                if not np.all((point > 3.) & (point < 637.)):
                    continue
                if any(np.linalg.norm(point - p) < 2.5 for p in placed):
                    continue
                if len(nearest(target, 1.50 + column_radius)[0]):
                    continue
                support = pavement.heights(point)
                support = support[abs(support - decks[0]) < .95]
                floors = terrain.heights(point)
                floors = floors[floors < low[k, 1] + .55]
                if not len(support) or not len(floors):
                    continue
                deck_delta = support[np.argmin(abs(support - decks[0]))] - decks[0]
                new_floor = max(floors) - .07
                height = high[k, 1] + deck_delta - new_floor
                if not 1.45 < height < 14.:
                    continue
                mask = same[component] & (component == k)
                base = pos[mask].copy()
                t = np.clip((base[:, 1] - low[k, 1]) / dimensions[k, 1], 0, 1)
                base[:, 1] = new_floor + t * height
                base[:, [0, 2]] += shift
                replacement = (base - origin) / scale
                if raw.dtype.kind in 'ui':
                    if replacement.min() < 0 or replacement.max() > np.iinfo(raw.dtype).max:
                        continue
                    replacement = np.rint(replacement)
                raw[mask] = replacement
                # The clipped footing fragments are buried with the old shaft.
                unused = same[component] & ~mask
                raw[unused, 1] = np.rint((new_floor - origin[1]) / scale[1]).clip(0, np.iinfo(raw.dtype).max) if raw.dtype.kind in 'ui' else (new_floor - origin[1]) / scale[1]
                relocated |= same
                placed.append(point)
                moved += 1
                break
        if moved:
            target=doc['accessors'][accessor]
            target['min']=raw.min(axis=0).tolist()
            target['max']=raw.max(axis=0).tolist()
    if moved:
        doc.setdefault('extras',{})['refittedPiers']=moved
        write_glb(path,doc,payload)
    return moved
