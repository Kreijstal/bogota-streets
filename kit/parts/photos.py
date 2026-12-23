"""Find several independent street photos near a point. usage: photos.py X Z RADIUS_M OUT_DIR [MAX=12]
World metres. Picks at most 3 per trip (sequence). Prints id, year, trip, position, heading. Reference only: never put photo pixels in the game."""
import sys,json,math,urllib.request,urllib.parse,pathlib,time
x,z,r=map(float,sys.argv[1:4]); O=pathlib.Path(sys.argv[4]); O.mkdir(parents=True,exist_ok=True); n=int(sys.argv[5]) if len(sys.argv)>5 else 12
T=__import__('os').environ['MAPILLARY_TOKEN'].strip(); KX=111320*math.cos(math.radians(4.6368)); KZ=110574
q=dict(bbox=f'{-74.0793+(x-r)/KX},{4.6368-(z+r)/KZ},{-74.0793+(x+r)/KX},{4.6368-(z-r)/KZ}',limit=500,fields='id,captured_at,computed_geometry,computed_compass_angle,is_pano,sequence,thumb_1024_url')
D=json.load(urllib.request.urlopen(urllib.request.Request('https://graph.mapillary.com/images?'+urllib.parse.urlencode(q),headers={'Authorization':'OAuth '+T}),timeout=40))['data']
D=[d for d in D if 'computed_geometry' in d and d.get('thumb_1024_url')]; D.sort(key=lambda d:-d['captured_at']); seen={}; out=[]
for d in D:
    s=d.get('sequence'); 
    if seen.get(s,0)<3: seen[s]=seen.get(s,0)+1; out.append(d)
print(len(D),'photos,',len(seen),'trips')
for d in out[:n]:
    o,a=d['computed_geometry']['coordinates']; f=O/f"{d['id']}.jpg"; f.write_bytes(urllib.request.urlopen(d['thumb_1024_url'],timeout=30).read())
    print(f,time.gmtime(d['captured_at']/1000).tm_year,'trip',str(d.get('sequence'))[:8],'xz',round((o+74.0793)*KX,1),round((4.6368-a)*KZ,1),'heading',d.get('computed_compass_angle'),'pano' if d.get('is_pano') else '')
