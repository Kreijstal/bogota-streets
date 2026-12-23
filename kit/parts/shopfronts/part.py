"""Bogotá facade kit: tinted wall rows plus recessed street-level modules, one atlas, one material, one draw per tile.

    building(paint, parts, base, lot, district, streets.classify, 'near'|'middle'|'far')   # the whole building
    streets = StreetIndex(road_polygons, building_polygons, lanes)        # once per tile
    faces = streets.classify(A, B)                                        # 'main' | 'corner' | 'side' | None per wall
    facade(paint, a, b, base, floors, lot, district, faces[i])            # every wall
    overhang(paint, polygon, base, floors, lot, district, streets.classify, body)  # cadastral CONVOLADIZ outlines
    doc/data: append_colored(...) writes the 11-column vertices (position, normal, uv, linear colour)

World metres, +X east, +Y up, +Z south. A wall runs a -> b with its outside at (-dz, dx), as calle39bis.wall does
for shapely rings oriented exterior_cw. UVs are metres in the 12.8 x 51.2 m atlas.
"""
import functools, math, random
import numpy as np, shapely as sh
MATERIAL='building.facade'; GLTF_MATERIAL={'name':MATERIAL,'pbrMetallicRoughness':{'metallicFactor':0.,'roughnessFactor':.88}}   # glTF defaults to metal, which renders black in shade
OUT=8*12.8   # added to U on geometry standing proud of the footprint: same texels, but BuildingDamage can tell it apart
STOREY=3.2; ATLAS_U, ATLAS_V=12.8, 51.2; PX=80
ROWS={n:i for i,n in enumerate(('plaster_a','plaster_b','brick_a','brick_b','office','glass','plain_plaster','plain_brick','plain_panel','plain_tile','ground_home','ground_shop','ground_north'))}
GROUND_ROWS={'ground_home','ground_shop','ground_north'}
_M=13*256
CELLS=dict(shutter=(0,_M,256,256),shutter_tag=(256,_M,256,256),garage=(512,_M,256,256),shop=(768,_M,256,256),
    door_metal=(0,_M+256,96,192),door_wood=(96,_M+256,96,192),door_lattice=(192,_M+256,96,192),window=(288,_M+256,192,192),lobby=(480,_M+256,256,192),window_dark=(736,_M+256,192,192),dark=(928,_M+256,96,192),
    awning=(0,_M+448,256,64),corrugated=(256,_M+448,256,64),light=(512,_M+448,64,64),white=(576,_M+448,64,64),metal=(640,_M+448,64,64),soffit=(704,_M+448,128,64),grille=(832,_M+448,192,64))
for _i in range(16): CELLS['sign%d'%_i]=(_i%4*256,_M+512+_i//4*64,256,64)
# invented names: trade, then a made-up name; background, lettering
SIGNS=[('TRIGO ALTO','PANADERÍA Y CAFETERÍA','#8c2f1f','#fff3d6'),('EL ROBLEDAL','DROGUERÍA','#1d4f8f','#ffffff'),('TUERCA LISTA','FERRETERÍA','#f0c020','#1c1c1c'),('DOÑA NUBIA','MISCELÁNEA','#2f7a45','#fff8e0'),
    ('HILO Y CANELA','CONFECCIONES','#6b2a63','#ffeaf6'),('LA MAZORCA AZUL','RESTAURANTE','#17607a','#ffe9a8'),('PEDAL Y RUEDA','BICICLETAS','#202428','#8fe07a'),('LA LUPITA CLARA','ÓPTICA','#f4f4f0','#1d4f8f'),
    ('CIELO DE LANA','VARIEDADES','#c23a4a','#ffffff'),('EL CHISPERO','ELÉCTRICOS','#e8792a','#201a16'),('MONTE FRESCO','FRUTAS Y VERDURAS','#dfe8c8','#2c5a24'),('TIJERA DE PLATA','PELUQUERÍA','#1a1a1e','#e9d9a0'),
    ('PASO FIRME','CALZADO','#f6e8c8','#7a2a1a'),('PUNTO Y COPIA','PAPELERÍA','#2e3f8f','#ffe04a'),('LA OLLA DE BARRO','COMIDAS CASERAS','#a8401e','#ffe8c0'),('TORNO NORTE','REPUESTOS','#d8d8d4','#b01e1e')]

def lin(h):   # sRGB hex -> linear tint, compensated for the 0.70 linear plaster texel
    c=[int(h[i:i+2],16)/255 for i in (1,3,5)]; return tuple(min(1.35,(v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4)/.70) for v in c)
WHITE=(1.,1.,1.)
PAINT={k:[lin(h) for h in v.split()] for k,v in dict(
    south='#e9e2cf #dfd3b0 #d6ab58 #bf5548 #ad4450 #4a86b0 #62aaa2 #64936a #dc9c7e #d8d8d4 #aab4ba #efe9dc #dfc473 #8fb18a',
    inner='#e4e0d5 #d8d2c2 #c9ccca #b6bdbf #e3d5a8 #b9c6b0 #d2b48e #8fa394 #ded9d0 #a8b6c4 #c98a72',
    center='#d9d0b8 #cfc6b0 #c4bfb2 #e3cf8a #d2cdc2 #b9b6ae #e6e0d2 #c98f55 #c5cbd0',
    north='#e8e4da #dcd6c8 #cbb9a0 #d8d4cb #c8a98c').items()}
METAL=[lin(h) for h in '#d8dadb #b9bec2 #e4b52a #2f6fa8 #8f5048 #55665e #e8e8e4 #5b4636 #8f9a94'.split()]
PANEL=[lin(h) for h in '#d9d0b8 #cfc6b0 #c4bfb2 #d2cdc2 #b9b6ae #e6e0d2 #cdb48c'.split()]
TRIM=[lin(h) for h in '#efece4 #6b2f2a #3f6f45 #2f5f8f #57504a #c9a23a #8a8f92'.split()]
CLOTH=[lin(h) for h in '#b8322c #2f6b46 #24508c #d99a2a #e9e4d6'.split()]
BRICK=[(1.,1.,1.),(1.16,1.04,.96),(.86,.82,.82),(1.22,1.18,1.08),(.72,.68,.68)]
BLOCK=[(1.05,1.14,1.2),(1.12,1.26,1.35),(.92,.95,.98)]
# finish weights, chance of a shop bay on main / side streets, home bay weights, balcony chance
STYLES=dict(
    south=dict(finish=dict(plaster=.55,brick=.45),tall='brick',shops=(.55,.16),home=dict(door=3,window=4,garage=4),awning=.35,balcony=.25,raw=.6),
    inner=dict(finish=dict(plaster=.62,brick=.33,panel=.05),tall='brick',shops=(.40,.08),home=dict(door=3,window=4,garage=5),awning=.25,balcony=.15,raw=.35),
    center=dict(finish=dict(plaster=.48,panel=.28,brick=.16,glass=.08),tall='panel',shops=(.88,.55),home=dict(door=4,window=2,garage=2),awning=.30,balcony=.10,raw=.25),
    north=dict(finish=dict(brick=.76,plaster=.18,panel=.06),tall='apartment',shops=(.14,.03),home=dict(lobby=3,window=5,garage=3),awning=.15,balcony=.45,raw=0.))

def district_of(x,z):
    """Four survey styles by map position. Boundaries are a judgement, not a surveyed line."""
    if z<-1500: return 'north'
    if x<-5500: return 'south'
    if -2000<=x and z>1100 and z<4500: return 'center'
    return 'inner'

import sys as _sys; _sys.path.insert(0,'/opt/bogota/kit/areas')
import areas as _areas
LOTS=_areas.lots()   # photo-checked looks per lot
MEAN={n:v for n,v in {'plain_brick': (0.372, 0.164, 0.105), 'glass': (0.068, 0.14, 0.221)}.items()}   # linear mean colour of the atlas rows
def tint(h,finish):
    """Vertex colour that makes the finish average out to sRGB colour h. Brick and glass textures have a colour of their own."""
    m={'brick':MEAN['plain_brick'],'apartment':MEAN['plain_brick'],'glass':MEAN['glass']}.get(finish)
    return lin(h) if m is None else tuple(min(4.,max(.02,.70*v/t)) for v,t in zip(lin(h),m))
def look(lot,district,floors):
    K=_look(lot,district,floors); e=LOTS.get(lot)
    if not e: return K
    K=dict(K); f=e.get('finish'); hexa=e.get('colour'); kind_=f or {'plain_brick':'brick'}.get(K['plain']) or ('glass' if K['up']=='glass' else 'plaster'); c=tint(hexa,kind_) if hexa else None
    if f:
        up,plain={'plaster':('plaster_a','plain_plaster'),'brick':('brick_a' if floors<5 else 'brick_b','plain_brick'),'apartment':('brick_b','plain_brick'),'glass':('glass','plain_panel'),'panel':('office','plain_panel')}[f]
        K.update(up=up,plain=plain); K['colour']=c or (K['colour'] if f=='plaster' and K['up'].startswith('plaster') else BRICK[0] if f in ('brick','apartment') else WHITE); K['street']=(plain,K['colour'])
    elif c: K['colour']=c; K['street']=(K['plain'],c)
    if f or c: K['raw']=(K['plain'],tint(hexa,'panel') if hexa and kind_=='glass' else K['colour'])   # blank walls match the checked colour
    if 'street' in e: K['street']=('plain_tile' if e.get('streetTile') else 'plain_plaster',lin(e['street']))
    for k in ('metal','trim'):
        if k in e: K[k]=lin(e[k])
    if 'balcony' in e: K['balcony']=e['balcony']
    return K
@functools.lru_cache(65536)
def _look(lot,district,floors):
    """Appearance shared by every wall of a lot."""
    r=random.Random(f'look:{lot}'); s=STYLES[district]; f=r.choices(list(s['finish']),list(s['finish'].values()))[0]
    if floors>=6: f=s['tall'] if r.random()<.7 else ('glass' if district=='center' else 'brick')
    colour=r.choice(PAINT[district]); brick=r.choice(BRICK)
    if f=='plaster': up,plain,c=r.choice(('plaster_a','plaster_b')),'plain_plaster',colour
    elif f=='brick': up,plain,c=('brick_b' if floors>=5 or district=='north' and floors>=4 else 'brick_a'),'plain_brick',brick
    elif f=='apartment': up,plain,c='brick_b','plain_brick',brick
    elif f=='glass': up,plain,c='glass','plain_panel',WHITE
    else: up,plain,c='office','plain_panel',r.choice(PANEL)
    g=r.random(); base=(plain,c)   # street storey: same as above, a second paint colour, or ceramic tile
    if district!='north' and g<.30: base=('plain_tile',r.choice(PAINT[district]))
    elif f=='plaster' and g<.62: base=('plain_plaster',tuple(.55*v for v in c) if r.random()<.5 else r.choice(PAINT[district]))
    raw=('plain_brick',r.choice(BLOCK)) if r.random()<s['raw'] else (plain,c)
    return dict(up=up,plain=plain,colour=c,street=base,raw=raw,metal=r.choice(METAL),trim=r.choice(TRIM),phase=r.randrange(4),balcony=r.random()<s['balcony'],shop=r.random())

class _Wall:
    """Local frame: s along the wall, y above base, d outwards. (s, y, d) is right handed."""
    def __init__(self,paint,a,b,base,proud=False):
        self.proud=proud; a=(float(a[0]),float(a[1])); dx,dz=float(b[0])-a[0],float(b[1])-a[1]; L=math.hypot(dx,dz)
        self.L=L; self.t=(dx/L,dz/L); self.o=(a[0],float(base),a[1]); self.out=[]; self.paint=paint
    def quad(self,p,uv,n,c):
        tx,tz=self.t; ox,oy,oz=self.o; N=(tx*n[0]-tz*n[2],float(n[1]),tz*n[0]+tx*n[2]); v=[]; off=OUT if self.proud or max(q[2] for q in p)>.05 else 0.
        for (s,y,d),(u,w) in zip(p,uv): v.append((ox+tx*s-tz*d,oy+y,oz+tz*s+tx*d,*N,u+off,w,*c))
        self.out.append((v[0],v[1],v[2])); self.out.append((v[0],v[2],v[3]))
    def front(self,s0,s1,y0,y1,d,uv,c):
        u0,v0,u1,v1=uv; self.quad(((s0,y0,d),(s1,y0,d),(s1,y1,d),(s0,y1,d)),((u0,v1),(u1,v1),(u1,v0),(u0,v0)),(0,0,1),c)
    def end(self,s,y0,y1,d0,d1,uv,c,right):   # vertical return facing +s (right) or -s
        u0,v0,u1,v1=uv; p=((s,y0,d1),(s,y0,d0),(s,y1,d0),(s,y1,d1)); q=((u0,v1),(u1,v1),(u1,v0),(u0,v0))
        if right: self.quad(p,q,(1,0,0),c)
        else: self.quad((p[1],p[0],p[3],p[2]),(q[1],q[0],q[3],q[2]),(-1,0,0),c)
    def flat(self,s0,s1,y,d0,d1,uv,c,up):
        u0,v0,u1,v1=uv; p=((s0,y,d1),(s1,y,d1),(s1,y,d0),(s0,y,d0)); q=((u0,v1),(u1,v1),(u1,v0),(u0,v0))
        if up: self.quad(p,q,(0,1,0),c)
        else: self.quad(p[::-1],q[::-1],(0,-1,0),c)
    def box(self,s0,s1,y0,y1,d0,d1,uv,c,edge,ec=None):   # five visible sides, 10 triangles
        ec=ec or c; self.front(s0,s1,y0,y1,d1,uv,c); self.end(s1,y0,y1,d0,d1,edge,ec,True); self.end(s0,y0,y1,d0,d1,edge,ec,False)
        self.flat(s0,s1,y1,d0,d1,edge,ec,True); self.flat(s0,s1,y0,d0,d1,edge,ec,False)
    def done(self): self.paint.parts[MATERIAL].extend(self.out); return len(self.out)

def cell(name,inset=1.5):
    x,y,w,h=CELLS[name]; return ((x+inset)/PX,(y+inset)/PX,(x+w-inset)/PX,(y+h-inset)/PX)
CELL={n:cell(n) for n in CELLS}
HALF={'plain_plaster':(0.,1.6),'roof_tile':(1.6,1.6)}   # two bands share atlas row 6
def row_uv(row,u0,u1,y0=0.,y1=STOREY):   # y measured up from the floor of the storey
    if row in HALF: o,h=HALF[row]; t=6*STOREY+o+.03; q=(h-.06)/STOREY; return (u0,t+(STOREY-y1)*q,u1,t+(STOREY-y0)*q)
    top=ROWS[row]*STOREY; e=.02; k=(STOREY-2*e)/STOREY; return (u0,top+e+(STOREY-y1)*k,u1,top+e+(STOREY-y0)*k)
def bays(L): return max(1,round(L/STOREY))

def plain_wall(paint,a,b,base,floors,row,colour,first=0,phase=0.,proud=False,foot=0.):
    """No openings. One quad covers up to three storeys: plaster is smooth, and brick enlarged this way reads as the
    21 cm hollow clay block of unrendered party walls."""
    w=_Wall(paint,a,b,base,proud); k=first; step=3; f=.75 if row=='plain_brick' else 1.
    if foot<0: w.front(0,w.L,foot,floors*STOREY,0,row_uv(row,phase,phase+w.L*f),colour); return w.done()   # far level: one quad down to the footing
    while k<floors: j=min(floors,k+step); w.front(0,w.L,k*STOREY,j*STOREY,0,row_uv(row,phase,phase+w.L*f,0,STOREY*(1 if j-k==3 or f==1 else (j-k)/3)),colour); k=j
    return w.done()

def facade(paint,a,b,base,floors,lot,district,facing,level=None,first=0,shops=None,proud=False,model=False,kind=None,tall=None):
    """One wall from storey `first` up to `floors`; model=True cuts real windows into the upper storeys. facing: 'main', 'corner', 'side' or None (neighbour, courtyard: plain).
    level 0 = modules with depth, 1 = flat baked street storey (2 triangles). Default: 1 on 'side', else 0.
    Returns the triangle count."""
    floors=int(floors); L=math.hypot(b[0]-a[0],b[1]-a[1]); K=look(str(lot),district,int(tall or floors))   # tall: storeys of the whole lot, so all its walls match
    if L<.02 or first>=floors: return 0
    if facing is None:
        e=LOTS.get(str(lot),{})
        if first==0 and e.get('blank') and 'street' in e: return plain_wall(paint,a,b,base,1,*K['street'],0,K['phase']*STOREY,proud)+(plain_wall(paint,a,b,base,floors,*K['raw'],1,K['phase']*STOREY,proud) if floors>1 else 0)
        return plain_wall(paint,a,b,base,floors,*K['raw'],first,K['phase']*STOREY,proud)
    if L<1.5: return plain_wall(paint,a,b,base,floors,K['plain'],K['colour'],first,K['phase']*STOREY,proud)
    if level is None: level=int(facing=='side')
    w=_Wall(paint,a,b,base,proud); n=bays(L); u=K['phase']*STOREY
    k=max(1,first); pair={'plaster_a':'plaster_b','plaster_b':'plaster_b','brick_a':'brick_b','brick_b':'brick_b'}.get(K['up'])
    if model: _upper(w,K,kind or 'house',n,k,floors,lot,district,proud); k=floors
    while k<floors:   # rows a and b are neighbours in the atlas, so one quad can show two storeys
        if pair and k+2<=floors: uv=row_uv(pair,u,u+n*STOREY,0,2*STOREY); j=k+2
        else: uv=row_uv(K['up'],u,u+n*STOREY); j=k+1
        w.front(0,L,k*STOREY,j*STOREY,0,uv,K['colour']); k=j
    if first==0:
        r=random.Random(f'wall:{lot}:{round(a[0]*10)}:{round(a[1]*10)}'); s=STYLES[district]
        shop=(K['shop']<s['shops'][facing!='main']) if shops is None else shops
        if 'shops' in LOTS.get(str(lot),{}): shop=LOTS[str(lot)]['shops']
        if kind=='warehouse': shop=False
        if level: 
            if type(shop) is int: shop=2*shop>=n
            row='ground_shop' if shop else 'ground_north' if district=='north' else 'ground_home'
            v=r.randrange(4)*STOREY; w.front(0,L,0,STOREY,0,row_uv(row,v,v+n*STOREY),K['colour'] if row!='ground_shop' else K['street'][1])
        else: _street(w,K,dict(s,home=dict(garage=5,door=1,window=2)) if kind=='warehouse' else s,n,shop,r,district)
        if not level and not model and K['balcony'] and floors>1 and L>=2.6: _balcony(w,L*(r.randrange(n)+.5)/n,STOREY*(1 if floors<3 else r.choice((1,2))),K,r,district)
    return w.done()

HEAD=2.45
def _street(w,K,s,n,shop,r,district):
    L=w.L; pitch=L/n; row,wc=K['street']; opens=[]; kinds=[]
    fixed=set(r.sample(range(n),min(n,shop))) if type(shop) is int else None   # a counted number of shop bays
    for i in range(n):
        if (i in fixed if fixed is not None else shop and r.random()<.86): k=r.choices(('shutter','open','tag'),(5,5,2))[0]
        else: k=r.choices(list(s['home']),list(s['home'].values()))[0]
        if i and k==kinds[-1] in ('door','lobby'): k='window'
        kinds.append(k)
    if not shop and n>1 and not {'door','lobby','garage'}&set(kinds): kinds[r.randrange(n)]='door'
    for i,k in enumerate(kinds):
        c=(i+.5)*pitch; m=.16
        if k in ('shutter','tag','open','garage','lobby'): half=min(pitch/2-m,1.42); lo=0.
        elif k=='window': half=min(pitch/2-.3,.95); lo=.95
        else:   # a door, with a barred window beside it when the bay is wide enough
            if pitch>2.5: x=c-pitch/2+.35; opens.append((x,x+.95,0.,'door')); opens.append((x+1.3,c+pitch/2-.28,.95,'window')); continue
            half=min(.48,pitch/2-.12); lo=0.
        opens.append((c-half,c+half,lo,k))
    def wall(s0,s1,y0,y1):
        if s1-s0>.004: w.front(s0,s1,y0,y1,0,row_uv(row,s0,s1,y0,y1),wc)
    wall(0,L,HEAD-.004,STOREY); x=0.   # 4 mm of continuous overlap closes the T joints
    for s0,s1,lo,k in opens: wall(x,s0+.002,0,HEAD); x=s1-.002; lo and wall(s0,s1,0,lo)
    wall(x,L,0,HEAD); edge=CELL['light']; soffit=CELL['soffit']; T=K['trim']; G=K['metal']
    for s0,s1,lo,k in opens:
        d=-.45 if k=='open' else -.30 if k=='lobby' else -.16
        w.end(s0,lo,HEAD,d,0,edge,T,True); w.end(s1,lo,HEAD,d,0,edge,T,False); w.flat(s0,s1,HEAD,d,0,soffit,T,False)
        if lo: w.flat(s0-.0,s1,lo,d,0,edge,T,True)
        face,fc={'shutter':('shutter',G),'tag':('shutter_tag',G),'open':('shop',WHITE),'garage':('garage',G),'lobby':('lobby',WHITE),'window':(r.choice(('window','window_dark')),WHITE),'door':(r.choice(('door_metal','door_lattice','door_wood')),G)}[k]
        w.front(s0,s1,lo,HEAD,d,CELL[face],WHITE if face=='door_wood' else fc)
        if k in ('shutter','tag','open'):   # rolled curtain housing
            w.front(s0,s1,HEAD-.26,HEAD,-.05,CELL['light'],G); w.flat(s0,s1,HEAD-.26,d,-.05,soffit,G,False)
        if k=='open' and s1-s0>1.7:   # counter across part of the doorway
            w.front(s0,s0+(s1-s0)*.55,0,.95,-.12,CELL['light'],(.62,.60,.56)); w.flat(s0,s0+(s1-s0)*.55,.95,d,-.12,edge,WHITE,True); w.end(s0+(s1-s0)*.55,0,.95,d,-.12,edge,T,True)
        if k=='window' and district!='north': _bars(w,s0,s1,lo,HEAD,r.choice(((1.25,1.25,1.25),(.05,.05,.05),T)))
    # one board per group of neighbouring shop bays, at most 5.6 m
    i=0
    while shop and i<n:
        if kinds[i] not in ('shutter','tag','open'): i+=1; continue
        j=i+1
        while j<n and kinds[j] in ('shutter','tag','open') and (j-i+1)*pitch<=5.7 and r.random()<.5: j+=1
        s0,s1=i*pitch+.14,j*pitch-.14
        if r.random()<.88: w.box(s0,s1,2.58,min(3.14,2.58+max(.42,(s1-s0)/5.2)),.003,.15,CELL['sign%d'%r.randrange(16)],WHITE,CELL['light'],G)
        if r.random()<STYLES[district]['awning']: _awning(w,s0,s1,r)
        i=j
def _bars(w,s0,s1,y0,y1,c):   # welded cage standing 7 cm off the wall: strips with a return at each end
    n=max(3,round((s1-s0)/.26)); d=.07; m=CELL['light']
    for i in range(n+1): x=s0+(s1-s0-.022)*i/n; w.front(x,x+.022,y0+.03,y1-.03,d,m,c)
    for y in (y0+.03,(y0+y1)/2,y1-.055): w.front(s0,s1,y,y+.026,d+.004,m,c)
    for y in (y0+.03,y1-.055): w.flat(s0,s1,y+.026,0,d+.004,m,c,True)
def _awning(w,s0,s1,r):
    striped=r.random()<.65; tex=CELL['awning' if striped else 'corrugated']; c=r.choice(CLOTH); out=.95 if striped else 1.1; y0,y1=2.2,2.56
    if not striped: c=r.choice(((.78,.78,.74),(.62,.72,.60),(.80,.70,.42)))
    n=(0,out/math.hypot(out,y1-y0),(y1-y0)/math.hypot(out,y1-y0)); u0,v0,u1,v1=tex; p=((s0,y0,out),(s1,y0,out),(s1,y1,.004),(s0,y1,.004)); q=((u0,v1),(u1,v1),(u1,v0),(u0,v0))
    w.quad(p,q,n,c); under=tuple(.45*v for v in c); w.quad(p[::-1],q[::-1],(0,-n[1],-n[2]),under)
    if striped:
        w.front(s0,s1,y0-.18,y0,out,tex,c); w.quad(((s1,y0-.18,out),(s0,y0-.18,out),(s0,y0,out),(s1,y0,out)),((u1,v1),(u0,v1),(u0,v0),(u1,v0)),(0,0,-1),under)
def _balcony(w,c,y,K,r,district):
    h=min(1.35,w.L/2-.15); s0,s1=c-h,c+h; d=.85 if district!='north' else 1.05
    w.box(s0,s1,y-.02,y+.12,.004,d,CELL['light'],WHITE,CELL['soffit']); g=CELL['grille']; col=(.12,.12,.12) if r.random()<.6 else WHITE; t=y+.12
    w.front(s0,s1,t,t+.92,d-.03,g,col); w.quad(((s1,t,d-.04),(s0,t,d-.04),(s0,t+.92,d-.04),(s1,t+.92,d-.04)),((g[0],g[3]),(g[2],g[3]),(g[2],g[1]),(g[0],g[1])),(0,0,-1),col)
    for s,right in ((s1-.03,True),(s0+.03,False)): w.end(s,t,t+.92,.004,d-.03,g,col,right); w.end(s,t,t+.92,.004,d-.03,g,col,not right)
    w.flat(s0,s1,t+.93,d-.07,d,CELL['light'],col,True)

def _cap(paint,poly,y,colour,up,name):
    x,z,wd,hh=CELLS[name]; tris=sh.get_parts(sh.constrained_delaunay_triangles(poly)) if hasattr(sh,'constrained_delaunay_triangles') else [t for t in sh.get_parts(sh.delaunay_triangles(poly)) if poly.contains(t.representative_point())]
    b=poly.bounds; sx=max(.1,b[2]-b[0]); sz=max(.1,b[3]-b[1]); n=0
    for t in tris:
        p=np.asarray(t.exterior.coords)[:3]; ccw=sh.is_ccw(t.exterior)   # clockwise in XZ faces up
        if ccw==up: p=p[::-1]
        paint.parts[MATERIAL].append([(q[0],y,q[1],0.,1. if up else -1.,0.,(x+3+(q[0]-b[0])/sx*(wd-6))/PX+OUT,(z+3+(q[1]-b[1])/sz*(hh-6))/PX,*colour) for q in p.tolist()]); n+=1
    return n
def split(A,B,regions,off=.15):
    """Cut wall edges where the space in front of them enters or leaves one of the regions, so each piece has one answer."""
    out=[]; edges=[g.boundary for g in regions if not g.is_empty]
    for a,b in zip(A,B):
        L=math.dist(a,b); t=[0.,L]
        if L>.8 and edges:
            u=(b-a)/L; o=np.array([-u[1],u[0]])*off; l=sh.LineString([a+o,b+o])
            for e in edges:
                for g in sh.get_parts(l.intersection(e)): t+=[float((np.array(c)-a-o)@u) for c in g.coords] if g.geom_type in('Point','LineString') else []
        keep=[0.]
        for v in sorted(t[2:]):
            if v-keep[-1]>.4 and L-v>.4: keep.append(v)
        keep.append(L); out+=[(a+(b-a)*(p/L),a+(b-a)*(q/L)) for p,q in zip(keep,keep[1:])] if L>0 else []
    return np.array([p for p,_ in out]).reshape(-1,2),np.array([q for _,q in out]).reshape(-1,2)
def overhang(paint,poly,base,floors,lot,district,faces,body,first=1,model=False,kind=None,tall=None):
    """Upper storeys jutting past the lot's ground outline `body` (cadastral voladizo polygon). Never below storey 1."""
    n=0; K=look(str(lot),district,int(tall or floors)); sh.prepare(body)
    if floors<=first: return 0
    for p in sh.get_parts(poly):
        if p.geom_type!='Polygon' or p.area<.25: continue
        p=sh.orient_polygons(p,exterior_cw=True)
        for ring in (p.exterior,*p.interiors):
            q=np.asarray(ring.coords); A,B=split(q[:-1],q[1:],[body]); d=B-A; L=np.linalg.norm(d,axis=1); ok=L>.03; A,B,d,L=A[ok],B[ok],d[ok],L[ok]
            m=(A+B)/2+np.column_stack((-d[:,1],d[:,0]))/L[:,None]*.06; inner=sh.contains_xy(body,m[:,0],m[:,1]); f=faces(A,B)
            for i in range(len(A)):
                if not inner[i]: n+=facade(paint,A[i],B[i],base,floors,lot,district,f[i] or ('side' if L[i]>2.2 else None),1,first,None,True,model,kind,tall)
        n+=_cap(paint,p,base+first*STOREY,K['colour'],False,'soffit')+_cap(paint,p,base+floors*STOREY,(.8,.8,.8),True,'light')
    return n

def _pieces(g,cell=40.):
    """A large road polygon cut into grid cells: a ray then meets a few small shapes instead of the whole network."""
    if sh.get_num_coordinates(g)<150: return [g]
    x0,z0,x1,z1=g.bounds; c=[sh.box(x,z,x+cell,z+cell) for x in np.arange(x0,x1,cell) for z in np.arange(z0,z1,cell)]; sh.prepare(g)
    return [q for p in sh.intersection(g,[b for b in c if g.intersects(b)]) for q in sh.get_parts(p) if q.geom_type=='Polygon' and q.area>1e-6]
def _once(f):
    """The three detail levels ask about the same walls: answer once."""
    @functools.wraps(f)
    def g(self,A,B,*rest):
        k=(f.__name__,np.asarray(A,float).tobytes(),np.asarray(B,float).tobytes(),*rest)
        if k not in self.memo: self.memo[k]=f(self,A,B,*rest)
        return list(self.memo[k])
    return g
class StreetIndex:
    """Which walls face a street. From each wall three rays leave along the outward normal. A ray counts when it meets a
    carriageway within REACH metres before any building. At least two of three must count (one of one for walls < 1.2 m).
    'main': the nearest road lies on a street with a bus lane, or three or more lanes, within 34 m and before the building opposite.
    'corner': any other street wall within NEAR metres of a bus lane, seen from the bus. 'side': the rest."""
    REACH=16.; NEAR=70.
    def __init__(self,roads,buildings,lanes=(),owners=None,tops=None):
        self.owners=np.array(owners if owners is not None else [None]*len(buildings),object); self.tops=np.array(tops if tops is not None else [np.inf]*len(buildings),float)
        """roads: polygons; buildings: polygons incl. neighbours; lanes: [(LineString, is_bus)]. All world XZ."""
        self.memo={}; self.roads=sh.STRtree([q for r in roads for g in sh.get_parts(r) if not g.is_empty for q in _pieces(g)]); self.buildings=sh.STRtree(list(buildings))
        self.lanes=sh.STRtree([l for l,_ in lanes]); self.bus=np.array([b for _,b in lanes],bool); self.busway=sh.STRtree([l for l,b in lanes if b])
    @staticmethod
    def _first(tree,rays,origin,far):
        best=np.full(len(rays),far)
        if len(tree.geometries):
            i,j=tree.query(rays,predicate='intersects'); np.minimum.at(best,i,sh.distance(origin[i],sh.intersection(rays[i],tree.geometries[j])))
        return best
    @_once
    def upper(self,A,B,lot,top):
        """Class of the storeys above a podium, a porch or a forecourt; `top`: height of the wall. Lower parts of the same lot do not
        block. 'side': a carriageway within 40 m in view. 'back': at least 5 m of open air. None: party wall or light well."""
        A,B=np.atleast_2d(np.asarray(A,float)),np.atleast_2d(np.asarray(B,float)); d=B-A; L=np.linalg.norm(d,axis=1); n=np.column_stack((-d[:,1],d[:,0]))/np.maximum(L,1e-9)[:,None]; air=np.zeros(len(A),int); seen=np.zeros(len(A),int)
        for t in (.2,.5,.8):
            o=A+d*t+n*.12; p=sh.points(o); rays=sh.linestrings(np.stack((o,o+n*40),1)); first=np.full(len(A),98.)
            if len(self.buildings.geometries):
                i,j=self.buildings.query(rays,predicate='intersects'); D=sh.distance(p[i],sh.intersection(rays[i],self.buildings.geometries[j])); own=self.owners[j]==lot; tall=self.tops[j]>=top-3.3
                block=np.where(own,self.tops[j]>=top-.2,tall|(D<1.)); np.minimum.at(first,i[block],D[block])
            road=self._first(self.roads,rays,p,99.); air+=first>=5; seen+=(road<=40)&(first>=road)
        return ['side' if s>=2 else 'back' if a>=2 else None for a,s in zip(air,seen)]
    @_once
    def classify(self,A,B):
        A,B=np.atleast_2d(np.asarray(A,float)),np.atleast_2d(np.asarray(B,float)); d=B-A; L=np.linalg.norm(d,axis=1); n=np.column_stack((-d[:,1],d[:,0]))/np.maximum(L,1e-9)[:,None]
        hits=np.zeros(len(A),int)
        for t in (.2,.5,.8):
            o=A+d*t+n*.12; rays=sh.linestrings(np.stack((o,o+n*self.REACH),1)); p=sh.points(o); road=self._first(self.roads,rays,p,99.)
            hits+=(road<=self.REACH)&(self._first(self.buildings,rays,p,98.)>=road)
        ok=(hits>=2)&(L>.02); main=np.zeros(len(A),bool); k=np.flatnonzero(ok)
        if len(k) and len(self.bus):
            o=(A+B)[k]/2+n[k]*.12; far=sh.linestrings(np.stack((o,o+n[k]*34),1)); reach=self._first(self.buildings,far,sh.points(o),34.)
            far=sh.linestrings(np.stack((o,o+n[k]*np.maximum(reach,.1)[:,None]),1)); i,j=self.lanes.query(far,predicate='intersects')
            count=np.bincount(i,minlength=len(k)); bus=np.bincount(i,weights=self.bus[j],minlength=len(k)); main[k]=(count>=3)|(bus>0)
            near=np.zeros(len(A),bool); i,_=self.busway.query(sh.points(o),predicate='dwithin',distance=self.NEAR); near[k[i]]=True
        else: near=main
        return [('main' if m else 'corner' if c else 'side') if h else None for h,m,c in zip(ok,main,near)]

def append_colored(doc,payload,part,geometry,origin,scale,add_accessor):
    """lane_finish.append_geometry for 11 columns. COLOR_0 stays float32: BuildingDamage reads raw attribute values."""
    unique,inverse=np.unique(np.asarray(geometry,np.float32),axis=0,return_inverse=True); f=lambda a:np.ascontiguousarray(a,np.float32)
    pos=f((unique[:,:3]-origin)/scale)
    part['attributes']={'POSITION':add_accessor(doc,payload,pos,5126,len(pos),'VEC3',34962,[pos.min(0).tolist(),pos.max(0).tolist()]),
        'NORMAL':add_accessor(doc,payload,f(unique[:,3:6]),5126,len(pos),'VEC3',34962),'TEXCOORD_0':add_accessor(doc,payload,f(unique[:,6:8]),5126,len(pos),'VEC2',34962),
        'COLOR_0':add_accessor(doc,payload,f(unique[:,8:11]),5126,len(pos),'VEC3',34962)}
    ix=inverse.ravel().astype(np.uint16 if len(pos)<=65536 else np.uint32); part['indices']=add_accessor(doc,payload,ix,5123 if ix.itemsize==2 else 5125,len(ix),'SCALAR',34963)

# ---- whole buildings ----
KINDS=('house','mixed','apartment','tower','warehouse')
def kind_of(floors,area,district,lot):
    """Building type from the cadastral storey count, ground area and district."""
    r=random.Random(f'kind:{lot}').random()
    if floors>=11 or floors>=6 and district=='center' and r<.6: return 'tower' if district=='center' or r<.25 else 'apartment'
    if floors>=5 or floors==4 and district=='north': return 'apartment'
    if floors>=3: return 'mixed'
    return 'warehouse' if area>=(700 if district=='north' else 420) else 'house'

def _upper(w,K,kind,n,k0,floors,lot,district,proud):
    """Upper storeys with real openings. Every storey repeats the same columns, so walls, sills and balconies line up."""
    if k0>=floors: return
    r=random.Random(f'upper:{lot}:{round(w.o[0]*10)}:{round(w.o[2]*10)}'); L=w.L; pitch=L/n; wc=K['colour']; T=K['trim']; lt=CELL['light']; so=CELL['soffit']
    def wall(s0,s1,y0,y1):
        while y1-y0>.004: y=min(y1,y0+3.1); w.front(s0,s1,y0,y,0,row_uv(K['plain'],s0,s1,0,min(STOREY,y-y0)),wc); y0=y
    if K['up']=='glass':   # curtain wall: glass skin, slab edges and full-height fins
        for k in range(k0,floors): w.front(0,L,k*STOREY,(k+1)*STOREY,0,row_uv('glass',0,n*STOREY),wc)
        m=max(1,round(L/3.2)); top=floors*STOREY; bot=k0*STOREY
        for i in range(m+1): x=(L-.1)*i/m; w.front(x,x+.1,bot,top,.14,CELL['metal'],WHITE); w.end(x+.1,bot,top,0,.14,CELL['metal'],WHITE,True); w.end(x,bot,top,0,.14,CELL['metal'],WHITE,False)
        for k in range(k0,floors,3): y=k*STOREY; w.front(0,L,y-.06,y+.14,.1,lt,(.5,.5,.52)); w.flat(0,L,y+.14,0,.1,lt,(.5,.5,.52),True); w.flat(0,L,y-.06,0,.1,so,(.5,.5,.52),False)
        return
    ribbon=kind=='tower' and K['up']=='office'
    if ribbon: n=max(1,(n+1)//2); pitch=L/n
    if kind=='warehouse': sill,head,half=1.75,2.65,pitch/2-.35
    elif ribbon: sill,head,half=.95,2.6,pitch/2-.09
    elif kind=='apartment': sill,head,half=.80,2.45,min(pitch/2-.30,1.35)
    else: sill,head,half=.95,2.38,min(pitch/2-.38,1.0 if kind=='house' else 1.2)
    if half<.3: wall(0,L,k0*STOREY,floors*STOREY); return
    cols=[]; every=r.choice((2,3)); bal=K['balcony'] or kind=='apartment'
    for i in range(n):
        c=(i+.5)*pitch; b=bal and not ribbon and kind!='warehouse' and not proud and L>2.6 and (i%every==every//2 if kind=='apartment' else i==r.randrange(n) or n==1)
        cols.append((c-half,c+half,b,r.choice(('window','window_dark')) if kind!='tower' else 'window_dark'))
    frame=(1.3,1.3,1.3) if cols[0][3]=='window' else (.12,.11,.10); y=k0*STOREY; ledge=kind in ('mixed','apartment') or r.random()<.5
    for k in range(k0,floors):
        f=k*STOREY; wall(0,L,y-.002,f+sill+.002); x=0.
        for s0,s1,b,tex in cols:
            wall(x,s0+.002,f+sill,f+head); x=s1-.002; d=-.16 if not ribbon else -.24; a,z=f+sill,f+head
            w.front(s0,s1,a,z,d,CELL[tex],WHITE); w.end(s0,a,z,d,0,lt,T,True); w.end(s1,a,z,d,0,lt,T,False); w.flat(s0,s1,z,d,0,so,T,False)
            if ribbon: w.flat(s0,s1,a,d,0,lt,T,True); m=3
            else: w.flat(s0-.08,s1+.08,a,d,.07,lt,T,True); w.front(s0-.08,s1+.08,a-.09,a,.07,lt,T); m=1
            for i in range(1,m+1): q=s0+(s1-s0)*i/(m+1); w.front(q-.03,q+.03,a,z,d+.06,CELL['white'],frame)
            if b: _balcony(w,(s0+s1)/2,f,dict(K),random.Random(f'bal:{lot}'),district)
        wall(x,L,f+sill,f+head); y=f+head
        if ledge and not proud and (kind!='apartment' or k<4 or k%2): w.front(0,L,f-.10,f+.08,.06,lt,T); w.flat(0,L,f+.08,0,.06,lt,T,True); w.flat(0,L,f-.10,0,.06,so,T,False)
    wall(0,L,y-.002,floors*STOREY)

def _tri_up(paint,poly,y):   # the main slab keeps material building.roof: BuildingStructure derives its floor plan from it
    n=0
    for t in sh.get_parts(sh.constrained_delaunay_triangles(poly)):
        p=np.asarray(t.exterior.coords)[:3]; p=p[::-1] if sh.is_ccw(t.exterior) else p
        paint.parts['building.roof'].append(np.column_stack((p[:,0],np.full(3,y),p[:,1],np.zeros(3),np.ones(3),np.zeros(3),p))); n+=1
    return n
def _skirt(paint,a,b,low,base):   # stays road.curb, which BuildingDamage leaves standing below 1.8 m
    d=np.subtract(b,a); L=math.hypot(*d); n=(-d[1]/L,0,d[0]/L); p=[(a[0],low,a[1]),(b[0],low,b[1]),(b[0],base,b[1]),(a[0],base,a[1])]; uv=[(0,base-low),(L,base-low),(L,0),(0,0)]
    v=np.array([(*q,*n,*t) for q,t in zip(p,uv)]); paint.parts['road.curb'].extend(v[[[0,1,2],[0,2,3]]]); return 2
def _block(paint,c,ax,hs,hd,y0,y1,row,colour,door=False,proud=False):   # an oriented box standing on a roof: 10 triangles, 12 with a door
    ax=np.asarray(ax,float); nv=np.array([-ax[1],ax[0]]); q=[c-ax*hs+nv*hd,c+ax*hs+nv*hd,c+ax*hs-nv*hd,c-ax*hs-nv*hd]; n=0
    q=q[::-1] if sh.is_ccw(sh.LinearRing(q)) else q   # clockwise in XZ, outside at (-dz, dx)
    for i in range(4):
        w=_Wall(paint,q[i],q[(i+1)%4],y0,proud); uv=CELL[row] if row in CELL else row_uv(row,0,w.L,0,min(STOREY,y1-y0)); w.front(0,w.L,0,y1-y0,0,uv,colour)
        if door and i==0: w.front(w.L/2-.42,w.L/2+.42,.02,2.0,.01,CELL['door_metal'],(.8,.8,.8))
        n+=w.done()
    a=[(p[0],y1,p[1],0.,1.,0.,*uv,*((.62,.61,.58) if row not in CELL else colour)) for p,uv in zip(q,((CELL['light'][0],CELL['light'][1]),(CELL['light'][2],CELL['light'][1]),(CELL['light'][2],CELL['light'][3]),(CELL['light'][0],CELL['light'][3])))]
    paint.parts[MATERIAL]+= [(a[0],a[1],a[2]),(a[0],a[2],a[3])]; return n+2
def _tank(paint,c,y,full):
    if not full: return _block(paint,c,(1,0),.48,.48,y,y+1.1,'metal',(.9,.9,.9))
    u0,v0,u1,v1=CELL['metal']; k=(.9,.9,.9); A=[(math.cos(i*math.pi/4),math.sin(i*math.pi/4)) for i in range(8)]; out=paint.parts[MATERIAL]
    P=lambda i,h,R:(c[0]+A[i%8][0]*R,y+h,c[1]+A[i%8][1]*R)
    for i in range(8):
        j=i+1; ni,nj=(A[i][0],0.,A[i][1]),(A[j%8][0],0.,A[j%8][1]); a,b,e,d=(*P(j,0,.52),*nj,u0,v1,*k),(*P(i,0,.52),*ni,u1,v1,*k),(*P(i,1.1,.58),*ni,u1,v0,*k),(*P(j,1.1,.58),*nj,u0,v0,*k); out+=[(a,b,e),(a,e,d)]
        out.append(((*P(j,1.1,.58),0.,1.,0.,u0,v0,*k),(*P(i,1.1,.58),0.,1.,0.,u1,v0,*k),(c[0],y+1.24,c[1],0.,1.,0.,u0,v1,*k)))
    return 24
def _pitched(paint,poly,y,sheet,wall,near):
    """Gable roof over a near-rectangular outline; returns 0 when the outline does not suit one."""
    m=poly.minimum_rotated_rectangle
    if m.geom_type!='Polygon' or poly.area<.93*m.area: return 0
    q=np.asarray(m.exterior.coords)[:4]; q=q[::-1] if sh.is_ccw(m.exterior) else q
    if max(poly.distance(sh.Point(c)) for c in q)>.35: return 0   # never past the real corners
    if np.linalg.norm(q[1]-q[0])<np.linalg.norm(q[2]-q[1]): q=np.roll(q,-1,0)
    L,W=np.linalg.norm(q[1]-q[0]),np.linalg.norm(q[2]-q[1])
    if W<2.5 or L>90: return 0
    rise=min(3.2,W/2*(.16 if sheet else .42)); r0,r1=(q[0]+q[3])/2,(q[1]+q[2])/2; n=0
    c=(.86,.88,.86) if sheet else WHITE; sl=math.hypot(W/2,rise)
    for a,b,ra,rb in ((q[0],q[1],r0,r1),(q[2],q[3],r1,r0)):
        t=(b-a)/L; up=np.array([-t[1],t[0]])*rise/sl; N=(float(up[0]),W/2/sl,float(up[1])); rows=1 if sheet or not near else max(1,round(sl/1.6)); cuts=max(1,round(L/3.2)) if sheet and near else 1
        for i in range(rows):
            for j in range(cuts):
                f0,f1,g0,g1=i/rows,(i+1)/rows,j/cuts,(j+1)/cuts; uv=CELL['corrugated'] if sheet else row_uv('roof_tile',0,L); V=[]
                for g,f,u,v in ((g0,f0,uv[0],uv[3]),(g1,f0,uv[2],uv[3]),(g1,f1,uv[2],uv[1]),(g0,f1,uv[0],uv[1])): e=a+(b-a)*g; h=ra+(rb-ra)*g; p=e+(h-e)*f; V.append((p[0],y+.02+rise*f,p[1],*N,u,v,*c))
                paint.parts[MATERIAL]+=[(V[0],V[1],V[2]),(V[0],V[2],V[3])]; n+=2
    for a,b,h in ((q[1],q[2],r1),(q[3],q[0],r0)):
        t=(b-a)/W; N=(-t[1],0.,t[0]); uv=row_uv(wall[0],0,W); V=[(a[0],y,a[1],*N,uv[0],uv[3],*wall[1]),(b[0],y,b[1],*N,uv[2],uv[3],*wall[1]),(h[0],y+.02+rise,h[1],*N,(uv[0]+uv[2])/2,uv[1],*wall[1])]; paint.parts[MATERIAL].append(tuple(V)); n+=1
    return n
def _canopy(paint,c,ax,hs,hd,y,h):   # sheet roof on four posts over a terrace, 36 triangles
    ax=np.asarray(ax,float); nv=np.array([-ax[1],ax[0]]); n=0
    for i in (-1,1):
        for j in (-1,1): n+=_block(paint,c+ax*(hs-.08)*i+nv*(hd-.08)*j,ax,.035,.035,y,y+h-.1,'metal',WHITE)-2; del paint.parts[MATERIAL][-2:]
    P=lambda i,j:(c+ax*hs*i+nv*hd*j); u0,v0,u1,v1=CELL['corrugated']; q=[P(-1,1),P(1,1),P(1,-1),P(-1,-1)]; hh=(h-.1,h-.1,h+.2,h+.2); T=[(p[0],y+e,p[1],0.,1.,0.,u,v,.8,.82,.8) for p,e,u,v in zip(q,hh,(u0,u1,u1,u0),(v1,v1,v0,v0))]
    if sh.is_ccw(sh.LinearRing(q)): T=T[::-1]
    dn=[(*v[:3],0.,-1.,0.,*v[6:8],.4,.41,.4) for v in T[::-1]]; paint.parts[MATERIAL]+=[(T[0],T[1],T[2]),(T[0],T[2],T[3]),(dn[0],dn[1],dn[2]),(dn[0],dn[2],dn[3])]; return n+4

def _plain_outline(p):   # far level: no light wells, no jogs under 60 cm; never moves a corner by more than that
    q=sh.Polygon(p.exterior,[h for h in p.interiors if sh.Polygon(h).area>60]).simplify(.6)
    return q if q.geom_type=='Polygon' and q.is_valid and q.area>1 else p
def _slice(paint,a,b,base,first,last,lot,district,fc,near,kind,top):
    if last>first: facade(paint,a,b,base,last,lot,district,fc,0 if near else 1,first,model=near,kind=kind,tall=top)
def storey_scale(district,kind):
    """Upper storeys of southern houses are about 2.8 m floor to floor (Bosa photo survey); the texture rows are 3.2 m."""
    return .875 if district=='south' and kind in ('house','mixed','apartment') else 1.
def real_height(y,base,k): return y if y<=base+STOREY else base+STOREY+(y-base-STOREY)*k
def building(paint,parts,base,lot,district,faces,detail='near',low=None,over=(),hidden=None,clip=None,kind=None,upper=None):
    """_building with real storey heights: see there. upper: StreetIndex.upper, for storeys set back behind a lower front."""
    top=max(int(f) for _,f in parts); kind=kind or LOTS.get(str(lot),{}).get('kind') or kind_of(top,sh.union_all([sh.set_precision(sh.make_valid(p),.01) for p,_ in parts],grid_size=.01).area,district,str(lot)); k=storey_scale(district,kind)
    before={n:len(v) for n,v in paint.parts.items()}; hid=hidden and (lambda a,b,n,y:hidden(a,b,n,real_height(y,base,k)))
    out=_building(paint,parts,base,lot,district,faces,detail,low,over,hid,clip,kind,upper and (lambda A,B,y:upper(A,B,str(lot),real_height(y,base,k))))
    if k!=1:
        t1,t2=base+STOREY,base+top*STOREY
        for n,v in paint.parts.items():
            i=before.get(n,0)
            if len(v)>i:
                q=np.asarray([np.asarray(t,float) for t in v[i:]]); y=q[:,:,1]; q[:,:,1]=np.where(y<=t1,y,np.where(y<=t2,t1+(y-t1)*k,t1+(t2-t1)*k+y-t2)); v[i:]=list(q)
    return out
def _building(paint,parts,base,lot,district,faces,detail,low,over,hidden,clip,kind,upper):
    """Paint one whole building. Returns dict(kind, triangles, outline) where outline is what was drawn, for the collider.
    parts: [(polygon, floors)], world XZ; taller parts win where they overlap. over: [(polygon, floors)] cadastral voladizos.
    faces: function (A, B) -> ['main'|'corner'|'side'|None], e.g. StreetIndex.classify or given_faces(edges).
    detail: 'near' openings, balconies, parapets, roof furniture; 'middle' textured flat walls, same outline; 'far' plain box.
    low: bottom of the foundation skirt (default base - 2.2). hidden(a, b, normal, top) -> True skips a covered wall.
    clip: tile box; walls lying on its border are left open for the neighbouring tile."""
    assert detail in ('near','middle','far'); near=detail=='near'; lot=str(lot); low=base-2.2 if low is None else low; n=0; before=sum(map(len,paint.parts.values()))
    parts=[(sh.set_precision(sh.make_valid(p),.01),int(f)) for p,f in parts]; top=max(f for _,f in parts); full=sh.union_all([p for p,_ in parts],grid_size=.01)
    kind=kind or LOTS.get(lot,{}).get('kind') or kind_of(top,full.area,district,lot); K=look(lot,district,top); r=random.Random(f'roof:{lot}'); over=[(p,min(f,top)) for p,f in over if f>1]
    style=r.random(); tile=dict(south=.12,inner=.22,center=.22,north=.22)[district]; pitched='sheet' if kind=='warehouse' else 'tile' if kind=='house' and style<tile else None
    rise=r.choice((.3,.55,.8)) if kind in ('house','mixed') else 1.0; covered=sh.Polygon(); drawn=[]; high=0
    levels={}; blank=LOTS.get(lot,{}).get('blank')
    for p,f in parts: levels.setdefault(f,[]).append(p)
    for f in sorted(levels,reverse=True):
        s=sh.union_all(levels[f],grid_size=.01); lower=[(k,sh.union_all(levels[k],grid_size=.01)) for k in levels if k<f]; tier=s.difference(covered,grid_size=.01); covered=covered.union(s,grid_size=.01); y=base+f*STOREY
        if clip is not None: tier=tier.intersection(clip)
        for p in sh.get_parts(sh.set_precision(sh.make_valid(tier),.01)):
            if p.geom_type!='Polygon' or p.area<1.5: continue
            if detail=='far': p=_plain_outline(p)
            p=sh.orient_polygons(p,exterior_cw=True); drawn.append(p); roofed=False
            if near and pitched and f==top and p.area>25: roofed=_pitched(paint,p,y,pitched=='sheet',(K['plain'],K['colour']),True)>0
            elif detail=='middle' and pitched and f==top and p.area>25: roofed=_pitched(paint,p,y,pitched=='sheet',(K['plain'],K['colour']),False)>0
            for ring in (p.exterior,*p.interiors):
                q=np.asarray(ring.coords); A,B=split(q[:-1],q[1:],[g for g,_ in over]+[g for _,g in lower]); d=B-A; L=np.linalg.norm(d,axis=1); ok=L>.02; A,B,d,L=A[ok],B[ok],d[ok],L[ok]; N=np.column_stack((-d[:,1],d[:,0]))/L[:,None]; F=faces(A,B); mid=(A+B)/2+N*.15
                if not len(A): continue
                U=upper(A,B,y) if upper else list(F); step=np.zeros(len(A),int)   # storeys behind a lower part of the same lot
                for k,g in lower: step=np.maximum(step,np.where(sh.contains_xy(g,mid[:,0],mid[:,1]),k,0))
                if blank: F=[None]*len(A); U=[None]*len(A)
                edge=np.zeros(len(A),bool)
                if clip is not None:
                    x0,z0,x1,z1=clip.bounds
                    for i,v in ((0,x0),(0,x1),(1,z0),(1,z1)): edge|=(np.abs(A[:,i]-v)<.02)&(np.abs(B[:,i]-v)<.02)
                under=np.zeros(len(A),int)   # storeys hidden behind an overhang on each wall
                for g,k in over: under=np.maximum(under,np.where(sh.contains_xy(g,mid[:,0],mid[:,1]),min(k,f),0))
                for a,b,l,nv,fc,e,u,uc,st in zip(A,B,L,N,F,edge,under,U,step):
                    if e: continue
                    if hidden and hidden(a,b,nv,y): 
                        if detail!='far' and not st and not hidden(a,b,nv,base): _skirt(paint,a,b,low,base)
                        continue
                    if detail=='far' and not ((fc or uc) and l>1.5) and not u and not st: plain_wall(paint,a,b,base,f,*(K['raw'] if fc is None else (K['plain'],K['colour'])),0,0.,False,low-base); continue
                    if not st and not (hidden and hidden(a,b,nv,base)): _skirt(paint,a,b,low,base)
                    fine=near and uc!='back'; uf='side' if uc=='back' else uc   # walls no street sees keep flat windows
                    if st: _slice(paint,a,b,base,max(int(u),int(st)),f,lot,district,uf,fine,kind,top)
                    elif u: _slice(paint,a,b,base,0,1,lot,district,fc,near,kind,top); _slice(paint,a,b,base,int(u),f,lot,district,fc or uf,near if fc else fine,kind,top)   # street storey below the overhang, then whatever rises above it
                    elif fc or not uc: _slice(paint,a,b,base,0,f,lot,district,fc,near,kind,top)
                    else: _slice(paint,a,b,base,0,1,lot,district,None,near,kind,top); _slice(paint,a,b,base,1,f,lot,district,uf,fine,kind,top)
                    if near and not roofed and p.area>=15:   # parapet: outer face, coping, inner face; cornice on the street
                        w=_Wall(paint,a,b,y); c=K['colour']; row=K['plain']
                        if fc is None: row,c=K['raw']
                        w.front(0,l,0,rise,0,row_uv(row,0,l,0,rise),c); w.flat(0,l,rise,-.14,0,CELL['light'],K['trim'] if fc else (.7,.69,.66),True)
                        w.quad(((l,0,-.14),(0,0,-.14),(0,rise,-.14),(l,rise,-.14)),((0,1.6+19.2-.1),(l,1.6+19.2-.1),(l,19.3),(0,19.3)),(0,0,-1),(.85,.85,.85))
                        if fc and l>1 and kind!='tower': w.box(0,l,rise-.2,rise+.04,.004,.12,CELL['light'],K['trim'],CELL['soffit'])
                        w.done()
            _tri_up(paint,p,y)
            if f==top and p.area>high: high=p.area; roof=(p,y,roofed)
    if high>32 and detail!='far' and not roof[2] and (clip is None or clip.buffer(-3).contains(sh.point_on_surface(roof[0]))):
        p,y,_=roof; inner=p.buffer(-.35); c=np.array(sh.point_on_surface(p.buffer(-1.6) if not p.buffer(-1.6).is_empty else p).coords[0]); q=np.asarray(p.exterior.coords); e=q[1:]-q[:-1]; ax=e[np.argmax(np.hypot(*e.T))]; ax=ax/np.hypot(*ax); nv=np.array([-ax[1],ax[0]])
        fits=lambda c,hs,hd:inner.contains(sh.Polygon([c-ax*hs-nv*hd,c+ax*hs-nv*hd,c+ax*hs+nv*hd,c-ax*hs+nv*hd]))
        big=kind in ('apartment','tower'); hs,hd,h=(2.6,1.9,2.9) if big else (1.25,1.1,2.2)
        if top>=2 and fits(c,hs,hd) and r.random()<.75:
            _block(paint,c,ax,hs,hd,y,y+h,K['raw'][0],K['raw'][1],near); 
            if r.random()<.75: _tank(paint,c-ax*(hs-.75),y+h,near)
        elif fits(c,.7,.7): _tank(paint,c,y,near)
        g=c+ax*(hs+2.1)
        if near and kind in ('house','mixed') and district!='north' and r.random()<.40:
            for g in (c+ax*(hs+2.1),c-ax*(hs+2.1),c+nv*(hd+1.9)):
                if fits(g,1.8,1.5): _canopy(paint,g,ax,1.8,1.5,y,2.35); break
    body=covered
    for p,f in over:
        if clip is not None: p=p.intersection(clip)
        overhang(paint,sh.set_precision(sh.make_valid(p),.01),base,f,lot,district,faces,body,1,near,kind,top)
    return dict(kind=kind,floors=top,triangles=sum(map(len,paint.parts.values()))-before,outline=sh.union_all(drawn,grid_size=.01) if drawn else sh.Polygon())

def given_faces(edges):
    """faces() for hand-picked street edges: [((x,z),(x,z),'main'|'corner'|'side')]. An edge matches when its midpoint lies on a listed one."""
    lines=[(sh.LineString([a,b]),k) for a,b,k in edges]
    return lambda A,B:[next((k for l,k in lines if l.distance(sh.Point((np.asarray(a)+b)/2))<.05),None) for a,b in zip(A,B)]

def apply(assets_dir,tiles,**kw):
    """Demo: rebuild the cadastral buildings of these tiles in a game copy with the facade kit."""
    import demo_blocks; return demo_blocks.run(assets_dir,tiles,**kw)
