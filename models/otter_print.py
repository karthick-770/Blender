"""Turn the furry otter into one solid, printable figurine (60 mm long).

Usage: python otter_print.py otter_v5.blend OUTDIR fine|soft   (fine: resin or full colour; soft: filament)
Writes OUTDIR/otter_<kind>.stl, .ply (with colour) and print_<kind>.blend.
"""
import bpy,bmesh,sys,numpy as np,time
from mathutils.kdtree import KDTree
SRC_FILE,OUT,kind=sys.argv[1:4]; VOX,R,KEEP,TRI=dict(fine=(.075,.115,.30,420000),soft=(.11,.17,.18,260000))[kind]; MM=60/28.1
t0=time.time(); rng=np.random.default_rng(4)
bpy.ops.wm.open_mainfile(filepath=SRC_FILE); D=bpy.data
V,F,C,G=[],[],[],[]; n0=0; NAME=""
def add(v,f,c):
    global n0
    V.append(v); F.append(f+n0); C.append(c); G.append(np.full(len(v),NAME=="Body" or NAME.startswith("Fur"))); n0+=len(v)
EAR={n:np.mean([D.objects[n].matrix_world@v.co for v in D.objects[n].data.vertices],0) for n in ("Ear.L","Ear.R")}; AXIS=EAR["Ear.R"]-EAR["Ear.L"]; AXIS/=np.linalg.norm(AXIS)
SKIP=("Backdrop","Mouth","Glint")
for o in D.objects:
    if o.type=="MESH" and not o.name.startswith(SKIP):
        NAME=o.name; me=o.data.copy(); me.transform(o.matrix_world); bm=bmesh.new(); bm.from_mesh(me); bmesh.ops.triangulate(bm,faces=bm.faces); bm.to_mesh(me)
        v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get("co",v); v=v.reshape(-1,3)
        if o.name in EAR: v=(v+AXIS*(.36 if o.name=="Ear.L" else -.36)).astype(np.float32)             # no fur around them here: sink them in so they cannot snap off
        f=np.empty(len(me.polygons)*3,np.int32); me.polygons.foreach_get("vertices",f); a=me.color_attributes.get("col")
        if a: c=np.empty(len(v)*4,np.float32); a.data.foreach_get("color",c); c=c.reshape(-1,4)[:,:3]
        else: c=np.tile(np.array(me.materials[0].diffuse_color)[:3],(len(v),1))
        if o.name=="Heart Pebble": c=c*np.array((.17,.17,.175))
        if o.name=="Body": lb=c.mean(1,keepdims=True); wb=np.clip((lb-.12)/.35,0,1); c=c*(1.05-.17*wb)*(1-.42*wb)+np.array((.76,.615,.475))*.42*wb
        add(v,f.reshape(-1,3),c.astype(np.float32))
EYES=[np.mean([o.matrix_world@v.co for v in o.data.vertices],0) for o in D.objects if o.name.startswith('Eye.')]
from mathutils.bvhtree import BVHTree
def tree(nm): m=D.objects[nm].data; return BVHTree.FromPolygons([v.co[:] for v in m.vertices],[p.vertices[:] for p in m.polygons])
assert all(np.allclose(np.array(D.objects[n].matrix_world),np.eye(4)) for n in ("Body","Arm.L","Arm.R"))
GL=[(np.mean([v.co for v in o.data.vertices],0),.19 if "small" not in o.name else .09) for o in D.objects if o.name.startswith("Glint")]; print("glints",len(GL))
BVH={n:tree(n) for n in ("Body","Arm.L","Arm.R")}; big=1.0 if kind=="fine" else 1.45; K=8
def tone(c):                                                                              # hair colours read brighter on a solid surface
    l=c.mean(-1,keepdims=True); w=np.clip((l-.12)/.35,0,1); return (c*(.62+.32*w))*(1-.42*w)+np.array((.76,.615,.475))*.42*w
#      keep   half width  thickness  height
SET={"Fur Locks":(.36,.185,.085,.10),"Fur Locks Arm.L":(.55,.15,.075,.09),"Fur Locks Arm.R":(.55,.15,.075,.09),"Fur Head Locks":(.62,.135,.070,.085),"Fur Cheeks":(.17,.105,.058,.055),"Fur Face":(.20,.095,.052,.045),"Fur Neck":(.12,.13,.065,.07)}
wid=np.array([.55,.95,1,.86,.52,.10]); hgt=np.array([-.4,.45,.9,1,.95,.75])
for o in list(D.objects):
    if o.type!="CURVES" or o.name not in SET: continue
    NAME=o.name; keep,W,TH,HH=SET[o.name]; W,TH,HH=W*big,TH*big,HH*big
    d=o.data; n=len(d.curves)
    p=np.empty(n*18,np.float32); d.attributes["position"].data.foreach_get("vector",p); p=p.reshape(n,6,3)
    c=np.empty(n*24,np.float32); d.attributes["col"].data.foreach_get("color",c); c=c.reshape(n,6,4)[...,:3]
    L=np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1); clear=np.min([np.linalg.norm(p-e,axis=2).min(1) for e in EYES],0)>.62+W*1.2
    idx=np.where((L>.34)&clear&(rng.random(n)<keep/big**1.5))[0]; p,c,L=p[idx],c[idx],L[idx]; m=len(idx)
    T=BVH["Arm.L" if "Arm.L" in o.name else "Arm.R" if "Arm.R" in o.name else "Body"]; k=np.minimum(1,L/.9)[:,None]*rng.uniform(.85,1.2,(m,1))
    P=np.empty((m,6,3)); N=np.empty((m,6,3))
    for i in range(m):
        for j in range(6): a,nn,_,_=T.find_nearest(p[i,j].tolist()); P[i,j]=a; N[i,j]=nn
    P+=N*(HH*k*hgt)[...,None]                                                             # hug the body, tip slightly proud of the next lock
    X=np.gradient(P,axis=1); X/=np.linalg.norm(X,axis=2)[...,None]+1e-9; S=np.cross(X,N); S/=np.linalg.norm(S,axis=2)[...,None]+1e-9; U=np.cross(S,X)
    th=np.arange(K)/K*2*np.pi
    v=P[:,:,None]+(W*k*wid)[...,None,None]*np.cos(th)[:,None]*S[:,:,None]+(TH*k*np.minimum(1,wid*1.1))[...,None,None]*np.sin(th)[:,None]*U[:,:,None]
    ring=lambda i,j:i*K+j%K; f=[]
    for i in range(5):
        for j in range(K): f+=[(ring(i,j),ring(i,j+1),ring(i+1,j+1)),(ring(i,j),ring(i+1,j+1),ring(i+1,j))]
    for j in range(1,K-1): f+=[(0,j+1,j),(ring(5,0),ring(5,j),ring(5,j+1))]
    f=(np.array(f)[None]+np.arange(m)[:,None,None]*6*K).reshape(-1,3); c=tone(c)
    add(v.reshape(-1,3).astype(np.float32),f,np.repeat(c[:,:,None],K,2).reshape(-1,3)); print("tufts",o.name,m)
V=np.concatenate(V); F=np.concatenate(F).astype(np.int32); C=np.concatenate(C)
z0=np.percentile(V[:,2],0.0)+.30; V[:,2]=np.maximum(V[:,2],z0)-z0                       # small flat foot so it stands
me=D.meshes.new("Otter print"); me.vertices.add(len(V)); me.vertices.foreach_set("co",V.ravel()); me.loops.add(F.size); me.loops.foreach_set("vertex_index",F.ravel())
me.polygons.add(len(F)); me.polygons.foreach_set("loop_start",np.arange(0,F.size,3)); me.update(calc_edges=True)
for o in list(D.objects):
    if o.name!="Backdrop" and o.type in("MESH","CURVES","CURVE"): D.objects.remove(o)
ob=D.objects.new("Otter print",me); bpy.context.scene.collection.objects.link(ob); bpy.context.view_layer.objects.active=ob; ob.select_set(True)
me.remesh_voxel_size=VOX; me.use_remesh_fix_poles=False; bpy.ops.object.voxel_remesh(); me=ob.data; print("remesh",len(me.polygons),round(time.time()-t0))
sm=ob.modifiers.new("s","SMOOTH"); sm.factor=.4; sm.iterations=3 if kind=="fine" else 5
dc=ob.modifiers.new("d","DECIMATE"); dc.ratio=min(1,TRI/(2*len(me.polygons))); bpy.ops.object.modifier_apply(modifier="s"); bpy.ops.object.modifier_apply(modifier="d")
bm=bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.triangulate(bm,faces=bm.faces)
seen=set(); parts=[]                                                                       # keep the one big piece
bm.verts.ensure_lookup_table()
for s in bm.verts:
    if s.index in seen: continue
    st=[s]; seen.add(s.index); comp=[]
    while st:
        q=st.pop(); comp.append(q)
        for e in q.link_edges:
            t=e.other_vert(q)
            if t.index not in seen: seen.add(t.index); st.append(t)
    parts.append(comp)
parts.sort(key=len,reverse=True); print("parts",[len(p) for p in parts[:6]],len(parts))
bmesh.ops.delete(bm,geom=[v for p in parts[1:] for v in p],context="VERTS")
bad=sum(not e.is_manifold for e in bm.edges); vol=bm.calc_volume(signed=True); bm.to_mesh(ob.data); me=ob.data
v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get("co",v); v=v.reshape(-1,3)
f=np.empty(len(me.polygons)*3,np.int32); me.polygons.foreach_get("vertices",f); f=f.reshape(-1,3); a,b,c=(v[f[:,i]].astype(float) for i in range(3))
sv=np.einsum("ij,ij->i",a,np.cross(b,c))/6; com=((a+b+c)/4*sv[:,None]).sum(0)/sv.sum(); base=v[v[:,2]<.06]
print(f"open/bad edges {bad}; triangles {len(f)}; volume {vol*MM**3/1000:.1f} ml; size mm {(np.ptp(v,axis=0)*MM).round(1)}")
print("balance point",com.round(2),"foot x",base[:,0].min().round(1),base[:,0].max().round(1),"y",base[:,1].min().round(1),base[:,1].max().round(1),len(base))
SRC=BVHTree.FromPolygons(V.tolist(),F.tolist()); col=np.empty((len(v),3)); G=np.concatenate(G); fur=np.empty(len(v),bool)
for i,p in enumerate(v):                                                                  # colour of the exact nearest surface point: crisp edges
    q,_,t,_=SRC.find_nearest(p.tolist()); w=1/(np.linalg.norm(V[F[t]]-np.array(q),axis=1)+1e-4); col[i]=(C[F[t]]*w[:,None]).sum(0)/w.sum(); fur[i]=G[F[t][0]]
from scipy.spatial import cKDTree                                                         # even out patchy fur colours, keep a hint of light tips
fi=np.where(fur)[0]; kt=cKDTree(v[fi][::4]); _,nb=kt.query(v[fi],k=90); soft_=col[fi][::4][nb].mean(1); col[fi]=.42*col[fi]+.58*soft_
for g,rad in GL:                                                                          # white sparkle in the eyes
    col[np.linalg.norm(v+(0,0,z0)-g,axis=1)<rad]=.92
at=me.color_attributes.new("col","FLOAT_COLOR","POINT"); at.data.foreach_set("color",np.c_[col,np.ones(len(col))].astype(np.float32).ravel())
me.materials.clear(); me.shade_smooth()
s=me.copy(); s.transform(__import__("mathutils").Matrix.Scale(MM,4)); t=np.zeros(len(f),dtype=[("n","<f4",3),("v","<f4",(3,3)),("a","<u2")]); t["v"]=(v*MM)[f]; nn=np.cross(b-a,c-a); t["n"]=nn/(np.linalg.norm(nn,axis=1)[:,None]+1e-12)
with open(f"{OUT}/otter_{kind}.stl","wb") as h: h.write(b"otter, millimetres".ljust(80,b" ")); h.write(np.uint32(len(f)).tobytes()); h.write(t.tobytes())
bpy.ops.wm.save_as_mainfile(filepath=__import__("os").path.abspath(f"{OUT}/print_{kind}.blend")); print("done",round(time.time()-t0))

# ---- close any torn edges, then read the saved STL back and check it
import bpy,bmesh,numpy as np
bpy.ops.wm.open_mainfile(filepath=f"{OUT}/print_{kind}.blend"); ob=bpy.data.objects["Otter print"]; bm=bmesh.new(); bm.from_mesh(ob.data)
for r in range(8):
    bad=[e for e in bm.edges if not e.is_manifold]; print("round",r,"bad",len(bad))
    if not bad: break
    over=[e for e in bad if len(e.link_faces)>2]
    if over or r: bmesh.ops.delete(bm,geom=list({v for e in (bad if r else over) for v in e.verts}),context="VERTS")      # from round 2: cut the whole torn patch out
    while True:                                                                      # no pinched corners left before closing
        pinch=[v for v in bm.verts if sum(len(e.link_faces)==1 for e in v.link_edges)>2]
        if not pinch: break
        bmesh.ops.delete(bm,geom=pinch,context="VERTS")
    lone=[v for v in bm.verts if not v.link_faces]; bmesh.ops.delete(bm,geom=lone,context="VERTS")
    bmesh.ops.holes_fill(bm,edges=[e for e in bm.edges if len(e.link_faces)==1],sides=0); bmesh.ops.triangulate(bm,faces=bm.faces)
bmesh.ops.recalc_face_normals(bm,faces=bm.faces); print("volume",bm.calc_volume(signed=True)); bm.to_mesh(ob.data); me=ob.data; MM=60/28.1
v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get("co",v); v=v.reshape(-1,3); f=np.empty(len(me.polygons)*3,np.int32); me.polygons.foreach_get("vertices",f); f=f.reshape(-1,3)
v=v*MM; v[:,2]-=v[:,2].min(); t=np.zeros(len(f),dtype=[("n","<f4",3),("v","<f4",(3,3)),("a","<u2")]); t["v"]=v[f]; n=np.cross(t["v"][:,1]-t["v"][:,0],t["v"][:,2]-t["v"][:,0]); t["n"]=n/(np.linalg.norm(n,axis=1)[:,None]+1e-12)
open(f"{OUT}/otter_{kind}.stl","wb").write(b"otter, millimetres".ljust(80,b" ")+np.uint32(len(f)).tobytes()+t.tobytes()); bpy.ops.wm.save_mainfile()
# read the saved STL back from disk and check it alone
d=np.fromfile(f"{OUT}/otter_{kind}.stl",dtype=t.dtype,offset=84); p,i=np.unique(d["v"].reshape(-1,3),axis=0,return_inverse=True); i=i.reshape(-1,3); i=i[(i[:,0]!=i[:,1])&(i[:,1]!=i[:,2])&(i[:,0]!=i[:,2])]
e=np.sort(np.concatenate([i[:,[0,1]],i[:,[1,2]],i[:,[2,0]]]),1); _,c=np.unique(e,axis=0,return_counts=True); print("STL file: triangles",len(d),"open edges",(c==1).sum(),"edges with >2 faces",(c>2).sum(),"size",np.ptp(p,axis=0).round(1))

# ---- same model with its colours
import bpy,numpy as np
from mathutils import Matrix
bpy.ops.wm.open_mainfile(filepath=f"{OUT}/print_{kind}.blend"); ob=bpy.data.objects["Otter print"]; me=ob.data; MM=60/28.1
me.transform(Matrix.Scale(MM,4)); z=min(v.co.z for v in me.vertices); me.transform(Matrix.Translation((0,0,-z))); me.color_attributes.active_color=me.color_attributes["col"]
bpy.ops.object.select_all(action="DESELECT"); ob.select_set(True); bpy.context.view_layer.objects.active=ob
bpy.ops.wm.ply_export(filepath=f"{OUT}/otter_{kind}.ply",export_selected_objects=True,export_colors="SRGB",export_normals=False,export_uv=False,forward_axis="Y",up_axis="Z",apply_modifiers=False)
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.wm.ply_import(filepath=f"{OUT}/otter_{kind}.ply"); m=bpy.context.object.data
c=np.empty(len(m.vertices)*4,np.float32); m.color_attributes[0].data.foreach_get("color",c); v=np.array([x.co for x in m.vertices])
import bmesh; b=bmesh.new(); b.from_mesh(m); print("PLY read back: triangles",len(m.polygons),"size",np.ptp(v,axis=0).round(1),"bad edges",sum(not e.is_manifold for e in b.edges),"colour range",c.reshape(-1,4)[:,:3].min(0).round(2),c.reshape(-1,4)[:,:3].max(0).round(2))
