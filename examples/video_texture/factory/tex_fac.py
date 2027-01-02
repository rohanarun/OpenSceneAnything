from afac import *
import open3d as o3d,scipy.sparse as sp
TV=list(range(10,83,6)); m=o3d.io.read_triangle_mesh('fac_mesh1.ply'); m0=o3d.io.read_triangle_mesh('fac_mesh.ply'); q=np.asarray(m.vertices); m.remove_vertices_by_mask(q[:,1]<-5); q=np.asarray(m0.vertices); m0.remove_vertices_by_mask(q[:,1]>-4.94); m=m+m0
from cab import cab_mesh
q=np.asarray(m.vertices); m.remove_vertices_by_mask((q[:,0]>-.45)&(q[:,0]<1.82)&(q[:,1]>-.3)&(q[:,1]<1.9)&(q[:,2]>.93)&(q[:,2]<2.5)); cb=cab_mesh(); print('cab',len(cb.vertices),np.asarray(cb.vertices).min(0).round(2),np.asarray(cb.vertices).max(0).round(2)); m=m+cb
def quad(a,b,c,d,nu,nv):
    a,b,c,d=map(np.array,(a,b,c,d)); u,v=np.meshgrid(np.linspace(0,1,nu),np.linspace(0,1,nv),indexing='ij'); u,v=u[...,None],v[...,None]; P=(a*(1-u)+b*u)*(1-v)+(d*(1-u)+c*u)*v; i=np.arange(nu*nv).reshape(nu,nv); f=np.stack([i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,1:]],-1).reshape(-1,4); return P.reshape(-1,3),np.r_[f[:,[0,1,2]],f[:,[0,2,3]]]
x0,x1,y0,y1,z1=-12.2,12.3,-19.,26.,8.7; parts=[quad((x0,y0,-.012),(x1,y0,-.012),(x1,9.4,-.012),(x0,9.4,-.012),160,180),quad((x0,y0,z1),(x1,y0,z1),(x1,9.4,z1),(x0,9.4,z1),120,140),quad((x0,y0,0),(x0,9.4,0),(x0,9.4,z1),(x0,y0,z1),140,60),quad((x1,y0,0),(x1,9.4,0),(x1,9.4,z1),(x1,y0,z1),140,60),quad((-16,y1,-.02),(18,y1,-.02),(18,y1,14),(-16,y1,14),200,90),quad((-16,9,-.01),(18,9,-.01),(18,y1,-.01),(-16,y1,-.01),150,90)]
bg=o3d.geometry.TriangleMesh()
for v,f in parts: bg+=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),o3d.utility.Vector3iVector(f.astype(np.int32)))
from panels import apply; m=apply(m,quad); m=m+bg; m.compute_vertex_normals(); P=np.asarray(m.vertices).astype(np.float32); F=np.asarray(m.triangles); N=np.asarray(m.vertex_normals); sc=o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
n=len(P); e=np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]; A=sp.csr_matrix((np.ones(len(e),np.float32),(e[:,0],e[:,1])),(n,n)); A=A+A.T; A.data[:]=1; A=sp.diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1)).astype(np.float32)@A
W=[]
for a in TV:
    R,C=cam(a); q=(P-C)@R; z=q[:,2]; zz=np.where(z>.05,z,1); u=K[0,0]*q[:,0]/zz+K[0,2]; v=K[1,1]*q[:,1]/zz+K[1,2]; d=P-C; L=np.linalg.norm(d,axis=1); d/=L[:,None]; t=sc.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(C,P.shape),d].astype(np.float32)))['t_hit'].numpy(); vis=(t>L*(1-.02)-.05).astype(np.float32); vis=(A@vis>.8)*vis
    vis=A@(A@vis)*vis; ins=(z>.05)*np.clip(np.minimum(np.minimum(u,1920-u)/60,np.minimum(v/40,(1080-v)/260)),0,1); fc=np.clip(np.abs((N*d).sum(1)),.05,1); W.append(ins*(vis*fc+2e-4)*(1/np.maximum(z,1))**.5)
W=np.stack(W,1).astype(np.float32); bad=W.max(1)<=0; W[bad]=1e-9; print('verts',n,'seen',(W.max(1)>1e-3).mean())
os.makedirs('tex_fac',exist_ok=True); 
for a in TV: cv2.imwrite(f'tex_fac/t{a}.png',get(a))
json.dump({'size':[1920,1080],'t':[f't{a}.png' for a in TV]},open('tex_fac/names.json','w'))
np.savez('fac_scene.npz',P=P,F=F.astype(np.int32),W=W,C=np.array([V[a]['c2w'] for a in TV]),K=K,sigma=1.15)
json.dump([{'name':f'v{i}','c2w':V[i]['c2w']} for i in (19,43,67)],open('vtf.json','w'))
