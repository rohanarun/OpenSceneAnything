from afac import *
import open3d as o3d
m=o3d.io.read_triangle_mesh('fac_mesh.ply'); sc=o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m)); os.makedirs('facz1',exist_ok=True); E=[]
for i in IDX:
    Z=np.load(f'facz/{i}.npy'); R,C=cam(i); r=sc.create_rays_pinhole(o3d.core.Tensor(K),o3d.core.Tensor(np.linalg.inv(np.array(V[i]['c2w']))),1920,1080).numpy(); d=(r[...,3:]@R[:,2]); t=sc.cast_rays(o3d.core.Tensor(r))['t_hit'].numpy()*d
    l=np.where(np.isfinite(t)&(t>0),np.log(np.maximum(t,1e-3)/Z),np.nan)[2::4,2::4].astype(np.float32); ok=np.abs(l)<.09; q=np.where(ok,l,0).astype(np.float32); lz=np.log(Z[2::4,2::4]).astype(np.float32)
    # edge-aware smoothing in slices of log depth
    num=np.zeros_like(q); den=np.zeros_like(q); lv=np.arange(lz.min()-.1,lz.max()+.2,.1)
    for c0 in lv:
        w=(np.exp(-.5*((lz-c0)/.07)**2)*ok).astype(np.float32); a=cv2.GaussianBlur(q*w,(0,0),7); b=cv2.GaussianBlur(w,(0,0),7); k=np.maximum(0,1-np.abs(lz-c0)/.1); num+=k*a; den+=k*b
    cor=num/(den+.004); LZ=np.log(Z); up=cv2.resize(cor,(1920,1080),interpolation=cv2.INTER_LINEAR); E.append(np.median(np.abs(l[ok]))); np.save(f'facz1/{i}.npy',(Z*np.exp(up)).astype(np.float32))
print('median disagreement',np.round(E[::6],4))
