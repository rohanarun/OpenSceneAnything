from afac import *
import open3d as o3d
def relief(i,sub=1,show=False):
    Z=np.load(f'facz1/{i}.npy').copy(); R,C=cam(i); im=get(i); X=(RAY*Z[...,None])@R.T+C
    # pixel box of the cab, from its 3D bounds
    B=np.array([(x,y,z) for x in(-.35,1.95) for y in(-.05,1.25) for z in(.85,2.3)]); q=(B-C)@R; u=K[0,0]*q[:,0]/q[:,2]+K[0,2]; v=K[1,1]*q[:,1]/q[:,2]+K[1,2]; x0,x1,y0,y1=[int(np.clip(t,0,lim)) for t,lim in((u.min()-10,1919),(u.max()+10,1919),(v.min()-25,1079),(v.max(),1079))]
    zb=-C[1]/1.; on=(Z<(1.65-C[1]))&(Z>(-.45-C[1])); gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    door=np.zeros_like(on); door[y0:y1,x0:x1]=True
    m=door&(on|(gray<135))&(X[...,1]<9); 
    return Z,X,im,m,(x0,x1,y0,y1),on
if __name__=='__main__':
    r=[]
    for i in (66,72,76):
        Z,X,im,m,b,on=relief(i); v=im.copy(); v[~m]=(255,0,255); v2=im.copy(); v2[~on]=(255,0,255); x0,x1,y0,y1=b; r.append(np.hstack([cv2.resize(q[y0:y1,x0:x1],(700,600)) for q in(im,v,v2)])); print(i,b)
def cab_mesh(i=76):
    from scipy import ndimage as nd
    Z,X,im,m,(x0,x1,y0,y1),on=relief(i); R,C=cam(i); gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    m=m&((X[...,0]<2.02)|~on); col=np.arange(1920)[None]; q=(np.array([2.0,.1,1.5])-C)@R; lim=K[0,0]*q[0]/q[2]+K[0,2]; m&=col<lim
    lab,n=nd.label(m); body=lab[int(y1-40),int((x0*.55+x1*.45))]; m=(lab==body); hole=nd.binary_closing(m,iterations=1); m=hole
    src=m&on&(nd.minimum_filter(Z,5)*1.03>Z); ii=nd.distance_transform_edt(~src,return_distances=False,return_indices=True); D=Z[ii[0],ii[1]]; D=np.minimum(D,(1.25-C[1])/np.maximum((RAY@R.T)[...,1],.2)); D=cv2.medianBlur(D.astype(np.float32),5)
    P=(RAY*D[...,None])@R.T+C; ys,xs=np.where(m); ys,xs=ys[(P[ys,xs,2]>.9)],xs[(P[ys,xs,2]>.9)]; id_=-np.ones(m.shape,int); id_[ys,xs]=np.arange(len(ys)); a,b,c,d=id_[:-1,:-1],id_[:-1,1:],id_[1:,1:],id_[1:,:-1]; ok=(a>=0)&(b>=0)&(c>=0)&(d>=0); z4=np.stack([D[:-1,:-1],D[:-1,1:],D[1:,1:],D[1:,:-1]],-1); ok&=(z4.max(-1)-z4.min(-1))<.25; f=np.r_[np.c_[a[ok],b[ok],c[ok]],np.c_[a[ok],c[ok],d[ok]]]
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(P[ys,xs]),o3d.utility.Vector3iVector(f.astype(np.int32)))
