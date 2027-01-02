"""Factory without the forklift: geometry removed, and a clean plate made for every texture frame.
Hidden places use other frames that saw them; floor and daylight nobody filmed are filled smoothly, surface by surface."""
from afac import *
import open3d as o3d,scipy.sparse as sp,scipy.sparse.linalg as sl
from scipy import ndimage as nd
from tex_fac_quad import quad
D=dict(np.load('fac_scene.npz',allow_pickle=True)); names=list(D['names']); ix=names.index; P,F,fl,W=D['P'],D['F'],D['objs'],D['W']; c=P[F].mean(1); x,y,z=c.T
truck=np.isin(fl,[ix('forklift'),ix('driver'),ix('forklift mast')])
gone=truck|((x>-1.0)&(x<2.40)&(y>-.9)&(y<5.3)&(z>.04)&(z<5.1))|((x>-2.45)&(x<2.86)&(y>5.0)&(y<9.0)&(z>.03)&(z<4.05))|((x>2.0)&(x<2.66)&(y>-.9)&(y<5.3)&(z>2.35)&(z<5.3))
qv,qf=quad((2.72,.5,0),(2.72,3.9,0),(2.72,3.9,2.3),(2.72,.5,2.3),70,50); nP=len(P); 
wv,wf=quad((2.85,6.12,0),(9.,6.12,0),(9.,6.12,5.6),(2.85,6.12,5.6),150,130); tv,tf=quad((-2.7,6.12,4.1),(2.85,6.12,4.1),(2.85,6.12,5.6),(-2.7,6.12,5.6),130,40)      # door jamb and lintel, behind the measured wall
P1=np.r_[P,qv,wv,tv].astype(np.float32); F1=np.r_[F[~gone],qf+nP,wf+nP+len(qv),tf+nP+len(qv)+len(wv)]; l1=np.r_[fl[~gone],np.full(len(qf),ix('wrapped packs')),np.full(len(wf)+len(tf),ix('back wall'))]
def scene(p,f): s=o3d.t.geometry.RaycastingScene(); s.add_triangles(o3d.core.Tensor(p.astype(np.float32)),o3d.core.Tensor(f.astype(np.uint32))); return s
ST=scene(P,F[truck]); S0=scene(P,F); S1=scene(P1,F1); TV=list(range(10,83,6)); INF=4294967295
def solid(bx):                                                 # coarse volumes of the truck, for a mask without gaps
    m=o3d.geometry.TriangleMesh()
    for x0,x1,y0,y1,z0,z1 in bx: b=o3d.geometry.TriangleMesh.create_box(x1-x0,y1-y0,z1-z0); b.translate((x0,y0,z0)); m+=b
    return scene(np.asarray(m.vertices),np.asarray(m.triangles))
SB=solid([(-.47,1.95,-.08,1.25,0,1.02),(-.45,.50,-.02,1.25,.9,1.42),(1.30,1.95,.0,1.25,.9,1.28),(1.66,2.16,.12,1.15,0,4.1),(2.0,2.36,.1,1.15,2.3,3.4),(-.15,1.8,.0,1.25,.9,2.28)])
def first(s,a): r=s.create_rays_pinhole(o3d.core.Tensor(K),o3d.core.Tensor(np.linalg.inv(np.array(V[a]['c2w']))),1920,1080); h=s.cast_rays(r); return h['primitive_ids'].numpy(),h['t_hit'].numpy(),r.numpy()
info={}
for a in TV:
    R,C=cam(a); h,t,r=first(ST,a); h0,t0,_=first(S0,a); sil=(h<INF)&(t<t0*1.02+.05); hb,tb,_=first(SB,a); hx,tx,_=first(scene(P,F[~truck]),a) if a>=10 else (0,0,0); sil|=(hb<INF)&(tb<np.where(np.isfinite(tx),tx,1e9)+.9); Zd=np.load(f'facz1/{a}.npy'); Xd=(RAY*Zd[...,None])@R.T+C; sil|=(Xd[...,0]>-.5)&(Xd[...,0]<2.2)&(Xd[...,1]>-.3)&(Xd[...,1]<1.6)&(Xd[...,2]>.12)&(Xd[...,2]<4.3); h1,t1,_=first(S1,a); L=np.where(h1<INF,l1[np.minimum(h1,len(l1)-1)],ix('yard')); X=(r[...,:3]+r[...,3:]*np.where(np.isfinite(t1),t1,60)[...,None]).astype(np.float32)
    sc_=max(1,int(6+26/max(.8,-C[1]+.3))); hid=cv2.dilate(sil.astype(np.uint8),cv2.getStructuringElement(2,(2*sc_+1,)*2)); hid=cv2.morphologyEx(hid,cv2.MORPH_CLOSE,np.ones((2*sc_+1,)*2))>0
    flo=(X[...,2]<.06)&(X[...,1]<5.8)&(X[...,0]>-9)&(X[...,0]<8); cls=np.full(L.shape,3); cls[flo]=1; op=(X[...,1]>5.9)&((L==ix('yard'))|(X[...,1]>9)); cls[op]=2; cls[(X[...,1]>5.6)&(X[...,2]<.07)&(X[...,0]>-2.6)&(X[...,0]<2.84)]=2
    # truck reflected in the glossy floor, and its contact shadow
    d=r[...,3:].copy(); d[...,2]*=-1; q=np.concatenate([X+np.array([0,0,.01],np.float32),d],-1)[::2,::2].astype(np.float32).copy(); hr=ST.cast_rays(o3d.core.Tensor(q))['primitive_ids'].numpy()<INF; hr=cv2.resize(hr.astype(np.uint8),(1920,1080),interpolation=0); hr=cv2.dilate(hr,np.ones((4*sc_+1,6*sc_+1)))>0; sh=(X[...,0]>-.9)&(X[...,0]<2.5)&(X[...,1]>-.75)&(X[...,1]<2.0)
    ref=flo&(hr|sh)&~hid; bh=cv2.dilate(hid.astype(np.uint8),np.ones((2*max(9,sc_)+1,)*2))>0; info[a]=dict(bh=bh,im=get(a).astype(np.float32),hid=hid,ref=ref,cls=cls,X=X,depth=None)
def membrane(im,mask,cls,f=4):
    """Smooth fill of the masked pixels, each surface class from its own surroundings."""
    h,w=1080//f,1920//f; m=mask[f//2::f,f//2::f]; k=cls[f//2::f,f//2::f]; s=cv2.blur(im,(f*2+1,)*2)[f//2::f,f//2::f]; out=s.copy()
    for cl in (1,2,3):
        reg=(k==cl); u=m&reg; n=int(u.sum())
        if n==0: continue
        good=reg&~m; id_=-np.ones((h,w),int); id_[u]=np.arange(n); yy,xx=np.where(u); I,J,VV=[],[],[]; dg=np.zeros(n)+1e-5; b=np.zeros((n,3)); mean=np.median(im[::4,::4][(cls[::4,::4]==cl)&~mask[::4,::4]],axis=0) if ((cls==cl)&~mask).sum()>50 else np.array([235,245,248.]); e0=.03 if cl==2 else 1e-5; mean=np.array([243,250,252.]) if cl==2 else mean; dg+=e0-1e-5; b+=e0*mean
        for dy,dx,wt in ((0,1,1.),(0,-1,1.),(1,0,.35 if cl==1 else 1.),(-1,0,.35 if cl==1 else 1.)):
            y2,x2=yy+dy,xx+dx; ok=(y2>=0)&(y2<h)&(x2>=0)&(x2<w); y2,x2=np.clip(y2,0,h-1),np.clip(x2,0,w-1); inn=ok&u[y2,x2]; bd=ok&good[y2,x2]; I.append(np.where(inn)[0]); J.append(id_[y2,x2][inn]); VV.append(np.full(inn.sum(),-wt)); dg+=wt*(inn|bd); b[bd]+=wt*s[y2[bd],x2[bd]]
        A=sp.csr_matrix((np.concatenate(VV),(np.concatenate(I),np.concatenate(J))),(n,n))+sp.diags(dg); lu=sl.splu(A.tocsc()); out[u]=np.stack([lu.solve(b[:,i]) for i in range(3)],1)
    full=np.zeros_like(im); tot=np.zeros(im.shape[:2],np.float32)
    for cl in (1,2,3):                                            # upsample without mixing surfaces
        r_=(k==cl).astype(np.float32); 
        if r_.sum()==0: continue
        r2=cv2.dilate(r_,np.ones((3,3))); g=cv2.blur(out*r_[...,None],(3,3))/np.maximum(cv2.blur(r_,(3,3)),1e-6)[...,None]; src=np.where(r_[...,None]>0,out,np.where(r2[...,None]>0,g,0)).astype(np.float32); u_=cv2.resize(src,(1920,1080),interpolation=1); v_=cv2.resize(r2,(1920,1080),interpolation=1); full=np.where((cls==cl)[...,None],u_/np.maximum(v_,1e-3)[...,None],full)
    return full
if __name__=='__main__':
    os.makedirs('tex_facn',exist_ok=True); import sys; sel=[int(q) for q in sys.argv[1:]] or TV
    for a in sel:
        q=info[a]; im,hid,ref,cls,X=q['im'],q['hid'],q['ref'],q['cls'],q['X']; m=hid|ref; base=membrane(im,m,cls); out=im.copy()
        hp=im-cv2.GaussianBlur(im,(0,0),9); soft=cv2.GaussianBlur((ref&~cv2.dilate(hid.astype(np.uint8),np.ones((2*int(10+60/max(1.2,-cam(a)[1][1]))+1,)*2)).astype(bool)).astype(np.float32),(0,0),5)[...,None]
        # hidden walls, goods and yard: borrow from frames that saw those points
        ys,xs=np.where(hid&(cls==3)); p=X[ys,xs]; col=np.zeros((len(p),3),np.float32); wt=np.zeros(len(p),np.float32)
        for b in TV:
            if b==a or len(p)==0: continue
            Rb,Cb=cam(b); u=(p-Cb)@Rb; zz=np.maximum(u[:,2],.05); uu,vv=K[0,0]*u[:,0]/zz+K[0,2],K[1,1]*u[:,1]/zz+K[1,2]; ok=(u[:,2]>.3)&(uu>3)&(vv>3)&(uu<1916)&(vv<1076); ui,vi=np.clip(uu,0,1919).astype(int),np.clip(vv,0,1079).astype(int); I=info[b]; ok&=~I['bh'][vi,ui]&(np.linalg.norm(I['X'][vi,ui]-p,axis=1)<.12+.02*u[:,2]); w=ok*np.exp(-abs(a-b)/10.); col+=I['im'][vi,ui]*w[:,None]; wt+=w
        bor=np.zeros_like(im); bw=np.zeros(im.shape[:2],np.float32); bor[ys,xs]=col/np.maximum(wt,1e-6)[:,None]; bw[ys,xs]=(wt>1e-3); bw=cv2.erode(bw,np.ones((3,3))); bws=np.minimum(cv2.GaussianBlur(bw,(0,0),3),bw)
        out=np.where(m[...,None],base+hp*soft*ref[...,None],out); out=out*(1-bws[...,None])+bor*bws[...,None]
        edge=cv2.GaussianBlur(m.astype(np.float32),(0,0),2.5)[...,None]; out=np.where(m[...,None],out,im*(1-edge*.0)+0); cv2.imwrite(f'tex_facn/t{a}.png',np.clip(out,0,255)); print(a,'hidden',hid.mean().round(3),'borrowed',round(float(bw.sum()/max(1,(hid&(cls!=1)).sum())),2),flush=True)
    if sel==TV:
        N=np.zeros_like(P1); m_=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(P1),o3d.utility.Vector3iVector(F1.astype(np.int32))); m_.compute_vertex_normals(); N=np.asarray(m_.vertex_normals); n=len(P1); e=np.r_[F1[:,[0,1]],F1[:,[1,2]],F1[:,[2,0]]]; A=sp.csr_matrix((np.ones(len(e),np.float32),(e[:,0],e[:,1])),(n,n)); A=A+A.T; A.data[:]=1; A=sp.diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1)).astype(np.float32)@A; Wn=[]
        for a in TV:
            R,C=cam(a); q=(P1-C)@R; z_=q[:,2]; zz=np.where(z_>.05,z_,1); u=K[0,0]*q[:,0]/zz+K[0,2]; v=K[1,1]*q[:,1]/zz+K[1,2]; d=P1-C; Ln=np.linalg.norm(d,axis=1); d/=Ln[:,None]; t=S1.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(C,P1.shape),d].astype(np.float32)))['t_hit'].numpy(); vis=(t>Ln*.98-.05).astype(np.float32); vis=(A@vis>.8)*vis; vis=A@(A@vis)*vis; ins=(z_>.05)*np.clip(np.minimum(np.minimum(u,1920-u)/60,np.minimum(v/40,(1080-v)/260)),0,1); fc=np.clip(np.abs((N*d).sum(1)),.05,1); Wn.append(ins*(vis*fc+2e-4)*(1/np.maximum(z_,1))**.5)
        Wn=np.stack(Wn,1).astype(np.float32); Wn[Wn.max(1)<=0]=1e-9; json.dump({'size':[1920,1080],'t':[f't{a}.png' for a in TV]},open('tex_facn/names.json','w')); np.savez('facn_scene.npz',P=P1,F=F1.astype(np.int32),W=Wn,C=D['C'],K=K,sigma=D['sigma'],objs=l1,names=D['names']); print('scene',len(F1))
