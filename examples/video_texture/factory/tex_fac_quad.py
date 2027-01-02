import numpy as np
def quad(a,b,c,d,nu,nv):
    a,b,c,d=map(np.array,(a,b,c,d)); u,v=np.meshgrid(np.linspace(0,1,nu),np.linspace(0,1,nv),indexing='ij'); u,v=u[...,None],v[...,None]; P=(a*(1-u)+b*u)*(1-v)+(d*(1-u)+c*u)*v; i=np.arange(nu*nv).reshape(nu,nv); f=np.stack([i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,1:]],-1).reshape(-1,4); return P.reshape(-1,3),np.r_[f[:,[0,1,2]],f[:,[0,2,3]]]
