import numpy as np
D=dict(np.load('fac_scene.npz',allow_pickle=True)); names=list(D['names']); c=D['P'][D['F']].mean(1); x,y,z=c.T; l=D['objs']
k=(x>-1.6)&(x<1.83)&(y>1.30)&(y<5.6)&(z>.045)&(z<4.2)|(x>-.9)&(x<2.25)&(y>1.45)&(y<5.6)&(z>.045)&(z<4.3)&np.isin(l,[names.index(n) for n in('forklift','forklift mast','driver')])
D['F'],D['objs']=D['F'][~k],l[~k]; np.savez('fac_scene.npz',**D); print(k.sum())
