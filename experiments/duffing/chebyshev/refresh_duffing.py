"""Compare Duffing warning methods under damping drift."""
import argparse
import json
import numpy as np
import torch
from time import perf_counter_ns
from pathlib import Path
import run_joint as J
from exploration_study import fast,scenarios as S
F=J.warning
D=F.D
T=F.study
arms=('cheb_stt_gru','direct_gru','physics64','adaptive64')
def physics(x,theta,w,cfg,arm):
    g,a,b=cfg
    freq=np.full(len(x),b)
    adaptive=arm=='adaptive64'
    m,c,_=fast.posterior(x,theta,a,freq,.10*scale,prior[0],prior[1],np.full(len(x),np.log(g)),S.M.START_LOG_SD if adaptive else 0.,q if adaptive else 0.,np.ones_like(x,dtype=bool))
    if arm.endswith('64'):
        z=fast.draw(m,c,S.NODES[:64] if adaptive else F.NODES64,fixed=not adaptive)
        e=fast.propagate(z,theta,a,freq,w,4,True)
        return (e>=4).mean(1)
    central=fast.central(m,theta,a,freq)
    if arm=='cheb_stt_gru':
        ch=np.linalg.cholesky(c[:,:2,:2]+1e-10*np.eye(2))
        nodes=m[:,None,:2]+D.COLLOCATION@ch.transpose(0,2,1)
        coll=np.concatenate((nodes,np.broadcast_to(m[:,None,2:],(*nodes.shape[:2],1))),axis=2)
        paths=fast.central(coll.reshape(-1,3),np.repeat(theta,16),a,np.repeat(freq,16)).reshape(-1,16,16)
        z=fast.draw(m,c,D.PARTICLES,fixed=True)
        s,t=D.PARTICLES.T
        terms=np.stack((s,t,s*s/2,s*t,t*t/2))
        approx=central[:,:,None]+(paths.transpose(0,2,1)@D.FUNCTIONALS)@terms
        last=F.PHYSICS.visit(z[:,:,0],w[:,None])
        e=np.zeros(last.shape,dtype=np.int8)
        for i in range(16):
            last,e=F.PHYSICS.record_entry(approx[:,i],last,e,-w[:,None],i+1)
    else:
        z=fast.draw(m,c,D.PARTICLES,fixed=True)
        e=fast.propagate(z,theta,a,freq,w,4,True)
    return (central*(-w[:,None])/scale).astype('f4'),F.collapse(fast.bins(e)).astype('f4')
def prepare(split,mode):
    records=[]; hist=[]; inputs=[]; features={a:[] for a in arms}
    for row in rows[split]:
        raw=J.reference(row,mode,cache)
        record,t=J.make_dataset(row,raw,center,scale,False)
        h,x,ctx,w=(z.numpy() for z in t[:4])
        theta=(raw[0][:,2,None]+J.base.MONITOR*D.ANGLE_STEP)[record['available']]
        x=x.astype('f8'); cfg=row['config']; w=w.astype(int)
        records.append(record);hist.append(h)
        if split=='test':
            inputs.extend((h[i:i+1],x[i:i+1],theta[i:i+1],w[i:i+1],cfg) for i in np.linspace(0,len(h)-1,16,dtype=int))
        for a in arms[:2] if split in ('train','select') else arms:
            parts=[physics(x[i:i+512],theta[i:i+512],w[i:i+512],cfg,a) for i in range(0,len(x),512)]
            features[a].append(np.concatenate([np.column_stack(p) if isinstance(p,tuple) else p for p in parts]))
    return {k:np.concatenate([r[k] for r in records]) for k in records[0]},np.concatenate(hist),{a:np.concatenate(v) for a,v in features.items() if v},inputs
def training_data(d,a):
    r,h,p,_=d
    return torch.from_numpy(h),torch.from_numpy(p[a]),torch.from_numpy(r['labels'][r['available']])
def readout(h,p,a):
    return np.mean([m(torch.from_numpy(h),torch.from_numpy(p)).softmax(1)[:,1].numpy() for m in models[a]],axis=0)
def scores(d,a):
    r,h,p,_=d
    z=np.full(r['available'].shape,np.nan)
    z[r['available']]=p[a] if a.endswith('64') else np.concatenate([readout(h[i:i+1024],p[a][i:i+1024],a) for i in range(0,len(h),1024)])
    return z
def main():
    """Train and score both forecast methods."""
    global rows, cache, center, scale, prior, q, models
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=J.ROOT / "reference_cache")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows=J.get_rows()
    cache=args.cache
    training=np.concatenate([J.reference(r,'drift',cache)[2] for r in rows['train']])
    center,scale=training[...,0].mean(),training[...,0].std(ddof=1)
    p=training[:,J.base.MONITOR-15].reshape(-1,2)
    prior=(p.mean(0),np.cov(p.T))
    q=json.loads((Path(T.__file__).parent/'runs/hidden_damping_v2/lock.json').read_text())['selected_q']
    models={}
    train=prepare('train','drift')
    sel=prepare('select','drift')
    for arm in arms[:2]:
        models[arm]=[]
        for seed in (761101,761102):
            torch.manual_seed(seed)
            model=T.ConditionedGRU(); opt=torch.optim.Adam(model.parameters(),lr=.001)
            x,p,y=training_data(train,arm); vx,vp,vy=training_data(sel,arm)
            g=torch.Generator().manual_seed(seed); best=float('inf')
            for ep in range(10):
                for ix in torch.randperm(len(y),generator=g).split(512):
                    opt.zero_grad(); loss=torch.nn.functional.cross_entropy(model(x[ix],p[ix]),y[ix]); loss.backward(); opt.step()
                with torch.inference_mode():
                    loss=sum(torch.nn.functional.cross_entropy(model(h,f),z,reduction='sum').item() for h,f,z in zip(vx.split(1024),vp.split(1024),vy.split(1024)))/len(vy)
                if loss<best:
                    best=loss; state={k:v.clone() for k,v in model.state_dict().items()}
            model.load_state_dict(state);models[arm].append(model.eval())
            print('trained',arm,seed,best,flush=True)
    out={}
    with torch.inference_mode():
        for mode in ('drift','strong'):
            cal=prepare('calibrate',mode);test=prepare('test',mode)
            out[mode]={}
            for a in arms:
                curve=J.scan(scores(cal,a),cal[0]);y=scores(test,a);testcurve=J.scan(y,test[0],[J.best_threshold(curve,cap)[0] for cap in J.CAL_CAPS])
                out[mode][a]={}
                for cap in (2.,3.,4.):
                    thr,_=J.best_threshold(curve,cap)
                    counts,leads=F.score_alerts(y,test[0],thr)
                    out[mode][a][str(cap)]=[F.metrics(counts,leads),J.best_threshold(testcurve,cap)[1]]
            if mode=='drift':
                timings={a:[] for a in arms}
                rng=np.random.default_rng(51)
                for _ in range(8):
                    for i in rng.permutation(len(test[-1])):
                        h,x,t,w,c=test[-1][i]
                        for a in rng.permutation(arms):
                            start=perf_counter_ns()
                            value=physics(x,t,w,c,a)
                            if not a.endswith('64'):
                                readout(h,np.column_stack(value),a)
                            timings[a].append((perf_counter_ns()-start)/1e6)
                out['ms']={a:np.percentile(v,[50,95]).tolist() for a,v in timings.items()}
            print('scored',mode,flush=True)
    J.write_results(args.output, out)


if __name__ == "__main__":
    main()
