import torch, glob, numpy as np, time, os
splits="/data/sjm/ecorec/dlrm_pt/2022/splits"; NF=788; N=2097152   # full global batch
t0=time.time()
card=torch.load(os.path.join(splits,"num_indices_per_key.pt"),map_location="cpu",weights_only=False)
counts=np.array([max(1,int(card[f"f{i}"])) for i in range(NF)],dtype=np.int32)
X_cat=np.zeros((N,NF),dtype=np.int32)
for i in range(NF):
    files=sorted(glob.glob(os.path.join(splits,f"f{i}_4096_*.pt")),
                 key=lambda p:int(p.split('[')[1].split(',')[0]))   # order by start offset
    vals=[]
    for f in files:
        obj=torch.load(f,map_location="cpu",weights_only=False)
        vals.append(np.concatenate([c["chunk"].values().numpy() for c in obj]).astype(np.int32) if obj else np.zeros(0,np.int32))
    v=np.concatenate(vals) if vals else np.zeros(0,np.int32)
    if len(v)>=N: col=v[:N]
    elif len(v)>0: col=np.resize(v,N)
    else: col=np.zeros(N,np.int32)
    np.clip(col,0,counts[i]-1,out=col); X_cat[:,i]=col
    if i%100==0: print(f"  feat {i} total_samples={len(v)} t={time.time()-t0:.0f}s",flush=True)
rng=np.random.RandomState(0)
X_int=rng.randn(N,13).astype(np.float32); y=(rng.rand(N)<0.5).astype(np.float32)
out="/data/sjm/meta788_full.npz"; np.savez(out,X_cat=X_cat,X_int=X_int,y=y,counts=counts)
print(f"SAVED {out} N={N} feats={NF} size={os.path.getsize(out)/1e9:.1f}GB t={time.time()-t0:.0f}s")
