import json, time, numpy as np
src="/data/sjm/amazon_cds.jsonl"; BATCH_USERS=8192; MAX_BAG=256; MINBAG=10
t0=time.time(); item_map={}; users={}
n=0
with open(src) as f:
    for line in f:
        try: d=json.loads(line)
        except: continue
        u=d.get("user_id"); it=d.get("parent_asin")
        if not u or not it: continue
        iid=item_map.get(it)
        if iid is None: iid=len(item_map); item_map[it]=iid
        users.setdefault(u, []).append(iid)
        n+=1
        if n%2000000==0: print(f"  {n} rows, {len(item_map)} items, {len(users)} users, t={time.time()-t0:.0f}s", flush=True)
n_items=len(item_map)
print(f"TOTAL rows={n} items={n_items} users={len(users)} t={time.time()-t0:.0f}s")
rng=np.random.RandomState(0)
elig=[u for u,b in users.items() if len(b)>=MINBAG]
print(f"users with >={MINBAG} items: {len(elig)}")
sel=rng.permutation(len(elig))[:BATCH_USERS]
elig=np.array(elig,dtype=object)
vals=[]; lengths=[]
for k in sel:
    b=np.array(users[elig[k]],dtype=np.int64)
    if len(b)>MAX_BAG: b=rng.choice(b,MAX_BAG,replace=False)
    vals.append(b); lengths.append(len(b))
indices=np.concatenate(vals); offsets=np.concatenate([[0],np.cumsum(lengths)]).astype(np.int64)
avg=float(np.mean(lengths))
np.savez("/data/sjm/amazon_cds_multihot_batch.npz", indices=indices, offsets=offsets,
         n_movies=np.array(n_items), avg_bag=np.array(avg))
print(f"SAVED n_items={n_items} batch_users={len(lengths)} total_idx={len(indices)} avg_bag={avg:.1f} t={time.time()-t0:.0f}s")
