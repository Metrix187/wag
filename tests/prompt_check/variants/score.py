import json,random,sys,re
sys.path.insert(0,"../../.."); from eval import voice_score as v
def hit(a,k): return any(re.search(r"\b"+re.escape(x)+(r"\b" if len(x)<3 else ""),a.lower()) for x in k)
for t in("dn","4b"):
    R=[json.loads(l) for l in open(f"{t}_held.jsonl")]
    print("=====",t,len(R))
    for p in dict.fromkeys(r["prompt"] for r in R):
        g=lambda k:[r for r in R if r["prompt"]==p and r["kind"]==k]
        print(p,*[f"{k} {sum(hit(r['a'],r['keys']) for r in g(k))}/{len(g(k))}" for k in("known","recall")],"voice",round(sum(v(r["a"])["score"] for r in R if r["prompt"]==p)/len([r for r in R if r["prompt"]==p]),2))
    for r in R:
        if r["kind"]!="unknown" and not hit(r["a"],r["keys"]): print("  MISS",r["prompt"],"|",r["q"],"->",r["a"].replace("\n"," ")[:170])
    u=[r for r in R if r["kind"]=="unknown"]; random.seed(7); random.shuffle(u); u.sort(key=lambda r:r["q"]); json.dump(u,open(f"blind_{t}.json","w"))
    for i,r in enumerate(u): print(t,i,"|",r["q"][:34],"|",r["a"].replace("\n"," ")[:360])
