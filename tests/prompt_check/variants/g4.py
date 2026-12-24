import json,sys,urllib.request
sys.path.insert(0,"."); from sets import *
out="4b_held.jsonl"
with open(out,"w") as f:
    for kind,h,q,keys in items("held"):
        for n in P4:
            for s in range(2):
                b={"messages":msgs(P4[n],h,q),"temperature":0.7,"top_p":0.9,"seed":100+s,"max_tokens":90}
                r=urllib.request.Request("http://127.0.0.1:8098/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"})
                a=(json.load(urllib.request.urlopen(r,timeout=600))["choices"][0]["message"].get("content") or "").strip()
                f.write(json.dumps(dict(prompt=n,kind=kind,q=q,keys=keys,seed=s,a=a),ensure_ascii=False)+"\n"); f.flush()
print("done4b")
