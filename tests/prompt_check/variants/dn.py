import json,sys,time,torch,os
sys.path.insert(0,"."); from sets import *
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as m
_o=m.create_causal_mask
m.create_causal_mask=lambda **kw: None if "full_attention" not in kw["config"].layer_types else _o(**kw)
d="wag-2b-deltanet"; tok=AutoTokenizer.from_pretrained(d); model=AutoModelForCausalLM.from_pretrained(d,dtype=torch.bfloat16).eval(); torch.set_num_threads(2)
eos=tok.convert_tokens_to_ids("<|im_end|>")
which,seeds,names,lim=sys.argv[1],int(sys.argv[2]),sys.argv[3].split(","),int(sys.argv[4]) if len(sys.argv)>4 else 999
out=f"dn_{which}.jsonl"; seen=set()
if os.path.exists(out): seen={(r["prompt"],r["q"],r["seed"]) for r in map(json.loads,open(out))}
t0=time.time();nt=0
with open(out,"a") as f, torch.no_grad():
    for kind,h,q,keys in items(which)[:lim]:
        for n in names:
            for s in range(seeds):
                if (n,q,s) in seen: continue
                e=tok.apply_chat_template(msgs(P2[n],h,q),add_generation_prompt=True,enable_thinking=False,return_tensors="pt",return_dict=True)
                torch.manual_seed(100+s)
                o=model.generate(**e,max_new_tokens=90,do_sample=True,temperature=0.7,top_p=0.9,eos_token_id=eos,pad_token_id=eos)
                a=tok.decode(o[0,e["input_ids"].shape[1]:],skip_special_tokens=True).strip(); nt+=o.shape[1]-e["input_ids"].shape[1]
                f.write(json.dumps(dict(prompt=n,kind=kind,q=q,keys=keys,seed=s,a=a),ensure_ascii=False)+"\n"); f.flush()
print("done",round(time.time()-t0),"s",nt,"tok")
