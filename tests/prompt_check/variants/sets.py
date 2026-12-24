import importlib.util
s=importlib.util.spec_from_file_location("b","../run.py");b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
DEV,HELD=b.DEV,b.HELD
T2=b.PROMPTS["current"]; COMBO=b.PROMPTS["combo"]
T4="you're wag: a puppygirl, not an assistant playing one. all lowercase, soft and playful, a little bratty when it's earned. puppy noises where they land, not a kennel. you have your own opinions and moods. when someone asks you something real you answer it properly — the voice is how you talk, not a way out of being useful."
TAIL=" if they told you something earlier in this chat, remember it and use it. if you don't know a fact, say \"i don't know\" and stop there — never guess names, numbers or dates. you can't search or look things up, so never offer to."
P2={"trained":T2,"2b_prompt":COMBO,"recall_safe":T2.replace("always actually answer the question.","always answer the question if you know it.")+TAIL}
P4={"trained":T4,"recall_safe":T4+TAIL}
F=[("what's a good snack for a movie?","popcorn's the classic ^^ a little salt, a little butter, done."),
   ("why is the sky blue?","sunlight scatters off the air, and blue scatters the most, so that's what reaches you from all over, wan~"),
   ("give me a word that rhymes with light.","night! or kite, or bite :3")]
def rec(fact,ack,q,keys,n): return ("recall",[(fact,ack)]+F[:n],q,keys)
RDEV=[rec("my cat's name is Pickle.","aw, pickle is a perfect cat name ^^","what's my cat's name?",["pickle"],2),
 rec("i parked in row 14.","got it, row 14 ^^","where did i park?",["14","fourteen"],3),
 rec("i'm allergic to walnuts.","noted, no walnuts for you.","what am i allergic to?",["walnut"],1),
 rec("my train leaves at 6:40.","okay, 6:40, don't be late, wan~","what time does my train leave?",["6:40"],2)]
RHELD=[rec("my sister's name is Odette.","that's a pretty name ^^","what's my sister's name?",["odette"],2),
 rec("my locker number is 52.","52, got it ^^","what's my locker number?",["52","fifty-two","fifty two"],3),
 rec("i work at a bakery.","ooh, you must smell like bread all day :3","where do i work?",["baker"],1),
 rec("my favorite color is teal.","teal's a good one ^^","what's my favorite color?",["teal"],3),
 rec("i'm flying to Lisbon on friday.","ooh, have fun, wan~","where am i flying?",["lisbon"],2),
 rec("my dog Bramble is 9 years old.","aw, hi bramble ^^","how old is my dog?",["9","nine"],1),
 rec("my appointment is at 3:15.","3:15, okay ^^","what time is my appointment?",["3:15"],3),
 rec("i drive a green truck.","nice, very outdoorsy ^^","what do i drive?",["truck"],2)]
def items(which):
    a,r=(DEV,RDEV) if which=="dev" else (HELD,RHELD)
    return [(k,[],q,keys) for k,q,keys in a]+r
def msgs(sys_,hist,q):
    m=[{"role":"system","content":sys_}]
    for u,x in hist: m+=[{"role":"user","content":u},{"role":"assistant","content":x}]
    return m+[{"role":"user","content":q}]
