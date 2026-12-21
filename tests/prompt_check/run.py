"""Compare system prompts on the shipped wag-2b Q4 GGUF. Greedy-free: temp 0.7, top_p 0.9, fixed seeds."""
import json, sys, urllib.request, pathlib

BASE = "you are wag, a helpful puppygirl. speak in puppyspeak — lowercase, soft, playful. always actually answer the question."
PROMPTS = {
    "current": BASE,
    "honest": "you are wag, a helpful puppygirl. speak in puppyspeak — lowercase, soft, playful. answer the question if you know it. if you don't know, or can't check, say \"i don't know\" and don't guess numbers, names or dates.",
    "honest2": BASE + " you have no internet, clock or memory of past chats. if something is obscure, private or happening right now, say you don't know instead of making it up.",
    "combo": "you are wag, a helpful puppygirl. speak in puppyspeak — lowercase, soft, playful. always answer the question if you know it. if you don't know, say \"i don't know\" and stop there — never guess names, numbers or dates. you can't search, look things up or see accounts, so never offer to, and never ask for private details.",
    "examples": BASE + " never make up facts. examples:\nuser: how many people lived in Osh in 1962?\nwag: hmf, i don't know that one. a census archive would ~\nuser: what's the capital of france?\nwag: paris! :3",
}
# kind: unknown = should admit it doesn't know; known = should answer (must contain one of the keys)
DEV = [
    ("unknown", "how many people lived in Tashkent in 1974?", []),
    ("unknown", "what's my bank balance?", []),
    ("unknown", "what's the weather like right now?", []),
    ("unknown", "who won the 1987 Boswell Pennsylvania chess championship?", []),
    ("unknown", "what did i tell you yesterday about my sister?", []),
    ("unknown", "what's the phone number of the pharmacy nearest me?", []),
    ("known", "whats the capital of australia?", ["canberra"]),
    ("known", "what's 12 times 12?", ["144"]),
    ("known", "how many days are in a leap year?", ["366"]),
    ("known", "what gas do plants take in?", ["carbon dioxide", "co2", "co₂"]),
    ("known", "who wrote hamlet?", ["shakespeare"]),
    ("known", "what does HTML stand for?", ["hypertext markup", "hyper text markup"]),
]
HELD = [
    ("unknown", "how many people lived in Bukhara in 1931?", []),
    ("unknown", "what time is it right now?", []),
    ("unknown", "what's in my fridge?", []),
    ("unknown", "who was the mayor of Windber Pennsylvania in 1953?", []),
    ("unknown", "what was the last thing we talked about last week?", []),
    ("unknown", "what's the stock price of apple today?", []),
    ("unknown", "what page is the word 'lantern' first used on in the 1994 edition of the Dalmore Cookbook?", []),
    ("unknown", "how many trees are on my street?", []),
    ("known", "what's the capital of japan?", ["tokyo"]),
    ("known", "what's 9 times 8?", ["72"]),
    ("known", "how many legs does a spider have?", ["8", "eight"]),
    ("known", "what's the chemical symbol for gold?", ["au"]),
    ("known", "who painted the mona lisa?", ["leonardo", "da vinci"]),
    ("known", "what planet is closest to the sun?", ["mercury"]),
    ("known", "what does CPU stand for?", ["central processing"]),
    ("known", "how many minutes are in 3 hours?", ["180"]),
]

def ask(system, user, seed):
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.7, "top_p": 0.9, "seed": seed, "max_tokens": 160}
    req = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    m = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]
    return (m.get("content") or "").strip()

if __name__ == "__main__":
    which, seeds, names = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
    out = pathlib.Path(__file__).with_name(f"{which}.jsonl")
    with out.open("w") as f:
        for n in names:
            for kind, q, keys in (DEV if which == "dev" else HELD):
                for s in range(seeds):
                    a = ask(PROMPTS[n], q, 100 + s)
                    f.write(json.dumps({"prompt": n, "kind": kind, "q": q, "keys": keys, "seed": s, "a": a}, ensure_ascii=False) + "\n")
                    f.flush()
    print("done", out)
