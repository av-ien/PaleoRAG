"""One query, three controlled modes using a local llama.cpp vision server."""
import argparse
import base64
import csv
import json
from pathlib import Path
from urllib.request import Request, urlopen

from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
MODES = ("none", "text", "multimodal")


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def words(text):
    return {"type": "text", "text": text}


def picture(path):
    data = base64.b64encode((ROOT / path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}


def ask(args, content, schema=None):
    body = dict(model=args.model, messages=[dict(role="user", content=content)],
                temperature=0, seed=7, max_tokens=500 if schema else 45)
    if schema:
        body["response_format"] = {"type":"json_schema","json_schema":{"name":"answer","schema":schema}}
    req = Request(args.server + "/v1/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type":"application/json"})
    with urlopen(req, timeout=300) as res:
        choice = json.load(res)["choices"][0]
    if choice.get("finish_reason") == "length" and schema:
        raise ValueError("Incomplete JSON response. Increase max_tokens.")
    return choice["message"]["content"].strip()


def select_sources(observation, corpus):
    encoder = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    index = encoder.fit_transform([d["text"] for d in corpus])
    query = "footprint shape " + observation
    scores = (index @ encoder.transform([query]).T).toarray().ravel()
    return [corpus[i] for i in sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:2]]


def run(args):
    variants = {(r["sample_id"],int(r["target_pct"])):r["image_path"]
                for r in rows("results/pilot_masking.csv")}
    ranks = sorted((r for r in rows("results/pilot_neighbors.csv")
                    if r["query"] == args.sample and int(r["target_pct"]) == args.level),
                   key=lambda r:int(r["rank"]))
    if len(ranks) != 3 or len({r["neighbor"] for r in ranks}) != 3:
        raise ValueError("Need three distinct neighbors from retrieve_pilot.py")
    if any(r["query_series"] == r["neighbor_series"] or r["neighbor"] == args.sample for r in ranks):
        raise ValueError("Reference leakage")
    ref_labels = {r["id"]:r["class"] for r in rows("data/pilot_manifest.csv")}
    target = picture(variants[args.sample,args.level])
    observation = ask(args,[target,words("Describe visible toe impressions, separation, heel and missing areas in this fossil footprint in one short sentence. Describe only what you see.")])
    corpus = json.loads((ROOT/"data/evidence_pilot.json").read_text())
    sources = select_sources(observation, corpus)
    out = {"model":args.model,"sample":args.sample,"level":args.level,
           "retrieval_observation":observation,"retrieved_sources":sources,"answers":{}}
    for mode in MODES:
        content = [words("Target footprint:"), target]
        ids = []
        if mode != "none":
            for doc in sources:
                ids.append(doc["id"])
                content.append(words(doc["id"] + " " + doc["text"]))
        refs = []
        if mode == "multimodal":
            for r in ranks:
                sid = r["neighbor"]
                refs.append(sid)
                content.extend([words("Comparison footprint labelled " + ref_labels[sid] + ":"),
                                picture(variants[sid,0])])
        content.append(words("Classify the FIRST image: theropod or ornithopod. Give one short reason based on visible morphology and cite only supplied passages that support it. Use an empty source list if none applies."))
        citations = {"type":"array","maxItems":2,"items":{"type":"string","enum":ids}} if ids else {"type":"array","maxItems":0,"items":{"type":"string"}}
        schema = {"type":"object","properties":{"label":{"type":"string","enum":["theropod","ornithopod"]},
                  "reason":{"type":"string","maxLength":160},"sources":citations},"required":["label","reason","sources"],"additionalProperties":False}
        answer = json.loads(ask(args,content,schema))
        if answer["label"] not in ("theropod","ornithopod") or not set(answer["sources"]) <= set(ids):
            raise ValueError("Invalid answer")
        out["answers"][mode] = {"answer":answer,"context_source_ids":ids,"neighbor_ids":refs}
        print(mode, answer, flush=True)
    path = ROOT / "results" / f"rag_{args.sample}_p{args.level:02d}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(path.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sample", default="FP002")
    p.add_argument("--level", type=int, choices=[0,10,25,50,75], default=25)
    p.add_argument("--server", default="http://127.0.0.1:8080")
    p.add_argument("--model", default="paleorag")
    run(p.parse_args())
