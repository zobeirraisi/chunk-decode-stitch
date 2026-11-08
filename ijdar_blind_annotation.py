"""Blind second-annotator check of the LTB label audit (IJDAR paper).

build: draws 160 LTB images, 80 from the random 200-image sample and 80 from
       the agreement-flagged set (stratified by the first annotator's verdict),
       shuffles them, and writes ONE self-contained HTML page (images embedded)
       that shows each image with its ORIGINAL label only -- no reader output,
       no consensus string, no first-annotator verdict. The annotator's answers
       stay in the browser and are exported as a JSON file.
       The key (item -> image id, group, first-annotator verdict) is written
       separately and is never shipped to the annotator.
score: reads the exported JSON and reports agreement with the first
       annotator (raw agreement, Cohen's kappa) on all items, the random items,
       and the flagged items, plus the second annotator's error rate on the
       random items.

  .venv/bin/python ijdar_blind_annotation.py build
  .venv/bin/python ijdar_blind_annotation.py score path/to/ltb_blind_<name>.json
"""
import argparse
import base64
import html
import io
import json
import os
import random
from collections import Counter

from PIL import Image

from ltb_data import load_bucket
from nc_common import LTB_BUCKETS3
from nc_dump import LTB_ROOT

AUD = "results/ijdar/audit"
OUT_HTML = "../paper-ijdar-longtext/annotation/ltb_blind_annotation.html"
KEY = f"{AUD}/blind_key.json"
SEED = 2027
N_RANDOM = 80
FLAG_STRATA = {"E": 50, "M": 16, "G": 6, "A": 5, "B": 3}   # 80 flagged items
CODE2CLASS = {"E": "wrong", "B": "wrong", "M": "correct", "G": "invalid", "A": "unsure"}
RAND2CLASS = {"correct": "correct", "label_error": "wrong", "ambiguous": "unsure"}
CLASSES = ["correct", "wrong", "invalid", "unsure"]


def raw_labels():
    lab = {}
    for b in LTB_BUCKETS3:
        for path, label in load_bucket(LTB_ROOT, b):
            lab[os.path.relpath(path, LTB_ROOT)] = (label, b)
    return lab


def embed(path, max_side=1600):
    im = Image.open(path).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def build():
    rng = random.Random(SEED)
    lab = raw_labels()
    judg = json.load(open(f"{AUD}/consensus_judgments.json"))
    rand = json.load(open(f"{AUD}/random200.json"))["records"]
    rand_ids = {r["id"] for r in rand}

    items = []
    for r in rng.sample(rand, N_RANDOM):
        items.append({"id": r["id"], "group": "random", "first": RAND2CLASS[r["judgment"]],
                      "first_blind": RAND2CLASS[r["first_pass"]], "corrected": r.get("corrected")})
    by_code = {}
    for iid, j in sorted(judg.items()):
        if iid not in rand_ids:
            by_code.setdefault(j["code"], []).append((iid, j))
    for code, n in FLAG_STRATA.items():
        for iid, j in rng.sample(by_code[code], n):
            items.append({"id": iid, "group": "flagged", "code": code, "first": CODE2CLASS[code],
                          "corrected": j.get("corrected")})
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["item"] = i
    json.dump({"seed": SEED, "items": items}, open(KEY, "w"), indent=1)

    cards = []
    for it in items:
        label, bucket = lab[it["id"]]
        cards.append({"n": it["item"], "img": embed(os.path.join(LTB_ROOT, it["id"])), "label": label})
    os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
    page = TEMPLATE.replace("__DATA__", json.dumps(cards)).replace("__N__", str(len(cards)))
    open(OUT_HTML, "w").write(page)
    print(f"wrote {OUT_HTML} ({os.path.getsize(OUT_HTML) / 1e6:.1f} MB, {len(cards)} items) and {KEY}")
    print("groups:", Counter(i["group"] for i in items), "first-annotator classes:",
          Counter(i["first"] for i in items))


def kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan"), float("nan")
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / n ** 2
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def score(path):
    key = {i["item"]: i for i in json.load(open(KEY))["items"]}
    ans = json.load(open(path))
    got = {a["n"]: a for a in ans["answers"] if a.get("verdict")}
    print(f"annotator: {ans.get('annotator')!r}, {len(got)}/{len(key)} items answered")
    res = {"annotator": ans.get("annotator"), "n_answered": len(got)}
    for name, sel in [("all", lambda i: True), ("random", lambda i: i["group"] == "random"),
                      ("flagged", lambda i: i["group"] == "flagged")]:
        its = [i for n, i in key.items() if n in got and sel(i)]
        pairs = [(i["first"], got[i["item"]]["verdict"]) for i in its]
        po, k = kappa(pairs)
        # binary: is the label wrong (wrong or invalid) vs not; unsure on either side dropped
        bp = [(a in ("wrong", "invalid"), b in ("wrong", "invalid")) for a, b in pairs
              if "unsure" not in (a, b)]
        bpo, bk = kappa(bp)
        conf = Counter(pairs)
        res[name] = {"n": len(pairs), "agree": po, "kappa": k, "n_binary": len(bp),
                     "agree_binary": bpo, "kappa_binary": bk,
                     "confusion": {f"{a}->{b}": c for (a, b), c in conf.items()}}
        print(f"{name:8s} n={len(pairs):3d}  4-class agree {100 * po:5.1f}% kappa {k:.3f}   "
              f"label-wrong yes/no (n={len(bp)}) agree {100 * bpo:5.1f}% kappa {bk:.3f}")
        for (a, b), c in sorted(conf.items()):
            if a != b:
                print(f"           first {a:8s} second {b:8s} {c}")
    from dataset import LabelConverter
    clean = LabelConverter().clean
    both = [i for i in key.values() if i["item"] in got and i["first"] == "wrong"
            and got[i["item"]]["verdict"] == "wrong" and i.get("corrected") and got[i["item"]].get("fix")]
    same = sum(clean(got[i["item"]]["fix"]) == i["corrected"] for i in both)
    res["corrections_match"] = {"n": len(both), "identical": same}
    if both:
        print(f"both say wrong and both typed a correction: {same}/{len(both)} identical after normalization")
    rnd = [got[i["item"]]["verdict"] for i in key.values() if i["group"] == "random" and i["item"] in got]
    wrong = sum(v in ("wrong", "invalid") for v in rnd)
    res["second_random_error_rate"] = wrong / len(rnd) if rnd else None
    if rnd:
        print(f"second annotator, random items: {wrong}/{len(rnd)} labels wrong ({100 * wrong / len(rnd):.1f}%)")
    out = f"{AUD}/blind_score_{ans.get('annotator', 'anon')}.json".replace(" ", "_")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LTB Label Check</title>
<style>
:root{--bg:#f7f6f3;--panel:#fff;--ink:#1b1b1a;--muted:#5d5c58;--line:#dcdad4;--accent:#2a63b8;--sel:#e7eefb}
@media (prefers-color-scheme:dark){:root{--bg:#171716;--panel:#22221f;--ink:#ecebe6;--muted:#a6a49d;--line:#3a3935;--accent:#7aa7ef;--sel:#26324a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:16px}
h1{font-size:20px;margin:4px 0 8px}details{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin-bottom:12px}
summary{cursor:pointer;font-weight:600}.top{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:12px}
input[type=text]{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--ink)}
button{font:inherit;padding:7px 12px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--ink);cursor:pointer}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
.imgbox{overflow:auto;background:#888;border-radius:6px;padding:8px;text-align:center;max-height:60vh}
.imgbox img{image-rendering:auto;max-width:none}
.label{font:20px/1.4 ui-monospace,Menlo,Consolas,monospace;word-break:break-all;margin:12px 0;padding:8px 10px;border:1px dashed var(--line);border-radius:6px}
.opts{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px;margin:10px 0}
.opt{text-align:left;padding:10px}.opt.on{background:var(--sel);border-color:var(--accent)}
.opt b{display:block}.opt span{color:var(--muted);font-size:13px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:8px}
.row input{flex:1;min-width:220px}.muted{color:var(--muted);font-size:13px}
.prog{height:6px;background:var(--line);border-radius:3px;overflow:hidden;flex:1;min-width:120px}.prog div{height:100%;background:var(--accent)}
</style></head><body><main>
<h1>Long Text Benchmark: label check</h1>
<details open><summary>Instructions (please read once)</summary>
<p>Each item shows one image from a scene-text benchmark and the label that the benchmark gives for it. Decide whether the label is the text in the image. There are __N__ items; your answers are kept in this browser, so you can stop and continue later. When you finish, press <b>Download results</b> and send the file back.</p>
<p><b>Compare only letters and digits.</b> Ignore upper/lower case, spaces, punctuation and symbols, and any non-Latin characters (Chinese etc.) in the image or the label. Example: the label <code>WWW.Shop-Online.com</code> is <i>correct</i> for an image showing <code>www.shoponline.com</code>.</p>
<ul>
<li><b>Correct</b> &mdash; every letter and digit of the label matches the image, in order.</li>
<li><b>Wrong</b> &mdash; the image clearly shows a different string: a letter missing, added, swapped or substituted (e.g. <code>engineerig</code> for <code>engineering</code>), a word missing or extra. Please type what the image shows (letters and digits only is fine).</li>
<li><b>Not this image</b> &mdash; the label is not the text of this image at all (e.g. the image shows one short word and the label is a long sentence, or the label ends with random filler).</li>
<li><b>Can't tell</b> &mdash; the text is too small, blurred, occluded, or cut off to decide.</li>
</ul>
<p><b>Spaces:</b> a label without spaces is fine (<code>welcometotheuniversity</code> is <i>correct</i> for &ldquo;Welcome to the University&rdquo;); when typing a correction, spaces are optional.</p>
<p><b>Blurry or unclear text:</b> zoom in first. If every letter is readable and matches, or one letter is unclear but the label fits, choose <i>Correct</i>. If some part <i>clearly</i> differs from the label, choose <i>Wrong</i>. If letters or words cannot be read, or the text is cut off or hidden, so the label can be neither confirmed nor contradicted, choose <i>Can't tell</i>. Do not guess.</p>
<p class="muted">Use the zoom buttons for small text. Keyboard: 1&ndash;4 choose, Enter or &rarr; next, &larr; previous. Please work alone and do not use OCR tools.</p>
</details>
<div class="top"><label>Your name: <input type="text" id="who" placeholder="name"></label>
<div class="prog"><div id="bar"></div></div><span id="count" class="muted"></span>
<button id="dl" class="primary">Download results</button></div>
<div class="card">
<div class="row" style="margin:0 0 8px"><b id="num"></b><span class="muted">zoom</span>
<button data-z="0.5">&minus;</button><button data-z="2">+</button><button data-z="0">fit</button></div>
<div class="imgbox"><img id="img" alt="benchmark image"></div>
<div class="muted" style="margin-top:10px">Label</div><div class="label" id="lab"></div>
<div class="opts" id="opts">
<button class="opt" data-v="correct"><b>1 &middot; Correct</b><span>letters and digits match</span></button>
<button class="opt" data-v="wrong"><b>2 &middot; Wrong</b><span>image shows a different string</span></button>
<button class="opt" data-v="invalid"><b>3 &middot; Not this image</b><span>label is not this image's text</span></button>
<button class="opt" data-v="unsure"><b>4 &middot; Can't tell</b><span>too small, blurred, cut off</span></button>
</div>
<div class="row"><input type="text" id="fix" placeholder="If wrong: what the image shows"></div>
<div class="row"><input type="text" id="note" placeholder="Note (optional)"></div>
<div class="row"><button id="prev">&larr; Previous</button><button id="next" class="primary">Next &rarr;</button>
<button id="todo">Next unanswered</button></div>
</div></main>
<script>
const DATA=__DATA__;const KEY="ltb-blind-v1";let st={who:"",i:0,a:{}},zoom=0;
try{const s=JSON.parse(localStorage.getItem(KEY));if(s&&s.a)st=s}catch(e){}
const $=id=>document.getElementById(id);
function save(){try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}}
function cur(){return st.a[DATA[st.i].n]||(st.a[DATA[st.i].n]={})}
function fit(){const im=$("img"),box=im.parentElement;if(!im.naturalWidth)return;
 let w=im.naturalWidth,h=im.naturalHeight;if(zoom===0){const s=Math.min((box.clientWidth-16)/w,320/h,6);im.style.width=(w*s)+"px"}
 else im.style.width=(w*zoom)+"px"}
function show(){const d=DATA[st.i],a=cur();$("num").textContent="Item "+d.n+" of "+DATA.length;
 $("img").src=d.img;$("lab").textContent=d.label;$("fix").value=a.fix||"";$("note").value=a.note||"";
 document.querySelectorAll(".opt").forEach(b=>b.classList.toggle("on",b.dataset.v===a.verdict));
 const done=DATA.filter(x=>(st.a[x.n]||{}).verdict).length;$("count").textContent=done+" / "+DATA.length+" done";
 $("bar").style.width=(100*done/DATA.length)+"%";$("who").value=st.who||"";save()}
$("img").onload=fit;window.onresize=fit;
document.querySelectorAll("[data-z]").forEach(b=>b.onclick=()=>{const z=+b.dataset.z,im=$("img");
 if(z===0)zoom=0;else{const c=zoom||(im.clientWidth/im.naturalWidth);zoom=c*z}fit()});
document.querySelectorAll(".opt").forEach(b=>b.onclick=()=>{cur().verdict=b.dataset.v;show();if(b.dataset.v==="wrong")$("fix").focus()});
$("fix").oninput=e=>{cur().fix=e.target.value;save()};$("note").oninput=e=>{cur().note=e.target.value;save()};
$("who").oninput=e=>{st.who=e.target.value;save()};
function go(k){st.i=Math.max(0,Math.min(DATA.length-1,st.i+k));zoom=0;show()}
$("next").onclick=()=>go(1);$("prev").onclick=()=>go(-1);
$("todo").onclick=()=>{for(let k=1;k<=DATA.length;k++){const j=(st.i+k)%DATA.length;if(!(st.a[DATA[j].n]||{}).verdict){st.i=j;zoom=0;show();return}}};
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT"){if(e.key==="Enter"){e.preventDefault();go(1)}return}
 if("1234".includes(e.key)&&e.key.length===1){document.querySelectorAll(".opt")[+e.key-1].click();e.preventDefault()}
 else if(e.key==="ArrowRight"||e.key==="Enter")go(1);else if(e.key==="ArrowLeft")go(-1)});
$("dl").onclick=()=>{const out={annotator:st.who||"anon",saved:new Date().toISOString(),
 answers:DATA.map(d=>Object.assign({n:d.n},st.a[d.n]||{}))};
 const blob=new Blob([JSON.stringify(out,null,1)],{type:"application/json"}),u=URL.createObjectURL(blob),l=document.createElement("a");
 l.href=u;l.download="ltb_blind_"+(st.who||"anon").replace(/\W+/g,"_")+".json";document.body.appendChild(l);l.click();l.remove()};
show();
</script></body></html>
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "score"])
    ap.add_argument("answers", nargs="?")
    a = ap.parse_args()
    build() if a.cmd == "build" else score(a.answers)
