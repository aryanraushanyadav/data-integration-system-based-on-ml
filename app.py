"""Local web UI for the ML data-cleaning pipeline. Runs fully offline (Flask + the project script).
Start:  pip install flask pandas scikit-learn matplotlib   (from a local wheel mirror if air-gapped)
        python app.py      then open http://127.0.0.1:5000
"""
import json, os, sys, tempfile, uuid
from argparse import Namespace
from flask import Flask, request, render_template_string, send_file, abort
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import hospital_data_cleaning_ml as pipe

app = Flask(__name__)
RUNS = {}  # run_id -> output directory

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Offline ML Data Cleaner</title>
<style>
:root{--bg:#f4f6fa;--card:#fff;--tx:#14213d;--mut:#718096;--ac:#2b6cb0;--ok:#2f855a;--bad:#c53030;--bd:#e2e8f0}
@media(prefers-color-scheme:dark){:root{--bg:#10151f;--card:#1a2130;--tx:#e8edf5;--mut:#9aa7ba;--ac:#63a4e8;--ok:#5ec28d;--bad:#f08080;--bd:#2b3548}}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--tx)}
main{max-width:860px;margin:0 auto;padding:20px 16px 48px}h1{font-size:1.5rem;margin:.2rem 0}p.s{color:var(--mut);margin:.2rem 0 1rem}
.card{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:16px;margin:12px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}.k{text-align:center;padding:12px;background:var(--bg);border-radius:10px}
.k b{display:block;font-size:1.6rem}.k span{color:var(--mut);font-size:.8rem}
label{display:block;margin:.6rem 0 .2rem;font-weight:600}input[type=file]{width:100%}
button,a.btn{background:var(--ac);color:#fff;border:0;border-radius:8px;padding:11px 18px;font-size:1rem;cursor:pointer;text-decoration:none;display:inline-block;margin-top:14px}
table{width:100%;border-collapse:collapse;font-size:.85rem}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--bd)}
.w{overflow-x:auto}.bad{color:var(--bad)}.ok{color:var(--ok)}code{word-break:break-all}
</style></head><body><main>
<h1>Offline ML Data Cleaner</h1><p class="s">Detects and repairs erroneous cells. No internet needed.</p>
{% if not r %}
<form class="card" method="post" action="/run" enctype="multipart/form-data" onsubmit="document.getElementById('b').textContent='Running... (about a minute)';">
<label>dirty.csv (data to clean)</label><input type="file" name="dirty" accept=".csv" required>
<label>clean.csv (ground truth, used to train the detector and score the result)</label><input type="file" name="clean" accept=".csv" required>
<button id="b" type="submit">Run pipeline</button></form>
{% else %}
<div class="card kpis">
<div class="k"><b>{{ r.error_cells }}</b><span>errors in input</span></div>
<div class="k"><b class="ok">{{ '%.3f'|format(r.detection_rf.f1) }}</b><span>detection F1</span></div>
<div class="k"><b class="ok">{{ '%.1f'|format(100*r.correction.repair_accuracy_on_flagged) }}%</b><span>repaired exactly</span></div>
<div class="k"><b>{{ r.correction.errors_after }}</b><span>errors left</span></div></div>
<div class="card"><b>Detection</b> (5-fold CV)<div class="w"><table><tr><th>Method</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
{% for n,m in [("Rule: contains x",r.baseline_contains_x),("Random Forest",r.detection_rf),("RF without x features",r.detection_rf_no_x_features)] %}
<tr><td>{{n}}</td><td>{{m.precision}}</td><td>{{m.recall}}</td><td>{{m.f1}}</td></tr>{% endfor %}</table></div></div>
<div class="card"><b>Per attribute</b><div class="w"><table><tr><th>Column</th><th>Errors</th><th>Found</th><th>False alarms</th></tr>
{% for k,v in r.per_column_detection.items() if v.true_errors or v.false_alarms %}<tr><td>{{k}}</td><td>{{v.true_errors}}</td><td>{{v.detected}}</td><td>{{v.false_alarms}}</td></tr>{% endfor %}</table></div></div>
<div class="card"><b>Example repairs</b><div class="w"><table><tr><th>Column</th><th>Dirty</th><th>Repaired</th><th></th></tr>
{% for e in ex %}<tr><td>{{e.col}}</td><td><code>{{e.dirty}}</code></td><td><code>{{e.fixed}}</code></td><td class="{{ 'ok' if e.good else 'bad' }}">{{ 'correct' if e.good else 'wrong' }}</td></tr>{% endfor %}</table></div>
<a class="btn" href="/download/{{rid}}">Download cleaned CSV</a> <a class="btn" href="/">Run again</a></div>
{% endif %}</main></body></html>"""


@app.get("/")
def home():
    return render_template_string(PAGE, r=None)


@app.post("/run")
def run():
    rid = uuid.uuid4().hex[:10]
    out = tempfile.mkdtemp(prefix="clean_" + rid)
    dp, cp = os.path.join(out, "dirty.csv"), os.path.join(out, "clean.csv")
    request.files["dirty"].save(dp); request.files["clean"].save(cp)
    pipe.main(Namespace(dirty=dp, clean=cp, out=out))
    RUNS[rid] = out
    r = json.load(open(os.path.join(out, "results.json")))
    d, c = pipe.load(dp, cp)
    f = pd.read_csv(os.path.join(out, "cleaned_by_ml.csv"), dtype=str, keep_default_na=False).drop(columns="index")
    ex = []
    for col in d.columns:
        for i in d.index[d[col] != c[col]][:1]:
            ex.append(dict(col=col, dirty=d.at[i, col][:60], fixed=f.at[i, col][:60], good=f.at[i, col] == c.at[i, col]))
    return render_template_string(PAGE, r=json.loads(json.dumps(r), object_hook=lambda x: type("O", (dict,), {"__getattr__": dict.get})(x)), ex=ex[:12], rid=rid)


@app.get("/download/<rid>")
def download(rid):
    if rid not in RUNS:
        abort(404)
    return send_file(os.path.join(RUNS[rid], "cleaned_by_ml.csv"), as_attachment=True, download_name="cleaned.csv")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
