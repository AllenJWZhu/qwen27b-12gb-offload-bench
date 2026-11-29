# Edit LLAMA / MODEL / OUT below for your machine. CONFIGS holds the run-3 set; earlier runs are documented in README.
import json, subprocess, time, urllib.request, os, sys, csv

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LLAMA = r"F:\llama.cpp\llama-server.exe"   # edit
MODEL = r"F:\path\to\Qwen3.8-27B-Q4_K_S.gguf"   # edit
PROMPTS_FILE = os.path.join(SCRIPT_DIR, "prompts.json")
OUT = r"."   # output folder for server_*.log, results.csv, outputs.json
PORT = 8080
COMMON = ["-m", MODEL, "-t", "12", "-fa", "on", "-c", "8192", "-np", "1",
          "--jinja", "--port", str(PORT), "--host", "127.0.0.1"]
MTP = ["--spec-type", "draft-mtp"]
OUTG = ["-ot", r"output\.weight=CUDA0"]
UB = ["-ub", "128"]
def mtp(k): return MTP + ["--spec-draft-n-max", str(k)]
CONFIGS = [
    ("mtp2_ngl44",           ["-ngl", "44"] + mtp(2)),
    ("mtp2_ngl46_ub128",     ["-ngl", "46"] + UB + mtp(2)),
    ("mtp2_ngl47_ub128",     ["-ngl", "47"] + UB + mtp(2)),
    ("mtp3_out_ngl40_ub128", ["-ngl", "40"] + UB + OUTG + mtp(3)),
    ("mtp4_out_ngl40_ub128", ["-ngl", "40"] + UB + OUTG + mtp(4)),
    ("mtp3_out_ngl41_ub128", ["-ngl", "41"] + UB + OUTG + mtp(3)),
    ("mtp4_out_ngl41_ub128", ["-ngl", "41"] + UB + OUTG + mtp(4)),
    ("mtp3_out_ngl42_ub128", ["-ngl", "42"] + UB + OUTG + mtp(3)),
    ("mtp4_out_ngl42_ub128", ["-ngl", "42"] + UB + OUTG + mtp(4)),
]
if len(sys.argv) > 1:
    CONFIGS = [c for c in CONFIGS if c[0] in sys.argv[1:]]
SYSTEM = "Translate the user's text into Simplified Chinese. Output only the translation, with no explanations."
with open(PROMPTS_FILE, encoding="utf-8") as f:
    PROMPTS = json.load(f)

def post(path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def wait_ready(proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False

def chat(text, max_tokens):
    body = {"model": "x", "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            "chat_template_kwargs": {"enable_thinking": False}}
    return post("/v1/chat/completions", body)


def port_busy():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3):
            return True
    except Exception as e:
        return getattr(e, "code", None) is not None
if port_busy():
    sys.exit(f"Port {PORT} is already in use - close any running llama-server first.")

os.makedirs(OUT, exist_ok=True)
rows, outputs = [], {}
for name, extra in CONFIGS:
    log_path = os.path.join(OUT, f"server_{name}.log")
    print(f"\n=== {name} ===", flush=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen([LLAMA] + COMMON + extra, stdout=log, stderr=subprocess.STDOUT)
        try:
            if not wait_ready(proc):
                print(f"  FAILED to start (see {log_path})", flush=True)
                rows.append({"config": name, "status": "start_failed"})
                continue
            chat("Hello.", 8)
            outs = []
            for i, p in enumerate(PROMPTS):
                r = chat(p, 600)
                tm = r.get("timings", {})
                txt = r["choices"][0]["message"]["content"]
                outs.append(txt)
                pn, pms = tm.get("predicted_n", 0), tm.get("predicted_ms", 0)
                dn, da = tm.get("draft_n", 0), tm.get("draft_n_accepted", 0)
                row = {"config": name, "status": "ok", "prompt": i,
                       "prompt_n": tm.get("prompt_n"), "prompt_tps": round(tm.get("prompt_per_second", 0), 2),
                       "gen_n": pn, "gen_tps": round(pn / pms * 1000, 3) if pms else 0,
                       "draft_n": dn, "draft_accepted": da,
                       "accept_rate": round(da / dn, 3) if dn else ""}
                rows.append(row)
                print(f"  prompt {i}: gen {row['gen_tps']} tok/s ({pn} tok), draft {da}/{dn}", flush=True)
            outputs[name] = outs
        finally:
            proc.terminate()
            try: proc.wait(30)
            except Exception: proc.kill()
            time.sleep(5)

keys = ["config","status","prompt","prompt_n","prompt_tps","gen_n","gen_tps","draft_n","draft_accepted","accept_rate"]
with open(os.path.join(OUT, "results.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
    for r in rows: w.writerow({k: r.get(k, "") for k in keys})
with open(os.path.join(OUT, "outputs.json"), "w", encoding="utf-8") as f:
    json.dump(outputs, f, ensure_ascii=False, indent=1)

print("\n=== summary ===")
ref = outputs.get(CONFIGS[0][0])
for name, _ in CONFIGS:
    ok = [r for r in rows if r["config"] == name and r.get("status") == "ok"]
    if not ok:
        print(f"{name:22s}  FAILED"); continue
    tps = sum(r["gen_n"] for r in ok) / sum(r["gen_n"] / r["gen_tps"] for r in ok if r["gen_tps"])
    dn = sum(r["draft_n"] or 0 for r in ok); da = sum(r["draft_accepted"] or 0 for r in ok)
    same = "" if ref is None or name not in outputs else f"same_as_first={sum(a==b for a,b in zip(outputs[name], ref))}/{len(ref)}"
    pps = sum(r["prompt_tps"] for r in ok)/len(ok)
    print(f"{name:22s}  prefill {pps:6.1f}  gen {tps:6.2f} tok/s   accept {da}/{dn} {round(da/dn*100,1) if dn else '-'}%   {same}")
