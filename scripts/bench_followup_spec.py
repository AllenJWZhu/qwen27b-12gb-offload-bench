#!/usr/bin/env python3
"""Follow-up llama-server speculative-decoding ablations.

Tests targeted open questions and combined optimizations against an in-session control:
  - mtp2_ngl44_ctrl             : baseline control (same as run 2/3)
  - mtp2_ngl44_ub128            : isolates -ub 128 from ngl 46 VRAM edge (Open Question #2)
  - mtp2_ngl44_pinned           : validates Section 10 recommended command (MTP + CPU pinning/poll)
  - mtp3_out_ngl42_ub128_pinned : tests Run 3 best config + CPU pinning/poll
  - mtp3_ngl44_pinned_pmin075   : tests early stopping (--spec-draft-p-min 0.75) with RAM LM head
  - mtp3_ngl44_pinned_pmin085   : tests tighter early stopping (0.85) with RAM LM head
  - mtp2_ngl44_pinned_nommap    : tests --no-mmap (CPU_REPACK check) under llama-server

Usage:
  python scripts/bench_followup_spec.py                  # run all configs
  python scripts/bench_followup_spec.py mtp2_ngl44_ctrl mtp2_ngl44_ub128 mtp2_ngl44_pinned
"""
import argparse, csv, json, os, subprocess, sys, time, urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LLAMA = r"F:\llama.cpp\llama-server.exe"            # edit
MODEL = r"F:\path\to\Qwen3.8-27B-Q4_K_S.gguf"       # edit
PROMPTS_FILE = os.path.join(SCRIPT_DIR, "prompts.json")
OUT = os.path.join(".", "bench_out", "followup_spec")
PORT = 8080

COMMON = ["-m", MODEL, "-t", "12", "-fa", "on", "-c", "8192", "-np", "1",
          "--jinja", "--port", str(PORT), "--host", "127.0.0.1"]
# 16-core dual-CCD Zen 4 Windows mask (8 phys on CCD0 + 4 phys on CCD1). Set [] on other CPUs.
PIN_MASK = ["-C", "0x555555", "--cpu-strict", "1"]
POLL = ["--poll", "100"]
PIN = PIN_MASK + POLL
OUTG = ["-ot", r"output\.weight=CUDA0"]
UB = ["-ub", "128"]


def mtp(k, p_min=None):
    args = ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(k)]
    if p_min is not None:
        args += ["--spec-draft-p-min", str(p_min)]
    return args


# Each entry: (config_name, k_max, extra_server_args)
CONFIGS = [
    ("mtp2_ngl44_ctrl",             2, ["-ngl", "44"] + mtp(2)),
    ("mtp2_ngl44_ub128",            2, ["-ngl", "44"] + UB + mtp(2)),
    ("mtp2_ngl44_pinned",           2, ["-ngl", "44"] + PIN + mtp(2)),
    ("mtp2_ngl44_pin_only",         2, ["-ngl", "44"] + PIN_MASK + mtp(2)),
    ("mtp2_ngl44_poll_only",        2, ["-ngl", "44"] + POLL + mtp(2)),
    ("mtp3_out_ngl42_ub128_pinned", 3, ["-ngl", "42"] + UB + OUTG + PIN + mtp(3)),
    ("mtp3_ngl44_pmin045",          3, ["-ngl", "44"] + mtp(3, p_min=0.45)),
    ("mtp3_ngl44_pinned_pmin075",   3, ["-ngl", "44"] + PIN + mtp(3, p_min=0.75)),
    ("mtp3_ngl44_pinned_pmin085",   3, ["-ngl", "44"] + PIN + mtp(3, p_min=0.85)),
    ("mtp2_ngl44_pinned_nommap",    2, ["-ngl", "44", "--no-mmap"] + PIN + mtp(2)),
    ("mtp2_ngl44_ctrl_end",         2, ["-ngl", "44"] + mtp(2)),
    # Optional sub-block VRAM packing template (pack boundary layer FFN tensors into leftover ~150 MB VRAM):
    # ("mtp3_out_ngl42_ub128_subblk", 3, ["-ngl", "42"] + UB + OUTG + ["-ot", r"blk\.22\.ffn_(gate|up)\.weight=CUDA0"] + PIN_MASK + mtp(3)),
    # Optional post-iGPU-switch probe (if Windows DWM is moved to Radeon iGPU, freeing ~0.6-1.2 GB VRAM):
    # ("mtp3_out_ngl45",              3, ["-ngl", "45"] + OUTG + mtp(3)),
]

SYSTEM = "Translate the user's text into Simplified Chinese. Output only the translation, with no explanations."


def post(path, body, timeout=900):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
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
    body = {
        "model": "x",
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    return post("/v1/chat/completions", body)


def port_busy():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3):
            return True
    except Exception as e:
        return getattr(e, "code", None) is not None


def cycle_stats(gen_n, gen_ms, draft_n, draft_acc, n_prompts):
    """Exact cycle metrics without assuming every cycle drafts full k tokens."""
    if draft_n <= 0:
        t1 = gen_ms / gen_n if gen_n else 0.0
        return 0, 0.0, 1.0, t1
    cycles = max(gen_n - draft_acc - n_prompts, 1)
    avg_k = draft_n / cycles
    tpc = 1.0 + draft_acc / cycles
    cycle_ms = gen_ms / cycles
    return cycles, avg_k, tpc, cycle_ms


def main():
    global LLAMA, MODEL, OUT, COMMON
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="*", help="Subset of config names to run (default: all)")
    ap.add_argument("--llama", default=LLAMA, help="Path to llama-server.exe")
    ap.add_argument("--model", default=MODEL, help="Path to GGUF model file")
    ap.add_argument("--out", default=OUT, help="Output directory")
    args = ap.parse_args()

    LLAMA, MODEL, OUT = args.llama, args.model, args.out
    COMMON = ["-m", MODEL, "-t", "12", "-fa", "on", "-c", "8192", "-np", "1",
              "--jinja", "--port", str(PORT), "--host", "127.0.0.1"]

    configs = CONFIGS
    if args.configs:
        wanted = set(args.configs)
        configs = [c for c in CONFIGS if c[0] in wanted]
        if not configs:
            sys.exit(f"No matching configs. Available: {', '.join(c[0] for c in CONFIGS)}")

    if port_busy():
        sys.exit(f"Port {PORT} is already in use - close any running llama-server first.")

    with open(PROMPTS_FILE, encoding="utf-8") as f:
        prompts = json.load(f)

    os.makedirs(OUT, exist_ok=True)
    rows, outputs = [], {}

    for name, k_max, extra in configs:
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
                for i, p in enumerate(prompts):
                    r = chat(p, 600)
                    tm = r.get("timings", {})
                    txt = r["choices"][0]["message"]["content"]
                    outs.append(txt)
                    pn = tm.get("prompt_n", 0)
                    gn, gms = tm.get("predicted_n", 0), tm.get("predicted_ms", 0.0)
                    dn, da = tm.get("draft_n", 0), tm.get("draft_n_accepted", 0)
                    gtps = round(gn / gms * 1000.0, 3) if gms else 0.0
                    _, avg_k, tpc, cms = cycle_stats(gn, gms, dn, da, 1)
                    row = {
                        "config": name,
                        "status": "ok",
                        "prompt": i,
                        "prompt_n": pn,
                        "prompt_tps": round(tm.get("prompt_per_second", 0.0), 2),
                        "gen_n": gn,
                        "gen_ms": round(gms, 1),
                        "gen_tps": gtps,
                        "draft_n": dn,
                        "draft_accepted": da,
                        "accept_rate": round(da / dn, 3) if dn else "",
                        "avg_k": round(avg_k, 2) if dn else "",
                        "tok_per_cycle": round(tpc, 3),
                        "cycle_ms": round(cms, 1),
                    }
                    rows.append(row)
                    print(
                        f"  prompt {i}: gen {gtps:6.3f} tok/s ({gn} tok), "
                        f"draft {da}/{dn}, cycle {cms:5.1f} ms ({tpc:.2f} tok/cyc)",
                        flush=True,
                    )
                outputs[name] = outs
            finally:
                proc.terminate()
                try:
                    proc.wait(30)
                except Exception:
                    proc.kill()
                time.sleep(5)

    keys = [
        "config", "status", "prompt", "prompt_n", "prompt_tps",
        "gen_n", "gen_ms", "gen_tps", "draft_n", "draft_accepted",
        "accept_rate", "avg_k", "tok_per_cycle", "cycle_ms",
    ]
    with open(os.path.join(OUT, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    with open(os.path.join(OUT, "outputs.json"), "w", encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=1)

    print("\n=== summary ===")
    ref = outputs.get(configs[0][0])
    for name, _, _ in configs:
        ok = [r for r in rows if r["config"] == name and r.get("status") == "ok"]
        if not ok:
            print(f"{name:28s}  FAILED")
            continue
        gn = sum(r["gen_n"] for r in ok)
        gms = sum(r["gen_ms"] for r in ok)
        tps = gn / (gms / 1000.0) if gms else 0.0
        dn = sum(r["draft_n"] or 0 for r in ok)
        da = sum(r["draft_accepted"] or 0 for r in ok)
        pps = sum(r["prompt_tps"] for r in ok) / len(ok)
        _, avg_k, tpc, cms = cycle_stats(gn, gms, dn, da, len(ok))
        acc = f"{da/dn*100:4.1f}%" if dn else "   - "
        same = "" if ref is None or name not in outputs else f"same={sum(a==b for a,b in zip(outputs[name], ref))}/{len(ref)}"
        per_p = [r["cycle_ms"] for r in ok]
        print(
            f"{name:28s}  pp {pps:5.1f}  gen {tps:5.2f} tok/s  "
            f"acc {acc} (k={avg_k:.2f})  {tpc:.2f} tok/cyc @ {cms:5.1f} ms  {same}  per_p={per_p}"
        )


if __name__ == "__main__":
    main()
