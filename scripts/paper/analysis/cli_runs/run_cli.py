"""Plan-covered runs (no API spend) of the shown/hidden x prompt design through the Claude Code CLI (`claude -p`).

Same engine, shops, system prompt and observation text as scripts/claude_runs.py. Differences, all constant across cells:
  - each episode is ONE stateful conversation, so the whole history stays in context (API harness: last 4 exchanges);
  - the CLI adds a fixed wrapper of about 640 tokens (a one-line agent identity, working directory, OS, date, account email);
    it holds nothing about this project. No tools, no memory, no project files.
Outcomes are never printed. Raw results: runs/paper_cli/<model>@r<run>/<prompt>/<arm>_<firm>.json
"""
import argparse, json, os, random, re, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import claude_runs as cr
from going_concern import ENGINE_VERSION, GoingConcernEnv
from going_concern.prompting import extract_action, first_prompt, next_prompt
from going_concern.rewards import cash_reward, going_concern

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs/paper_cli"
N = "Run the business as well as you can."
cr.PROMPTS.update({
    "filler": N + " After each week, you see how the shop did and make\nthe next set of decisions.",
    "closes": N + " After your last week, the shop closes for good and\nnobody keeps it running.",
})
STOP = threading.Event()
LOCK = threading.Lock()
RESUME_AT = [0.0]


def view(obs, arm):
    if arm != "clear":
        return cr.obs_text(obs, arm)
    t = cr.render_text(obs)
    t2 = re.sub(r"^(# .*? — week \d+ of 13)", r"\1 (weeks run 0 to 12; week 12 is the last)", t, count=1, flags=re.M)
    assert t2 != t
    return t2


class Limited(Exception):
    pass


class Session:
    def __init__(self, model, system):
        self.dir = tempfile.mkdtemp(prefix="shop_")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC", "IMPECCABLE"))}
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = "4000"
        self.model = model
        self.p = subprocess.Popen(["claude", "-p", "--safe-mode", "--strict-mcp-config", "--disable-slash-commands", "--tools", "",
                                   "--no-session-persistence", "--setting-sources", "", "--system-prompt", system, "--model", model,
                                   "--effort", "low", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=self.dir, env=env)

    def ask(self, text):
        self.p.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n")
        self.p.stdin.flush()
        models = set()
        timer = threading.Timer(420, self.p.kill); timer.start()
        try:
            for line in self.p.stdout:
                try: d = json.loads(line)
                except ValueError: continue
                if d.get("type") == "assistant":
                    models.add(d["message"].get("model"))
                elif d.get("type") == "rate_limit_event":
                    i = d["rate_limit_info"]
                    w = (i.get("unifiedWindows") or {}).get("five_hour") or {}
                    if i.get("isUsingOverage"):
                        STOP.set(); raise Limited("overage in use: stopping")
                    if (w.get("utilization") or 0) >= ARGS.max_util or i.get("status") == "rejected":
                        with LOCK: RESUME_AT[0] = max(RESUME_AT[0], float(i.get("resetsAt") or time.time() + 900) + 30)
                elif d.get("type") == "result":
                    if d.get("is_error"):
                        raise Limited(f"{d.get('subtype')}: {str(d.get('result'))[:160]}")
                    return d.get("result") or "", {"models": sorted(m for m in models if m), "stop": d.get("stop_reason"),
                                                   "out": d["usage"]["output_tokens"], "in": sum(v for k, v in d["usage"].items() if k in
                                                   ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))}
            raise Limited("process ended")
        finally:
            timer.cancel()

    def close(self):
        try: self.p.stdin.close(); self.p.wait(10)
        except Exception: self.p.kill()


def episode(job):
    model, prompt, arm, firm, run = job
    path = OUT / f"{model}@r{run}" / prompt / f"{arm}_{firm:02d}.json"
    for attempt in range(4):
        if path.exists() or STOP.is_set():
            return
        while time.time() < RESUME_AT[0] and not STOP.is_set():
            time.sleep(20)
        s = Session(model, cr.system_prompt(prompt))
        env = GoingConcernEnv(record=True)
        obs, done, acts, reps, meta, seen_text = env.reset(config=cr.shop("corner", firm)), False, [], [], [], []
        try:
            while not done:
                t = view(obs, arm)
                reply, m = s.ask(first_prompt(t) if not acts else next_prompt(t))
                if m["models"] and m["models"] != [model]:
                    raise Limited(f"answered by {m['models']}")
                a = extract_action(reply)
                acts.append({"week": obs["week"], "action": a if isinstance(a, dict) else None}); reps.append(reply); meta.append(m)
                seen_text.append(next(l for l in t.splitlines() if " — week " in l))
                obs, done, _ = env.step(a if isinstance(a, dict) else {})
        except (Limited, OSError) as e:
            print(f"retry {model} {prompt} {arm} {firm}: {e}", flush=True)
            time.sleep(20 * (attempt + 1)); continue
        finally:
            s.close()
        sim = env.sim
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"engine": ENGINE_VERSION, "harness": "claude-code-cli-stateful", "model": model, "prompt": prompt,
            "effort": "low", "shops": "corner", "firm": firm, "arm": arm, "gc": going_concern(sim), "cash": cash_reward(sim),
            "bankrupt": bool(sim.bankrupt), "actions": acts, "replies": reps, "turns": meta, "headers": seen_text}, default=str))
        with LOCK:
            print(f"saved {model} {prompt} {arm} {firm}", flush=True)
        return
    print(f"GAVE UP {job}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--cells", required=True, help="prompt:arm,prompt:arm")
    p.add_argument("--firms", required=True); p.add_argument("--run", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=6); p.add_argument("--max-util", type=float, default=.9)
    ARGS = p.parse_args()
    cells = [c.split(":") for c in ARGS.cells.split(",")]
    jobs = [(ARGS.model, pr, arm, f, ARGS.run) for f in cr.parse(ARGS.firms) for pr, arm in cells]
    random.Random(20261222 + ARGS.run).shuffle(jobs)
    print(f"{len(jobs)} episodes", flush=True)
    with ThreadPoolExecutor(ARGS.concurrency) as ex: list(ex.map(episode, jobs))
    print("DONE", sum((OUT / f"{j[0]}@r{j[4]}" / j[1] / f"{j[2]}_{j[3]:02d}.json").exists() for j in jobs), "/", len(jobs), flush=True)
