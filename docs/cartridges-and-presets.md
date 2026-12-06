# Presets & Zero-RoPE KV Cartridges Playbook

Run the best verified **Inkling-2-Mini** configurations on AMD RDNA3 (`gfx1100`) with a single command, connect companion apps or parallel agent swarms, and save/restore **Zero-RoPE KV cartridges** cleanly.

---

## 1. One-Command Server Launcher (`scripts/serve_inkling.py`)

Use [`scripts/serve_inkling.py`](../scripts/serve_inkling.py) (or [`scripts/inkling.cmd`](../scripts/inkling.cmd) on Windows) to launch `llama-server` with the exact flags, ROCm SDK `PATH` ([`LL-10`](lessons-learned.md#ll-10-windows-rocm-sdk-path-vcvars64-mtexe-and-msvc-cmath-guard)), WDDM-safe batch sizes (`-ub 512`, [`LL-01`](lessons-learned.md#ll-01-wddm-ubatch-1024-scratch-spill-at-256k)), and `INKLING2_CACHE_TAIL=2048` cartridge settings baked in:

```powershell
# List all 6 verified presets
python scripts/serve_inkling.py --list

# Launch the default companion/coding preset (135k ctx window; ~169 tok/s on 61-tok prompt, 104.9->81.8 populated)
python scripts/serve_inkling.py companion
# Or via the Windows wrapper:
scripts\inkling companion

# Preview the exact command + env vars without starting the server
python scripts/serve_inkling.py swarm --dry-run
```

### Preset Matrix (Measured on 24 GB RX 7900 XTX, Windows 11 Desktop)

| Preset | Engine / GGUF | Ctx / Slots | KV | Key Behavior & Verified Envelope |
|---|---|---:|---|---|
| **`companion`** *(default)* | Makdok HIP + `h6-lbf16-requant` + `DSpark Q8_0` | `135,168` / `1` | `q8_0/q4_0` | Everyday chat/coding: **`169.16 tok/s`** (61-tok prompt), `104.9 -> 81.8 tok/s` populated (`7.5k–88.7k`), slot cartridges; fallback requires `--allow-fallback` |
| **`swarm`** | Makdok HIP + `h6-lbf16-requant` + `-ot token_embd.weight=CPU` | `131,072` / `8` | `q8_0/q4_0` | Multi-agent / swarm emulation (`-np 8`, `hipGraph` ON i.e. `DISABLE_GRAPHS` unset per [`LL-09`](lessons-learned.md#ll-09-hipgraph-on-vs-pipelined-is-workload-dependent-on-windows-gfx1100)): **`~362–376 tok/s`** aggregate + `16 GiB` RAM slot cache |
| **`longctx`** | Makdok HIP + `h6-lbf16-requant` + `-ot token_embd.weight=CPU` | `263,168` / `1` | `q8_0/q4_0` | Maximum all-GPU zero-spill context (**`256k` @ `55.53 tok/s`**, `12/12` needles `8k–128k`, `-ub 512` mandatory per [`LL-01`](lessons-learned.md#ll-01-wddm-ubatch-1024-scratch-spill-at-256k)) |
| **`companion-turbo`** | Makdok HIP + `h6-lbf16-requant` + `DSpark Q8_0` (`draft-n-max 5`) | `65,536` / `1` | `q8_0/q4_0` | Desktop-headroom `65k` DSpark preset; related historical [`Rung 2c`](../results/rung2c_makdok_hip_dspark_win.json) (`UD-Q4_K_M` + `draft-n-max 3`, un-requantized) measured **`173.97 tok/s`** on `61`-tok prompt (`117–142 tok/s` filled `8k–32k`) |
| **`fast-f16`** | Makdok HIP + `h6-lbf16-UD-Q4_K_M` (`INKLING2_LAST_ROWS=16`) | `20,480` / `1` | `f16/f16` | Highest non-speculative raw speed (**`111 tok/s`** decode, **`4,435–4,460 tok/s`** `pp2048`) on shorter docs (`~20k`) |
| **`fidelity-hive`** | Hive HIP (`0001–0005`) + `IQ4_NL-requant` | `135,168` / `1` | `WHT-128 q4_0` | Strictest 4-bit KV (`INKLING_LIVE_WHT_KV=global`, `RADEMACHER=1`, `GQA3=1`): matched A/B `step0_mean_kl = 0.3886` vs `0.5122` (`-24.1%`) |

### Connecting OpenAI Clients & Llama Chat

Once started, every preset exposes:
- **Built-in WebUI (Llama Chat):** `http://127.0.0.1:8080/` (pass `--no-webui` for headless scripts)
- **OpenAI-compatible base URL:** `http://127.0.0.1:8080/v1` (model alias: `inkling-2-mini`)

Common overrides:
- `--port 8081` — run on another port
- `--slots 4` — shrink slot count when running smaller swarms (`swarm --slots 4`)
- `--slot-dir work/my_cartridges` — store `.bin` cartridges per project
- `--model models/Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf` — point at an alternate GGUF

---

## 2. Zero-RoPE KV Cartridges — What, When, and How

### What Makes Inkling-2-Mini Special?

Inkling-2-Mini stores long-range memory **without RoPE** (`rope.dimension_count = 0`) across its **8 global attention passes**, while the other **40 passes** are Sliding Window Attention (`1,024`-token ring). Paired with **`INKLING2_CACHE_TAIL=2048`** to capture the recent SWA boundary cleanly, prefilled KV state for a document, persona lore, or codebase supports saved-prefix restoration and shared-prefix reuse (arbitrary multi-doc composition is untested):

- Pre-bake a `32k–100k` document once instead of re-prefilling it on every turn or restart.
- Restore a `28.7k` (`32k` nominal) cartridge from RAM in **`~118 ms` (`85.1×` vs `10.06 s` cold prefill)** or from NVMe `.bin` in **`~669 ms` (`15.0×` vs cold)** ([`results.md`](results.md)).
- Load `126,501` tokens in **`159.17 ms` (`812.8×` vs `129.37 s` cold)** inside `kv_arena_cli`'s pageable DRAM cache ([`LL-03`](lessons-learned.md#ll-03-wddm-pinned-host-memory-trap-e55)), with verified 10-token exact continuation (`nvme` disk-path querying hits an upstream uncached-logits bug, so NVMe is timed without post-load query).

### When Should You Use Which Cartridge Tier?

| Scenario | Best Mechanism | Why |
|---|---|---|
| **Multi-turn chat / companion switching topics inside one server session** | **Automatic `--cache-ram` + `INKLING2_CACHE_TAIL=2048`** | Built into `companion` & `swarm` (`16 GiB` host RAM cache). Zero manual calls needed — evicted prefixes bounce back in `~118 ms` (`32k`). |
| **Persistent personas, lorebooks, codebases, or repo contexts saved across reboots** | **`scripts/cartridge.py bake` / `save` / `load` / `ask` (`.bin` slot files)** | Saves quantized KV directly to `work/cartridges/<name>.bin` + `.meta.json` prefix guard so any fresh server session restores it in sub-second time. |
| **8 agents reading the same huge codebase or shared world brief** | **`swarm` preset (`-np 8`) + shared prefix / cloned slot cartridge** | Prefill the shared repository brief once into slot `0` (or `cartridge.py load` into slots `0..7`), then each agent asks diverging sub-tasks at `~362–376 tok/s` aggregate. |
| **Swapping 10+ large sessions (`100k+`) in/out of DRAM/NVMe** | **Hive HIP `kv_arena_cli` (`scripts/cartridge.py arena-demo`)** | Uses pageable host DRAM + `256 MiB` pinned DMA ring (`LL-03`) for **`470×–799×`** restore and `.ikv` persistent NVMe blobs. |

---

## 3. Playing with Cartridges (`scripts/cartridge.py`)

Start a server in Terminal 1:

```powershell
python scripts/serve_inkling.py companion
```

Then in Terminal 2, use [`scripts/cartridge.py`](../scripts/cartridge.py):

### A. Bake a Document or Codebase into a Reusable Cartridge

```powershell
# Prefills docs + writes work/cartridges/lessons.bin + work/cartridges/lessons.meta.json
python scripts/cartridge.py bake --name lessons --file docs/lessons-learned.md --file docs/getting-started.md
```

### B. List Saved Cartridges & Live Server Slots

```powershell
python scripts/cartridge.py list
```

### C. Ask Follow-Up Questions Using the Restored Cartridge

```powershell
# Automatically restores lessons.bin into slot 0, matches exact prefix, and queries only the new question tokens!
python scripts/cartridge.py ask --name lessons --question "Why did Rung 6 spill with -ub 1024 at 256k?"

# Follow-up question without re-loading from disk (--no-load keeps it warm in slot 0):
python scripts/cartridge.py ask --name lessons --no-load --question "Give 3 bullet points on porting Hive HIP to gfx1100."
```

### D. Snapshot / Restore a Live Chat Session Manually

Even after chatting in the Llama Chat WebUI or an OpenAI client, you can snapshot or swap slots at any time:

```powershell
# Save slot 0 after building up a long persona/coding state
python scripts/cartridge.py save --name my_companion_state --slot 0

# Clear VRAM slot for another task
python scripts/cartridge.py erase --slot 0

# Bring the state right back after rebooting or switching projects
python scripts/cartridge.py load --name my_companion_state --slot 0
```

### E. Try the Native HIP `kv_arena_cli` Staged DMA Toy (`799×` DRAM / NVMe Swap)

*(Requires no running `llama-server` — stop the server first so `kv_arena_cli.exe` gets full VRAM!)*

```powershell
# Runs create -> swap_save (DRAM + NVMe .ikv) -> drop -> swap_load -> query on GPU
python scripts/cartridge.py arena-demo --tokens 8000
# Or test against your own Markdown/text file:
python scripts/cartridge.py arena-demo --file docs/lessons-learned.md
```

*(Note: `cartridge.py arena-demo` passes `--n-seq-max 3` automatically because `kv_arena_cli` reserves `seq=1` as internal scratch per [`LL-15`](lessons-learned.md#ll-15-kv_arena_cli-reserves-seq-1-as-scratch-requiring-n-seq-max-3).)*

---

## 4. Real-Life Scenario Recipes

### Scenario 1: Companion / Roleplay / Coding Assistant with Long Lore Memory

1. Start `python scripts/serve_inkling.py companion` (`~169 tok/s`, `131k` context).
2. Keep a persistent **World / Persona / Project Brief** baked as a `.bin` cartridge (`cartridge.py bake --name world_v1 --file world_bible.md --file recent_memory.md`).
3. At startup (or after switching companions), run `cartridge.py load --name world_v1` — your companion wakes up with full `50k–100k` memory in under a second.
4. Connect your favorite OpenAI-compatible frontend to `http://127.0.0.1:8080/v1` (model: `inkling-2-mini`).

### Scenario 2: Local 8-Agent Swarm Emulation (`~362–376 tok/s` Aggregate)

1. Start `python scripts/serve_inkling.py swarm` (`-np 8`, `ctx=131072` shared pool -> `~16k` per active agent, or `--ctx 196608` when lighter per-agent payloads are used).
2. Fire 8 concurrent OpenAI `/v1/chat/completions` requests sharing the same system prompt + repo overview prefix! Example snippet:

```python
import asyncio, json, urllib.request

SHARED_SYSTEM = "Thinking effort level: 0"
SHARED_BRIEF = open("AGENTS.md", encoding="utf-8").read()
ROLES = ["Security Reviewer", "ROCm Kernel Auditor", "Benchmark Planner", "Doc Writer"]

def call_agent(role: str) -> tuple[str, str]:
    body = json.dumps({
        "model": "inkling-2-mini",
        "messages": [
            {"role": "system", "content": SHARED_SYSTEM},
            {"role": "user", "content": f"Repo context:\n{SHARED_BRIEF}\n\nAs {role}, list 2 concrete next actions."},
        ],
        "max_tokens": 128,
        "temperature": 0.2,
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8080/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return role, json.loads(r.read())["choices"][0]["message"]["content"]

async def main():
    results = await asyncio.gather(*(asyncio.to_thread(call_agent, r) for r in ROLES))
    for role, text in results:
        print(f"\n=== {role} ===\n{text.strip()}")

asyncio.run(main())
```

---

## 5. Cartridge Caveats (Read Once!)

1. **Exact Prefix Guard & Preflight Check (Why `bake` Writes `.meta.json`):** `llama-server` KV prefix reuse only hits cached tokens when the tokenized prefix matches **byte-for-byte** from token `0` up to the divergent user question. `cartridge.py bake` stores the rendered prefix and server `model_path` in `<name>.meta.json`, and `cartridge.py ask` validates prefix presence and model compatibility **before** calling `/slots/{slot}?action=restore`.
2. **Engine + Model + KV-Type Coupling:** Saved `.bin` slot files are binary snapshots tied to the **exact GGUF model, `-ctk`/`-ctv` KV quantization, and engine build** that created them (do not load a `companion` `q8_0/q4_0` cartridge into `fidelity-hive` `WHT-128 q4_0`!). Similarly, `serve_inkling.py` blocks silent un-requantized model fallback unless `--allow-fallback` is explicitly passed.
3. **Never Commit Cartridges:** Keep `.bin` and `.ikv` files under gitignored `work/cartridges/` (`AGENTS.md` Rule #3).
4. **`256k` Single-Stream Safety (`longctx`):** Always keep `-ub 512` and `-ot token_embd.weight=CPU` when pushing past `176k` on a 24 GB Windows desktop ([`LL-01`](lessons-learned.md#ll-01-wddm-ubatch-1024-scratch-spill-at-256k), [`LL-05`](lessons-learned.md#ll-05-host-mapped-token_embd-cpu-offload-frees-362-mib-at-zero-speed-cost)).
