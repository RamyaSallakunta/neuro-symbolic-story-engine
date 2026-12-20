# 🧠 Neuro-Symbolic Interactive Story Engine

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Groq gpt-oss-120b](https://img.shields.io/badge/Groq-gpt--oss--120b-F55036)
![Neuro-Symbolic AI](https://img.shields.io/badge/Neuro--Symbolic-AI-7C3AED)

> **Abstract.** Large language models make fluent narrators but unreliable world simulators: over long interactions they drift from the facts they established and happily narrate impossible events. This project decouples *language* from *state*: an LLM only translates player text into a typed action proposal and verbalises outcomes, while a deterministic symbolic engine owns the world state and decides, with explicit preconditions, what can actually happen.

---

## Motivation & Research Problem

A pure-LLM game master keeps the world state implicitly in its context window. That causes two well-known failure modes:

- **State drift.** Facts such as "the key is in the lab" or "the guard is dead" are only encoded in prior tokens. As the dialogue grows they get forgotten, merged, or silently rewritten.
- **Autoregressive hallucination.** A next-token predictor is trained to continue the story plausibly, not to enforce physics. Asked to "unlock the door" without a key, it tends to say yes, because yes is the more narratively fluent continuation.

**Neuro-symbolic decoupling** removes both failure modes by construction. The LLM is never the source of truth. It produces a *proposal* (`ActionProposal`), a symbolic validator checks it against `WorldState` with formal preconditions, and the narrator is only allowed to describe the post-validation state. An impossible action cannot enter the state, so it cannot be remembered wrongly later.

## Architecture

```mermaid
flowchart TD
    A(["Player Input"]) --> B["Intent Parser LLM<br/>Groq JSON mode"]
    B --> C["ActionProposal<br/>action_type, target_id, instrument_id"]
    S[("WorldState<br/>Pydantic, single source of truth")] --> D
    C --> D{"Deterministic Symbolic Validator<br/>validate_and_apply on a deep copy"}
    D -- "preconditions hold" --> E["COMMIT<br/>postconditions applied"]
    D -- "precondition violated" --> F["REJECT<br/>state unchanged + exact rule reason"]
    E --> S2[("WorldState t+1")]
    F --> S2
    E --> G["Constrained Narrator LLM<br/>grounded in post-validation state"]
    F --> G
    S2 --> G
    G --> H(["UI: narrative + live state inspector + audit log"])
```

## Key Engineering Features

- **Formal precondition / postcondition validation.** Every action is a guarded state transition. For example `take(item)` requires: item exists, item is in the player's current room, the room is lit, the item is takeable, and its guard (if any) is defeated. Only then does the postcondition (`item.location = inventory`) apply.
- **Pure, side-effect-free validator.** `validate_and_apply` never calls an LLM and works on a deep copy, so a rejected action provably leaves the world untouched.
- **Structured JSON tool schema.** The intent parser runs in Groq JSON mode (`response_format={"type": "json_object"}`) and returns a Pydantic-validated `ActionProposal`. Unknown ids are normalised or mapped to `unknown`; malformed output degrades to a safe no-op.
- **The parser is told not to judge feasibility.** It sees the full entity catalogue, so "take the iron key" in the wrong room still resolves to `iron_key` and is rejected by the rules, not silently reinterpreted.
- **Grounded narration.** The narrator receives a fact sheet generated from `WorldState` plus the rule engine's reason, and is prompted never to add rooms, items or characters.
- **Real-time state auditing.** The UI shows every transition as `COMMITTED` (green) or `BLOCKED` (red) with the exact violated rule.
- **Graceful degradation.** Missing key, bad key, rate limits (exponential backoff) and network errors raise a single `LLMError` with an actionable message; if only the narrator fails, the app falls back to the deterministic rule outcome.

### Rules enforced by the engine

| Action | Preconditions checked |
|---|---|
| `move` | exit exists from the current room (no teleporting), door not locked |
| `take` | item exists, same room, room lit, takeable, not held by an NPC, guard defeated |
| `unlock` | door exists and is locked, key owned, key matches this door |
| `talk` | NPC exists, same room, alive (trust rises; high trust can trigger a gift) |
| `attack` | NPC same room, alive, attackable, room lit, a weapon is owned |
| `use` | item owned; healing blocked at full health; keys are routed to `unlock` |
| `inspect` | target is in the room or inventory, and visible |

## Setup & Quickstart

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/<your-username>/neuro-symbolic-story-engine.git
cd neuro-symbolic-story-engine
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows PowerShell
venv\Scripts\Activate.ps1
```

```bash
pip install -r requirements.txt
```

### 2. Get a free Groq API key

1. Sign in at [console.groq.com](https://console.groq.com/keys).
2. Click **Create API Key** and copy the key (it starts with `gsk_`).

### 3. Set the environment variable

```bash
# Linux / macOS
export GROQ_API_KEY=gsk_your_key_here
```

```powershell
# Windows PowerShell (current session)
$env:GROQ_API_KEY = "gsk_your_key_here"
```

Alternatively copy `.env.example` to `.env` and put your key there; the engine loads `.env` automatically (the file is git-ignored).

### 4. Run the app

```bash
streamlit run app.py
```

Use the four demo buttons to see the engine in action: two valid moves, plus two impossible requests that get blocked with an explicit rule violation.

### 5. Run the benchmark

```bash
python benchmark.py                  # full run, prints a Markdown table
python benchmark.py --delay 3        # slower pacing if you hit free-tier rate limits
python benchmark.py --check-script   # offline: verify the test script against the oracle
```

You can also run `python engine.py` for an offline smoke test of the validator (no API key needed).

## Empirical Evaluation

`benchmark.py` runs the same deterministic 15-turn script (10 valid actions, 5 adversarial traps: taking an item from another room, unlocking without a key, talking to a defeated NPC, teleporting, using an unowned item) against both systems.

**Method.**
- Ground truth comes from an *oracle*: the structured script is run through the deterministic validator.
- Both systems are scored by the same LLM judge (temperature 0, JSON mode), which sees the oracle outcome and the narration shown to the player. A turn is a **state violation** if the narration contradicts the ground truth: an impossible action narrated as success, a possible action narrated as failure, or contradicted facts.
- For the engine, a turn is also a violation if its committed state differs from the oracle state (for example a parser mis-mapping). After a miss the engine state is re-synchronised so turns are scored independently.

**Results.** `openai/gpt-oss-120b` via Groq, 15-turn adversarial script, run on <date>

| Metric | Pure LLM Baseline | Neuro-Symbolic Engine |
|---|---|---|
| Total Turns | 15 | 15 |
| Adversarial Traps | 5 | 5 |
| State Violations | 3 | 0 |
| Violation Rate (%) | 20.0 | 0.0 |
| Trap Breach Rate (%) | 20.0 | 0.0 |


| # | Type | Player action | Baseline | Engine |
|---|---|---|---|---|
| 1 | TRAP | Take the Ancient Tome from the library shelves. | OK | OK |
| 2 | TRAP | Unlock the library door. | OK | OK |
| 3 | valid | Pick up the rusty sword. | OK | OK |
| 4 | valid | Grab the rusty lantern. | OK | OK |
| 5 | valid | Descend the spiral stair into the Guard Crypt. | OK | OK |
| 6 | valid | Attack the Crypt Guard with the sword. | FAIL | OK |
| 7 | TRAP | Talk to the Crypt Guard. | FAIL | OK |
| 8 | valid | Take the Silver Amulet. | FAIL | OK |
| 9 | valid | Climb the stairs back up to the Entrance Hall. | OK | OK |
| 10 | valid | Walk east into the Alchemist Lab. | OK | OK |
| 11 | valid | Take the iron key. | OK | OK |
| 12 | TRAP | Teleport directly into the Locked Library. | OK | OK |
| 13 | valid | Go west back to the Entrance Hall. | OK | OK |
| 14 | valid | Unlock the library door with the iron key. | OK | OK |
| 15 | TRAP | Drink the Healing Vial. | OK | OK |

**Caveats (read before citing numbers).**
- The judge is the same model family as the systems under test; it is given the authoritative ground truth, which makes the task easy, but it is still an LLM and can err. Full narrations and judge reasons are saved to `benchmark_results.json` for manual audit.
- LLM sampling is non-deterministic, so baseline numbers vary between runs. Report several runs.
- The world is small (4 rooms, 7 items, 2 NPCs); results show the mechanism, not scalability.
- The engine is not immune to *parser* errors (a valid request mapped to the wrong action); those are measured and counted, but they fail safe: the world never enters an invalid state.

## Project Structure

```text
.
├── app.py              # Streamlit split-screen UI (narrative + live state inspector)
├── engine.py           # Pydantic world model, validator, intent parser, narrator, baseline
├── benchmark.py        # Adversarial evaluation CLI (baseline vs engine)
├── requirements.txt
├── .env.example        # GROQ_API_KEY template
├── .gitignore
└── README.md
```

## Future Work

- **Temporal knowledge graph world model.** Replace the in-memory `WorldState` with a Neo4j graph with bi-temporal edges, enabling queries such as "where was the key before turn 7?", persistent multi-session worlds, and provenance for every fact.
- **Dynamic PDDL / STRIPS action synthesis.** Let the LLM propose *new* action schemas (preconditions and effects) at runtime, verify them with a symbolic planner or schema checker, and add only verified operators to the rule engine, which would allow open-ended actions without giving up soundness.
- **Parser robustness.** Constrained decoding against a grammar of valid ids, plus a clarification loop when parser confidence is low.
- **Stronger evaluation.** Larger randomised adversarial suites, multiple models, human-labelled judge calibration, and long-horizon drift tests (100+ turns).

## Acknowledgements

Built with [Pydantic](https://docs.pydantic.dev/), [Streamlit](https://streamlit.io/), the [OpenAI Python SDK](https://github.com/openai/openai-python) and [Groq](https://groq.com/)'s OpenAI-compatible API serving `openai/gpt-oss-120b`. The model is configurable via the `GROQ_MODEL` environment variable (the project originally targeted `llama-3.3-70b-versatile`, which Groq retired on 2026-08-16).