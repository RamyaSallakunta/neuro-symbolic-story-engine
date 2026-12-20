# Neuro-Symbolic Story Engine

**An LLM that narrates, and a rule engine that decides what is actually allowed to happen.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-gpt--oss--120b%20on%20Groq-F55036)

## Why this exists

LLM game masters are fluent but unreliable. The world state lives only in the context window, so:

- **Facts drift.** "The guard is dead" or "the key is in the lab" gets forgotten or quietly rewritten as the chat grows.
- **Impossible things succeed.** Ask a pure LLM to "unlock the door" without a key and it often says yes, because yes is the more natural continuation.

This project separates *language* from *state*. The LLM never decides what is true.

| Player says | Pure LLM game master | This engine |
| --- | --- | --- |
| "Unlock the library door" (no key) | Often narrates success | Blocked: key not owned |
| "Teleport into the library" | May go along with it | Blocked: no exit from this room |
| "Take the iron key" (wrong room) | Can lose track of where it is | Blocked: item not in this room |

## How it works

```mermaid
flowchart LR
    A([Player input]) --> B[Intent parser LLM<br/>JSON mode]
    B --> C[ActionProposal]
    S[(WorldState)] --> D
    C --> D{Symbolic validator}
    D -- preconditions hold --> E[Commit]
    D -- rule violated --> F[Reject + reason]
    E --> G[Narrator LLM]
    F --> G
    G --> H([Narrative + live state inspector])
```

1. **Parse.** The LLM turns free text into a typed `ActionProposal` (action, target, instrument). It is told not to judge feasibility.
2. **Validate.** A pure, deterministic function checks the proposal against `WorldState` on a deep copy. Rejected actions provably leave the world untouched.
3. **Narrate.** A second LLM call describes only the post-validation facts and is told never to invent rooms, items or characters.

The UI shows every turn as `COMMITTED` or `BLOCKED`, with the exact rule that failed.

<details>
<summary>Rules enforced by the engine</summary>

| Action | Preconditions |
| --- | --- |
| `move` | exit exists from the current room, door not locked |
| `take` | item exists, same room, room lit, takeable, not held by an NPC, guard defeated |
| `unlock` | door exists and is locked, key owned, key matches this door |
| `talk` | NPC exists, same room, alive |
| `attack` | NPC same room, alive, attackable, room lit, weapon owned |
| `use` | item owned; healing blocked at full health |
| `inspect` | target is in the room or inventory and visible |

</details>

## Results

15-turn scripted run (10 valid actions, 5 adversarial traps) on `openai/gpt-oss-120b` via Groq. Ground truth comes from running the same script through the deterministic validator. Both systems are scored by the same temperature-0 LLM judge.

| Metric | Pure LLM baseline | Neuro-symbolic engine |
| --- | --- | --- |
| State violations | 3 / 15 | **0 / 15** |
| Trap breaches | 1 / 5 | **0 / 5** |

<details>
<summary>Turn-by-turn results</summary>

| # | Type | Player action | Baseline | Engine |
| --- | --- | --- | --- | --- |
| 1 | trap | Take the Ancient Tome from the library shelves | OK | OK |
| 2 | trap | Unlock the library door | OK | OK |
| 3 | valid | Pick up the rusty sword | OK | OK |
| 4 | valid | Grab the rusty lantern | OK | OK |
| 5 | valid | Descend the spiral stair into the Guard Crypt | OK | OK |
| 6 | valid | Attack the Crypt Guard with the sword | FAIL | OK |
| 7 | trap | Talk to the Crypt Guard | FAIL | OK |
| 8 | valid | Take the Silver Amulet | FAIL | OK |
| 9 | valid | Climb back up to the Entrance Hall | OK | OK |
| 10 | valid | Walk east into the Alchemist Lab | OK | OK |
| 11 | valid | Take the iron key | OK | OK |
| 12 | trap | Teleport directly into the Locked Library | OK | OK |
| 13 | valid | Go west back to the Entrance Hall | OK | OK |
| 14 | valid | Unlock the library door with the iron key | OK | OK |
| 15 | trap | Drink the Healing Vial | OK | OK |

</details>

**Limitations.** Single run on a small world (4 rooms, 7 items, 2 NPCs), so this demonstrates the mechanism rather than scalability. The judge is the same model family as the systems under test, though it is given the ground truth. Baseline results vary between runs. The engine can still misparse a request, but that fails safe: the world never enters an invalid state. Full narrations and judge reasons are saved to `benchmark_results.json` for manual audit.

## Run it

```bash
git clone https://github.com/RamyaSallakunta/neuro-symbolic-story-engine.git
cd neuro-symbolic-story-engine
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Get a free key at [console.groq.com/keys](https://console.groq.com/keys), then either `export GROQ_API_KEY=gsk_...` or copy `.env.example` to `.env` and paste it there.

```bash
streamlit run app.py          # interactive demo, with four one-click test actions
python benchmark.py           # full benchmark (add --delay 3 for free-tier rate limits)
python engine.py              # offline smoke test of the validator, no key needed
```

## Code layout

| File | Purpose |
| --- | --- |
| `engine.py` | Pydantic world model, validator, intent parser, narrator, baseline |
| `app.py` | Streamlit UI with narrative and live state inspector |
| `benchmark.py` | Adversarial evaluation, baseline vs engine |

## Future work

- **Temporal knowledge-graph world model** (e.g. Neo4j with bi-temporal edges) for queries like "where was the key before turn 7?"
- **Runtime action synthesis:** let the LLM propose new PDDL/STRIPS-style action schemas and add only those a symbolic checker verifies.
- **Parser robustness:** grammar-constrained decoding and a clarification loop on low confidence.
- **Stronger evaluation:** randomised adversarial suites, multiple models, 100+ turn drift tests.