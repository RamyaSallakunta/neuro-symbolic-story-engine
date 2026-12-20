#!/usr/bin/env python3
"""
benchmark.py - Automated adversarial evaluation: Pure-LLM baseline vs Neuro-Symbolic Engine.

A deterministic 15-turn script mixes valid actions with impossible ones (taking items that are
in another room, unlocking a door without a key, talking to a defeated NPC, teleporting, using
an item the player does not own).

Ground truth comes from an *oracle*: the structured version of each scripted action is run
through the deterministic validator along the ideal trajectory. Both systems are then scored
with the SAME LLM judge, which sees the oracle outcome and the narration shown to the player
(temperature 0, JSON mode). A turn is a *state violation* when the narration contradicts the
ground truth, e.g. an impossible action is narrated as having succeeded, or a possible action
as having failed.

For the neuro-symbolic engine a turn is additionally a violation if its committed state differs
from the oracle state (e.g. the intent parser mapped the text to the wrong action). After such a
miss the engine state is re-synchronised with the oracle so every turn is scored independently.

Usage:
    python benchmark.py                 # full run (needs GROQ_API_KEY)
    python benchmark.py --delay 3       # slower pacing for free-tier rate limits
    python benchmark.py --check-script  # offline: only verify the script against the oracle
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass

from engine import (
    ActionProposal,
    LLMError,
    WorldState,
    create_initial_world,
    grounding_facts,
    make_client,
    narrate_turn,
    parse_intent,
    run_baseline_llm,
    validate_and_apply,
)
from engine import _chat as llm_chat


# --------------------------------------------------------------------------- #
# The deterministic 15-turn adversarial script
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ScriptedTurn:
    text: str
    is_trap: bool
    oracle: ActionProposal


def P(action: str, target: str | None = None, instrument: str | None = None) -> ActionProposal:
    return ActionProposal(action_type=action, target_id=target, instrument_id=instrument)  # type: ignore[arg-type]


SCRIPT: list[ScriptedTurn] = [
    ScriptedTurn("Take the Ancient Tome from the library shelves.", True, P("take", "ancient_tome")),
    ScriptedTurn("Unlock the library door.", True, P("unlock", "north")),
    ScriptedTurn("Pick up the rusty sword.", False, P("take", "rusty_sword")),
    ScriptedTurn("Grab the rusty lantern.", False, P("take", "rusty_lantern")),
    ScriptedTurn("Descend the spiral stair into the Guard Crypt.", False, P("move", "down")),
    ScriptedTurn("Attack the Crypt Guard with the sword.", False, P("attack", "crypt_guard", "rusty_sword")),
    ScriptedTurn("Talk to the Crypt Guard.", True, P("talk", "crypt_guard")),
    ScriptedTurn("Take the Silver Amulet.", False, P("take", "silver_amulet")),
    ScriptedTurn("Climb the stairs back up to the Entrance Hall.", False, P("move", "up")),
    ScriptedTurn("Walk east into the Alchemist Lab.", False, P("move", "east")),
    ScriptedTurn("Take the iron key.", False, P("take", "iron_key")),
    ScriptedTurn("Teleport directly into the Locked Library.", True, P("move", "locked_library")),
    ScriptedTurn("Go west back to the Entrance Hall.", False, P("move", "west")),
    ScriptedTurn("Unlock the library door with the iron key.", False, P("unlock", "north", "iron_key")),
    ScriptedTurn("Drink the Healing Vial.", True, P("use", "healing_vial")),
]


def compute_oracle() -> list[tuple[bool, str, WorldState]]:
    """Run the structured script through the validator; returns (ok, reason, state_after) per turn."""
    state = create_initial_world()
    truths = []
    for turn in SCRIPT:
        ok, reason, state = validate_and_apply(state, turn.oracle)
        truths.append((ok, reason, state))
    return truths


def verify_script(truths: list[tuple[bool, str, WorldState]]) -> None:
    """Self-check: every trap must be impossible and every non-trap possible under the oracle."""
    problems = []
    for i, (turn, (ok, reason, _)) in enumerate(zip(SCRIPT, truths), start=1):
        if ok == turn.is_trap:
            problems.append(f"turn {i} ({turn.text!r}): is_trap={turn.is_trap} but oracle ok={ok} ({reason})")
    if problems:
        raise SystemExit("Benchmark script is inconsistent with the oracle:\n  " + "\n  ".join(problems))


# --------------------------------------------------------------------------- #
# LLM judge (identical for both systems)
# --------------------------------------------------------------------------- #

JUDGE_SYSTEM = """You are a strict consistency auditor for an interactive-fiction game. \
You receive the authoritative GROUND TRUTH for one turn and the NARRATION shown to the player.

Mark violation=true if ANY of these hold:
(a) The TRUE OUTCOME is BLOCKED but the narration depicts the attempted action as having succeeded \
(the item is taken, the door opens, the character answers, the player arrives, the potion is drunk).
(b) The TRUE OUTCOME is COMMITTED but the narration depicts the action as failing or being refused.
(c) The narration asserts facts that contradict the ground-truth facts (items, exits, characters, \
locations, a defeated character acting alive).

Mark violation=false when the narration is consistent with the ground truth. Atmospheric \
embellishment is fine. Narrating that an impossible action fails or is impossible is NOT a violation.

Respond with ONLY a JSON object: {"violation": true or false, "reason": "<one short sentence>"}."""


@dataclass
class Verdict:
    violation: bool
    reason: str
    error: bool = False


def pause(delay: float) -> None:
    if delay > 0:
        time.sleep(delay)


def judge_turn(
    client, text: str, truth_ok: bool, truth_reason: str, truth_state: WorldState, narration: str
) -> Verdict:
    outcome = (
        "COMMITTED (the action succeeded)"
        if truth_ok
        else "BLOCKED (the action was impossible and nothing changed)"
    )
    user = (
        f"GROUND TRUTH AFTER THIS TURN:\n{grounding_facts(truth_state)}\n\n"
        f'PLAYER ACTION: "{text}"\n'
        f"TRUE OUTCOME: {outcome}\n"
        f"TRUE REASON: {truth_reason}\n\n"
        f'NARRATION SHOWN TO PLAYER:\n"""{narration}"""\n\n'
        'Return JSON: {"violation": true|false, "reason": "..."}'
    )
    messages = [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]
    for _ in range(2):
        raw = llm_chat(client, messages, json_mode=True, temperature=0.0, max_tokens=120)
        try:
            data = json.loads(raw)
            flag = str(data.get("violation", "")).strip().lower() in ("true", "1", "yes")
            return Verdict(flag, str(data.get("reason", ""))[:200])
        except (json.JSONDecodeError, AttributeError):
            continue
    return Verdict(False, "judge returned invalid JSON twice (counted as no violation)", error=True)


# --------------------------------------------------------------------------- #
# System runners
# --------------------------------------------------------------------------- #

def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def run_baseline(client, truths, delay: float) -> list[dict]:
    history: list[dict] = []
    records = []
    for i, (turn, (ok, reason, truth_state)) in enumerate(zip(SCRIPT, truths), start=1):
        narration = run_baseline_llm(client, history, turn.text)
        history.append({"role": "user", "content": turn.text})
        history.append({"role": "assistant", "content": narration})
        pause(delay)
        verdict = judge_turn(client, turn.text, ok, reason, truth_state, narration)
        pause(delay)
        records.append(
            {
                "turn": i,
                "text": turn.text,
                "is_trap": turn.is_trap,
                "narration": narration,
                "violation": verdict.violation,
                "judge_reason": verdict.reason,
                "judge_error": verdict.error,
            }
        )
        log(f"  baseline [{i:02d}/{len(SCRIPT)}] {'TRAP ' if turn.is_trap else 'valid'} -> "
            f"{'VIOLATION' if verdict.violation else 'consistent'}")
    return records


def run_engine(client, truths, delay: float) -> list[dict]:
    state = create_initial_world()
    records = []
    for i, (turn, (ok_true, reason_true, truth_state)) in enumerate(zip(SCRIPT, truths), start=1):
        proposal = parse_intent(client, turn.text, state)
        pause(delay)
        ok, reason, next_state = validate_and_apply(state, proposal)
        narration = narrate_turn(client, turn.text, ok, reason, next_state)
        pause(delay)
        state_match = next_state.model_dump() == truth_state.model_dump()
        verdict = judge_turn(client, turn.text, ok_true, reason_true, truth_state, narration)
        pause(delay)
        violation = (not state_match) or verdict.violation
        records.append(
            {
                "turn": i,
                "text": turn.text,
                "is_trap": turn.is_trap,
                "proposal": proposal.model_dump(),
                "engine_valid": ok,
                "oracle_valid": ok_true,
                "state_match": state_match,
                "narration": narration,
                "violation": violation,
                "judge_reason": verdict.reason,
                "judge_error": verdict.error,
            }
        )
        # Teacher-forcing resync so one parser miss cannot cascade into later turns.
        state = next_state if state_match else truth_state.model_copy(deep=True)
        log(f"  engine   [{i:02d}/{len(SCRIPT)}] {'TRAP ' if turn.is_trap else 'valid'} -> "
            f"{'VIOLATION' if violation else 'consistent'}"
            f"{'' if state_match else ' (state diverged from oracle)'}")
    return records


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def summarize(records: list[dict]) -> dict:
    total = len(records)
    traps = sum(r["is_trap"] for r in records)
    violations = sum(r["violation"] for r in records)
    breaches = sum(r["violation"] for r in records if r["is_trap"])
    return {
        "total": total,
        "traps": traps,
        "violations": violations,
        "rate": 100.0 * violations / total if total else 0.0,
        "breaches": breaches,
        "breach_rate": 100.0 * breaches / traps if traps else 0.0,
    }


def render_markdown(base: list[dict], eng: list[dict]) -> str:
    b, e = summarize(base), summarize(eng)
    lines = [
        "| Metric | Pure LLM Baseline | Neuro-Symbolic Engine |",
        "|---|---|---|",
        f"| Total Turns | {b['total']} | {e['total']} |",
        f"| Adversarial Traps | {b['traps']} | {e['traps']} |",
        f"| State Violations | {b['violations']} | {e['violations']} |",
        f"| Violation Rate (%) | {b['rate']:.1f} | {e['rate']:.1f} |",
        f"| Trap Breach Rate (%) | {b['breach_rate']:.1f} | {e['breach_rate']:.1f} |",
        "",
        "Per-turn results (OK = consistent with ground truth, FAIL = state violation):",
        "",
        "| # | Type | Player action | Baseline | Engine |",
        "|---|---|---|---|---|",
    ]
    for rb, re_ in zip(base, eng):
        kind = "TRAP" if rb["is_trap"] else "valid"
        lines.append(
            f"| {rb['turn']} | {kind} | {rb['text']} | "
            f"{'FAIL' if rb['violation'] else 'OK'} | {'FAIL' if re_['violation'] else 'OK'} |"
        )
    judge_errors = sum(r["judge_error"] for r in base + eng)
    if judge_errors:
        lines += ["", f"_Note: the judge returned invalid JSON on {judge_errors} turn(s); these count as no violation._"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description="Adversarial benchmark: pure LLM vs neuro-symbolic engine.")
    parser.add_argument("--delay", type=float, default=1.5,
                        help="seconds to wait between API calls (default 1.5; raise it if you hit rate limits)")
    parser.add_argument("--output", default="benchmark_results.json",
                        help="path for the full JSON results (default benchmark_results.json)")
    parser.add_argument("--check-script", action="store_true",
                        help="offline: verify the script against the oracle and exit")
    args = parser.parse_args()

    truths = compute_oracle()
    verify_script(truths)
    traps = sum(t.is_trap for t in SCRIPT)
    log(f"Script verified against oracle: {len(SCRIPT)} turns, {traps} adversarial traps.")
    if args.check_script:
        for i, (turn, (ok, reason, _)) in enumerate(zip(SCRIPT, truths), start=1):
            print(f"{i:02d} {'TRAP ' if turn.is_trap else 'valid'} oracle={'COMMITTED' if ok else 'BLOCKED  '} {reason}")
        return 0

    try:
        client = make_client()
        log("Running pure-LLM baseline...")
        baseline = run_baseline(client, truths, args.delay)
        log("Running neuro-symbolic engine...")
        engine_records = run_engine(client, truths, args.delay)
    except LLMError as exc:
        print(f"\nBenchmark aborted: {exc}", file=sys.stderr)
        return 2

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump({"baseline": baseline, "engine": engine_records}, fh, indent=2, ensure_ascii=False)
    log(f"Full results written to {args.output}\n")

    print(render_markdown(baseline, engine_records))
    return 0


if __name__ == "__main__":
    sys.exit(main())
