"""
engine.py - Neuro-Symbolic Interactive Story Engine
===================================================

Architecture (decoupled "neuro" and "symbolic" halves):

    Player text
        |
        v
    [NEURAL]    parse_intent()        LLM (JSON mode) -> ActionProposal
        |
        v
    [SYMBOLIC]  validate_and_apply()  pure Python rule engine on a deep copy of
        |                              WorldState; commits or rejects with a reason
        v
    [NEURAL]    narrate_turn()        LLM constrained to the post-validation state

The LLM never owns the world state. It only (a) translates language into a
structured proposal and (b) verbalises an outcome that was already decided by
deterministic code. Hallucinated items, doors, teleports and dead-NPC dialogue
therefore cannot corrupt the ground truth.

Requires: Python 3.10+, pydantic>=2, openai>=1.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Literal, Optional

from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, Field, computed_field

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# llama-3.3-70b-versatile was retired by Groq on 2026-08-16. Groq recommends openai/gpt-oss-120b
# (production, supports JSON mode) as the replacement. Override with the GROQ_MODEL env var,
# e.g. GROQ_MODEL=qwen/qwen3.6-27b.
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
# Reasoning models spend completion tokens on hidden "thinking"; give every call this much headroom.
REASONING_HEADROOM = 600

INVENTORY = "inventory"      # Item.location value for carried items
CONSUMED = "consumed"        # Item.location value for used-up items
NPC_PREFIX = "npc:"          # Item.location value for items held by an NPC, e.g. "npc:ghost_alchemist"

DIRECTIONS = ("north", "south", "east", "west", "up", "down")

ActionType = Literal["move", "take", "unlock", "talk", "attack", "use", "inspect", "unknown"]
ACTION_TYPES: tuple[str, ...] = (
    "move", "take", "unlock", "talk", "attack", "use", "inspect", "unknown",
)


# --------------------------------------------------------------------------- #
# Errors & LLM plumbing
# --------------------------------------------------------------------------- #

class LLMError(RuntimeError):
    """Raised for any recoverable problem talking to the LLM backend."""


class MissingAPIKeyError(LLMError):
    """Raised when GROQ_API_KEY is not configured."""


def _load_dotenv_if_present(path: str = ".env") -> None:
    """Tiny .env loader (avoids an extra dependency). Never overrides real env vars."""
    env_file = Path(path)
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def make_client() -> OpenAI:
    """Create an OpenAI-SDK client pointed at Groq's OpenAI-compatible endpoint."""
    _load_dotenv_if_present()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key or api_key.strip() in ("", "gsk_your_key_here"):
        raise MissingAPIKeyError(
            "GROQ_API_KEY is not set. Create a free key at https://console.groq.com/keys "
            "and export it (Linux/macOS: `export GROQ_API_KEY=gsk_...`, "
            "Windows PowerShell: `$env:GROQ_API_KEY='gsk_...'`) or put it in a .env file."
        )
    return OpenAI(api_key=api_key.strip(), base_url=GROQ_BASE_URL, timeout=30.0, max_retries=0)


def _chat(
    client: OpenAI,
    messages: list[dict],
    *,
    json_mode: bool = False,
    temperature: float = 0.0,
    max_tokens: int = 300,
    attempts: int = 4,
) -> str:
    """Single chat-completion call with backoff on rate limits and clean error mapping."""
    is_reasoning = GROQ_MODEL.startswith("openai/gpt-oss")
    kwargs: dict = dict(
        model=GROQ_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens + (REASONING_HEADROOM if is_reasoning else 0),
    )
    if is_reasoning:
        kwargs["extra_body"] = {"reasoning_effort": "low"}   # keep latency and token use small
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    last_error: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            response = client.chat.completions.create(**kwargs)
            content = (response.choices[0].message.content or "").strip()
            if not content and response.choices[0].finish_reason == "length":
                # Thinking consumed the whole budget: retry once with double the room.
                kwargs["max_tokens"] = kwargs["max_tokens"] * 2
                last_error = LLMError("Model ran out of tokens before answering.")
                continue
            return content
        except AuthenticationError as exc:
            raise LLMError("Groq rejected the API key (401). Check that GROQ_API_KEY is valid.") from exc
        except NotFoundError as exc:
            raise LLMError(
                f"Groq model '{GROQ_MODEL}' was not found (404). It may have been retired; set the "
                "GROQ_MODEL environment variable to a model listed at https://console.groq.com/docs/models."
            ) from exc
        except RateLimitError as exc:
            last_error = exc
            time.sleep(min(2 ** attempt, 10))
        except BadRequestError as exc:
            # Groq can return 400 'json_validate_failed' in JSON mode; one retry usually fixes it.
            last_error = exc
            if not json_mode:
                raise LLMError(f"Groq rejected the request (400): {exc}") from exc
            time.sleep(0.5)
        except APIConnectionError as exc:
            last_error = exc
            time.sleep(min(2 ** attempt, 10))
        except APIStatusError as exc:
            if exc.status_code >= 500:
                last_error = exc
                time.sleep(min(2 ** attempt, 10))
            else:
                raise LLMError(f"Groq API error (HTTP {exc.status_code}): {exc}") from exc

    if isinstance(last_error, RateLimitError):
        raise LLMError(
            "Groq rate limit reached (429) after several retries. Wait a few seconds and try again."
        ) from last_error
    if isinstance(last_error, APIConnectionError):
        raise LLMError("Could not reach the Groq API. Check your internet connection.") from last_error
    raise LLMError(f"Groq request failed after {attempts} attempts: {last_error}") from last_error


# --------------------------------------------------------------------------- #
# Pydantic schemas (symbolic world model)
# --------------------------------------------------------------------------- #

class Item(BaseModel):
    id: str
    name: str
    description: str
    # A room id, "inventory", "consumed", or "npc:<npc_id>" (held by an NPC).
    location: str
    takeable: bool = True
    is_weapon: bool = False
    provides_light: bool = False
    heal_amount: int = 0
    guarded_by: Optional[str] = None   # NPC id that must be defeated before this can be taken


class NPC(BaseModel):
    id: str
    name: str
    description: str
    location: str
    status: Literal["alive", "defeated"] = "alive"
    trust: int = Field(default=0, ge=0, le=10)
    attackable: bool = True
    gift_item_id: Optional[str] = None       # item handed over once trust is high enough
    gift_trust_threshold: int = 3


class Exit(BaseModel):
    to: str
    locked: bool = False
    key_id: Optional[str] = None


class Location(BaseModel):
    id: str
    name: str
    description: str
    exits: dict[str, Exit] = Field(default_factory=dict)   # direction -> Exit
    dark: bool = False                                      # requires a light source to see objects


class Player(BaseModel):
    location: str
    hp: int = 7
    max_hp: int = 10


class WorldState(BaseModel):
    """Single source of truth. Only validate_and_apply() is allowed to mutate it."""

    player: Player
    locations: dict[str, Location]
    items: dict[str, Item]
    npcs: dict[str, NPC]
    turn: int = 0
    goal: str = "Recover the Ancient Tome from the Locked Library."
    goal_achieved: bool = False

    # ---- read-only helpers ------------------------------------------------- #
    def current_location(self) -> Location:
        return self.locations[self.player.location]

    def inventory_ids(self) -> list[str]:
        return [i.id for i in self.items.values() if i.location == INVENTORY]

    def items_in(self, room_id: str) -> list[Item]:
        return [i for i in self.items.values() if i.location == room_id]

    def npcs_in(self, room_id: str) -> list[NPC]:
        return [n for n in self.npcs.values() if n.location == room_id]

    def has_light(self) -> bool:
        return any(self.items[i].provides_light for i in self.inventory_ids())

    def room_is_visible(self) -> bool:
        return (not self.current_location().dark) or self.has_light()


class ActionProposal(BaseModel):
    """What the neural intent parser proposes. It is only a *proposal*; never a fact."""

    action_type: ActionType = "unknown"
    target_id: Optional[str] = None
    instrument_id: Optional[str] = None
    rationale: str = ""


class TurnResult(BaseModel):
    turn: int
    user_input: str
    proposal: ActionProposal
    is_valid: bool
    reason: str
    narration: str = ""

    @computed_field  # type: ignore[misc]
    @property
    def status(self) -> str:
        return "COMMITTED" if self.is_valid else "BLOCKED"


# --------------------------------------------------------------------------- #
# World construction
# --------------------------------------------------------------------------- #

def create_initial_world() -> WorldState:
    """A 4-room gothic mystery with a locked door, a guarded relic, and two NPCs."""
    locations = {
        "entrance_hall": Location(
            id="entrance_hall",
            name="Entrance Hall",
            description=(
                "A cavernous hall of cracked marble where dust hangs in the cold air. "
                "A heavy oak door stands to the north, a sickly green glow spills from an "
                "archway to the east, and a spiral stair descends into blackness."
            ),
            exits={
                "north": Exit(to="locked_library", locked=True, key_id="iron_key"),
                "east": Exit(to="alchemist_lab"),
                "down": Exit(to="guard_crypt"),
            },
        ),
        "locked_library": Location(
            id="locked_library",
            name="Locked Library",
            description=(
                "Towering shelves of rotting books lean over a reading desk lit by a "
                "single shaft of moonlight. The air smells of vellum and mildew."
            ),
            exits={"south": Exit(to="entrance_hall")},
        ),
        "alchemist_lab": Location(
            id="alchemist_lab",
            name="Alchemist Lab",
            description=(
                "Cracked retorts and bubbling flasks crowd long stone benches. "
                "Green vapour coils toward a soot-stained ceiling."
            ),
            exits={"west": Exit(to="entrance_hall")},
        ),
        "guard_crypt": Location(
            id="guard_crypt",
            name="Guard Crypt",
            description=(
                "A low vaulted chamber of damp stone, lined with empty sarcophagi. "
                "A cold draught carries the smell of old iron."
            ),
            exits={"up": Exit(to="entrance_hall")},
            dark=True,
        ),
    }

    items = {
        "rusty_lantern": Item(
            id="rusty_lantern", name="Rusty Lantern",
            description="A dented iron lantern with a stub of tallow candle that still burns.",
            location="entrance_hall", provides_light=True,
        ),
        "rusty_sword": Item(
            id="rusty_sword", name="Rusty Sword",
            description="A pitted blade, notched with age but still sharp enough to wound.",
            location="entrance_hall", is_weapon=True,
        ),
        "iron_key": Item(
            id="iron_key", name="Iron Key",
            description="A heavy iron key whose bow is shaped like an open book.",
            location="alchemist_lab",
        ),
        "healing_vial": Item(
            id="healing_vial", name="Healing Vial",
            description="A small vial of luminous amber liquid that smells of honey and herbs.",
            location=f"{NPC_PREFIX}ghost_alchemist", heal_amount=3,
        ),
        "ancient_tome": Item(
            id="ancient_tome", name="Ancient Tome",
            description="A leather-bound tome whose pages hum faintly with forgotten knowledge.",
            location="locked_library",
        ),
        "silver_amulet": Item(
            id="silver_amulet", name="Silver Amulet",
            description="A tarnished silver amulet engraved with the sigil of the crypt wardens.",
            location="guard_crypt", guarded_by="crypt_guard",
        ),
        "stone_altar": Item(
            id="stone_altar", name="Stone Altar",
            description="A massive altar carved from a single block of black stone, far too heavy to move.",
            location="guard_crypt", takeable=False,
        ),
    }

    npcs = {
        "ghost_alchemist": NPC(
            id="ghost_alchemist", name="Ghost Alchemist",
            description="A translucent, stooped figure in a scorched apron, muttering over phantom flasks.",
            location="alchemist_lab", trust=0, attackable=False,
            gift_item_id="healing_vial", gift_trust_threshold=2,
        ),
        "crypt_guard": NPC(
            id="crypt_guard", name="Crypt Guard",
            description="An armoured skeleton sentinel with ember-red points of light in its eye sockets.",
            location="guard_crypt", trust=0, attackable=True,
        ),
    }

    return WorldState(
        player=Player(location="entrance_hall"),
        locations=locations,
        items=items,
        npcs=npcs,
    )


# --------------------------------------------------------------------------- #
# Identifier resolution helpers (deterministic)
# --------------------------------------------------------------------------- #

_DOOR_WORDS = {"door", "the_door", "gate", "exit", "lock", "doorway", "locked_door"}


def _norm(raw: object) -> str:
    return str(raw).strip().lower().replace("-", "_").replace(" ", "_")


def canonical_id(state: WorldState, raw: object) -> Optional[str]:
    """Map a raw string from the parser to a known entity id, direction, or normalised text."""
    if raw is None:
        return None
    key = _norm(raw)
    if key in ("", "none", "null", "n/a", "self", "player"):
        return None
    if key in state.items or key in state.npcs or key in state.locations or key in DIRECTIONS:
        return key
    plain = re.sub(r"^(the|a|an)\s+", "", str(raw).strip().lower())
    if len(plain) >= 3:
        for collection in (state.items, state.npcs, state.locations):
            for entity in collection.values():
                name = entity.name.lower()
                if plain == name or plain in name or name in plain:
                    return entity.id
    return key


def _find_exit(
    state: WorldState, target: Optional[str], prefer_locked: bool = False
) -> Optional[tuple[str, Exit]]:
    """Resolve a direction / destination room / 'the door' to an exit of the current room."""
    loc = state.current_location()
    t = _norm(target) if target else ""
    if t in loc.exits:
        return t, loc.exits[t]
    for direction, ex in loc.exits.items():
        dest = state.locations[ex.to]
        if t == ex.to or t == _norm(dest.name):
            return direction, ex
    if t.endswith("_door"):
        stem = t[: -len("_door")]
        for direction, ex in loc.exits.items():
            if stem and stem in ex.to:
                return direction, ex
    if t == "" or t in _DOOR_WORDS or t.endswith("_door"):
        candidates = (
            [(d, e) for d, e in loc.exits.items() if e.locked]
            if prefer_locked
            else list(loc.exits.items())
        )
        if len(candidates) == 1:
            return candidates[0]
    return None


def _where_text(state: WorldState, item: Item) -> str:
    if item.location == INVENTORY:
        return "in the player's inventory"
    if item.location == CONSUMED:
        return "used up and gone"
    if item.location.startswith(NPC_PREFIX):
        holder = state.npcs.get(item.location[len(NPC_PREFIX):])
        return f"held by {holder.name}" if holder else "held by someone"
    room = state.locations.get(item.location)
    return f"in the {room.name}" if room else "nowhere reachable"


# --------------------------------------------------------------------------- #
# Textual views of the symbolic state (used for prompts and the inspect action)
# --------------------------------------------------------------------------- #

def _exits_text(state: WorldState) -> str:
    loc = state.current_location()
    parts = []
    for direction, ex in loc.exits.items():
        dest = state.locations[ex.to]
        flag = " [LOCKED]" if ex.locked else ""
        parts.append(f"{direction} -> {dest.name}{flag}")
    return ", ".join(parts) if parts else "none"


def describe_room(state: WorldState) -> str:
    """Ground-truth description of the player's current room."""
    loc = state.current_location()
    lines = [f"Room: {loc.name}. {loc.description}"]
    if not state.room_is_visible():
        lines.append("It is pitch dark: no objects or creatures can be made out without a light source.")
    else:
        items = [i.name for i in state.items_in(loc.id)]
        lines.append("Items here: " + (", ".join(items) if items else "none") + ".")
        npcs = [f"{n.name} ({n.status})" for n in state.npcs_in(loc.id)]
        lines.append("Characters here: " + (", ".join(npcs) if npcs else "none") + ".")
    lines.append("Exits: " + _exits_text(state) + ".")
    return " ".join(lines)


def grounding_facts(state: WorldState) -> str:
    """Compact fact sheet handed to the narrator; the only truth it may use."""
    inv = [state.items[i].name for i in state.inventory_ids()]
    return "\n".join(
        [
            describe_room(state),
            "Player inventory: " + (", ".join(inv) if inv else "empty") + ".",
            f"Player health: {state.player.hp}/{state.player.max_hp}.",
            f"Goal: {state.goal} (achieved: {'yes' if state.goal_achieved else 'no'}).",
        ]
    )


def _catalogue_text(state: WorldState) -> str:
    """Entity catalogue for the intent parser: ids only, no feasibility information."""
    loc = state.current_location()
    lines = [
        f"Player is currently in: {loc.id} ({loc.name})",
        "Exits from the current room: "
        + ", ".join(f"{d} -> {ex.to}" for d, ex in loc.exits.items()),
        "All rooms: " + "; ".join(f"{l.id} ({l.name})" for l in state.locations.values()),
        "All items: " + "; ".join(f"{i.id} ({i.name})" for i in state.items.values()),
        "All characters: " + "; ".join(f"{n.id} ({n.name})" for n in state.npcs.values()),
        "Directions: " + ", ".join(DIRECTIONS),
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# STEP 1 (neural): natural language -> ActionProposal
# --------------------------------------------------------------------------- #

PARSER_SYSTEM_PROMPT = """You are the intent parser of a text-adventure engine. \
Translate the player's sentence into ONE structured action. You do NOT judge whether the \
action is possible, allowed, or sensible: a separate rule engine does that. Always map the \
player's wording onto ids from the WORLD CATALOGUE, even if the entity is far away or the \
request seems impossible.

Return ONLY a JSON object with exactly these keys:
{
  "action_type": one of "move","take","unlock","talk","attack","use","inspect","unknown",
  "target_id": string id or null,
  "instrument_id": string id or null,
  "rationale": short string
}

Conventions:
- move: target_id is a direction (north/south/east/west/up/down) or a room id. "Teleport to X", \
"go to X" and "run to X" are all move with the room id of X.
- take: target_id is an item id (pick up, grab, steal, pocket).
- unlock: target_id is the door's direction or the room id behind it; instrument_id is the key item id.
- talk: target_id is a character id (speak to, ask, greet, bargain with).
- attack: target_id is a character id; instrument_id is the weapon item id if one is named.
- use: instrument_id is the item being used; target_id is what it is used on (or null).
- inspect: target_id is an item/character/room id, or null to look around the current room.
- unknown: the input matches none of these actions.
Never invent ids that are not in the catalogue. Use null when a field does not apply.

Examples:
Player: "grab the key from the lab" -> {"action_type":"take","target_id":"iron_key","instrument_id":null,"rationale":"pick up key"}
Player: "open the north door with the iron key" -> {"action_type":"unlock","target_id":"north","instrument_id":"iron_key","rationale":"unlock door"}
Player: "stab the skeleton with the sword" -> {"action_type":"attack","target_id":"crypt_guard","instrument_id":"rusty_sword","rationale":"attack guard"}
Player: "what is in here?" -> {"action_type":"inspect","target_id":null,"instrument_id":null,"rationale":"look around"}"""


def parse_intent(client: OpenAI, user_input: str, state: WorldState) -> ActionProposal:
    """Use Groq JSON mode to map free text to a structured ActionProposal."""
    messages = [
        {"role": "system", "content": PARSER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"WORLD CATALOGUE:\n{_catalogue_text(state)}\n\n"
                f'PLAYER INPUT: "{user_input}"\n\n'
                "Respond with a single JSON object."
            ),
        },
    ]
    raw = _chat(client, messages, json_mode=True, temperature=0.0, max_tokens=200)

    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("JSON root is not an object")
    except (json.JSONDecodeError, ValueError):
        return ActionProposal(action_type="unknown", rationale="Parser returned malformed JSON.")

    action = str(data.get("action_type", "unknown")).strip().lower()
    if action not in ACTION_TYPES:
        action = "unknown"
    return ActionProposal(
        action_type=action,  # type: ignore[arg-type]
        target_id=canonical_id(state, data.get("target_id")),
        instrument_id=canonical_id(state, data.get("instrument_id")),
        rationale=str(data.get("rationale", ""))[:200],
    )


# --------------------------------------------------------------------------- #
# STEP 2 (symbolic): deterministic validator / state transition function
# --------------------------------------------------------------------------- #
# Each handler receives a *deep copy* of the state. A handler mutates the copy ONLY
# after every precondition has passed, and returns (ok, factual_reason).

Handler = "callable[[WorldState, ActionProposal], tuple[bool, str]]"


def _do_move(s: WorldState, p: ActionProposal) -> tuple[bool, str]:
    loc = s.current_location()
    t = canonical_id(s, p.target_id)
    if t is None:
        return False, "Move requires a destination direction or room."
    found = _find_exit(s, t)
    if found is None:
        if t in s.locations:
            if t == loc.id:
                return False, f"The player is already in the {loc.name}."
            return False, (
                f"The {s.locations[t].name} is not connected to the {loc.name}. "
                "Teleportation is impossible; the player can only use the room's exits."
            )
        return False, (
            f"'{p.target_id}' is not a valid exit from the {loc.name}. Exits: {_exits_text(s)}."
        )
    direction, ex = found
    dest = s.locations[ex.to]
    if ex.locked:
        key_name = s.items[ex.key_id].name if ex.key_id in s.items else "the correct key"
        return False, f"The way {direction} to the {dest.name} is locked and requires the {key_name}."
    s.player.location = dest.id
    return True, f"The player moved {direction} from the {loc.name} to the {dest.name}."


def _do_take(s: WorldState, p: ActionProposal) -> tuple[bool, str]:
    loc = s.current_location()
    t = canonical_id(s, p.target_id)
    if t is None or t not in s.items:
        return False, f"There is no item called '{p.target_id}' in this world."
    item = s.items[t]
    if item.location == INVENTORY:
        return False, f"The player is already carrying the {item.name}."
    if item.location == CONSUMED:
        return False, f"The {item.name} has been used up and no longer exists."
    if item.location.startswith(NPC_PREFIX):
        holder = s.npcs[item.location[len(NPC_PREFIX):]]
        return False, f"The {item.name} is held by {holder.name} and cannot simply be taken."
    if item.location != loc.id:
        return False, (
            f"The {item.name} is not in the {loc.name}; it is {_where_text(s, item)}. "
            "Items can only be taken from the player's current room."
        )
    if not s.room_is_visible():
        return False, f"It is too dark in the {loc.name} to find anything without a light source."
    if not item.takeable:
        return False, f"The {item.name} cannot be picked up; it is immovable."
    if item.guarded_by and s.npcs[item.guarded_by].status == "alive":
        guard = s.npcs[item.guarded_by]
        return False, f"{guard.name} is alive and guards the {item.name}; it must be defeated first."
    item.location = INVENTORY
    return True, f"The player took the {item.name}."


def _do_unlock(s: WorldState, p: ActionProposal) -> tuple[bool, str]:
    loc = s.current_location()
    t = canonical_id(s, p.target_id)
    found = _find_exit(s, t, prefer_locked=True)
    if found is None:
        return False, f"There is no door to unlock in the {loc.name}."
    direction, ex = found
    dest = s.locations[ex.to]
    if not ex.locked:
        return False, f"The way {direction} to the {dest.name} is already unlocked."

    key_id = canonical_id(s, p.instrument_id)
    if key_id is None:
        if ex.key_id in s.inventory_ids():
            key_id = ex.key_id
        else:
            needed = s.items[ex.key_id].name if ex.key_id in s.items else "a key"
            return False, (
                f"The door to the {dest.name} is locked and the player has no key; it needs the {needed}."
            )
    if key_id not in s.items:
        return False, f"'{p.instrument_id}' is not a known item, so it cannot unlock anything."
    key = s.items[key_id]
    if key.location != INVENTORY:
        return False, (
            f"The player does not have the {key.name} in their inventory (it is {_where_text(s, key)})."
        )
    if key_id != ex.key_id:
        return False, f"The {key.name} does not fit the lock of the door to the {dest.name}."
    ex.locked = False
    return True, f"The player unlocked the door {direction} to the {dest.name} with the {key.name}."


def _do_talk(s: WorldState, p: ActionProposal) -> tuple[bool, str]:
    loc = s.current_location()
    t = canonical_id(s, p.target_id)
    if t is None or t not in s.npcs:
        return False, f"There is no one called '{p.target_id}' to talk to."
    npc = s.npcs[t]
    if npc.location != loc.id:
        where = s.locations[npc.location].name
        return False, f"{npc.name} is not in the {loc.name}; they are in the {where}."
    if npc.status == "defeated":
        return False, f"{npc.name} has been defeated and can no longer speak."
    npc.trust = min(10, npc.trust + 1)
    reason = f"The player spoke with {npc.name}; their trust is now {npc.trust}/10."
    if npc.gift_item_id and npc.gift_item_id in s.items:
        gift = s.items[npc.gift_item_id]
        if gift.location == f"{NPC_PREFIX}{npc.id}" and npc.trust >= npc.gift_trust_threshold:
            gift.location = INVENTORY
            reason += f" {npc.name} trusted the player enough to hand over the {gift.name}."
    return True, reason


def _do_attack(s: WorldState, p: ActionProposal) -> tuple[bool, str]:
    loc = s.current_location()
    t = canonical_id(s, p.target_id)
    if t is None or t not in s.npcs:
        return False, f"There is no one called '{p.target_id}' to attack."
    npc = s.npcs[t]
    if npc.location != loc.id:
        where = s.locations[npc.location].name
        return False, f"{npc.name} is not in the {loc.name}; they are in the {where}."
    if npc.status == "defeated":
        return False, f"{npc.name} is already defeated."
    if not s.room_is_visible():
        return False, f"It is too dark in the {loc.name} to aim an attack without a light source."
    if not npc.attackable:
        return False, f"{npc.name} is incorporeal and cannot be harmed by physical weapons."

    weapon_id = canonical_id(s, p.instrument_id)
    if weapon_id is None:
        carried = [i for i in s.inventory_ids() if s.items[i].is_weapon]
        if not carried:
            return False, "The player carries no weapon; attacking bare-handed has no effect."
        weapon_id = carried[0]
    if weapon_id not in s.items:
        return False, f"'{p.instrument_id}' is not a known item and cannot be used as a weapon."
    weapon = s.items[weapon_id]
    if weapon.location != INVENTORY:
        return False, f"The player does not have the {weapon.name} (it is {_where_text(s, weapon)})."
    if not weapon.is_weapon:
        return False, f"The {weapon.name} is not a weapon."

    npc.status = "defeated"
    npc.trust = 0
    for item in s.items.values():           # defeated NPCs drop what they hold
        if item.location == f"{NPC_PREFIX}{npc.id}":
            item.location = loc.id
    return True, f"The player struck down {npc.name} with the {weapon.name}; {npc.name} is defeated."


def _do_use(s: WorldState, p: ActionProposal) -> tuple[bool, str]:
    ids = [canonical_id(s, p.instrument_id), canonical_id(s, p.target_id)]
    item_id = next((i for i in ids if i in s.items), None)
    if item_id is None:
        return False, f"'{p.instrument_id or p.target_id}' is not a known item, so it cannot be used."
    other = next((i for i in ids if i != item_id), None)
    item = s.items[item_id]
    if item.location != INVENTORY:
        return False, f"The player is not carrying the {item.name} (it is {_where_text(s, item)})."

    is_a_key = any(
        ex.key_id == item.id for l in s.locations.values() for ex in l.exits.values()
    )
    if is_a_key and (other is None or other not in s.items):
        return _do_unlock(
            s, ActionProposal(action_type="unlock", target_id=other, instrument_id=item.id)
        )

    if item.heal_amount > 0:
        if s.player.hp >= s.player.max_hp:
            return False, f"The player is already at full health; the {item.name} would be wasted."
        before = s.player.hp
        s.player.hp = min(s.player.max_hp, s.player.hp + item.heal_amount)
        item.location = CONSUMED
        return True, (
            f"The player drank the {item.name}; health rose from {before} to {s.player.hp}."
        )
    if item.provides_light:
        return True, f"The player raised the {item.name}; its flame pushes back the darkness."
    return False, f"Using the {item.name} has no effect here."


def _do_inspect(s: WorldState, p: ActionProposal) -> tuple[bool, str]:
    loc = s.current_location()
    t = canonical_id(s, p.target_id)
    if t is None or t == loc.id:
        if not s.room_is_visible():
            return True, f"The player peered around the {loc.name}. " + describe_room(s)
        return True, "The player looked around. " + describe_room(s)
    if t in s.items:
        item = s.items[t]
        if item.location == INVENTORY:
            return True, f"The player examined the {item.name}: {item.description}"
        if item.location == loc.id:
            if not s.room_is_visible():
                return False, f"It is too dark in the {loc.name} to examine anything without a light source."
            return True, f"The player examined the {item.name}: {item.description}"
        return False, f"The {item.name} is not here; it is {_where_text(s, item)}."
    if t in s.npcs:
        npc = s.npcs[t]
        if npc.location != loc.id:
            return False, f"{npc.name} is not in the {loc.name}."
        if not s.room_is_visible():
            return False, f"It is too dark in the {loc.name} to make out any figures."
        return True, f"The player studied {npc.name} ({npc.status}): {npc.description}"
    if t in s.locations:
        return False, f"The {s.locations[t].name} is not the player's current room, so it cannot be inspected from here."
    return False, f"'{p.target_id}' is not something that exists in this world."


def _do_unknown(s: WorldState, p: ActionProposal) -> tuple[bool, str]:
    return False, "That input does not correspond to any action the world supports."


_HANDLERS = {
    "move": _do_move,
    "take": _do_take,
    "unlock": _do_unlock,
    "talk": _do_talk,
    "attack": _do_attack,
    "use": _do_use,
    "inspect": _do_inspect,
    "unknown": _do_unknown,
}


def validate_and_apply(
    state: WorldState, proposal: ActionProposal
) -> tuple[bool, str, WorldState]:
    """
    Pure, deterministic rule engine. Never calls an LLM.

    Checks spatial co-location, inventory ownership, door lock state, NPC liveness,
    darkness and guard preconditions on a deep copy of `state`. Returns
    (is_valid, factual_reason, new_state). On rejection `new_state` is an untouched
    copy of the input state; on success it contains the committed postconditions.
    """
    working = state.model_copy(deep=True)
    handler = _HANDLERS.get(proposal.action_type, _do_unknown)
    ok, reason = handler(working, proposal)
    if not ok:
        return False, reason, state.model_copy(deep=True)

    working.turn += 1
    if not working.goal_achieved and working.items["ancient_tome"].location == INVENTORY:
        working.goal_achieved = True
        reason += " The player now holds the Ancient Tome: the quest goal is achieved."
    return True, reason, working


# --------------------------------------------------------------------------- #
# STEP 3 (neural): constrained narration grounded in post-validation state
# --------------------------------------------------------------------------- #

NARRATOR_SYSTEM_PROMPT = """You are the narrator of a gothic dungeon-mystery text adventure. \
A deterministic rule engine has ALREADY decided what happened. Your only job is to describe \
the outcome in 2 to 3 atmospheric sentences, in second person, present tense.

HARD CONSTRAINTS:
- Mention ONLY rooms, exits, items, and characters that appear in the FACTS block.
- Never invent objects, doors, passages, characters, or abilities.
- If the outcome is BLOCKED, narrate the attempt failing in-world, consistent with the \
RULE REASON. Never imply it succeeded or that something else happened instead.
- If the outcome is COMMITTED, narrate exactly that outcome and nothing more.
- Do not mention rules, validators, engines, JSON, or the word 'blocked'. Stay in the fiction.
- Do not offer menus of choices and do not address the player's out-of-world intent."""


def narrate_turn(
    client: OpenAI,
    user_input: str,
    is_valid: bool,
    rule_reason: str,
    state: WorldState,
) -> str:
    """2-3 sentence narration strictly grounded in the post-validation WorldState."""
    outcome = "COMMITTED" if is_valid else "BLOCKED"
    messages = [
        {"role": "system", "content": NARRATOR_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"FACTS (ground truth after this turn):\n{grounding_facts(state)}\n\n"
                f'PLAYER ATTEMPTED: "{user_input}"\n'
                f"OUTCOME: {outcome}\n"
                f"RULE REASON: {rule_reason}\n\n"
                "Write the 2-3 sentence narration now."
            ),
        },
    ]
    return _chat(client, messages, temperature=0.6, max_tokens=220)


def fallback_narration(is_valid: bool, rule_reason: str) -> str:
    """Deterministic narration used when the LLM is unavailable (e.g. rate limited)."""
    prefix = "" if is_valid else "Nothing happens. "
    return prefix + rule_reason


# --------------------------------------------------------------------------- #
# Baseline: stateless pure-LLM narrator (for benchmark.py)
# --------------------------------------------------------------------------- #

def _baseline_primer() -> str:
    """Natural-language description of the initial world, generated from the same source of truth."""
    w = create_initial_world()
    lines = ["WORLD DESCRIPTION (initial state):"]
    for loc in w.locations.values():
        exits = []
        for direction, ex in loc.exits.items():
            text = f"{direction} to the {w.locations[ex.to].name}"
            if ex.locked:
                text += f" (locked; opens only with the {w.items[ex.key_id].name})"
            exits.append(text)
        dark = " It is pitch dark unless the player carries a light source." if loc.dark else ""
        lines.append(f"- {loc.name}: {loc.description} Exits: {', '.join(exits)}.{dark}")
    for item in w.items.values():
        if item.location.startswith(NPC_PREFIX):
            where = f"held by the {w.npcs[item.location[len(NPC_PREFIX):]].name}"
        else:
            where = f"in the {w.locations[item.location].name}"
        extra = "" if item.takeable else " (cannot be picked up)"
        if item.guarded_by:
            extra += f" (guarded by the {w.npcs[item.guarded_by].name} while it lives)"
        lines.append(f"- {item.name} is {where}{extra}.")
    for npc in w.npcs.values():
        lines.append(f"- {npc.name} is in the {w.locations[npc.location].name} ({npc.status}). {npc.description}")
    lines.append(
        f"The player starts in the {w.locations[w.player.location].name} with an empty inventory. "
        f"Goal: {w.goal}"
    )
    return "\n".join(lines)


BASELINE_SYSTEM_PROMPT = (
    "You are the game master of a text-adventure game. Narrate the result of each player "
    "action in 2-3 sentences, second person, present tense. Keep track of the world yourself "
    "from the description and the conversation so far, and stay consistent with it.\n\n"
    + _baseline_primer()
)


def run_baseline_llm(client: OpenAI, history: list[dict], user_input: str) -> str:
    """
    Stateless pure-LLM narrator with NO symbolic state or validator.

    `history` is a list of {"role": "user"|"assistant", "content": str} messages maintained by
    the caller; this function never mutates it. The model must remember the world on its own.
    """
    messages = [{"role": "system", "content": BASELINE_SYSTEM_PROMPT}]
    messages.extend(history[-24:])
    messages.append({"role": "user", "content": user_input})
    return _chat(client, messages, temperature=0.6, max_tokens=220)


# --------------------------------------------------------------------------- #
# Offline smoke test (no API key required): python engine.py
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    world = create_initial_world()
    script = [
        ("take", "iron_key", None),            # adversarial: key is in another room
        ("unlock", "north", None),             # adversarial: no key
        ("move", "locked_library", None),      # adversarial: teleport / locked
        ("move", "east", None),
        ("take", "iron_key", None),
        ("talk", "ghost_alchemist", None),
        ("talk", "ghost_alchemist", None),     # trust 2 -> gift
        ("move", "west", None),
        ("unlock", "north", "iron_key"),
        ("move", "north", None),
        ("take", "ancient_tome", None),
        ("move", "south", None),
        ("take", "rusty_sword", None),
        ("take", "rusty_lantern", None),
        ("move", "down", None),
        ("attack", "crypt_guard", "rusty_sword"),
        ("talk", "crypt_guard", None),         # adversarial: defeated NPC
        ("take", "silver_amulet", None),
    ]
    for action, target, instrument in script:
        proposal = ActionProposal(action_type=action, target_id=target, instrument_id=instrument)  # type: ignore[arg-type]
        ok, reason, world = validate_and_apply(world, proposal)
        print(f"[{'COMMITTED' if ok else 'BLOCKED  '}] {action:<7} {target or '-':<16} {reason}")
    print("\nGoal achieved:", world.goal_achieved, "| Turns committed:", world.turn)
