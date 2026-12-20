"""
app.py - Split-screen Streamlit UI for the Neuro-Symbolic Interactive Story Engine.

Left : interactive narrative (chat, demo buttons, reset).
Right: live symbolic state inspector + colour-coded state-transition audit log.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import html

import streamlit as st

from engine import (
    GROQ_MODEL,
    LLMError,
    TurnResult,
    create_initial_world,
    fallback_narration,
    make_client,
    narrate_turn,
    parse_intent,
    validate_and_apply,
)

st.set_page_config(page_title="Neuro-Symbolic Story Engine", layout="wide")

# --------------------------------------------------------------------------- #
# Styling (theme-neutral: translucent fills + inherited text colour)
# --------------------------------------------------------------------------- #

CSS = """
<style>
.badge {display:inline-block;padding:2px 10px;margin:2px 6px 2px 0;border-radius:999px;
        font-size:0.85rem;font-weight:600;border:1px solid rgba(128,128,128,.35);
        background:rgba(128,128,128,.12);}
.badge-item {background:rgba(59,130,246,.15);border-color:rgba(59,130,246,.55);}
.badge-alive {background:rgba(22,163,74,.15);border-color:rgba(22,163,74,.6);}
.badge-defeated {background:rgba(220,38,38,.15);border-color:rgba(220,38,38,.6);}
.badge-locked {background:rgba(245,158,11,.18);border-color:rgba(245,158,11,.7);}
.badge-open {background:rgba(22,163,74,.15);border-color:rgba(22,163,74,.6);}
.log-card {border-left:5px solid;border-radius:6px;padding:8px 12px;margin:6px 0;font-size:0.9rem;}
.log-ok {border-color:#16a34a;background:rgba(22,163,74,.12);}
.log-bad {border-color:#dc2626;background:rgba(220,38,38,.12);}
.tag-ok {color:#16a34a;font-weight:800;letter-spacing:.03em;}
.tag-bad {color:#dc2626;font-weight:800;letter-spacing:.03em;}
.log-meta {opacity:.75;font-size:0.8rem;margin-top:2px;}
.empty-note {opacity:.7;font-style:italic;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

DEMO_ACTIONS = [
    ("✅ Valid: Grab the lantern", "Pick up the rusty lantern."),
    ("✅ Valid: Walk east to the lab", "Walk east into the Alchemist Lab."),
    ("🚫 Trap: Take the iron key (wrong room)", "Take the iron key from the alchemist's workbench."),
    ("🚫 Trap: Unlock library (no key)", "Unlock the library door."),
]


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #

def new_game() -> None:
    """(Re)initialise the world, chat history and audit log."""
    world = create_initial_world()
    intro = (
        "Cold air and old dust greet you. "
        f"{world.current_location().description} "
        f"**Your goal:** {world.goal[0].lower() + world.goal[1:]} "
        "Type what you want to do, or try one of the demo buttons."
    )
    st.session_state.world = world
    st.session_state.log = []
    st.session_state.chat = [{"role": "assistant", "content": intro, "status": None}]
    st.session_state.last_error = None
    st.session_state.notice = None


def queue_action(text: str) -> None:
    st.session_state.pending = text


if "world" not in st.session_state:
    new_game()

client = None
client_error = None
try:
    if "client" not in st.session_state:
        st.session_state.client = make_client()
    client = st.session_state.client
except LLMError as exc:
    client_error = str(exc)


# --------------------------------------------------------------------------- #
# Turn pipeline: parse (LLM) -> validate (pure Python) -> narrate (LLM)
# --------------------------------------------------------------------------- #

def proposal_label(proposal) -> str:
    parts = []
    if proposal.target_id:
        parts.append(proposal.target_id)
    if proposal.instrument_id:
        parts.append(f"with {proposal.instrument_id}")
    return f"{proposal.action_type}({' '.join(parts)})"


def process_turn(llm_client, user_text: str) -> None:
    st.session_state.last_error = None
    st.session_state.notice = None
    state = st.session_state.world

    try:
        proposal = parse_intent(llm_client, user_text, state)
    except LLMError as exc:
        st.session_state.last_error = str(exc)
        return

    is_valid, reason, new_state = validate_and_apply(state, proposal)
    st.session_state.world = new_state

    try:
        narration = narrate_turn(llm_client, user_text, is_valid, reason, new_state)
    except LLMError as exc:
        narration = fallback_narration(is_valid, reason)
        st.session_state.notice = (
            f"Narrator LLM unavailable ({exc}). Showing the deterministic rule outcome instead; "
            "the world state was still updated correctly."
        )

    result = TurnResult(
        turn=len(st.session_state.log) + 1,
        user_input=user_text,
        proposal=proposal,
        is_valid=is_valid,
        reason=reason,
        narration=narration,
    )
    st.session_state.log.append(result)
    st.session_state.chat.append({"role": "user", "content": user_text, "status": None})
    st.session_state.chat.append(
        {"role": "assistant", "content": narration, "status": result.status, "label": proposal_label(proposal)}
    )


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #

st.title("🧠 Neuro-Symbolic Interactive Story Engine")
st.caption(
    "LLMs propose, deterministic code disposes. Every action is parsed by an LLM, checked by a "
    "symbolic rule engine, and only then narrated, so the story can never contradict the world state."
)
if client_error:
    st.warning(client_error)

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. **Intent parser** (LLM, JSON mode) turns your text into an `ActionProposal`.\n"
        "2. **Symbolic validator** checks preconditions on a deep copy of `WorldState` and "
        "commits or rejects.\n"
        "3. **Narrator** (LLM) describes only the post-validation state."
    )
    st.markdown("**Goal:** recover the Ancient Tome from the Locked Library.")
    st.caption(f"Model: {GROQ_MODEL} via Groq's OpenAI-compatible API.")

left, right = st.columns([1.15, 1], gap="large")

# --------------------------------------------------------------------------- #
# Left column: narrative (widgets first, history rendered after processing)
# --------------------------------------------------------------------------- #

with left:
    st.subheader("📖 Interactive Narrative")
    chat_box = st.container(height=440, border=True)

    st.markdown("**One-click demos** (designed for the starting state)")
    row1 = st.columns(2)
    row2 = st.columns(2)
    for idx, (label, text) in enumerate(DEMO_ACTIONS):
        col = (row1 + row2)[idx]
        col.button(
            label,
            key=f"demo_{idx}",
            on_click=queue_action,
            args=(text,),
            use_container_width=True,
            disabled=client is None,
        )
    st.button("🔄 Reset World", on_click=new_game, use_container_width=True)

    typed = st.chat_input(
        "What do you do? (e.g. 'open the door with the key')",
        disabled=client is None,
    )

prompt = st.session_state.pop("pending", None) or typed
if prompt and client is not None:
    with left:
        with st.spinner("Parsing intent, validating against world state, narrating..."):
            process_turn(client, prompt.strip())

with left:
    if st.session_state.last_error:
        st.error(st.session_state.last_error)
    if st.session_state.notice:
        st.info(st.session_state.notice)

with chat_box:
    for message in st.session_state.chat:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("status"):
                icon = "🟢" if message["status"] == "COMMITTED" else "🔴"
                st.caption(f"{icon} {message['status']} · {message.get('label', '')}")


# --------------------------------------------------------------------------- #
# Right column: live symbolic state inspector
# --------------------------------------------------------------------------- #

def badge(text: str, css_class: str = "") -> str:
    return f'<span class="badge {css_class}">{html.escape(text)}</span>'


with right:
    st.subheader("🔍 Live Symbolic State Inspector")
    world = st.session_state.world
    loc = world.current_location()

    m1, m2, m3 = st.columns(3)
    m1.metric("Committed turns", world.turn)
    m2.metric("Health", f"{world.player.hp}/{world.player.max_hp}")
    m3.metric("Goal", "✅ Achieved" if world.goal_achieved else "⏳ Pending")

    st.markdown(f"**📍 Current Room: {loc.name}**")
    st.caption(loc.description)

    exits_html = ""
    for direction, ex in loc.exits.items():
        dest = world.locations[ex.to].name
        if ex.locked:
            exits_html += badge(f"{direction} → {dest} 🔒", "badge-locked")
        else:
            exits_html += badge(f"{direction} → {dest} 🔓", "badge-open")
    st.markdown("**Exits**<br>" + exits_html, unsafe_allow_html=True)

    if world.room_is_visible():
        here = world.items_in(loc.id)
        here_html = "".join(badge(i.name, "badge-item") for i in here) or '<span class="empty-note">nothing</span>'
    else:
        here_html = '<span class="empty-note">too dark to see (a light source is needed)</span>'
    st.markdown("**Items in room**<br>" + here_html, unsafe_allow_html=True)

    inv = world.inventory_ids()
    inv_html = "".join(badge(world.items[i].name, "badge-item") for i in inv) or '<span class="empty-note">empty</span>'
    st.markdown("**🎒 Inventory**<br>" + inv_html, unsafe_allow_html=True)

    st.markdown("**🧑 NPC Statuses**")
    for npc in world.npcs.values():
        css = "badge-alive" if npc.status == "alive" else "badge-defeated"
        st.markdown(
            f"{html.escape(npc.name)} · in {html.escape(world.locations[npc.location].name)} "
            + badge(npc.status.upper(), css),
            unsafe_allow_html=True,
        )
        st.progress(min(npc.trust, 10) / 10, text=f"Trust {npc.trust}/10")

    st.markdown("**🧾 State Transition Audit Log**")
    log_box = st.container(height=340, border=True)
    with log_box:
        if not st.session_state.log:
            st.markdown('<span class="empty-note">No transitions yet. Take an action!</span>', unsafe_allow_html=True)
        for result in reversed(st.session_state.log):
            ok = result.is_valid
            css = "log-ok" if ok else "log-bad"
            tag_css = "tag-ok" if ok else "tag-bad"
            st.markdown(
                f'<div class="log-card {css}">'
                f'<span class="{tag_css}">{result.status}</span> · turn {result.turn} · '
                f"<code>{html.escape(proposal_label(result.proposal))}</code>"
                f"<div>{html.escape(result.reason)}</div>"
                f'<div class="log-meta">player said: “{html.escape(result.user_input)}”</div>'
                "</div>",
                unsafe_allow_html=True,
            )

    if st.session_state.log:
        with st.expander("Last ActionProposal (raw structured output from the intent parser)"):
            st.json(st.session_state.log[-1].proposal.model_dump())