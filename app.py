"""Streamlit Chat & Agent App built in plain Python (no LLM frameworks)."""

from __future__ import annotations

import json
import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from tools import TOOLS, execute_tool

load_dotenv()

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. You have access to tools for arithmetic "
    "calculations, looking up products in the store catalog, and checking the "
    "current date and time. Use tools when needed and answer clearly."
)
MAX_TOOL_ITERATIONS = 8


def get_client() -> tuple[OpenAI | None, str, str | None]:
    """Build an OpenAI-compatible client from environment variables."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
    model = os.getenv("OPENAI_MODEL", "").strip() or (
        "llama3.2" if base_url else "gpt-4o-mini"
    )

    if not api_key and not base_url:
        return None, model, (
            "Missing API credentials. Copy `.env.example` to `.env` and set "
            "`OPENAI_API_KEY` (or `OPENAI_BASE_URL` for a local server like Ollama)."
        )

    client = OpenAI(
        api_key=api_key or "ollama",
        base_url=base_url,
    )
    return client, model, None


def init_session_state() -> None:
    """Initialize conversation state and sidebar defaults."""
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = DEFAULT_SYSTEM_PROMPT
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "system", "content": st.session_state.system_prompt}
        ]


def reset_conversation() -> None:
    """Clear chat history while preserving the current system prompt."""
    st.session_state.messages = [
        {"role": "system", "content": st.session_state.system_prompt}
    ]


def sync_system_prompt(new_prompt: str) -> None:
    """Keep messages[0] synchronized with the sidebar system prompt."""
    st.session_state.system_prompt = new_prompt
    if st.session_state.messages and st.session_state.messages[0]["role"] == "system":
        st.session_state.messages[0]["content"] = new_prompt
    else:
        st.session_state.messages.insert(0, {"role": "system", "content": new_prompt})


def render_history() -> None:
    """Render user and assistant messages, grouping intermediate tool calls."""
    messages = st.session_state.messages
    pending_tools: list[tuple[dict[str, Any], str]] = []
    tool_results_by_id = {
        m["tool_call_id"]: m["content"]
        for m in messages
        if m["role"] == "tool" and "tool_call_id" in m
    }

    for msg in messages:
        role = msg["role"]
        if role == "system" or role == "tool":
            continue

        if role == "user":
            pending_tools.clear()
            with st.chat_message("user"):
                st.markdown(msg["content"])
            continue

        if role == "assistant":
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    result = tool_results_by_id.get(tc["id"], "")
                    pending_tools.append((tc, result))
                if not msg.get("content"):
                    continue

            with st.chat_message("assistant"):
                if pending_tools:
                    with st.expander(f"Tool calls ({len(pending_tools)})", expanded=False):
                        for tc, result in pending_tools:
                            st.markdown(f"**`{tc['function']['name']}`**")
                            st.code(tc["function"]["arguments"], language="json")
                            st.caption("Result:")
                            st.code(result, language="json")
                    pending_tools.clear()
                st.markdown(msg.get("content") or "")


def run_agent_turn(
    client: OpenAI,
    model: str,
    temperature: float,
    max_tokens: int,
) -> None:
    """Send the full message list and execute tool calls in a plain Python loop."""
    tool_trace: list[tuple[str, str, str]] = []

    for _ in range(MAX_TOOL_ITERATIONS):
        response = client.chat.completions.create(
            model=model,
            messages=st.session_state.messages,
            tools=TOOLS,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice_msg = response.choices[0].message

        assistant_record: dict[str, Any] = {
            "role": "assistant",
            "content": choice_msg.content or "",
        }
        if choice_msg.tool_calls:
            assistant_record["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in choice_msg.tool_calls
            ]

        st.session_state.messages.append(assistant_record)

        if not choice_msg.tool_calls:
            with st.chat_message("assistant"):
                if tool_trace:
                    with st.expander(f"Tool calls ({len(tool_trace)})", expanded=False):
                        for name, raw_args, result in tool_trace:
                            st.markdown(f"**`{name}`**")
                            st.code(raw_args, language="json")
                            st.caption("Result:")
                            st.code(result, language="json")
                st.markdown(assistant_record["content"])
            return

        for tc in choice_msg.tool_calls:
            raw_args = tc.function.arguments or "{}"
            try:
                parsed_args = json.loads(raw_args)
                if not isinstance(parsed_args, dict):
                    raise ValueError("Tool arguments must be a JSON object.")
                result = execute_tool(tc.function.name, parsed_args)
            except (json.JSONDecodeError, ValueError) as exc:
                result = json.dumps({"error": f"Invalid tool arguments: {exc}"})

            tool_trace.append((tc.function.name, raw_args, result))
            st.session_state.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )

    fallback = (
        "Reached the maximum number of tool iterations without a final response."
    )
    st.session_state.messages.append({"role": "assistant", "content": fallback})
    with st.chat_message("assistant"):
        st.warning(fallback)


def main() -> None:
    st.set_page_config(page_title="Chat & Agent App", page_icon="🤖", layout="centered")
    init_session_state()

    client, model, config_error = get_client()

    with st.sidebar:
        st.header("Agent Settings")
        st.caption(f"Model: `{model}`")

        system_prompt_input = st.text_area(
            "System prompt",
            value=st.session_state.system_prompt,
            height=140,
        )
        if system_prompt_input != st.session_state.system_prompt:
            sync_system_prompt(system_prompt_input)

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=0.7,
            step=0.1,
        )
        max_tokens = st.number_input(
            "Maximum tokens",
            min_value=64,
            max_value=8192,
            value=1024,
            step=64,
        )

        if st.button("New conversation", use_container_width=True):
            reset_conversation()
            st.rerun()

        with st.expander("Available tools (3)"):
            for tool in TOOLS:
                fn = tool["function"]
                st.markdown(f"- **`{fn['name']}`**: {fn['description']}")

    st.title("Chat & Agent App")
    st.caption("Plain Python + Streamlit · Full message history · 3 custom tools")

    if config_error:
        st.warning(config_error)

    render_history()

    if user_input := st.chat_input("Ask me anything (e.g., product prices, math, or the current time)..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        if client is None:
            st.error("Cannot send request: API credentials are not configured.")
            return

        with st.spinner("Thinking..."):
            try:
                run_agent_turn(
                    client=client,
                    model=model,
                    temperature=float(temperature),
                    max_tokens=int(max_tokens),
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Model request failed: {exc}")


if __name__ == "__main__":
    main()

