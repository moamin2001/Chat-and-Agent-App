# GenAI Project: Chat and Agent App

A Streamlit chat and tool-calling agent built in plain Python without any LLM frameworks.

## Features

- **Full conversation memory:** Maintains `messages` with `system`, `user`, and `assistant` (plus `tool`) roles in `st.session_state.messages` and sends the complete list on every turn.
- **Sidebar controls:** Edit the **System prompt**, **Temperature**, and **Maximum tokens**, or click **New conversation** to clear history.
- **Three plain-Python tools:**
  1. `calculate`: Safe AST-based arithmetic evaluator (`+`, `-`, `*`, `/`, `//`, `%`, `**`, `abs`, `round`, `sqrt`, `pi`, `e`) — never uses bare `eval()`.
  2. `lookup_product`: Searches [data/products.json](data/products.json) by product ID, name, or category.
  3. `get_current_datetime`: Returns the current date, time, day of the week, and timezone via Python's `datetime` and `zoneinfo`.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create a `.env` file from `.env.example`:
   ```bash
   cp .env.example .env
   ```
   Set `OPENAI_API_KEY` and `OPENAI_MODEL` (or point `OPENAI_BASE_URL` to a local Ollama server at `http://localhost:11434/v1`).
3. Run the app:
   ```bash
   streamlit run app.py
   ```

