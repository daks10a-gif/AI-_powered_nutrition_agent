# NutriPulse Studio (Gemini Edition)

A multi-agent nutrition, calorie, and Indian meal-cost advisor built with **Chainlit**, **OpenAI Agents SDK** (routed to **Google Gemini** via its OpenAI-compatible API), **ChromaDB RAG**, **Exa Live Search MCP**, and **SQLiteSession** memory.

## Folder Structure
```text
nutripulse-gemini-studio-v2/
├── .env.template                         # Copy to .env locally and add your keys
├── .gitignore                            # Keeps .env and local caches out of Git
├── .python-version                       # Pins Python 3.13.5 for Render
├── requirements.txt                      # Cross-platform dependencies (Windows + Render Linux)
├── README.md
├── chroma/                               # Pre-built ChromaDB vector store (nutrition_db)
└── multi_agent_chatbot/
    ├── __init__.py
    ├── nutrition_agent.py                # 4-agent Gemini backend + ChromaDB RAG + Exa MCP + Guardrail
    ├── agentic_chatbot.py                # Revamped Chainlit UI (profiles, settings, starters, actions)
    ├── chainlit.md                       # Readme / architecture guide tab
    ├── run_chatbot.sh                    # Helper launch script
    ├── .chainlit/
    │   ├── config.toml                   # Theme, custom CSS/JS, SVG logo, full CoT steps
    │   └── translations/                 # Chainlit UI localization files
    └── public/
        ├── stylesheet.css                # Complete editorial emerald-teal CSS overhaul
        ├── custom.js                     # Architecture pipeline strip & hero banner
        └── logo.svg                      # Custom vector brand emblem
```

## Local Setup (Windows / VS Code)
1. Copy `.env.template` to `.env` in this folder and fill in `GEMINI_API_KEY`, `EXA_API_KEY`, and `CHAINLIT_AUTH_SECRET`.
2. Install dependencies:
   ```powershell
   py -3.11 -m pip install -r requirements.txt
   ```
3. Run the app:
   ```powershell
   cd multi_agent_chatbot
   py -3.11 -m chainlit run agentic_chatbot.py --port 10000 --host 0.0.0.0
   ```
4. Open `http://localhost:10000` in your browser and sign in with `admin` / `admin`.

## Render Deployment (New GitHub Repo)
* **Root Directory**: *(leave blank)*
* **Build Command**: `pip install -r requirements.txt`
* **Start Command**: `cd multi_agent_chatbot && chainlit run agentic_chatbot.py --port 10000 --host 0.0.0.0`
* **Environment Variables**:
  * `PYTHON_VERSION` = `3.13.5`
  * `GEMINI_API_KEY` = `<your Google AI Studio key>`
  * `GEMINI_MODEL` = `gemini-3.5-flash-lite`
  * `EXA_API_KEY` = `<your Exa API key>`
  * `CHAINLIT_AUTH_SECRET` = `<your Chainlit secret>`
  * `CHAINLIT_USERNAME` = `admin`
  * `CHAINLIT_PASSWORD` = `admin`
