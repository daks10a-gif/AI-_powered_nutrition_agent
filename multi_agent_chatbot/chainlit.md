# NutriPulse Studio — Gemini Multi-Agent Architecture

Powered by **Google Gemini** (via the OpenAI Agents SDK Chat Completions adapter), **ChromaDB RAG**, **Exa Live Search MCP**, **SQLite short-term memory**, and an **Input Guardrail**:

1. **Input Guardrail (`food_topic_guardrail`)**: Blocks off-topic and prompt-injection queries before execution.
2. **Breakfast Advisor (Orchestrator)**: Coordinates meal planning, calorie calculation, and cost estimation.
3. **Calorie Calculator (`.as_tool()`)**: Queries the local `nutrition_db` ChromaDB vector store and cross-checks ingredients via Exa Search MCP.
4. **Breakfast Price Checker (`handoff`)**: Estimates live Indian supermarket prices in **INR (₹)**.

### Interactive Controls
* Click the **Settings (sliders) icon** inside the message bar to filter by **Diet**, **City**, **Max Prep Time**, and **₹150 Budget Mode**.
* Switch modes anytime using the **Profile dropdown** in the top header.
