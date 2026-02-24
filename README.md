---
title: santiago-diaz-ai
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "5.49.1"
app_file: app.py
pinned: false
---

# Career Chatbot (POC)

A proof-of-concept AI agent that acts as a personal career assistant on a website. Visitors can chat about your background, experience, and skills—the agent answers from a summary and LinkedIn profile and stays in character without inventing facts.

## How It Works

- **RAG-style chat**: Uses `me/summary.txt` and `me/linkedin.txt` as context to answer questions about your background.
- **Function calling**: Two tools:
  - `record_user_details` – saves email, name, and notes when someone wants to stay in touch
  - `record_unknown_question` – logs questions it cannot answer from the provided context
- **LLM-as-judge**: Every reply is evaluated by a second model to ensure it stays in character, doesn’t invent facts, and doesn’t mention client names.
- **Retry loop**: If a reply fails evaluation, the agent gets feedback and generates a new reply.
- **Pushover** (optional): Push notifications when contact info or unknown questions are recorded.

## What We Learned

- RAG from text files for grounded answers
- OpenAI function calling and multi-turn tool-use loops
- Evaluation pattern: separate LLM call to judge output quality
- Gradio deployment to Hugging Face Spaces

## Local Setup

1. **Install**: `pip install -r requirements.txt` or `uv sync` / `uv pip install -r requirements.txt`
2. **Create `.env`**: Copy `.env.example` to `.env` and add your `OPENAI_API_KEY`
3. **Content**: Create `me/` and add `me/linkedin.txt` and `me/summary.txt` with your profile content (not in repo for privacy)
4. **Run**: `python app.py`

## HF Spaces

1. Set `OPENAI_API_KEY` (and optionally `PUSHOVER_USER`, `PUSHOVER_TOKEN`) in Space Settings → Variables and Secrets.
2. Add `me/linkedin.txt` and `me/summary.txt` by injecting them via a Space build step (they are not in the repo for privacy).
