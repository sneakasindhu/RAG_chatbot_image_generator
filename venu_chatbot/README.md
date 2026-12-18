# Venu AI Chatbot (RAG + Full Context + Normal Chat)

## Folder structure
venu_chatbot/
- app.py              Flask server (run this)
- config.py           name, model paths, settings
- requirements.txt
- data/resume.txt     PUT YOUR RESUME TEXT HERE
- chatbot/llm.py      model loading + generation
- chatbot/rag.py      hybrid search (BM25 + embeddings)
- chatbot/engine.py   the 3 modes
- templates/index.html  chat UI
- sneaka_model/       (optional) your fine-tuned model folder from Colab

## Run in VS Code
1. Open the venu_chatbot folder in VS Code.
2. Terminal -> New Terminal:
   python -m venv venv
   venv\Scripts\activate          (Windows)   |   source venv/bin/activate (Mac/Linux)
   pip install -r requirements.txt
3. Edit data/resume.txt with your real resume (blank line between sections).
4. python app.py
5. Open http://127.0.0.1:5000

First run downloads Qwen2.5-0.5B-Instruct and the embedding model (internet needed once).
To use your own "sneaka" model, copy its folder into venu_chatbot/sneaka_model.

## Modes
- RAG: finds relevant resume chunks, sends only those to the AI (fast, scales to long resumes)
- Full context: whole resume is in the AI's context window (simple, good for short resumes)
- Normal chatbot: general chat, no resume

## Smart assistant mode (gold rate, stocks, news, weather, images)
1. Get a FREE key: https://console.groq.com/keys
2. Copy `.env.example` to `.env` and paste the key: GROQ_API_KEY=xxxx
3. Restart `python app.py` and choose "Smart assistant" (default).
Tools: web search, news, stock/index/crypto prices, gold & silver, currency, weather, image search (shown inside chat).
