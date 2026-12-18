import config


class ChatEngine:
    """Modes:
       agent   -> smart assistant: any question + live tools (gold, stocks, news, weather, images) [needs Groq key]
       chat    -> normal local chatbot (no resume)
       context -> whole resume in the local LLM context window
       rag     -> only relevant resume chunks sent to the local LLM
    """

    def __init__(self):
        with open(config.RESUME_PATH, encoding="utf-8") as f:
            self.resume = f.read()
        self.name = config.OWNER_NAME
        self._llm = None
        self._retriever = None
        self._agent = None

    # lazy loading so the app starts fast
    @property
    def llm(self):
        if self._llm is None:
            from chatbot.llm import LLM
            self._llm = LLM()
        return self._llm

    @property
    def retriever(self):
        if self._retriever is None:
            from chatbot.rag import Retriever
            self._retriever = Retriever(self.resume)
        return self._retriever

    @property
    def agent(self):
        if self._agent is None:
            from chatbot.agent import Agent
            self._agent = Agent(self.resume)
        return self._agent

    def _history(self, history):
        return [{"role": h["role"], "content": h["content"]}
                for h in history[-config.HISTORY_TURNS * 2:] if h.get("role") in ("user", "assistant")]

    def reply(self, message, mode="agent", history=None):
        """returns (answer, sources, images)"""
        history = history or []

        if mode == "agent":
            answer, images, _ = self.agent.reply(message, history)
            return answer, [], images

        if mode == "chat":
            system = "You are a friendly, helpful AI assistant. Answer clearly and concisely."
            msgs = [{"role": "system", "content": system}] + self._history(history) \
                   + [{"role": "user", "content": message}]
            return self.llm.generate(msgs, creative=True), [], []

        sources = []
        rules = (f"You answer questions about {self.name}'s resume. Use ONLY the resume information given. "
                 "If the answer is not there, say \"I don't have that information in the resume.\" Be concise.")
        if mode == "context":
            resume = self.llm.truncate(self.resume, config.MAX_CONTEXT_TOKENS)
            system, user = f"{rules}\n\nFULL RESUME:\n{resume}", message
        else:
            sources = self.retriever.search(message)
            ctx = "\n---\n".join(s["text"] for s in sources)
            system, user = rules, f"Resume excerpts:\n{ctx}\n\nQuestion: {message}"
        msgs = [{"role": "system", "content": system}] + self._history(history) \
               + [{"role": "user", "content": user}]
        return self.llm.generate(msgs), sources, []
