import json
import re
from datetime import datetime
from groq import Groq
import config
from chatbot import tools

SYSTEM = """You are a smart, friendly AI assistant that can answer ANY question.
Today is {today}. The user is in India (Coimbatore, Tamil Nadu) unless told otherwise; use INR for prices.

Rules:
- For anything live or recent (gold/silver rate, stock market, crypto, currency, weather, news, sports, prices, 'latest'), ALWAYS call the tools. Never guess or use memory for live numbers.
- Gold rate: call gold_price, and also web_search "gold rate today <city>" for the local retail rate. Explain the difference briefly.
- Stocks: pick the right symbol yourself (Indian stocks end with .NS). Give price, change and % change.
- If the user wants to SEE a picture/photo/image, call image_search. The pictures are displayed automatically in the chat, so NEVER write image links or URLs. Just say something short like "Here are some images of ...".
- Reply in the same language/style the user writes (Tamil, Tanglish or English). Keep answers clear and concise.
- If a tool fails, say so honestly and offer what you can.
{resume_block}"""

URL_IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)|https?://\S+\.(?:jpg|jpeg|png|gif|webp)\S*", re.I)


class Agent:
    def __init__(self, resume_text=""):
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY missing. Copy .env.example to .env and add your key.")
        self.client = Groq(api_key=config.GROQ_API_KEY)
        self.resume = resume_text

    def reply(self, message, history):
        resume_block = ""
        if self.resume:
            resume_block = (f"\nYou also know {config.OWNER_NAME}'s resume. Use it when asked about "
                            f"{config.OWNER_NAME}:\n{self.resume[:6000]}")
        msgs = [{"role": "system", "content": SYSTEM.format(
            today=datetime.now().strftime("%A, %d %B %Y, %I:%M %p"), resume_block=resume_block)}]
        for h in history[-config.HISTORY_TURNS * 2:]:
            if h.get("role") in ("user", "assistant"):
                msgs.append({"role": h["role"], "content": h["content"]})
        msgs.append({"role": "user", "content": message})

        images, used = [], []
        for _ in range(config.MAX_TOOL_ROUNDS):
            resp = self.client.chat.completions.create(
                model=config.GROQ_MODEL, messages=msgs, tools=tools.TOOL_SPECS,
                tool_choice="auto", temperature=0.3, max_tokens=900)
            m = resp.choices[0].message
            if not m.tool_calls:
                answer = URL_IMG.sub("", m.content or "").strip()
                return answer, images, used
            msgs.append({"role": "assistant", "content": m.content or "", "tool_calls": [
                {"id": t.id, "type": "function",
                 "function": {"name": t.function.name, "arguments": t.function.arguments}}
                for t in m.tool_calls]})
            for t in m.tool_calls:
                name = t.function.name
                try:
                    args = json.loads(t.function.arguments or "{}")
                    result = tools.FUNCTIONS[name](**args)
                except Exception as e:
                    result = {"error": str(e)}
                used.append(name)
                if name == "image_search" and isinstance(result, list):
                    images.extend(result)
                    result = f"{len(result)} images found and will be shown to the user automatically. Do not output links."
                msgs.append({"role": "tool", "tool_call_id": t.id, "name": name,
                             "content": json.dumps(result, ensure_ascii=False, default=str)[:6000]})
        return "Sorry, I couldn't finish that. Please try again.", images, used
