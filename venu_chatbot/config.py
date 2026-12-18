import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESUME_PATH = os.path.join(BASE_DIR, "data", "resume.txt")

# Your fine-tuned "sneaka" model folder (optional). If missing, Qwen is downloaded.
LOCAL_MODEL_DIR = os.path.join(BASE_DIR, "sneaka_model")
FALLBACK_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

OWNER_NAME = "Venu"          # change to your name
MAX_CONTEXT_TOKENS = 6000    # max tokens of resume stuffed in "full context" mode
MAX_NEW_TOKENS = 256
RAG_TOP_K = 3
HISTORY_TURNS = 4            # past exchanges remembered

# ---- Smart assistant (agent) mode ----
from dotenv import load_dotenv
load_dotenv(os.path.join(BASE_DIR, ".env"))
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_TOOL_ROUNDS = 5
