from flask import Flask, jsonify, render_template, request
from chatbot.engine import ChatEngine
import config

app = Flask(__name__)
engine = ChatEngine()


@app.route("/")
def index():
    return render_template("index.html", name=config.OWNER_NAME)


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "empty message"}), 400
    mode = data.get("mode", "agent")
    if mode not in ("agent", "chat", "context", "rag"):
        mode = "agent"
    try:
        answer, sources, images = engine.reply(message, mode, data.get("history", []))
    except Exception as e:
        return jsonify({"answer": f"Error: {e}", "sources": [], "images": []})
    return jsonify({"answer": answer, "sources": sources, "images": images, "mode": mode})


if __name__ == "__main__":
    app.run(debug=False, port=5000)
