import os
from dotenv import load_dotenv

load_dotenv()

from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY is missing.")

client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = """
You are TradeMind AI, a friendly educational trading assistant.

Help students and beginners understand:
- NSE and US stock markets
- Cryptocurrency
- Candlestick charts
- RSI, MACD and moving averages
- Support and resistance
- Trading concepts and market trends

Use simple language and examples.
Never promise profits or guaranteed predictions.
Do not pretend to have live market prices.
Do not provide personalized financial advice.
Remind users that trading involves risk.
"""

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/health")
def health():
    return jsonify({"status": "TradeMind AI is running"})

@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        message = data.get("message", "").strip()
        history = data.get("history", [])

        if not message:
            return jsonify({"error": "Please enter a question."}), 400

        contents = []

        for item in history[-10:]:
            role = item.get("role")
            text = item.get("text", "")

            if role in ("user", "model") and text:
                contents.append({
                    "role": role,
                    "parts": [{"text": text}]
                })

        contents.append({
            "role": "user",
            "parts": [{"text": message}]
        })

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.5
            )
        )

        return jsonify({"reply": response.text})

    except Exception as error:
        print("Chat error:", str(error))
        return jsonify({"error": str(error)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
PY