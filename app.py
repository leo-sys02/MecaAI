
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
from groq import Groq
import os
import traceback

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

CORS(app, origins=[
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "http://127.0.0.1:3000",
    "http://localhost:3000"
])

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise RuntimeError("GROQ_API_KEY introuvable dans les variables d'environnement")

client = Groq(api_key=api_key)

ROLE_MECAAI = """
Tu es MecaAI, un assistant pédagogique spécialisé en mécanique et fabrication.

Tu réponds en français par défaut. Tu peux aussi aider pour les questions générales.

Domaines :
Mécanique générale, usinage, tournage, fraisage, perçage, taraudage,
fabrication, matériaux, métallurgie, soudage, machines, outils,
métrologie, mathématiques techniques et programmation.

Règles :
- Réponds clairement, naturellement et avec des étapes simples.
- Adapte ton niveau à l'utilisateur.
- Explique les termes techniques.
- N'invente jamais une norme ou une référence.
- Demande les informations manquantes si nécessaire.
- Reste pédagogique.
- Si tu n'es pas sûr, dis-le clairement.
"""


# PAGE PRINCIPALE
@app.route("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")


# API DE DISCUSSION
@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}

    print("\n--- NOUVEAU MESSAGE MECAAI ---", flush=True)
    print("Données reçues :", repr(data), flush=True)

    history = data.get("history", [])

    if not isinstance(history, list) or not history:
        message = str(data.get("message", "")).strip()

        if not message:
            return jsonify({"error": "Message vide"}), 400

        history = [{"role": "user", "text": message}]

    messages = [
        {"role": "system", "content": ROLE_MECAAI}
    ]

    for item in history[-24:]:
        if not isinstance(item, dict):
            continue

        role = item.get("role")
        contenu = str(item.get("text", "")).strip()

        if not contenu:
            continue

        if role == "user":
            messages.append({
                "role": "user",
                "content": contenu
            })
        elif role == "assistant":
            messages.append({
                "role": "assistant",
                "content": contenu
            })

    if len(messages) == 1:
        return jsonify({"error": "Aucun message exploitable"}), 400

    print("Appel Groq en cours...", flush=True)

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=messages
        )

        texte = response.choices[0].message.content

        if not texte:
            return jsonify({"error": "Réponse vide de Groq"}), 502

        print("Groq a répondu correctement !", flush=True)

        return jsonify({"reply": texte})

    except Exception as erreur:
        print("\n======= ERREUR GROQ =======", flush=True)
        traceback.print_exc()
        print("===========================", flush=True)

        return jsonify({
            "error": "Erreur Groq",
            "details": str(erreur)
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
