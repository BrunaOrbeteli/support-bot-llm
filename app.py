from flask import Flask, request, jsonify
from transformers import AutoModelForCausalLM, AutoTokenizer

app = Flask(__name__)

MODEL_NAME = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)


def rule_based(message: str):
    text = message.lower()
    if "nao liga" in text or "não liga" in text:
        return "Você já verificou cabos, energia e tentou reiniciar o equipamento?"
    if "senha" in text:
        return "Use a opção 'Esqueci minha senha' na tela de login para redefini-la."
    if "lento" in text:
        return "Feche programas não utilizados e verifique o espaço em disco."
    return None


def generate_llm(prompt: str, max_tokens: int = 50) -> str:
    inputs = tokenizer.encode(prompt, return_tensors="pt")
    outputs = model.generate(
        inputs,
        max_length=len(inputs[0]) + max_tokens,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text[len(prompt):].strip()


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    message = data.get("message", "").strip()
    if not message:
        return jsonify({"error": "Mensagem vazia."}), 400

    rb = rule_based(message)
    if rb:
        return jsonify({"reply": rb, "type": "rule-based"})

    prompt = f"Cliente: {message}
Suporte:"
    reply = generate_llm(prompt)
    return jsonify({"reply": reply, "type": "llm"})


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
