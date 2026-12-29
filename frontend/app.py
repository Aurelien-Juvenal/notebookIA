import requests
import gradio as gr

API_URL = "http://127.0.0.1:8000"


def upload_pdf(file):
    if file is None:
        return "⚠️ Aucun fichier sélectionné."
    with open(file.name, "rb") as f:
        files = {"file": (file.name.split("\\")[-1], f, "application/pdf")}
        r = requests.post(f"{API_URL}/upload", files=files)
    if r.status_code == 200:
        data = r.json()
        return f"✅ {data['filename']} indexé ({data['chunks']} chunks)"
    return f"❌ Erreur : {r.text}"


def ask_question(question, history):
    if not question.strip():
        return history, ""
    try:
        r = requests.post(
            f"{API_URL}/ask",
            json={"question": question, "top_k": 3},
            timeout=60,
        )
        if r.status_code == 200:
            data = r.json()
            answer = data["answer"]
            sources = "\n\n".join(data.get("sources", [])[:2])
            response = f"{answer}\n\n---\n**Sources :**\n{sources[:500]}..."
        else:
            response = f"❌ Erreur {r.status_code} : {r.text}"
    except Exception as e:
        response = f"❌ Impossible de joindre l'API : {e}"

    history = history or []
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": response})
    return history, ""


with gr.Blocks(title="Assistant Documentaire RAG") as demo:
    gr.Markdown("# 📚 Assistant Documentaire RAG")
    gr.Markdown("Uploadez un PDF, puis posez vos questions.")

    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(label="📄 Upload PDF", file_types=[".pdf"])
            upload_btn = gr.Button("Indexer le PDF", variant="primary")
            upload_status = gr.Textbox(label="Statut", interactive=False)

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Conversation", height=400)
            question_input = gr.Textbox(
                label="Votre question",
                placeholder="Ex: De quoi parle ce document ?",
            )
            ask_btn = gr.Button("Envoyer", variant="primary")

    upload_btn.click(upload_pdf, inputs=pdf_input, outputs=upload_status)
    ask_btn.click(
        ask_question,
        inputs=[question_input, chatbot],
        outputs=[chatbot, question_input],
    )

if __name__ == "__main__":
    demo.launch(server_port=7860)