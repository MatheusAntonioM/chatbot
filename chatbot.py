from transformers import pipeline
from typing import Any, List

# Carrega o modelo pré-treinado do Hugging Face para geração de texto
chatbot: Any = pipeline("text-generation", model="microsoft/DialoGPT-medium")

# Mantém um histórico simples de mensagens como lista de turnos
conversation_history: List[str] = []

def get_response(user_input: str) -> str:
    # Adiciona a nova entrada do usuário ao histórico
    conversation_history.append(f"User: {user_input}")
    
    # Monta o prompt a partir dos últimos turnos (limite para evitar prompts muito longos)
    max_turns = 6
    recent = conversation_history[-max_turns*2:]  # cada turno pode ser User/Bot
    prompt = "\n".join(recent) + "\nBot:"

    # Gera uma continuação do prompt
    outputs = chatbot(prompt, max_length=len(prompt.split()) + 60, do_sample=True, top_k=50, top_p=0.95, num_return_sequences=1)
    generated = outputs[0].get("generated_text", "")

    # Extrai a resposta gerada removendo o prefixo do prompt
    if generated.startswith(prompt):
        response = generated[len(prompt):].strip()
    else:
        # fallback: tenta usar todo o texto gerado
        response = generated.strip()

    # Guarda a resposta no histórico
    conversation_history.append(f"Bot: {response}")

    return response

if __name__ == "__main__":
    print("Olá! Eu sou um chatbot. Digite 'sair' para encerrar a conversa.")
    
    while True:
        user_input = input("Você: ")
        
        if user_input.lower() in ["sair", "tchau"]:
            print("Chatbot: Adeus!")
            break
        
        response = get_response(user_input)
        print(f"Chatbot: {response}")
