from transformers import pipeline

# Carrega o modelo pré-treinado do Hugging Face para chatbots
chatbot = pipeline(task="text-generation", model="microsoft/DialoGPT-medium")

def get_response(user_input, max_length=100):
    # Gera uma resposta a partir da entrada do usuário
    outputs = chatbot(user_input, max_length=max_length, do_sample=True, top_k=50)
    generated = outputs[0]["generated_text"]
    # Remove possível repetição da entrada do usuário no início da saída
    if generated.startswith(user_input):
        return generated[len(user_input):].strip()
    return generated.strip()

if __name__ == "__main__":
    print("Olá! Eu sou um chatbot. Digite 'sair' para encerrar a conversa.")
    
    while True:
        user_input = input("Você: ")
        
        if user_input.lower() in ["sair", "tchau"]:
            print("Chatbot: Adeus!")
            break
        
        response = get_response(user_input)
        print(f"Chatbot: {response}")
