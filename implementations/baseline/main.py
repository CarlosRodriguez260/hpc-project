import retrieval
import sys
import urllib.request
import json

OLLAMA_URL = "http://localhost:11434/api/chat"
CHAT_MODEL = "llama3.2:3b" 
def main():
    # Simple CLI Chatbot
    option = sys.argv[1] # Argument 1 -> BruteForce or PG Search ("brute" or "pg")
    memory = []

    cli_on = True 
    chatbot_response = "Hello! How may I help today?"
    while cli_on:
        print("[CHATTY]: " + chatbot_response + "\n")
        user_input = input("> ")
        memory.append({"role":"user",
                       "content":user_input})
        
        docs = []
        if(option == "brute"):
                docs = retrieval.bruteForce(user_input)
        elif(option == "pg"):
                docs = retrieval.pgSearch(user_input)

        if not docs:
            chatbot_response = "Sorry, your input is lackluster for my instructions. Try a different instruction or question, please."
        else:
            chatbot_prompt = f"""You are a research assistant answering questions about a patient database.

            Rules:
            - Only use the provided Documents to answer specific questions from the user.
            - If the user's input is unclear, conversational (like "hello" or "blah"), or unrelated to the Documents, ignore the Documents and ask how you can help.
            - Do not summarize the Documents unless explicitly asked.

            Documents: {docs}"""

            print(docs)
            system_message = [({"role":"system","content":chatbot_prompt})]
            payload = json.dumps({"model": CHAT_MODEL, "messages": system_message + memory, "stream": False}).encode("utf-8")
            req = urllib.request.Request(
                OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}
            )
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.URLError as e:
                raise ConnectionError("Could not reach Ollama — is it running? (ollama serve)") from e
            chatbot_response = data["message"]["content"]

        memory.append({"role":"assistant",
                       "content":chatbot_response})

if __name__ == "__main__":
    main()