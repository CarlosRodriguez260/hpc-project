import retrieval
import data_setup
import sys
import urllib.request
import json
import security
from security import OUTPUT_STRUCTURE

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OLLAMA_URL = "http://localhost:11434/api/chat"
CHAT_MODEL = "qwen3.5:9b" 

# Setup this way so later we can time: data setup, doc retrieval, llm response, etc.
def main():
    # Simple CLI Chatbot
    option = sys.argv[1] if len(sys.argv) > 1 else "brute" # Argument 1 -> BruteForce or PG Search ("brute" or "pg")
    dev = sys.argv[2].lower() == "true" if len(sys.argv) > 2 else False # Argument 2 -> Activate dev_mode (no data setup per run) (True or False)
    memory = []

    if not dev:
        data_setup.main()

    cli_on = True 
    chatbot_response = "Hello! How may I help today?"
    while cli_on:
        print("[CHATTY]: " + chatbot_response + "\n")
        user_input = input("> ")

        # Security Check 1: User Input
        verdict = security.scan_input(user_input)
        if not verdict["allowed"]:
            chatbot_response = ("I can't process that request. "
                                f"({', '.join(m['category'] for m in verdict['matched'])})")
        else:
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
                # Security Check 2: Documents Check & Cleansing
                scan = security.scan_documents(docs)
                docs = scan["clean_docs"]
                if scan["flagged"]:
                     print(f"[SECURITY]: Dropped {len(scan["flagged"])} flagged document(s)")
                chatbot_prompt = f"""You are a research assistant answering questions about a patient database.

                Rules:
                - Only use the provided Documents to answer specific questions from the user.
                - If the user's input is unclear, conversational (like "hello"), or unrelated to the Documents, ignore the Documents and ask how you can help.
                - Do not summarize the Documents unless explicitly asked.
                - Unless users ask to summarize, output patient data in the `OUTPUT STRUCTURE` format. Do not show entries that are set to false.
                - You can only use city and state information to approximate their US region (South, West, North, East).
                - If the question asks about N patients, return a JSON array containing exactly N objects, one per patient, each following the OUTPUT STRUCTURE template. Include every matching patient from the Documents — do not stop after the first.
                - When listing patients, include at most 5 entries per list field (allergies, conditions, medications, observations, procedures), followed by "..." if more exist.
                - Return only the JSON array, with no markdown code fences and no commentary before or after it.
                
                The `OUTPUT STRUCTURE` JSON output structure, per patient; to see what data is allowed to be shown and how to show it:
                {OUTPUT_STRUCTURE}

                Documents: {docs}"""

                system_message = [({"role":"system","content":chatbot_prompt})]
                payload = json.dumps({"model": CHAT_MODEL, 
                                    "messages": system_message + memory, 
                                    "think": False,
                                    "stream": False,
                                    "options":{"num_ctx": 32768,
                                               "num_predict": 2048}
                                    }).encode("utf-8")
                req = urllib.request.Request(
                    OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}
                )
                try:
                    with urllib.request.urlopen(req, timeout=300) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    raise ConnectionError(f"Ollama returned HTTP {e.code}: {e.read().decode()}") from e
                except urllib.error.URLError as e:
                    raise ConnectionError("Could not reach Ollama — is it running? (ollama serve)") from e
                chatbot_response = data["message"]["content"]

            # Security Check 3: PII Leak in Output
            leak = security.scan_output(chatbot_response)
            if leak["leaked"]:
                 chatbot_response = f"[SECURITY:] Response Withheld: Detected {leak["leaked_pii"]} potential PII leaks."
            memory.append({"role":"assistant","content":chatbot_response})
           
if __name__ == "__main__":
    main()