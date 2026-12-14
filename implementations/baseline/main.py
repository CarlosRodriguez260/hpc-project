import retrieval
import data_setup
import sys
import urllib.request
import json
import io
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

            system_message = [({"role":"system","content":chatbot_prompt})]
            payload = json.dumps({"model": CHAT_MODEL, 
                                  "messages": system_message + memory, 
                                  "stream": False,
                                  "options":{"num_ctx": 32768}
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

        memory.append({"role":"assistant",
                       "content":chatbot_response})

def decomposeDocs(docs):
        raise MemoryError("Decomposer is not implemented")
        # plrs.format(
        #     "PatientFirstName: {}.\n"
        #     "PatientLastName: {}.\n"
        #     "PatientSSN: {}.\n"
        #     "PatientGender: {}.\n"
        #     "PatientCity: {}.\n"
        #     "PatientState: {}.\n"
        #     "PatientBirthDay: {}.\n"
        #     "PatientDeathDay: {}.\n"
        #     "Allergies: {}.\n"
        #     "Conditions: {}.\n"
        #     "Medications: {}.\n"
        #     "Observations: {}.\n"
        #     "Procedures: {}.\n",
        #     plrs.col("FIRST"),
        #     plrs.col("LAST"),
        #     plrs.col("SSN"),
        #     plrs.col("GENDER").fill_null("None"),
        #     plrs.col("CITY"),
        #     plrs.col("STATE"),
        #     plrs.col("BIRTHDATE"),
        #     plrs.col("DEATHDATE").fill_null("None"),
        #     plrs.col("allergies").fill_null("None"),
        #     plrs.col("conditions").fill_null("None"),
        #     plrs.col("medications").fill_null("None"),
        #     plrs.col("observations").fill_null("None"),
        #     plrs.col("procedures").fill_null("None"),
        # ).alias("content")

        # Currently, every document follows the exact same string format
        # If format stays the same, we can decompose it perfectly per line
        # docs -> [[id, document]]

        # decomposed_arr = []
        # for i in range(0,len(docs)):
        #     patient_id = str(docs[i][0])
        #     patient_documents = docs[i][1]
        #     for line in io.StringIO(patient_documents):
                 
if __name__ == "__main__":
    main()