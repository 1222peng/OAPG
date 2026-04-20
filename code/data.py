import json
import time
import ollama



def query(messages: "list[dict]") -> str:

    time.sleep(1)  

    try:
        response = ollama.chat(
            model='qwen2.5:72b-instruct',  
            messages=messages,
        )
        return response['message']['content']
    except Exception as e:
        print(f"Error querying model: {e}")
        return "[ERROR]"


def load_json_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_to_file(data, filename):
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    print(f"✅ Data saved to {filename}")


def generate_prompt_for_reasoning(item):
    level = item['output'][-1]
    return (
        f"The following passage has been classified as level {level} on the Cambridge English scale:\n"
        f"Level 1 – Elementary (CEFR A1-A2)\n"
        f"Level 2 – Intermediate (CEFR B1)\n"
        f"Level 3 – Advanced (CEFR B2-C1)\n"
        f"Briefly explain why the text fits level {level}.\n"
        f"Focus on:\n"
        f"- Vocabulary simplicity\n"
        f"- Sentence structure\n"
        f"- Topic familiarity\n"
        f"Keep your answer concise."
    )

def update_provide_basis_and_reason(data, output_file):
    updated_data = []
    total_items = len(data)

    for i, item in enumerate(data):
        print(f"\n🔄 Processing {i + 1}/{total_items}...")

        messages = [
            {"role": "user", "content": item["input"]},
            {
                "role": "user",
                "content": (
                        f"You are a reader at the level described in: {item['instruction']}.\n"
                        f"The result of your comprehension evaluation is: {item['output']}.\n"
                        f"Please explain this result in detail using the following structure:\n\n"
                        f"[1] Lexical Difficulty – was the vocabulary familiar or difficult?\n"
                        f"[2] Grammatical Structure – were the sentence structures easy or complex?\n"
                        f"[3] Topic Content – was the topic understandable or too abstract?\n\n"
                        f"Then give a one-sentence conclusion explaining whether this level of reader can understand the text and why."
                )
            }
        ]
        provide_basis = query(messages)
        item["reason"] = provide_basis

        updated_data.append(item)

        save_to_file(updated_data, output_file)

        print(f"✅ Done: {i + 1}/{total_items} | Remaining: {total_items - (i + 1)}")

    return updated_data

def main():
    input_file = 'input.txt'  
    output_file = 'output.txt'  

    print("🚀 Starting Readability Reasoning Update...\n")

    data = load_json_file(input_file)
    update_provide_basis_and_reason(data, output_file)

    print("\n🏁 All items processed.")

if __name__ == '__main__':
    main()



