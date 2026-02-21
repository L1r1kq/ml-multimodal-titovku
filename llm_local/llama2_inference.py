from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def main():
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
    model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf", device_map="auto")

    prompt = "Напиши короткий рассказ про искусственный интеллект."
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    output = model.generate(**inputs, max_new_tokens=200)
    print(tokenizer.decode(output[0]))

if __name__ == "__main__":
    main()