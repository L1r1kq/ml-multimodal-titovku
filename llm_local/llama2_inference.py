import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _pick_device(device: str | None) -> str:
    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument(
        "--prompt",
        help="Простой режим: один строковый промпт (fallback, если нет чат-шаблона).",
        default="Напиши короткий рассказ про искусственный интеллект.",
    )
    parser.add_argument(
        "--system",
        help="Системное сообщение для чат-моделей (например, TinyLlama Chat).",
        default="Ты дружелюбный ассистент, который отвечает на русском языке.",
    )
    parser.add_argument(
        "--user",
        help="Сообщение пользователя для чат-моделей. Если не задано, используется --prompt.",
        default=None,
    )
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()

    device = _pick_device(args.device)
    torch_dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch_dtype)
    model.to(device)
    model.eval()

    # Формируем вход: сначала пробуем чат-шаблон (поддерживается у TinyLlama Chat и др.),
    # иначе падаем обратно к обычному строковому промпту.
    user_text = args.user if args.user is not None else args.prompt

    if hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": args.system},
            {"role": "user", "content": user_text},
        ]
        chat_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(chat_prompt, return_tensors="pt").to(device)
    else:
        inputs = tokenizer(user_text, return_tensors="pt").to(device)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
        )

    generated_ids = output[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print(text.strip())


if __name__ == "__main__":
    main()