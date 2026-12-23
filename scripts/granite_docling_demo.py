"""Run ibm-granite/granite-docling-v2-2b on one image: python granite_docling_demo.py card.jpg

Fast on a CUDA GPU (e.g. Colab T4). On CPU it works but takes many minutes per image.
"""
import sys

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "ibm-granite/granite-docling-v2-2b"
cuda = torch.cuda.is_available()
dtype = torch.bfloat16 if cuda else torch.float32
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, dtype=dtype, device_map="cuda" if cuda else None
).eval()

image = Image.open(sys.argv[1] if len(sys.argv) > 1 else "page.png").convert("RGB")
messages = [{"role": "user", "content": [
    {"type": "image", "image": image},
    {"type": "text", "text": "<doclang>"},
]}]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
).to(model.device, dtype=dtype)

output = model.generate(**inputs, max_new_tokens=16384, do_sample=False)
doclang = processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
doclang = doclang.removesuffix(processor.tokenizer.eos_token)
print(doclang)
