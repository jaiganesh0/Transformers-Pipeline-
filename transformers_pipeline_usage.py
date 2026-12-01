"""Day 4 - Task 2: Transformers Pipeline Usage"""

# %% [markdown]
# # Day 4 - Task 2: Transformers Pipeline Usage
# **Goal:** integrate a local transformer / HuggingFace Hub pipeline to execute sequence generation.
#
# > Needs `pip install transformers torch` and internet the first time (the small `distilgpt2` model, about 350 MB, is downloaded once and then cached). Works on CPU; on Google Colab it is also fine.

# %%
# pip install transformers torch   # (uncomment in a notebook cell: !pip install -q transformers torch)
import time
import torch
from transformers import pipeline, set_seed

set_seed(42)                                   # reproducible sampling
device = 0 if torch.cuda.is_available() else -1
print("Running on:", "GPU" if device == 0 else "CPU")

# %% [markdown]
# ## 1. Load a HuggingFace Hub pipeline for text (sequence) generation

# %%
generator = pipeline("text-generation", model="distilgpt2", device=device)
print("Model loaded:", generator.model.config._name_or_path)
print("Parameters  :", f"{generator.model.num_parameters():,}")

# %% [markdown]
# ## 2. Generate text from a prompt

# %%
prompt = "Artificial intelligence will change the way students learn because"
start = time.time()
result = generator(prompt, max_new_tokens=40, num_return_sequences=1, do_sample=True,
                   temperature=0.8, top_k=50, top_p=0.95,
                   pad_token_id=generator.tokenizer.eos_token_id)
print(result[0]["generated_text"])
print(f"\nGenerated in {time.time() - start:.2f} s")

# %% [markdown]
# ## 3. Compare decoding strategies (greedy vs sampling with different temperatures)

# %%
prompt = "The future of cloud computing is"
settings = {
    "Greedy (deterministic)": dict(do_sample=False),
    "Sampling, temperature 0.7": dict(do_sample=True, temperature=0.7, top_k=50),
    "Sampling, temperature 1.2": dict(do_sample=True, temperature=1.2, top_k=50),
}
for name, kwargs in settings.items():
    set_seed(42)
    out = generator(prompt, max_new_tokens=30, pad_token_id=generator.tokenizer.eos_token_id, **kwargs)
    print(f"--- {name}\n{out[0]['generated_text']}\n")

# %% [markdown]
# ## 4. Several prompts and several continuations at once

# %%
prompts = ["Machine learning is", "A good software engineer should"]
set_seed(7)
outputs = generator(prompts, max_new_tokens=25, num_return_sequences=2, do_sample=True,
                    temperature=0.9, top_k=50, pad_token_id=generator.tokenizer.eos_token_id)
for p, seqs in zip(prompts, outputs):
    print(f"PROMPT: {p}")
    for i, s in enumerate(seqs, 1):
        print(f"  {i}. {s['generated_text']}")
    print()

# %% [markdown]
# ## 5. Save the model locally and run the pipeline from disk (no internet needed)

# %%
generator.save_pretrained("./local_distilgpt2")
local_generator = pipeline("text-generation", model="./local_distilgpt2", device=device)

set_seed(42)
out = local_generator("Cloud computing helps developers by", max_new_tokens=30, do_sample=True,
                      temperature=0.8, pad_token_id=local_generator.tokenizer.eos_token_id)
print("Loaded from local folder ->", out[0]["generated_text"])

# %% [markdown]
# ## 6. Bonus: a second Hub pipeline (sentiment analysis)

# %%
sentiment = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english", device=device)
texts = ["I loved learning about transformers today!", "The setup kept failing and I was frustrated."]
for t, r in zip(texts, sentiment(texts)):
    print(f"{r['label']:8s} ({r['score']:.3f})  {t}")

# %% [markdown]
# ## Summary
# A HuggingFace `pipeline` hides tokenisation, model inference and decoding behind one call. Text generation was run from the Hub model, with different decoding strategies, saved to a local folder and re-loaded from disk, plus a second pipeline for sentiment analysis.
