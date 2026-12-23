# Local LLMs vs. classic machine learning for phishing detection

Phishing emails are increasingly written, or rewritten, by LLMs: fluent, typo-free, and worded
differently every time. Detectors trained on yesterday's phishing learn its wording. Do they still
work when the wording changes? And are small LLMs running on an ordinary laptop (private: no email
leaves the machine) a better answer than classic machine learning?

This project compares, on the same emails:

| Family | Methods |
|---|---|
| **Classic ML** | TF-IDF words + logistic regression, character n-grams + linear SVM, naive Bayes |
| **Local LLMs** (via [Ollama](https://ollama.com)) | zero-shot (instructions only) and few-shot (plus three labelled examples), with output constrained to a JSON schema |
| **LLM embeddings + classic** | email embeddings from a local embedding model, fed to logistic regression |

## Data: emails written by people, and the same emails rewritten by an LLM

[PhishFuzzer](https://github.com/DataPhish/PhishFuzzer) (Toth, Gruschka & Bisztray, CYBERSEC 2026) has
3,300 real emails labelled **phishing**, **spam** or **valid**, from a private collection, the Nazario
phishing corpus, SpamAssassin and Kaggle. For each one it also has **six rewrites by an LLM** (Gemini),
in three lengths, naming either real companies or invented ones. 23,100 emails in all.

That pairing is the experiment: train on what people wrote, test on emails reworded by an LLM.

**The split is by template.** An original email and its six rewrites are always on the same side
(70% of templates for training, 30% for testing), so no test email has a near-copy in training. All
methods see the same text: sender, subject, links, attachments and body, cut to 1,000 characters (so a laptop CPU can run the LLMs).
The LLMs run on a stratified sample of 60 test templates (420 emails); every method is scored on that
same sample, and the classic models on the full test set too.

The dataset is downloaded from the authors' repository, pinned to one commit, and is not redistributed
here (licence: CC BY-NC 4.0).

## Results

Run on an ordinary Windows laptop with no graphics card: every LLM ran on the processor, through Ollama.
All methods are scored on the same 420 test emails: 60 originals (20 phishing, 20 spam, 20 valid) and their
360 LLM rewrites. With samples this size, differences of a few points are within noise; the large gaps below
are not. Full tables are in [`results/summary.md`](results/summary.md).

![Accuracy on originals vs. rewrites](results/figures/rewritten.png)

| Method | Written by people | Rewritten by an LLM | Phishing caught | Valid mail called phishing | Time per email |
|---|---|---|---|---|---|
| Word model, trained on originals + rewrites | 96.7% | **97.5%** | 100% | 0% | 0.3 ms |
| Character model, trained on originals + rewrites | 96.7% | 96.7% | 100% | 0% | 1.7 ms |
| LLM embeddings + logistic regression (originals only) | 93.3% | 89.7% | 99.3% | 3.6% | 0.9 s |
| Word model, years and http(s) masked (originals only) | 98.3% | 88.9% | 99.3% | 6.4% | 0.3 ms |
| **llama3.2:3b, three examples** | 80.0% | 86.7% | 95.0% | **0%** | 12 s |
| qwen2.5:7b, three examples | 81.7% | 84.7% | 94.3% | 0% | 24 s |
| Word model (originals only) | 98.3% | 84.4% | 99.3% | 7.1% | 0.2 ms |
| llama3.2:3b, instructions only | 71.7% | 83.1% | 89.3% | 2.1% | 13 s |
| Character model (originals only) | 100% | 82.5% | 99.3% | 10.7% | 1.6 ms |
| qwen2.5:7b, instructions only | 81.7% | 81.4% | 88.6% | 0% | 110 s* |
| qwen2.5:1.5b, three examples | 58.3% | 53.9% | 92.9% | 40.0% | 7 s |
| qwen2.5:1.5b, instructions only | 36.7% | 36.4% | 100% | **90.7%** | 6 s |

\* Inflated: part of this run had two models in memory and Windows swapping to disk. With three examples,
the same model took 24 s per email.

### 1. Classic models trained on human-written email fail on LLM-written email

Trained only on what people wrote, the classic models score 98–100% on held-out originals, and **82–87% on
LLM rewrites of the same emails**. On the full test set (6,930 emails) the drop is 10–16 points for every
classic model. They also flag **7–14% of legitimate mail** as phishing.
They learned the wording of the training emails, not what makes an email phishing.

### 2. Part of what they learned is the dataset itself

The strongest clues in the word model include **years** ("2007", "2008", "2023"), **`http` versus
`https`** (old collections predate https), and names from the source archives: "jose" and "monkey.org" from
the Nazario phishing corpus, "spambayes" and "opensuse" from old mailing lists. Masking years and URL schemes
recovers up to 4.5 points on rewrites (word model: 84.4% → 88.9%; about 3 points on the full test set). The
archive names are still there, so the true cost of these shortcuts is larger.

### 3. Training on LLM rewrites fixes it, cheaply

Adding the LLM rewrites of the *training* emails to the training data closes the gap almost completely: **97.5%
on rewrites of unseen emails**, no legitimate mail flagged, at a third of a millisecond per email. It's also
the most consistent: for 95% of emails, the original and all six rewrites got the right label.

### 4. Local LLMs don't lose accuracy when the wording changes, but they're less accurate

The LLMs score the same or *better* on rewrites than on originals (llama3.2:3b with examples: 80.0% →
86.7%). The originals are messy old email with headers, signatures and quoted text; the rewrites are clean.
But the best LLM reaches **86.7%, against 97.5%** for a retrained word model that's **about 40,000 times
faster**.

The errors differ in kind. The LLMs almost never call legitimate mail phishing (0% for both bigger models),
but they **miss 5–11% of phishing**, and call much spam "valid" (llama: 41 of 140 spam emails). Classic
models trained on originals do the opposite: they catch nearly all phishing, at the price of false alarms.

### 5. Bigger isn't better, and small models are unusable alone

**llama3.2:3b beat qwen2.5:7b** (86.7% vs 84.7% on rewrites, with examples) at half the time per email. The
smallest model, qwen2.5:1.5b, called almost everything phishing: **90.7% of legitimate mail**. Three example
emails in the prompt helped every model, most of all the smallest (36% → 54%).

### 6. LLM embeddings are the best of both

Feeding a small embedding model's vectors (nomic-embed-text) to plain logistic regression, trained only on
human-written email, gave **89.7% on rewrites**. That beats every classic model trained the same way and
every prompted LLM, and it lost only 3.6 points to rewording. It takes under a second per email, against
6–110 seconds for the prompted LLMs.

### What this means

If you can retrain, a classic model trained on examples that include LLM-written phishing is more accurate,
far cheaper and more consistent than any local LLM tested here. If you can't, because tomorrow's phishing is
written differently from your training data, **embeddings + a simple classifier** are the most robust option.
Prompted local LLMs are a reasonable second opinion (they rarely raise false alarms), not a filter.

## Run it (Windows, macOS or Linux)

1. Install [Ollama](https://ollama.com/download) and pull the models:
   ```
   ollama pull qwen2.5:1.5b
   ollama pull llama3.2:3b
   ollama pull qwen2.5:7b
   ollama pull nomic-embed-text
   ```
2. Install and run:
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
   pip install -e ".[dev]"
   pytest                              # 11 offline tests, with a fake Ollama server
   phishbench download
   phishbench check
   phishbench all
   ```

`phishbench llm` takes the longest (each LLM reads 420 emails, twice). `phishbench speed` times each model on a few emails and estimates the whole run first. Every answer is saved as it
arrives, so it can be stopped with Ctrl+C and resumed by running the same command again. Use
`--models` to choose models and `--templates` to change the sample size.

## Limitations

- 60 test templates (420 emails) for the LLM comparison, limited by CPU time: about 20 hours of LLM inference
  in total. Differences of a few points are within noise.
- Each email is cut to 1,000 characters for every method, so the LLMs could run on a CPU.
- One dataset, and one LLM (Gemini) wrote all the rewrites. Phishing rewritten by other models, or written
  from scratch, may differ.
- Small open models (1.5–7B) only, on a CPU. Larger models, or a graphics card, would change the cost side
  and possibly the accuracy.

## Layout

```
src/phishbench/
  data.py        download, parsing, the template-level split, artifact masking
  classic.py     TF-IDF models
  ollama.py      local LLM client (chat with a JSON schema, embeddings)
  llm.py         prompts, zero/few-shot classification with a resumable cache, embeddings + classifier
  evaluate.py    accuracy, F1, phishing recall, false alarms on valid mail, consistency across rewrites
  experiment.py  runs each family and saves its predictions
  report.py      figures and results/summary.md
```

## Author

Jody-Ann Trimmingham ([@Jody2905](https://github.com/Jody2905)).

Dataset: R. Toth, N. Gruschka, T. Bisztray, "The Phish, The Spam, and The Valid: Generating Feature-Rich
Emails for Benchmarking LLMs", CYBERSEC 2026.
