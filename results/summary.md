# Results

Split by template (an email and its six rewrites are always on the same side): 2,310 training templates, 990 test templates. Every method below is scored on the same 60 test templates (420 emails: each original plus its six LLM rewrites).

## Accuracy on emails written by people vs. rewritten by an LLM

![](figures/rewritten.png)

| method | human | llm | drop | phishing_recall | valid_flagged_as_phishing | ms_per_email | unparsed |
|---|---|---|---|---|---|---|---|
| logreg-words (trained on human + LLM rewrites) | 96.7% | 97.5% | +0.8% | 100.0% | 0.0% | 0.28 | 0.0% |
| svm-chars (trained on human + LLM rewrites) | 96.7% | 96.7% | +0.0% | 100.0% | 0.0% | 1.70 | 0.0% |
| naive-bayes (trained on human + LLM rewrites) | 98.3% | 93.3% | -5.0% | 100.0% | 0.7% | 0.26 | 0.0% |
| nomic-embed-text embeddings + logreg (trained on human-written) | 93.3% | 89.7% | -3.6% | 99.3% | 3.6% | 880.5 | 0.0% |
| logreg-words (human-written, years and http(s) masked) | 98.3% | 88.9% | -9.4% | 99.3% | 6.4% | 0.25 | 0.0% |
| naive-bayes (human-written, years and http(s) masked) | 98.3% | 87.5% | -10.8% | 100.0% | 15.0% | 0.22 | 0.0% |
| naive-bayes (trained on human-written) | 98.3% | 86.9% | -11.4% | 100.0% | 14.3% | 0.22 | 0.0% |
| llama3.2:3b (few-shot) | 80.0% | 86.7% | +6.7% | 95.0% | 0.0% | 11,669.0 | 0.0% |
| svm-chars (human-written, years and http(s) masked) | 100.0% | 85.6% | -14.4% | 99.3% | 9.3% | 1.59 | 0.0% |
| qwen2.5:7b (few-shot) | 81.7% | 84.7% | +3.1% | 94.3% | 0.0% | 24,490.0 | 0.0% |
| logreg-words (trained on human-written) | 98.3% | 84.4% | -13.9% | 99.3% | 7.1% | 0.22 | 0.0% |
| llama3.2:3b (zero-shot) | 71.7% | 83.1% | +11.4% | 89.3% | 2.1% | 13,174.8 | 0.0% |
| svm-chars (trained on human-written) | 100.0% | 82.5% | -17.5% | 99.3% | 10.7% | 1.57 | 0.0% |
| qwen2.5:7b (zero-shot) | 81.7% | 81.4% | -0.3% | 88.6% | 0.0% | 110,063.5 | 0.0% |
| qwen2.5:1.5b (few-shot) | 58.3% | 53.9% | -4.4% | 92.9% | 40.0% | 7,094.0 | 0.0% |
| qwen2.5:1.5b (zero-shot) | 36.7% | 36.4% | -0.3% | 100.0% | 90.7% | 6,137.1 | 0.0% |

*human / llm*: accuracy on the original emails and on their LLM rewrites. *valid_flagged_as_phishing*: share of legitimate emails wrongly called phishing.

## Accuracy against cost

![](figures/cost.png)

## Rewrites: real vs. made-up brands, and length

Accuracy on LLM rewrites that name real companies vs. invented ones, and by length.

| method | well_known | fabricated | short | medium | long |
|---|---|---|---|---|---|
| llama3.2:3b (few-shot) | 86.1% | 87.2% | 87.5% | 85.8% | 86.7% |
| llama3.2:3b (zero-shot) | 80.6% | 85.6% | 85.8% | 80.0% | 83.3% |
| logreg-words (human-written, years and http(s) masked) | 88.9% | 88.9% | 91.7% | 85.0% | 90.0% |
| logreg-words (trained on human + LLM rewrites) | 97.2% | 97.8% | 98.3% | 96.7% | 97.5% |
| logreg-words (trained on human-written) | 83.3% | 85.6% | 86.7% | 82.5% | 84.2% |
| naive-bayes (human-written, years and http(s) masked) | 87.8% | 87.2% | 88.3% | 85.8% | 88.3% |
| naive-bayes (trained on human + LLM rewrites) | 93.3% | 93.3% | 94.2% | 92.5% | 93.3% |
| naive-bayes (trained on human-written) | 86.7% | 87.2% | 87.5% | 85.0% | 88.3% |
| nomic-embed-text embeddings + logreg (trained on human-written) | 87.8% | 91.7% | 90.8% | 89.2% | 89.2% |
| qwen2.5:1.5b (few-shot) | 51.7% | 56.1% | 58.3% | 52.5% | 50.8% |
| qwen2.5:1.5b (zero-shot) | 36.7% | 36.1% | 40.8% | 34.2% | 34.2% |
| qwen2.5:7b (few-shot) | 83.9% | 85.6% | 84.2% | 85.0% | 85.0% |
| qwen2.5:7b (zero-shot) | 81.1% | 81.7% | 80.0% | 82.5% | 81.7% |
| svm-chars (human-written, years and http(s) masked) | 85.0% | 86.1% | 85.8% | 85.0% | 85.8% |
| svm-chars (trained on human + LLM rewrites) | 96.1% | 97.2% | 97.5% | 96.7% | 95.8% |
| svm-chars (trained on human-written) | 80.6% | 84.4% | 83.3% | 80.8% | 83.3% |

## Consistency across the seven versions of each email

If a detector understands an email, rewording it shouldn't change the verdict.

| method | templates | all_versions_right | all_versions_wrong | mixed |
|---|---|---|---|---|
| logreg-words (trained on human + LLM rewrites) | 60 | 95.0% | 1.7% | 3.3% |
| svm-chars (trained on human + LLM rewrites) | 60 | 90.0% | 1.7% | 8.3% |
| naive-bayes (trained on human + LLM rewrites) | 60 | 88.3% | 1.7% | 10.0% |
| nomic-embed-text embeddings + logreg (trained on human-written) | 60 | 78.3% | 1.7% | 20.0% |
| naive-bayes (human-written, years and http(s) masked) | 60 | 76.7% | 1.7% | 21.7% |
| naive-bayes (trained on human-written) | 60 | 76.7% | 1.7% | 21.7% |
| qwen2.5:7b (few-shot) | 60 | 76.7% | 6.7% | 16.7% |
| logreg-words (human-written, years and http(s) masked) | 60 | 75.0% | 1.7% | 23.3% |
| svm-chars (human-written, years and http(s) masked) | 60 | 73.3% | 0.0% | 26.7% |
| logreg-words (trained on human-written) | 60 | 71.7% | 1.7% | 26.7% |
| svm-chars (trained on human-written) | 60 | 70.0% | 0.0% | 30.0% |
| llama3.2:3b (few-shot) | 60 | 68.3% | 3.3% | 28.3% |
| qwen2.5:7b (zero-shot) | 60 | 66.7% | 11.7% | 21.7% |
| llama3.2:3b (zero-shot) | 60 | 56.7% | 6.7% | 36.7% |
| qwen2.5:1.5b (zero-shot) | 60 | 33.3% | 51.7% | 15.0% |
| qwen2.5:1.5b (few-shot) | 60 | 31.7% | 20.0% | 48.3% |

## Classic models on the full test set (6,930 emails)

| method | human | llm | drop | phishing_recall | valid_flagged_as_phishing |
|---|---|---|---|---|---|
| logreg-words (trained on human + LLM rewrites) | 94.9% | 93.6% | -1.4% | 95.1% | 2.2% |
| svm-chars (trained on human + LLM rewrites) | 95.4% | 93.5% | -1.9% | 95.0% | 1.9% |
| naive-bayes (trained on human + LLM rewrites) | 93.3% | 90.1% | -3.2% | 95.2% | 5.7% |
| logreg-words (human-written, years and http(s) masked) | 94.3% | 84.1% | -10.3% | 95.0% | 11.6% |
| naive-bayes (human-written, years and http(s) masked) | 92.2% | 82.8% | -9.4% | 95.9% | 19.2% |
| naive-bayes (trained on human-written) | 92.4% | 82.4% | -10.0% | 95.9% | 19.0% |
| svm-chars (human-written, years and http(s) masked) | 94.9% | 81.7% | -13.2% | 94.6% | 12.4% |
| logreg-words (trained on human-written) | 94.5% | 81.0% | -13.6% | 94.9% | 11.0% |
| svm-chars (trained on human-written) | 95.2% | 78.7% | -16.4% | 94.3% | 11.9% |

## Confusion matrices (rows: true label, columns: prediction)

**logreg-words (trained on human + LLM rewrites)**

| true | phishing | spam | valid |
|---|---|---|---|
| phishing | 140 | 0 | 0 |
| spam | 0 | 139 | 1 |
| valid | 0 | 10 | 130 |

**nomic-embed-text embeddings + logreg (trained on human-written)**

| true | phishing | spam | valid |
|---|---|---|---|
| phishing | 139 | 0 | 1 |
| spam | 2 | 136 | 2 |
| valid | 5 | 31 | 104 |

**llama3.2:3b (few-shot)**

| true | phishing | spam | valid |
|---|---|---|---|
| phishing | 133 | 1 | 6 |
| spam | 5 | 94 | 41 |
| valid | 0 | 7 | 133 |

## What the word model leans on

Strongest words and word pairs per class in the logistic regression (human-written training data):

- **phishing**: account, monkey, your, monkey org, jose, your account, update, security, usaa, payment, jose monkey, co, dear, bank, kindly
- **spam**: https www, https, 2023, newsletter, unsubscribe, thestar, links https, npr, star, www, up, shop, newsletters, untroubled, best
- **valid**: http www, http, 2008, wrote, opensuse, 2007, subject re, at, www, spambayes, oslo, no, 08, feb, that

With years and http(s) masked:

- **phishing**: account, monkey, jose, monkey org, your, your account, update, jose monkey, security, usaa, payment, co, dear, bank, kindly
- **spam**: url www, unsubscribe, newsletter, star, thestar, npr, www, up, newsletters, untroubled, june, npr org, best, shop, redacted
- **valid**: wrote, opensuse, at, subject re, www, spambayes, url www, 08, mailman, when, oslo, spamassassin, listinfo, mailman listinfo, february

