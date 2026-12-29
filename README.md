# Fact-Checking Numerical Claims with a Tri-Model Ensemble

**Team AKSH at the CLEF 2026 CheckThat! Lab, Task 2**

Given a claim containing numbers, some evidence, and up to 20 reasoning traces written by an LLM, this system decides which traces to trust. It scores and ranks each trace, then outputs a verdict: **True**, **False** or **Conflicting**. We built it for English, Spanish and Arabic.

📄 **Paper:** [CEUR-WS Vol. 4283, paper 79](https://ceur-ws.org/Vol-4283/paper79.pdf) ([copy in this repo](paper/AKSH-CheckThat2026-Task2.pdf))<br>
🏛️ **Venue:** CLEF 2026 Working Notes, Jena, Germany, 21–24 September 2026<br>
📘 **Lab overview (Springer LNCS 17087):** [doi.org/10.1007/978-3-032-39150-6_23](https://doi.org/10.1007/978-3-032-39150-6_23)

**Contents:** [How it works](#how-it-works) · [Results](#results) · [Navigation guide](#navigation-guide) · [Running the notebooks](#running-the-notebooks) · [Data](#data) · [Citation](#citation)

## How it works

```mermaid
flowchart TD
    A["Claim + evidence + reasoning traces"] --> B["Parse each trace and pick its best evidence snippet (BM25)"]
    B --> C["Approach 1<br>XLM-RoBERTa<br>fine-tuned classifier"]
    B --> D["Approach 2<br>LLaMA-3.2-1B-Instruct<br>4-bit QLoRA"]
    A --> E["Approach 3<br>GPT-4o-mini<br>zero-shot"]
    C --> F["Weighted soft voting<br>(weights tuned per language)"]
    D --> F
    E --> F
    F --> G["True / False / Conflicting"]
```

| | Model | How it scores a trace |
|---|---|---|
| **Approach 1** | `xlm-roberta-base`, fine-tuned with class weights | Probability of the class that the trace argues for |
| **Approach 2** | `Llama-3.2-1B-Instruct`, fine-tuned with 4-bit QLoRA | Next-token probability of the trace's verdict word |
| **Approach 3** | `gpt-4o-mini` through OpenRouter, no training | Labels all of a claim's traces in one call, then a weighted vote with a numeric consistency check |

The ensemble weights come from a grid search over 231 combinations on the development set:

| Language | XLM-RoBERTa | LLaMA | GPT-4o-mini |
|---|---|---|---|
| English | 0.00 | 0.60 | 0.40 |
| Spanish | 1.00 | 0.00 | 0.00 |
| Arabic | 1.00 | 0.00 | 0.00 |

## Results

**Hidden test set, English**

| Metric | Score |
|---|---|
| False F1 | **0.8915** (highest in the English track) |
| True F1 | 0.6482 |
| Conflicting F1 | 0.2055 |
| Macro F1 | 0.5817 |
| Recall@5 | 0.2435 |

**Development set, Macro F1**

| System | English | Spanish | Arabic |
|---|---|---|---|
| Baseline | 0.5362 | 0.3717 | 0.5364 |
| Approach 1: XLM-RoBERTa | 0.5069 | 0.4541 | **0.5603** |
| Approach 2: LLaMA-3.2-1B | 0.5214 | 0.4184 | 0.5381 |
| Approach 3: GPT-4o-mini | 0.4618 | 0.3583 | 0.5025 |
| **Ensemble** | **0.5446** | **0.4541** | 0.5588 |

The [paper](paper/AKSH-CheckThat2026-Task2.pdf) has the full results, error analysis and future work.

> **Where to find these numbers.** The scorer, validation and grid search notebooks show the development scores above for the three approaches and the ensemble. Training notebooks also print metrics as they run. Those use a different setup (for example, scoring single traces), so use the scorer and validation notebooks when comparing with the paper. Outdated final scores were cleared from the English and Spanish LLaMA training notebooks.

## Navigation guide

**New here?** Read the [paper](paper/AKSH-CheckThat2026-Task2.pdf), then the three English notebooks in order: [Approach 1](approach1/english/task2-english-approach1.ipynb), [Approach 2](approach2/english/task2-approach2-english.ipynb), [Approach 3](approach3/task2-approach3.ipynb). Finish with the [English grid search](gridsearch/task2-english-gridsearch.ipynb) and the [final English ensemble](ensemble/task2-english-ensemble-final.ipynb).

| Folder | What's inside |
|---|---|
| [`paper/`](paper) | The published paper (PDF) |
| [`approach1/`](approach1) | XLM-RoBERTa: training and scoring, one folder per language |
| [`approach2/`](approach2) | LLaMA-3.2-1B with QLoRA: training and scoring, one folder per language |
| [`approach3/`](approach3) | GPT-4o-mini zero-shot: one notebook covers all three languages |
| [`gridsearch/`](gridsearch) | Search for the ensemble weights, plus ensemble Recall@k |
| [`ensemble/`](ensemble) | Builds the final English test submission from the tuned weights |
| [`evaluation/`](evaluation) | Spanish and Arabic scoring, and a submission formatting script |
| [`data/`](data) | Test files, gold labels and baseline predictions from the organisers |

### Notebook by notebook

| Stage | English | Spanish | Arabic |
|---|---|---|---|
| Approach 1: train and predict | [notebook](approach1/english/task2-english-approach1.ipynb) | [notebook](approach1/spanish/spanish-train-task2-cross-encoder.ipynb) | [notebook](approach1/arabic/arabic-train-task2-cross-encoder.ipynb) |
| Approach 1: score | [notebook](approach1/english/task2-english-approach1-scorer.ipynb) | [notebook](approach1/spanish/approach1-spanish-scorer.ipynb) | [notebook](approach1/arabic/approach1-arabic-scorer.ipynb) |
| Approach 2: train and predict | [notebook](approach2/english/task2-approach2-english.ipynb) | [notebook](approach2/spanish/spanish-task2-supervised-fine-tuning.ipynb) | [notebook](approach2/arabic/arabic-task2-supervised-fine-tuning.ipynb) |
| Approach 2: score | [notebook](approach2/english/task2-approach2-english-validation.ipynb) | [notebook](approach2/spanish/approach2-spanish-scorer.ipynb) | [notebook](approach2/arabic/approach2-arabic-scorer.ipynb) |
| Approach 3: predict | [shared notebook](approach3/task2-approach3.ipynb) | same | same |
| Approach 3: score | [shared notebook](approach3/task2-approach3-scorer.ipynb) | same | same |
| Grid search | [notebook](gridsearch/task2-english-gridsearch.ipynb) | [notebook](gridsearch/task2-spanish-gridsearch.ipynb) | [notebook](gridsearch/task2-arabic-gridsearch.ipynb) |
| Final ensemble | [notebook](ensemble/task2-english-ensemble-final.ipynb) | – | – |

The Spanish LLaMA scorer reads [the saved predictions](approach2/spanish/predictions) in this repo, so you can run it without a GPU.

**In `evaluation/`:**
- [`task2-metrics-spanish-arabic.ipynb`](evaluation/task2-metrics-spanish-arabic.ipynb) scores Spanish and Arabic prediction files against the gold labels.
- [`placeholder-trace-script.ipynb`](evaluation/placeholder-trace-script.ipynb) fills the `Reasoning_traces` field with placeholder text of the right length, which the submission format needed (paper, section 4.6).

## Running the notebooks

The notebooks were run on Kaggle with T4 GPUs. To run them yourself:

1. **Get the data.** See [Data](#data).
2. **Update the paths.** Most notebooks read from `/kaggle/input/...`, so change these to your own locations.
3. **Install the packages:**
   ```bash
   pip install torch transformers datasets accelerate peft bitsandbytes rank_bm25 scikit-learn scipy pandas openai nest-asyncio
   ```
4. **Add your keys as Kaggle secrets:** `HF_TOKEN` for Approaches 1 and 2 (LLaMA also needs access approval on Hugging Face), and `OPENROUTER_API_KEY` for Approach 3.
5. **Run in this order:** Approach 1, Approach 2, Approach 3 (it uses Approach 1's scores), then the grid search and the final ensemble.

Trained model weights and the notebooks that ran each model on the hidden test set are not included.

## Data

The dataset belongs to the CheckThat! Lab organisers. The files in `data/` are unmodified copies from the [official repository](https://gitlab.com/checkthat_lab/clef2026-checkthat-lab/-/tree/main/task2), which also has the training and development files and a link to the English training set.

| Folder | Contents |
|---|---|
| [`data/test/`](data/test) | Hidden test sets without labels |
| [`data/test_gold/`](data/test_gold) | The same test sets with gold labels |
| [`data/organizer_baseline/`](data/organizer_baseline) | The organisers' example predictions on the English development set |

| Claims | Train | Development | Test |
|---|---|---|---|
| English | 6,400 | 1,600 | 2,558 |
| Spanish | 2,246 | 562 | 1,164 |
| Arabic | 2,608 | 652 | 511 |

## Citation

```bibtex
@inproceedings{raza2026aksh,
  author    = {Raza, Syed Hamza and Karim, Abdul and Alvi, Faisal and Samad, Abdul},
  title     = {{AKSH} at {CheckThat!} 2026: A Tri-Model Ensemble Approach for Fact-Checking Numerical Claims},
  booktitle = {Working Notes of the Conference and Labs of the Evaluation Forum (CLEF 2026)},
  series    = {CEUR Workshop Proceedings},
  volume    = {4283},
  pages     = {1192--1209},
  year      = {2026},
  url       = {https://ceur-ws.org/Vol-4283/paper79.pdf}
}
```

## Authors

Syed Hamza Raza, Abdul Karim, Faisal Alvi and Abdul Samad, Dhanani School of Science and Engineering, Habib University, Karachi, Pakistan.

The paper is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Thanks to the CheckThat! Lab organisers for the task, the data and the evaluation.
