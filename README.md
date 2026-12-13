# Context-Aware Sarcasm Detection: Leveraging Conversational Structure and Graded Annotations with Transformer Models

MSc Individual Research Project (7005SCN), School of Science, College of Engineering, Environment and Computing, Coventry University. Academic year 2025/26.

**Author:** Manideep (16878460)


**Supervisor:** Amin Noroozi Fakhabi`

## Quick links

| Resource | Link |
|---|---|
| Google Colab notebook | https://colab.research.google.com/drive/1V9LkyktgkQmsd2M-3iDQNDGGbANVGRFI?usp=sharing|
| Dataset (Hugging Face) | [Dalilame/Multi-Sarcasm](https://huggingface.co/datasets/Dalilame/Multi-Sarcasm) |

---

## 1. Project purpose

Sarcasm is hard for NLP systems because the intended meaning often depends on the conversation around a message, not on its literal words. This project builds and compares transformer models for **graded sarcasm detection** (non-sarcastic / mild / strong) and tests whether adding the **parent comment** as context improves results.

**Aim:** To develop and evaluate transformer-based models for detecting graded sarcasm using conversational context, comparing context-aware against context-free classification approaches. 

**Objectives**

•	To critically review existing research on sarcasm detection, comparing context-free and context-aware approaches in natural language processing. 

•	To preprocess and prepare the Multi-Sarcasm dataset's conversational parent-reply pairs, addressing class imbalance across graded sarcasm annotation levels. 

•	To develop and compare transformer-based models (BERT, RoBERTa) using context-free versus context-aware input representations for sarcasm classification. 

•	To evaluate and compare model performance across graded and binary sarcasm classification tasks, identifying the contribution of conversational context. 

•	To analyse linguistic and contextual features that most influence model predictions, using attention visualisation or SHAP explainability techniques. 


**Research questions**
1.	Does incorporating conversational context (parent comment plus reply) improve transformer-based sarcasm detection accuracy compared to context-free classification approaches? 

2.	How well do transformer models perform across different graded sarcasm intensity levels compared to traditional binary sarcasm classification? 

3.	Which linguistic and contextual features do explainability techniques identify as most influential in detecting graded, context-dependent sarcasm? 


### Method
- **Design:** quantitative, experimental, using secondary data.
- **Models:** `bert-base-uncased` and `roberta-base` (Hugging Face Transformers).
- **Input modes:**
  - *Context-free:* the reply only.
  - *Context-aware:* the parent and reply as a sentence pair (`Parent comment: ... Reply: ...`).
- **Tasks:** graded (3-class) and dedicated binary (2-class). That gives 2 models x 2 modes x 2 tasks = 8 experiments.
- **Leakage-safe split:** `StratifiedGroupKFold`, grouped by `parent_comment`, so replies to the same parent never appear in different splits (about 71% train / 14% validation / 14% test).
- **Imbalance handling:** class-weighted cross-entropy loss, with weights computed from the training set only.
- **Evaluation:** accuracy, macro-precision, macro-recall, macro-F1, confusion matrices, ROC-AUC, and MAE for graded predictions.
- **Explainability:** SHAP word-level attributions (parent vs reply share) and last-layer attention from the `[CLS]` token.

### Main findings
- Context-aware models beat their context-free counterparts on the reported aggregate metrics.
- **Context-aware RoBERTa was best:** graded accuracy 0.8068, macro-F1 **0.8051**, lowest MAE **0.1970**.
- Context-free BERT: accuracy 0.7200, macro-F1 0.7035. Context-aware BERT: macro-F1 0.7762.
- Macro-F1 gain from context: +0.0726 (BERT) and +0.0486 (RoBERTa).
- MAE fell with context: BERT 0.2960 to 0.2210, RoBERTa 0.2501 to 0.1970.
- Per-class F1 for context-aware RoBERTa: non-sarcastic 0.9223, mild 0.8386, **strong 0.6543** (strong sarcasm is the hardest class).
- Binary: dedicated context-aware RoBERTa reached accuracy 0.9810 and macro-F1 0.9648, against 0.9534 for the collapsed graded model.

---

## 2. Repository structure

```
.
├── README.md
├── Sarcasm_Detection_Manideep_Code_File.ipynb  
```

The notebook runs in this order: setup, dataset loading, cleaning, exploratory analysis, leak-free split, training (graded then binary), evaluation, comparison, error analysis, explainability, summary.

---

## 3. Software requirements and dependencies

**Environment:** Google Colab with a GPU runtime (T4 or better). 

**Python packages** (installed by the first notebook cell with `pip`):

| Package | Used for |
|---|---|
| `transformers`, `accelerate` | BERT / RoBERTa fine-tuning (`Trainer`) |
| `datasets`, `huggingface_hub` | Loading the dataset and Hugging Face login |
| `torch` (pre-installed on Colab) | Deep learning backend |
| `scikit-learn`, `scipy` | Metrics, grouped splits, class weights, statistical tests |
| `pandas`, `numpy` | Data handling |
| `matplotlib`, `wordcloud` | Plots and word clouds |
| `shap` | Explainability |

---

## 4. Installation and configuration

1. **Hugging Face access** (the dataset is gated):
   - Create a account at [huggingface.co](https://huggingface.co).
   - Open the [dataset page](https://huggingface.co/datasets/Dalilame/Multi-Sarcasm), log in, and click to accept the conditions (one time).
   - Create a **Read** token at *Settings > Access Tokens*.
4. Settings are in one place, the configuration cell in Section 1 of the notebook:

| Setting | Default | Meaning |
|---|---|---|
| `MODELS` | `bert-base-uncased`, `roberta-base` | Models compared |
| `MODES` | `free`, `context` | Context-free and context-aware inputs |
| `MAX_LEN` | 256 | Max tokens per input |
| `EPOCHS` | 3 | Training epochs |
| `LR` | 2e-5 | Learning rate |
| `TRAIN_BS` / `EVAL_BS` | 16 / 32 | Batch sizes |
| `WEIGHT_DECAY` | 0.01 | Weight decay |
| `SEEDS` / `SPLIT_SEED` | `[42]` / 42 | Random seeds |
| `USE_CLASS_WEIGHTS` | `True` | Weighted loss for class imbalance |
| `RUN_BINARY` | `True` | Run the binary experiments |
| `EXPLAIN_N_PER_CLASS` | 15 | Samples per class for SHAP |

---

## 5. Running the work

1. Run the notebook from top to bottom (**Runtime > Run all**).
2. When the Hugging Face login widget appears in Section 2, paste the token.
3. Wait for training. Each of the 8 experiments is skipped automatically if its result file already exists, so the run can continue after a Colab disconnect.

---

## 6. Testing and checking the results

- **Built-in checks:** the notebook has assertions after cleaning (no missing values, no empty text, labels only 0/1/2), a parent-comment overlap check between train, validation and test, and a SHAP input-consistency check. A failed check stops the run with an error.
- **Quick test run:** set `RUN_BINARY = False`, `EPOCHS = 1` and lower `EXPLAIN_N_PER_CLASS` in the configuration cell. This finishes much faster, though the scores will be lower.
- **Out of memory:** lower `TRAIN_BS` (for example to 8) or `MAX_LEN`.
- **Reproducing the reported numbers:** keep the default settings (seed 42). Full results are in `results/graded_summary_table.csv` and `results/all_runs_metrics.csv`.

---

## 7. Dataset and sample input

**Multi-Sarcasm** (`Dalilame/Multi-Sarcasm`): [https://huggingface.co/datasets/Dalilame/Multi-Sarcasm](https://huggingface.co/datasets/Dalilame/Multi-Sarcasm)

- 23,715 parent-reply pairs of English conversational text from Reddit and chatbot dialogues.
- Labels were re-annotated with LLM-assisted pre-annotation followed by human validation.

| Column | Meaning |
|---|---|
| `comment` | The target reply |
| `parent_comment` | The comment it replies to (context) |
| `label` | Binary label: 0 = non-sarcastic, 1 = sarcastic |
| `sarcasm_level` | Graded label: 0 = none, 1 = mild, 2 = strong |

**Sample input** (made-up example, only to show the format; it is not a row from the dataset):

| Field | Value |
|---|---|
| `parent_comment` | The train was cancelled again this morning. |
| `comment` | Great, I love starting my day with a long walk. |
| `sarcasm_level` | 1 or 2 (mild or strong, decided by the annotators) |

How the same pair is fed to the models:

- **Context-free:** `Great, I love starting my day with a long walk.`
- **Context-aware:** `Parent comment: The train was cancelled again this morning. Reply: Great, I love starting my day with a long walk.`

---

## 8. Known limitations

- Single random seed and a single train/validation/test split, so small differences between models should be read cautiously.
- Limited hyperparameter tuning, because of Colab GPU and session limits.
- SHAP was run on a small sample and only for one model (RoBERTa). The influential words were mostly topical rather than rhetorical.
- Sarcasm labels are subjective, and strong sarcasm remains the hardest class (F1 0.6543).
- Results depend on the Multi-Sarcasm dataset (English, Reddit and chatbot text) and may not carry over to other platforms or languages.
- Training takes a long time without a GPU.

---

## 9. Third-party resources and licensing

| Resource | Use | License / terms |
|---|---|---|
| Multi-Sarcasm dataset (Mekhzoumi et al., 2026) | Training and evaluation data | CC BY 4.0, gated: access needs Hugging Face login and acceptance of the dataset conditions |
| `bert-base-uncased` | Pre-trained model | Apache 2.0 (see the model page on Hugging Face) |
| `roberta-base` | Pre-trained model | MIT (see the model page on Hugging Face) |
| Hugging Face Transformers, PyTorch, scikit-learn, SHAP and other libraries | Code dependencies | Open-source licenses of the respective projects |

The dataset is not redistributed in this repository. It is downloaded from Hugging Face at run time.

**Citation (dataset):** Mekhzoumi, D. et al. (2026). *Multi-Sarcasm and ConSarcasm: A Contextual Dataset and Hybrid Model for Fine-Grained Sarcasm Detection.* Multimedia Tools and Applications. DOI: 
https://doi.org/10.1007/s11042-026-21511-3 


