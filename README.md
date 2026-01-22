
# Russian Legal Text Vagueness Classification

This repository contains code (and, optionally, data) for detecting **adjectivial vagueness** in Russian legal and official documents.  
We experiment with classic machine‑learning models (TF‑IDF + classifiers) to automatically classify sentences as **vague** or **non‑vague** in the legal sense.

> Task: given a Russian sentence from a legal / official‑business text, predict whether it contains semantic uncertainty that affects the interpretation of the norm.

---

## 1. Dataset

The experiments are based on a **manually annotated Russian‑language dataset** of legal and official‑business sentences.

- **Total sentences:** 7 675  
- **Sources:**
  - **CorCodex** corpus of legal texts (282 normative documents, ≈ 3.2M tokens)  
    – federal laws, codes, government decrees, etc.
  - A user‑defined subcorpus of official‑business texts from the **Russian National Corpus (RNC / НКРЯ, ruscorpora.ru)**.
- **Annotation:**
  - Performed by a team of linguists and legal experts in **2023–2024**.
  - Each sentence is assigned a binary label:
    - `0` — no uncertainty
    - `1` — contains semantic uncertainty
  - A sentence is labeled as **uncertain (1)** if at least one semantic component is underdetermined and this affects the interpretation of the legal provision as a whole.

**Class distribution**

- Label `0` (no uncertainty): **3 853** sentences – **50.2%**
- Label `1` (has uncertainty): **3 822** sentences – **49.8%**

The dataset is therefore **balanced**.

**Examples**

- (2a) `Заполненные аммиаком дефектные цистерны должны быть срочно слиты.` → **[1]**  
  (contains uncertainty: scope and reference of “defective” and “filled with ammonia” are ambiguous)
- (2b) `Если ранее имели другие фамилию, имя, отчество, укажите их.` → **[0]**  
  (no relevant semantic uncertainty for legal interpretation)

> **Note on licensing.**  
> The original texts from **CorCodex** and the **Russian National Corpus** will be distributed later.  

---

## 2. Task and Labels

The core task is **binary sentence classification**:

- **Input:** one Russian sentence from a legal / official‑business document.
- **Output:**  
  - `0` — *no* semantic vagueness; meaning is sufficiently determined.  
  - `1` — *yes* vague: at least one crucial semantic component is underdetermined; interpretation of the norm depends on how it is resolved.

The goal is to support research on **legal vagueness** and to build baseline models for further work with modern deep‑learning architectures.

---

## 3. Preprocessing

The following preprocessing pipeline is used:

1. **Tokenization** of sentences.
2. **Stop‑word removal** using the [Stopwords‑iso](https://github.com/stopwords-iso/stopwords-ru) list for Russian:
   - Original list size: **539** stop words.
   - We manually filtered out items that may themselves mark uncertainty, e.g. Russian words like `к`, `около`, `чем`, etc.
3. **No lemmatization**:
   - We intentionally keep surface word forms because morphological features (e.g. synthetic comparative/superlative forms of adjectives) can be informative for detecting uncertainty.
4. **Vectorization** with **TF‑IDF** over tokens.
5. **Dimensionality reduction**:
   - We apply **Truncated SVD** (LSA) to reduce TF‑IDF vectors to **300 components**, preserving the most informative latent dimensions while reducing sparsity.

---

## 4. Models

We evaluate a set of classic machine‑learning classifiers, divided into:

### 4.1. Base classifiers

- **Naïve Bayes**
- **Logistic Regression**
- **Support Vector Machine (SVM / SVC)**
- **Random Forest**
- **XGBoost**

All models are trained on TF‑IDF (+ SVD) features.

### 4.2. Ensemble methods

#### Soft Voting Classifier

Soft Voting combines several base models by averaging their predicted class probabilities:

- Base learners: **Logistic Regression**, **Random Forest**, **XGBoost**, **SVM**.
- The predicted class is:

\[
y = \arg\max_k \sum_{i=1}^N P_{ik}
\]

where:

- \( y \) — predicted class  
- \( N \) — number of models  
- \( k \in \{0, 1\} \) — class index  
- \( P_{ik} \) — probability assigned by model \( i \) to class \( k \).

#### Stacking Classifier

Stacking is a **two‑level** ensemble:

- **Level 1 (base models):** Random Forest, XGBoost, SVM.  
  Each model outputs class probabilities for each sentence.
- **Level 2 (meta‑model):** Logistic Regression.  
  - The input features are the concatenated probability outputs from level‑1 models on a validation set.
  - The meta‑model learns to optimally combine these outputs.

The probability of class `1` is modeled as:

\[
P(y = 1) = \sigma(w_0 + w_1 P_{1,1} + w_2 P_{2,1} + \dots + w_N P_{N,1})
\]

where:

- \( \sigma \) — the sigmoid function  
- \( P_{i,1} \) — probability of class `1` from model \( i \)  
- \( w_0, w_1, \dots, w_N \) — parameters of the meta‑model.

---

## 5. Results

Evaluation is performed using four standard metrics:

- **Precision** (class 1)  
- **Recall** (class 1)  
- **F1‑score** (class 1)  
- **Accuracy** (overall)

### 5.1. Summary table

| Model              | Precision (1) | Recall (1) | F1 (1) | Accuracy |
|--------------------|--------------|-----------:|-------:|---------:|
| SVC                | 0.87         | 0.89       | 0.86   | 0.88     |
| Logistic Regression| 0.79         | 0.80       | 0.78   | 0.79     |
| XGBoost            | 0.87         | 0.89       | 0.85   | 0.88     |
| Random Forest      | 0.88         | 0.87       | 0.76   | 0.87     |
| Naïve Bayes        | 0.66         | 0.79       | 0.69   | 0.68     |
| Voting Classifier  | 0.87         | 0.89       | 0.86   | 0.88     |
| **Stacking**       | **0.89**     | **0.88**   | **0.88** | **0.88** |

### 5.2. Interpretation

- **Stacking Classifier** achieves the **best F1‑score (0.88)** with balanced precision (0.89) and recall (0.88).  
  This indicates a strong ability to correctly detect uncertain sentences without sacrificing recall.
- **SVM**, **XGBoost**, and the **Voting Classifier** reach very close performance (F1 ≈ 0.85–0.87), confirming the robustness of models with flexible decision boundaries and ensemble structures.
- **Random Forest** shows high precision (0.88) but a lower F1‑score (0.76), suggesting it **misses** more uncertain sentences (lower sensitivity).
- **Logistic Regression** yields moderate results (F1 = 0.78), which is expected from a linear model with limited capacity to capture complex lexical patterns.
- **Naïve Bayes** performs worst (F1 = 0.69), likely due to its inability to model rich contextual dependencies important for legal ambiguity.
