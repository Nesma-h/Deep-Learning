<div align="center">

# 📰 AG News Topic Classification

**An NLP project comparing classical machine learning and recurrent neural networks for news classification.**

From raw news articles to an interactive Streamlit classifier.

![Python](https://img.shields.io/badge/Python-3.x-861041?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F39813?style=flat-square)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-861041?style=flat-square&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-F39813?style=flat-square&logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Best%20Test%20Accuracy-90.4%25-861041?style=flat-square)

**16,000 training articles · 7,600 test articles · 4 topics · 10 model configurations**

</div>

---

## Overview

AG News Topic Classification is a Natural Language Processing (NLP) project that automatically categorizes English news headlines and articles into four topics. It compares traditional text classification techniques with recurrent deep learning architectures using the same sampled training dataset and the full official test set.

The best-performing model, **TF-IDF + Linear SVM**, is used in an interactive Streamlit application that lets users classify their own news text, explore model decision scores, and inspect dataset and evaluation visualizations.

| Topic | Description |
| :--- | :--- |
| 🌍 **World** | International affairs, politics, and global events |
| ⚽ **Sports** | Matches, athletes, teams, and sporting events |
| 💼 **Business** | Companies, finance, markets, and the economy |
| 🔬 **Sci/Tech** | Science, technology, and innovation |

## Application Preview

### 01 — News Classification

Enter an English headline or a short news article, classify it with the trained model, and inspect the predicted topic, decision scores, or preprocessed text. The application also provides a built-in example and a clear button.

<p align="center">
  <img src="screenshots/classification.png" alt="Streamlit classifier with news input, Business prediction, and SVM decision scores" width="100%" />
</p>

> Decision scores are Linear SVM margins, not calibrated probabilities or confidence percentages.

### 02 — Model & Data Insights

Explore the Task 3 vs Task 4 accuracy comparison, confusion matrix, class distribution, article-length distribution, and the most frequent unigrams and bigrams. The screenshot below shows the confusion matrix and two dataset visualizations.

<p align="center">
  <img src="screenshots/insights.png" alt="Insights page showing confusion matrix, class balance, and words per article" width="100%" />
</p>

### 03 — Our Solution

An overview of the training dataset, best reported accuracy, and the five stages of the NLP workflow.

<p align="center">
  <img src="screenshots/solution.png" alt="Our solution page showing project metrics and five pipeline stages" width="100%" />
</p>

## Dataset

The project uses the **AG News** dataset, which is provided with official training and testing splits. The CSV files contain a class label, title, and description. Titles and descriptions are combined into a single text input, and class labels are mapped from 1–4 to 0–3.

| Dataset split | Articles | Articles per class |
| :--- | ---: | ---: |
| Full training set | 120,000 | 30,000 |
| Balanced training sample used in experiments | 16,000 | 4,000 |
| Official test set | 7,600 | 1,900 |

The notebook's initial training-data inspection reports zero missing values and zero duplicate combined texts. A balanced sample is selected with random seed `42` to keep training manageable. The recurrent models use a stratified 90/10 training/validation split of this sample (14,400 / 1,600 articles).

**Dataset source:** [AG News CSV files](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv).

## Methodology

### 1. Text Preprocessing

- Combine the news title and description.
- Decode HTML entities and convert text to lowercase.
- Remove URLs, HTML remnants, punctuation, numbers, and other non-letter characters.
- Remove English stopwords and single-character tokens.
- Apply WordNet lemmatization.

### 2. Task 3 — Classical Machine Learning

Two text vectorization techniques are evaluated: **CountVectorizer** and **TF-IDF**. Both use unigrams and bigrams (`ngram_range=(1, 2)`) with `min_df=2`. Each vectorizer is paired with three classifiers, resulting in six configurations:

| Feature extraction | Classifiers |
| :--- | :--- |
| CountVectorizer | Logistic Regression, Linear SVM, Multinomial Naive Bayes |
| TF-IDF | Logistic Regression, Linear SVM, Multinomial Naive Bayes |

Hyperparameter tuning uses `GridSearchCV` with three-fold stratified cross-validation and macro F1 as the selection metric. The best model is TF-IDF + Linear SVM (`C=0.5`).

### 3. Task 4 — Deep Learning

Four recurrent architectures are evaluated: **Simple RNN, LSTM, GRU, and Bidirectional LSTM (BiLSTM)**. A Keras `TextVectorization` layer learns the vocabulary from the neural training split only and converts cleaned text into fixed-length integer sequences.

| Setting | Value |
| :--- | :--- |
| Vocabulary size | 20,000 |
| Sequence length | 46 tokens (99th percentile of training lengths) |
| Embedding dimension | 64 |
| Recurrent units | 64 |
| Hidden dense layer | 32 units, ReLU |
| Dropout | 0.5 and 0.3 |
| Output | 4 units, softmax |
| Optimizer | Adam |
| Loss | Sparse categorical cross-entropy |
| Maximum epochs / batch size | 6 / 64 |
| Early stopping | Validation loss, patience 2, restore best weights |

All four networks share the same general architecture, with only the recurrent layer changed. Embeddings are learned from scratch.

### 4. Evaluation

All model configurations are evaluated on the full 7,600-article test set using accuracy, macro precision, macro recall, macro F1, and confusion matrices. The notebook also records training/tuning time and visualizes neural training and validation curves.

## Experimental Results

The following results are transcribed from the saved evaluation table in [`AG_News_Topic_Classification.ipynb`](AG_News_Topic_Classification.ipynb), sorted by macro F1. Scores are rounded to three decimal places, as displayed in the notebook.

| Task | Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Time (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 3 | **TF-IDF + Linear SVM** | **0.904** | **0.904** | **0.904** | **0.904** | 8.4 |
| 3 | TF-IDF + Logistic Regression | 0.901 | 0.901 | 0.901 | 0.901 | 33.7 |
| 3 | TF-IDF + Naive Bayes | 0.897 | 0.897 | 0.897 | 0.897 | 6.3 |
| 3 | CountVectorizer + Naive Bayes | 0.896 | 0.895 | 0.896 | 0.895 | 8.3 |
| 3 | CountVectorizer + Linear SVM | 0.890 | 0.890 | 0.890 | 0.890 | 12.5 |
| 3 | CountVectorizer + Logistic Regression | 0.889 | 0.889 | 0.889 | 0.889 | 25.7 |
| 4 | **BiLSTM** | **0.877** | **0.880** | **0.877** | **0.877** | 11.3 |
| 4 | LSTM | 0.873 | 0.874 | 0.873 | 0.872 | 13.5 |
| 4 | RNN | 0.864 | 0.865 | 0.864 | 0.864 | 20.9 |
| 4 | GRU | 0.863 | 0.864 | 0.863 | 0.862 | 6.7 |

The recorded times are specific to the notebook's execution environment and are not hardware-independent benchmarks.

### Key Findings

- **Best overall model:** TF-IDF + Linear SVM achieves **90.4% accuracy** and a macro F1 of **0.904**.
- **Best recurrent model:** BiLSTM achieves **87.7% accuracy** and a macro F1 of **0.877**.
- Classical models outperform the recurrent networks in this experiment, suggesting that distinctive keywords and bigrams are effective features for this dataset and training sample.
- Sports is the easiest topic for the best model (class F1 of 0.96); Business and Sci/Tech are more difficult to distinguish.

> **Reproducibility note:** The notebook's saved evaluation table is the source of truth for these results. Some neural-network values in the existing Streamlit comparison chart and the notebook's closing narrative differ from that table. The Streamlit app retrains the selected SVM when its resource cache is empty; the comparison chart is a static summary, while its SVM confusion matrix is computed at runtime.

## Project Workflow

```mermaid
flowchart TD
    A[AG News Dataset] --> B[Exploratory Data Analysis]
    B --> C[Text Preprocessing]
    C --> D[Task 3: Count and TF-IDF]
    C --> E[Task 4: Tokenization and Padding]
    D --> F[LR / Linear SVM / Naive Bayes]
    E --> G[RNN / LSTM / GRU / BiLSTM]
    F --> H[Evaluation on Official Test Set]
    G --> H
    H --> I[Best Model: TF-IDF + Linear SVM]
    I --> J[Streamlit Classifier]
    classDef main fill:#F6D0DA,stroke:#861041,color:#2B1B22;
    classDef best fill:#861041,stroke:#861041,color:#FFFFFF;
    classDef branch fill:#F39813,stroke:#861041,color:#2B1B22;
    class A,B,C,H main;
    class D,E,F,G branch;
    class I,J best;
```

## Tech Stack

| Technology | Purpose |
| :--- | :--- |
| Python | Core programming language |
| Pandas & NumPy | Data handling and numerical operations |
| NLTK | Stopword removal and lemmatization |
| scikit-learn | Vectorization, classical models, tuning, evaluation |
| TensorFlow / Keras | Recurrent neural networks |
| Matplotlib & Seaborn | Notebook charts and evaluation visualizations |
| Streamlit | Interactive classification application |
| Altair | Interactive charts in the application |
| HTML & CSS | Custom styling, layout, and animations |

## Repository Structure

```text
AG-News-Topic-Classification-NLP/
├── AG_News_Topic_Classification.ipynb   # Experiments, training and evaluation
├── app.py                             # Streamlit application
├── README.md                          # Project documentation
└── screenshots/
        ├── classification.png
        ├── insights.png
        └── solution.png
```

## Getting Started

### Run the Streamlit Application

Open a terminal in the project directory. Create a virtual environment if desired, then install the application's dependencies:

```bash
python -m pip install streamlit altair pandas nltk scikit-learn
```

Start the application:

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`). On the first run, the app downloads the AG News CSV files and NLTK resources, trains the TF-IDF + Linear SVM model, and computes the dataset insights. An internet connection is required for these initial downloads. The model and insights are cached for subsequent interactions.

### Run the Notebook

Open [`AG_News_Topic_Classification.ipynb`](AG_News_Topic_Classification.ipynb) in Google Colab or Jupyter Notebook. For a local Jupyter environment, install the experiment dependencies:

```bash
python -m pip install notebook numpy pandas matplotlib seaborn nltk scikit-learn tensorflow
jupyter notebook AG_News_Topic_Classification.ipynb
```

Run all cells in order. A GPU is optional but can accelerate recurrent-model training. The notebook sets random seed `42`; results may still vary with hardware and software versions.

## Scope & Limitations

- The classifier is designed for English text and predicts one of four fixed AG News topics.
- The experiments use a balanced 16,000-article subset rather than the entire training set.
- The Streamlit app uses Linear SVM decision margins, not calibrated probabilities.
- The trained model is rebuilt on an uncached application run rather than loaded from a serialized model artifact.

---

<div align="center">

**AG News Topic Classification** · NLP Course Project

Classical Machine Learning × Deep Learning × Interactive Visualization

</div>
