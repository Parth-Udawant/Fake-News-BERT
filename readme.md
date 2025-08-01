
# 📰 Fake News Detection using BERT

A binary classification system that detects whether a news article is **real** or **fake** using a fine-tuned BERT model. Built with PyTorch and HuggingFace Transformers.

## 🚀 Project Overview

Fake news detection is critical for ensuring the integrity of information shared online. This project uses the **BERT-base-uncased** model fine-tuned on the [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset).

## 🧠 Technologies Used

- BERT (base-uncased) via 🤗 Transformers
- PyTorch & Torch DataLoaders
- Tokenization & Attention Masking
- Training on CUDA-enabled GPU
- Evaluation using Sklearn Metrics

## 📦 How to Run
   ```bash
   git clone https://github.com/parthudawant/Fake-News-BERT.git
   cd fake-news-bert
   pip install torch transformers pandas scikit-learn tqdm
   Download the dataset and place `True.csv` and `Fake.csv` inside a `data/` directory.
   python train.py
   ```
   ## 👨‍💻 Author

**Parth Udawant**  
📫 [Instagram](https://instagram.com/theidealcoder)  
💼 [GitHub](https://github.com/Parth-Udawant)