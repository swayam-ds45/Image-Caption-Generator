# 🖼️ Image Captioning using CNN + LSTM

> Automatically generate natural language descriptions for images using a deep learning model that combines **Xception (CNN encoder)** for visual feature extraction and an **LSTM decoder** for text generation — trained on the **Flickr8k** dataset.

---

## 📸 Sample Output

| Image | Generated Caption |
|---|---|
| Dog playing in grass | `dog is running through the grass` |
| Kids at playground | `two children are playing outside` |
| Person on bicycle | `man is riding bicycle on road` |

---

## 🏗️ Model Architecture

```
Input Image (any size)
        │
  Resize to 299×299
        │
  ┌─────▼──────────────────┐
  │   Xception CNN          │  ← Pre-trained on ImageNet
  │   (include_top=False)   │
  │   pooling = 'avg'       │
  └─────────────────────────┘
        │
   2048-d feature vector
        │
   Dense(256) + Dropout(0.5)
        │
        ├────────────────────────────────────┐
        │                                    │
   Image features                    Caption tokens
                                  Embedding(256, mask_zero=True)
                                  Dropout(0.5)
                                  LSTM(256, use_cudnn=False)
                                            │
                                    ──── Add() ────
                                            │
                                      Dense(256, ReLU)
                                            │
                               Dense(vocab_size, Softmax)
                                            │
                                     Predicted word
```

---

## 📁 Project Structure

```
image-captioning/
│
├── imagecaption.ipynb          # Main training notebook (Google Colab)
├── app.py                      # Gradio web app for deployment
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── .gitignore                  # Excludes large files from git
```

> ⚠️ The following files are **generated after training** and are NOT in the repo (too large for GitHub):
> - `image_captioning_model.keras` — trained model weights
> - `vocab.pkl` — vocabulary mappings
> - `training_history.pkl` — loss history
> - `flickr8k_dataset/` — dataset images and captions

---

## 📊 Dataset

| Property | Value |
|---|---|
| Name | Flickr8k |
| Total images | 8,000 |
| Captions per image | 5 |
| Total captions | 40,000 |
| Train / Test split | 80% / 20% |
| Source | [Kaggle — Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k) |

---

## ⚙️ Training Configuration

| Hyperparameter | Value |
|---|---|
| Epochs | 20 |
| Batch size | 32 |
| Optimizer | Adam |
| Loss function | Categorical cross-entropy |
| Embedding dimension | 256 |
| LSTM units | 256 |
| Dropout rate | 0.5 |
| Min word frequency | 10 |
| Feature vector size | 2048 (Xception output) |
| Image input size | 299 × 299 |

---

## 🚀 How to Run

### Option 1 — Google Colab (recommended)

1. Open `imagecaption.ipynb` in [Google Colab](https://colab.research.google.com/)
2. Upload your `archive.zip` (Flickr8k dataset) to the Colab environment
3. Click **Runtime → Run all**
4. After training completes, download `image_captioning_model.keras` and `vocab.pkl`

### Option 2 — Run the web app locally(Not done now , After End sem i will learn more about deployment and it should be done.)

```bash
# 1. Clone the repo
git clone https://github.com/swayam/image-captioning.git
cd image-captioning

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place these two files in the project folder (download from Colab):
#    - image_captioning_model.keras
#    - vocab.pkl

# 4. Launch the web app
python app.py
# Opens at → http://localhost:7860
```

---

## 🔄 Pipeline Steps

| Step | Description |
|---|---|
| 1️⃣ Extract dataset | Unzip Flickr8k archive |
| 2️⃣ Parse captions | Read `captions.txt`, map image → list of captions |
| 3️⃣ Clean captions | Lowercase, remove punctuation, filter single chars |
| 4️⃣ Build vocabulary | Count word frequencies, filter min count ≥ 10 |
| 5️⃣ Tokenise | Add `startseq` / `endseq` tokens, build `word_to_idx` maps |
| 6️⃣ Extract features | Run all images through Xception → 2048-d vectors |
| 7️⃣ Train/test split | 80% train, 20% test (random_state=42) |
| 8️⃣ Data generator | Yields `(image_feat, partial_caption) → next_word` batches |
| 9️⃣ Train model | CNN-LSTM model for 20 epochs |
| 🔟 Save & evaluate | Save model + vocab, generate captions for test images |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Feature extractor | Xception (Keras, ImageNet weights) |
| Sequence model | LSTM (TensorFlow / Keras) |
| Web interface | Gradio |
| Language | Python 3.10+ |
| Training platform | Google Colab (T4 GPU) |
| Deep learning framework | TensorFlow 2.15 |

---

## 📦 Dependencies

```
tensorflow==2.15.0
numpy
matplotlib
scikit-learn
Pillow
gradio>=4.0.0
```

Install with:
```bash
pip install -r requirements.txt
```

---

## 📈 How Caption Generation Works (Inference)

```
1. Load image → resize to 299×299
2. Pass through Xception → get 2048-d feature vector
3. Start with in_text = "startseq"
4. Loop:
   a. Convert current words → integer sequence
   b. Pad sequence to max_caption_length
   c. Predict next word probability distribution
   d. Pick word with highest probability (argmax)
   e. Append word to in_text
   f. Stop if word == "endseq" or max length reached
5. Remove "startseq" → return final caption
```

---

## 🗂️ Key Files Explained

### `imagecaption.ipynb`
The complete end-to-end training notebook. Contains all steps from dataset loading to model evaluation. Designed to run on Google Colab with a GPU runtime.

### `app.py`
A Gradio web application that loads the trained model and vocabulary, accepts an uploaded image, and returns a generated caption. Suitable for deployment on Hugging Face Spaces.

### `requirements.txt`
Lists all Python package dependencies needed to run the project.

---

## ⚠️ Important Notes

- The **dataset is not included** in this repo. Download from [Kaggle](https://www.kaggle.com/datasets/adityajn105/flickr8k) and rename to `archive.zip`
- The **model weights** (`image_captioning_model.keras`) are not included due to file size. Train using the notebook or request them via email
- Always run **Runtime → Run all** after a Colab session restart — variables don't persist between sessions
- Training takes approximately **30–60 minutes** on a Colab T4 GPU

---

## 👤 Author

**Swayam Agarwal**
B.Tech Computer Engineering — Silicon University, Bhubaneswar (2023–2027)

| | |
|---|---|
| 📧 Email | swayamagarwal26@gmail.com |
| 💼 LinkedIn | [linkedin.com/in/swayam](https://linkedin.com/in/swayam) |
| 🐙 GitHub | [github.com/swayam](https://github.com/swayam) |

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.

---

## 🙏 Acknowledgements

- [Flickr8k Dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k) — Hodosh et al.
- [Xception](https://arxiv.org/abs/1610.02357) — François Chollet, Google
- [Show and Tell](https://arxiv.org/abs/1411.4555) — Vinyals et al. (inspiration for this architecture)
- Google Colab for free GPU access
