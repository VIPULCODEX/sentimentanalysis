# IMDB Sentiment Analysis Fine-tuning & Deployment

This project fine-tunes a **DistilBERT** transformer model on the IMDB sentiment dataset and automates the deployment to the **Hugging Face Model Hub**.

## 🚀 Features
- **Fine-tuning**: Uses `transformers` and `datasets` to train on 50k IMDB reviews.
- **Auto-Upload**: Pushes the model, tokenizer, and model card directly to Hugging Face.
- **Inference**: Includes a script to test the deployed model from the Hub.
- **Windows-Friendly**: Security-focused login helper for local environments.

## 🛠️ Setup
1. **Clone the repo**:
   ```bash
   git clone <your-repo-url>
   cd <repo-name>
   ```
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Authenticate with Hugging Face**:
   Run the login script and paste your [write-access token](https://huggingface.co/settings/tokens):
   ```bash
   python login_hf.py
   ```

## 🚄 Usage
### Training & Deployment
```bash
python train.py
```
This script will:
1. Download the IMDB dataset.
2. Fine-tune `distilbert-base-uncased`.
3. Push everything to your HF repository.

### Inference (Live Demo)
Test your deployed model:
```bash
python predict.py
```

## 📂 Project Structure
- `train.py`: Full fine-tuning & deployment pipeline.
- `predict.py`: Interactive inference script.
- `login_hf.py`: Helper script for secure authentication.
- `requirements.txt`: Project dependencies.
