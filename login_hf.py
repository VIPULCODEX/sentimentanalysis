"""
login_hf.py — Authenticate with Hugging Face Hub (Windows-friendly)

Run this script ONCE before running train.py:
    python login_hf.py

You need a Hugging Face Access Token with WRITE permission.
Get one at: https://huggingface.co/settings/tokens
"""

from huggingface_hub import login, whoami

print("\n" + "="*60)
print("  Hugging Face Authentication")
print("="*60)
print("\nGet your token at: https://huggingface.co/settings/tokens")
print("Make sure it has WRITE permission!\n")

token = input("Paste your HF token here: ").strip()

try:
    login(token=token, add_to_git_credential=False)
    user = whoami()
    print(f"\n✅  Successfully logged in as: {user['name']}")
    print(f"    Your model will be: {user['name']}/distilbert-imdb-sentiment")
    print("\nYou can now run: python train.py\n")
except Exception as e:
    print(f"\n❌  Login failed: {e}")
    print("    Make sure your token is correct and has WRITE permission.\n")
