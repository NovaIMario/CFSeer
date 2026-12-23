# CFSeer: notes for Claude

Predicts tags and difficulty of Codeforces problems (TF-IDF, logistic and linear regression). FastAPI; AlgoReady uses it. Live: https://cfseer.onrender.com/

## Commands
| Do | Command |
|---|---|
| install | `pip install -r requirements.txt` |
| run it locally | `uvicorn main:app --reload` |
| retrain the tags | `python train_tags.py` |
| retrain the ratings | `python train_ratings.py` |

## Where to start reading
- `README.md`; `main.py`: the service; `train_tags.py`, `train_ratings.py`: the models.

## Going live
Render deploys it.

## Watch out
- Newer, better versions of both models are in the repo CCCoach. Improve them there.
- The `.pkl` files are the trained models: only replace them after comparing results.
- AlgoReady calls `/predict-rating`: don't change its answer format.
- Keep the numbers in `README.md` true: measure again when you change what they describe.
- Never commit keys, passwords or `.env` files.
