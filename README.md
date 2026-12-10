# ShopLearn (Lab 08)

CLI tool for tabular Q-learning and policy comparison on the inventory shop MDP (`lab08_core.py`), with checkpoint save/resume support (`gamma = 0.95`).

## Setup (Python 3.12)

```bash
git clone [https://github.com/karinainamkhodzhayeva-sh/lab-08-AI-course.git](https://github.com/karinainamkhodzhayeva-sh/lab-08-AI-course.git)
cd lab-08-AI-course
python -m pip install -r requirements.txt

python -m unittest discover -s tests -v

python -m shoplearn train --fee 200 --days 50 --seed 7 --out ckpt.json
python -m shoplearn train --fee 200 --days 50 --seed 7 --out ckpt2.json --resume ckpt.json

python -m shoplearn evaluate ckpt2.json

python -m shoplearn compare --fee 200 --days 50 --n-seeds 2
```
