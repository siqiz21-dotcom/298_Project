## Steam Recommendation Experiments

This project uses the Steam Video Game and Bundle dataset to build two user-item interaction graphs: **played** and **recommended**.

It trains and compares the following models on these graphs:
- LightGCN
- NGCF
- FM
- User-based Collaborative Filtering

Quantitative experiments are included for model comparison.

## Project Structure

- `train.py`: training and evaluation entry point.
- `data/filter.py`: filtering and ID remapping.
- `data/process_gcn.py`: extraction of valid `recommend` and `play` interactions.

## Data Preparation

The data pipeline has two stages: filtering and preprocessing.

If you want to reproduce the full preprocessing pipeline, download the raw Steam dataset from:
https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data

Then run the processing scripts in order:
1. `data/filter.py`
2. `data/process_gcn.py`

The repository also includes a preprocessed file:
- `lightgcn_recom_train.pkl`

## Training and Evaluation

Run the training script:

```bash
python train.py
```

This command trains models on the user-item interaction graphs and reports evaluation results.

## Citation

```bibtex
@inproceedings{pathak2017steam,
  author    = {Pathak, Apurva and Gupta, Kshitiz and McAuley, Julian},
  title     = {Generating and Personalizing Bundle Recommendations on Steam},
  year      = {2017},
  isbn      = {9781450350228},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  url       = {https://doi.org/10.1145/3077136.3080724},
  doi       = {10.1145/3077136.3080724},
  booktitle = {Proceedings of the 40th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages     = {1073--1076},
  numpages  = {4},
  keywords  = {steam bundle, matrix factorization, collaborative filtering, bpr},
  location  = {Shinjuku, Tokyo, Japan},
  series    = {SIGIR '17}
}
```