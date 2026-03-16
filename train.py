import pandas as pd
import pickle
from libreco.data import random_split, DatasetPure
from libreco.algorithms import LightGCN,FM,ItemCF,UserCF,NGCF,SVD
from libreco.evaluation import evaluate

with open("./data/lightgcn_recom_train.pkl", "rb") as f:
    data = pickle.load(f)

interactions = data["interactions"]
df = pd.DataFrame(interactions, columns=["user", "item"])
df["label"] = 1  # implicit feedback

print(df.head())
train_data, eval_data, test_data = random_split(df, multi_ratios=[0.8, 0.1, 0.1])
train_data, data_info = DatasetPure.build_trainset(train_data)
eval_data = DatasetPure.build_evalset(eval_data)
test_data = DatasetPure.build_testset(test_data)

print(data_info)
models = {
    "LightGCN": LightGCN(
        task="ranking",
        data_info=data_info,
        embed_size=32,
        n_epochs=15,
        lr=0.001,
        batch_size=8000,
        device="cuda"
    ),
    "FM": FM(
        task="ranking",
        data_info=data_info,
        embed_size=32,
        n_epochs=6,
        lr=0.001,
        batch_size=8000,
    ),

    "UserCF": UserCF(
        task="ranking",
        data_info=data_info,
        k_sim=100,
    ),
    "NGCF": NGCF(
        task="ranking",
        data_info=data_info,
        embed_size=32,
        n_epochs=15,
        lr=0.001,
        batch_size=8000,
        device="cuda"
    ),
}


results = {}

for name, model in models.items():
    print(f"\n===== Training {name} =====")
    model.fit(train_data, eval_data=eval_data, neg_sampling=True, verbose=2)
    
    metrics = evaluate(model, test_data, metrics=["recall", "ndcg"], neg_sampling=True, k=10)
    results[name] = metrics
    print(f"{name} Test metrics:", metrics)

user_id = 123
for name, model in models.items():
    recs = model.recommend_user(user=user_id, n_rec=10)
    print(f"{name} Top-10 recommendations for user {user_id}:", recs)

# played
# n_users: 20617, n_items: 9127, data density: 0.6311 %
# LightGCN Test metrics: {'recall': 0.15899380225843499, 'ndcg': 0.37294062453021176}
# FM Test metrics: {'recall': 0.13313705633395612, 'ndcg': 0.3228681577178261}
# NGCF Test metrics: {'recall': 0.13492406303723642, 'ndcg': 0.287578992268973}
# ItemCF Test metrics: {'recall': 0.1818119503720198, 'ndcg': 0.4038283971407658}
# UserCF Test metrics: {'recall': 0.1398526277533052, 'ndcg': 0.34193689682168044}




#recom
#n_users: 19440, n_items: 2793, data density: 0.0702%
#LightGCN Test metrics: {'recall': 0.2566277514289189, 'ndcg': 0.1631960948306333}
#NGCF Test metrics: {'recall': 0.184786574242977, 'ndcg': 0.1012941098238415}
#FM Test metrics: {'recall': 0.096649641250152, 'ndcg': 0.07145309774492714}
#ItemCF Test metrics: {'recall': 0.11285418946856378, 'ndcg': 0.07245399133336124}
#UserCF Test metrics: {'recall': 0.12921075033442783, 'ndcg': 0.11179816170728478}
