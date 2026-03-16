import gzip
import ast
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import defaultdict
import tqdm
import pickle

def load_python_dict_gz(file_path, head=None):
    data = []
    count = 0
    
    with gzip.open(file_path, 'rt', encoding='utf-8') as f:
        for line in tqdm.tqdm(f):
            line = line.strip()
            if not line:
                continue
            record = ast.literal_eval(line)

            data.append(record)
            count += 1
            if head is not None and count >= head:
                break

    return data

review_path = '../filtered_user_reviews.json.gz'
item_path = '../filtered_users_items.json.gz'
game_path = '../filtered_steam_games.json.gz'

users = load_python_dict_gz(item_path)
# ['user_id', 'items_count', 'steam_id', 'user_url', 'items']
#32135
games = load_python_dict_gz(game_path)
reviews = load_python_dict_gz(review_path)

print(users[0].keys())
print(reviews[0].keys())
print(games[0].keys())

all_genres = set()
all_specs = set()
all_tags = set()
game_dict = {}

for g in games:
    if 'id' not in g:
        continue
    game_dict[g['id']] = g
    all_genres.update(g.get('genres', []))
    all_specs.update(g.get('specs', []))
    all_tags.update(g.get('tags', []))

genres_to_idx = {g: i for i, g in enumerate(sorted(all_genres))}
specs_to_idx = {s: i for i, s in enumerate(sorted(all_specs))}
tags_to_idx = {t: i for i, t in enumerate(sorted(all_tags))}

review_per_user = defaultdict(int)
recommand_per_user = defaultdict(int)
review_per_item = defaultdict(int)
recommand_per_item = defaultdict(int)
recommand_cnt = 0
for r in reviews:
    first_r = r['reviews'][0] if r['reviews'] else None
    if first_r:
        review_per_user[r['user_id']] += 1
        review_per_item[first_r['item_id']] += 1
        if first_r['recommend'] == True:
            recommand_cnt += 1
            recommand_per_user[r['user_id']] += 1
            recommand_per_item[first_r['item_id']] += 1

average_recommand = recommand_cnt / len(reviews)
print(f'average_recommand: {average_recommand}')
for k,v in recommand_per_user.items():
    recommand_per_user[k] = v / review_per_user[k] if review_per_user[k]>0 else 0.0
for k,v in recommand_per_item.items():
    recommand_per_item[k] = v / review_per_item[k] if review_per_item[k]>0 else 0.0

user_features = {}
for u in users:
    feature = {}
    total_playtime_forever = 0
    total_playtime_2weeks = 0
    total_price = 0.0
    geners_vec = np.zeros(len(genres_to_idx), dtype=np.float32)
    specs_vec = np.zeros(len(specs_to_idx), dtype=np.float32)
    tags_vec = np.zeros(len(tags_to_idx), dtype=np.float32)

    for item in u.get('items', []):
        total_playtime_forever += item.get('playtime_forever', 0)
        total_playtime_2weeks += item.get('playtime_2weeks', 0)
        price_raw = game_dict.get(item['item_id'], {}).get('price', 0.0)
        try:
            price = float(price_raw)
        except (ValueError, TypeError):
            price = 0.0
        total_price += price
        for g in game_dict.get(item['item_id'], {}).get('genres', []):
            if g in genres_to_idx:
                geners_vec[genres_to_idx[g]] += 1.0
        for s in game_dict.get(item['item_id'], {}).get('specs', []):
            if s in specs_to_idx:
                specs_vec[specs_to_idx[s]] += 1.0
        for t in game_dict.get(item['item_id'], {}).get('tags', []):
            if t in tags_to_idx:
                tags_vec[tags_to_idx[t]] += 1.0
    tmp = u.get('items', [])
    feature['items_count'] = u.get('items_count', 0)
    feature['playtime_forever'] = total_playtime_forever/feature['items_count'] if feature['items_count']>0 else 0
    feature['playtime_2weeks'] = total_playtime_2weeks/feature['items_count'] if feature['items_count']>0 else 0
    feature['average_price'] = total_price/feature['items_count'] if feature['items_count']>0 else 0
    feature['genres_vec'] = geners_vec
    feature['specs_vec'] = specs_vec
    feature['tags_vec'] = tags_vec
    # No recommendation ratio because the data sparsity
    user_features[u['user_id']] = feature

print(len(user_features))
with open('user_features.pkl', 'wb') as f:
    pickle.dump(user_features, f, protocol=pickle.HIGHEST_PROTOCOL)

game_features = {}
for game in games:
    feature = {}
    genres_vec = np.zeros(len(genres_to_idx), dtype=np.float32)
    specs_vec = np.zeros(len(specs_to_idx), dtype=np.float32)
    tags_vec = np.zeros(len(tags_to_idx), dtype=np.float32)

    for g in game.get('genres', []):
        if g in genres_to_idx:
            genres_vec[genres_to_idx[g]] = 1.0
    for s in game.get('specs', []):
        if s in specs_to_idx:
            specs_vec[specs_to_idx[s]] = 1.0
    for t in game.get('tags', []):
        if t in tags_to_idx:
            tags_vec[tags_to_idx[t]] = 1.0
    price_raw = game_dict.get(game['id'], {}).get('price', 0.0)
    try:
        price = float(price_raw)
    except (ValueError, TypeError):
        price = 0.0
    feature['price'] = price
    feature['genres_vec'] = genres_vec
    feature['specs_vec'] = specs_vec
    feature['tags_vec'] = tags_vec
    feature['review_count'] = review_per_item.get(game['id'], 0)
    feature['recommend_ratio'] = recommand_per_item.get(game['id'], average_recommand)
    game_features[game['id']] = feature

print(len(game_features))
with open('game_features.pkl', 'wb') as f:
    pickle.dump(game_features, f, protocol=pickle.HIGHEST_PROTOCOL)

play_time_forever = {}
play_time_2weeks = {}
for u in users:
    for item in u.get('items', []):
        play_time_forever[(u['user_id'], item['item_id'])] = item.get('playtime_forever', 0)
        play_time_2weeks[(u['user_id'], item['item_id'])] = item.get('playtime_2weeks', 0)

# interactions = []
# i = 0
# for u in users:
#     for item in u.get('items', []):
#         if item.get('playtime_forever', 0) > 0:
#             user_id = u['user_id']
#             item_id = item['item_id']
#             interactions.append((user_id, item_id))
#             i += 1
# print(i)
# print("Total positive interactions:", len(interactions))

# user_set = set([u for u, i in interactions])
# item_set = set([i for u, i in interactions])

# user2id = {u: idx for idx, u in enumerate(user_set)}
# item2id = {i: idx for idx, i in enumerate(item_set)}
# mapped_interactions = [
#     (user2id[u], item2id[i])
#     for u, i in interactions
# ]

# num_users = len(user2id)
# num_items = len(item2id)

# print("num_users:", num_users)
# print("num_items:", num_items)
# print("Total mapped interactions:", len(mapped_interactions))

# lightgcn_data = {
#     "num_users": num_users,
#     "num_items": num_items,
#     "interactions": mapped_interactions
# }

# with open("lightgcn_train.pkl", "wb") as f:
#     pickle.dump(lightgcn_data, f)

# Total positive interactions: 1484349
# num_users: 20637
# num_items: 9385

# print("Saved lightgcn_train.pkl")


print("\nBuilding recommend-based interactions...")

recom_interactions_raw = []
for r in reviews:
    if not r.get("reviews"):
        continue

    user_id = r["user_id"]

    for review in r["reviews"]:
        if review.get("recommend") == True:
            item_id = review.get("item_id")
            if item_id is not None:
                recom_interactions_raw.append((user_id, item_id))

print("Total raw positive recommend interactions:",
      len(recom_interactions_raw))

user_set = set(u for u, _ in recom_interactions_raw)
item_set = set(i for _, i in recom_interactions_raw)

user2id = {u: idx for idx, u in enumerate(user_set)}
item2id = {i: idx for idx, i in enumerate(item_set)}

num_users = len(user2id)
num_items = len(item2id)

print("num_users:", num_users)
print("num_items:", num_items)

recom_interactions = [
    (user2id[u], item2id[i])
    for u, i in recom_interactions_raw
]

print("Final mapped interactions:", len(recom_interactions))

lightgcn_recom_data = {
    "num_users": num_users,
    "num_items": num_items,
    "interactions": recom_interactions
}

with open("lightgcn_recom_train.pkl", "wb") as f:
    pickle.dump(lightgcn_recom_data, f)

print("Saved lightgcn_recom_train.pkl")