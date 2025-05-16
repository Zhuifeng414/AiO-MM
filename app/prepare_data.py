import pandas as pd 
# MET-Meme
dataset_pth = '/home/tuq24452/code/Text2Image/A_MemeAgent/dataset/'
save_pth = '/home/tuq24452/code/Text2Image/A_MemeAgent/sample/'
save_pth_v2 = '/home/lei/OWL/code/MemeAgent/sample_v2/'

df_text = pd.read_csv(dataset_pth + 'MET-Meme/data/v2/E_text.csv', encoding="GBK")
df_label = pd.read_csv(dataset_pth + 'MET-Meme/data/v2/label_E.csv', encoding="GBK")
df_all = df_text.merge(df_label, on='file_name', how='inner')
#df_sampled = df_all.groupby("sentiment category").sample(n=70, random_state=42)
df_sampled = df_all.groupby("sentiment category", group_keys=False).apply(
    lambda x: x.sample(max(1, int(len(x) * 0.13)), random_state=42))
df_sampled.to_csv(save_pth + 'MET-Meme_sampled.csv', index=False)

## add samples each to 1100
df_sampled = pd.read_csv(save_pth + 'MET-Meme_sampled.csv')
needed_count = 1100 - df_sampled.shape[0]
# Ensure we don't include any already sampled 'file_name'
excluded_files = set(df_sampled['file_name'])
# Filter df_all to exclude those file names
remaining_df = df_all[~df_all['file_name'].isin(excluded_files)]
# Sample the needed amount from the remaining set
new_sampled_df = remaining_df.sample(n=needed_count, random_state=42)
new_sampled_df.to_csv(save_pth_v2 + 'MET-Meme_sampled.csv', index=False)


# HatReD & WOAH-5
df_hatred = pd.read_json(dataset_pth + "HatReD/datasets/hatred/annotations/fhm_test_reasonings.jsonl", lines=True)
df_hatred_race = pd.read_json(dataset_pth + "HatReD/datasets/hatred/auxiliary/fhm_test_race.jsonl", lines=True)
del df_hatred_race['img']
df_hatred_entity = pd.read_json(dataset_pth + "HatReD/datasets/hatred/auxiliary/fhm_test_entity.jsonl", lines=True)
del df_hatred_entity['img']
df_woah5_dev_unseen = pd.read_json(dataset_pth + "WOAH-5/data/annotations/dev_unseen.json", lines=True)
df_woah5_dev_seen = pd.read_json(dataset_pth + "WOAH-5/data/annotations/dev_seen.json", lines=True)
df_woah5_test = pd.read_json(dataset_pth + "WOAH-5/data/annotations/test.jsonl", lines=True)
df_woah5_train = pd.read_json(dataset_pth + "WOAH-5/data/annotations/train.json", lines=True)
df_woah5 = pd.concat([df_woah5_dev_unseen, df_woah5_dev_seen, df_woah5_test, df_woah5_train])
print(df_woah5.shape)
df_woah5 = df_woah5[['id', 'text', 'img', 'gold_hate', 'gold_pc', 'gold_attack']]
df_woah5 = df_woah5.drop_duplicates(subset=['img']).reset_index(drop=True)
print(df_woah5.shape)
del df_woah5['img']
df = df_hatred.merge(df_hatred_race, on='id', how='inner').merge(df_hatred_entity, on='id', how='inner')
print(df.shape)
df = df.merge(df_woah5, on='id', how='inner')
print(df.shape)
df.to_csv(save_pth + '/HatReD_WOAH5_sampled.csv', index=False)

## add samples each to 1100
df_sampled = pd.read_csv(save_pth + 'HatReD_WOAH5_sampled.csv')

# HatReD & WOAH-5 load from train
df_hatred = pd.read_json(dataset_pth + "HatReD/datasets/hatred/annotations/fhm_train_reasonings.jsonl", lines=True)
df_hatred_race = pd.read_json(dataset_pth + "HatReD/datasets/hatred/auxiliary/fhm_train_race.jsonl", lines=True)
del df_hatred_race['img']
df_hatred_entity = pd.read_json(dataset_pth + "HatReD/datasets/hatred/auxiliary/fhm_train_entity.jsonl", lines=True)
del df_hatred_entity['img']
df = df_hatred.merge(df_hatred_race, on='id', how='inner').merge(df_hatred_entity, on='id', how='inner')
print(df.shape)
df_all = df.merge(df_woah5, on='id', how='inner')

needed_count = 1100 - df_sampled.shape[0]
# Ensure we don't include any already sampled 'file_name'
excluded_files = set(df_sampled['img'])
# Filter df_all to exclude those file names
remaining_df = df_all[~df_all['img'].isin(excluded_files)]
# Sample the needed amount from the remaining set
new_sampled_df = remaining_df.sample(n=needed_count, random_state=42)
new_sampled_df.to_csv(save_pth_v2 + 'HatReD_WOAH5_sampled.csv', index=False)