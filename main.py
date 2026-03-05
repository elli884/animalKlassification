#https://www.kaggle.com/datasets/sanadalali/animal-categories-90-masters-of-survival?select=animals

from img2vec_pytorch import Img2Vec
import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
import pickle

#prepare data

img2Vec = Img2Vec()

train_dir = "\\archive\\train"
val_dir  = "\\archive\\test"

data = {}
img_paths = {}
for j, dir_ in enumerate([train_dir, val_dir]):
    features = []
    labels = []
    paths = []
    for category in os.listdir(dir_):
        for img_path in os.listdir(os.path.join(dir_, category)):
            img_path_ = os.path.join(dir_,category, img_path)
            img = Image.open(img_path_)

            img_features = img2Vec.get_vec(img)

            features.append(img_features)
            labels.append(category)
            paths.append(img_path_)

    data[['training_data', 'validation_data'][j]] = features
    data[['training_labels', 'validation_labels'][j]] = labels
    img_paths[['training_paths', 'validation_paths'][j]] = paths


# print(data.keys())

#train model
# model = RandomForestClassifier(
#     n_estimators=300,
#     max_depth=None,
#     random_state=42,
#     n_jobs=-1
# )
# model.fit(data['training_data'], data['training_labels'])

#test performance
# y_pred = model.predict(data['validation_data'])
# score = accuracy_score(y_pred, data['validation_labels'])
# print(score)

# # misclassifications
# misclassified_idx = np.where(y_pred != data['validation_labels'])[0]
# print(f"Number of misclassifications: {len(misclassified_idx)}")

#plot the misclassified pictures
# batch_size = 20
# for start in range(0, len(misclassified_idx), batch_size):
#     end = min(start + batch_size, len(misclassified_idx))
#     batch = misclassified_idx[start:end]

#     plt.figure(figsize=(20, 10))
#     for i, idx in enumerate(batch):
#         img = Image.open(img_paths['validation_paths'][idx])
#         true_label = data['validation_labels'][idx]
#         pred_label = y_pred[idx]

#         plt.subplot(4, 5, i + 1)  # 4 rows × 5 cols = 20 images
#         plt.imshow(img)
#         plt.title(f"T: {true_label}\nP: {pred_label}", color="red", fontsize=8)
#         plt.axis("off")

#     plt.suptitle(f"Misclassified images {start+1}–{end}", fontsize=14, color="red")
#     plt.tight_layout()
#     plt.show()


#trying to reach a higher accuracy with fine tuning the classifier - often gives 2-5% more accuracy without extra data
#this method tests multiple RandomForest settings and finds the best
# define parameter grid
param_grid = {
    "n_estimators": [100, 200, 500],
    "max_depth": [None, 10, 30],
    "min_samples_split": [2, 5, 10],
}

model = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid,
    cv=3,
    verbose=2,
    n_jobs=-1
)

model.fit(data['training_data'], data['training_labels'])

print("Best parameters:", model.best_params_)
print("Best CV score:", model.best_score_)

# evaluate with best model
best_model = model.best_estimator_
y_pred = best_model.predict(data['validation_data'])
score = accuracy_score(data['validation_labels'], y_pred)
print("Validation accuracy:", score)


#save the model
with open('./best_model.p', 'wb') as f:
    pickle.dump(best_model,f)
    f.close()
