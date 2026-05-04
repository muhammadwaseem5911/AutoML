from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    confusion_matrix, classification_report
)

# ── Supervised – Classification ───────────────────────────────────────────────
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier, AdaBoostClassifier, BaggingClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
try:
    from lightgbm import LGBMClassifier
    _HAS_LGBM = True
except Exception:
    _HAS_LGBM = False

# ── Supervised – Regression ───────────────────────────────────────────────────
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    ExtraTreesRegressor, AdaBoostRegressor
)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
try:
    from lightgbm import LGBMRegressor
    _HAS_LGBM_REG = True
except Exception:
    _HAS_LGBM_REG = False

# ── Unsupervised ──────────────────────────────────────────────────────────────
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, Birch
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
CLASSIFIERS = {
    "Logistic Regression":      LogisticRegression(max_iter=500, random_state=42),
    "Decision Tree":            DecisionTreeClassifier(random_state=42),
    "Random Forest":            RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":        GradientBoostingClassifier(random_state=42),
    "Extra Trees":              ExtraTreesClassifier(n_estimators=100, random_state=42),
    "AdaBoost":                 AdaBoostClassifier(random_state=42),
    "Bagging":                  BaggingClassifier(random_state=42),
    "SVM (RBF)":                SVC(probability=True, random_state=42),
    "K-Nearest Neighbors":      KNeighborsClassifier(),
    "Naive Bayes":              GaussianNB(),
    "XGBoost":                  XGBClassifier(random_state=42, verbosity=0, eval_metric="logloss"),
    "SGD Classifier":           SGDClassifier(random_state=42, max_iter=500),
}
if _HAS_LGBM:
    CLASSIFIERS["LightGBM"] = LGBMClassifier(random_state=42, verbose=-1)

REGRESSORS = {
    "Linear Regression":        LinearRegression(),
    "Ridge Regression":         Ridge(random_state=42),
    "Lasso Regression":         Lasso(random_state=42),
    "ElasticNet":               ElasticNet(random_state=42),
    "Huber Regressor":          HuberRegressor(),
    "Decision Tree":            DecisionTreeRegressor(random_state=42),
    "Random Forest":            RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting":        GradientBoostingRegressor(random_state=42),
    "Extra Trees":              ExtraTreesRegressor(n_estimators=100, random_state=42),
    "AdaBoost":                 AdaBoostRegressor(random_state=42),
    "SVR (RBF)":                SVR(),
    "K-Nearest Neighbors":      KNeighborsRegressor(),
    "XGBoost":                  XGBRegressor(random_state=42, verbosity=0),
}
if _HAS_LGBM_REG:
    REGRESSORS["LightGBM"] = LGBMRegressor(random_state=42, verbose=-1)

CLUSTERERS = {
    "K-Means (k=3)":            KMeans(n_clusters=3, random_state=42, n_init=10),
    "K-Means (k=5)":            KMeans(n_clusters=5, random_state=42, n_init=10),
    "K-Means (k=7)":            KMeans(n_clusters=7, random_state=42, n_init=10),
    "Agglomerative (k=3)":      AgglomerativeClustering(n_clusters=3),
    "Agglomerative (k=5)":      AgglomerativeClustering(n_clusters=5),
    "Gaussian Mixture (k=3)":   GaussianMixture(n_components=3, random_state=42),
    "Gaussian Mixture (k=5)":   GaussianMixture(n_components=5, random_state=42),
    "BIRCH (k=3)":              Birch(n_clusters=3),
    "BIRCH (k=5)":              Birch(n_clusters=5),
    "DBSCAN (eps=0.5)":         DBSCAN(eps=0.5, min_samples=5),
    "DBSCAN (eps=1.0)":         DBSCAN(eps=1.0, min_samples=5),
    "DBSCAN (eps=2.0)":         DBSCAN(eps=2.0, min_samples=5),
}
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import r2_score
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.linear_model import LinearRegression

# def train_models(df, target):

#     X = df.drop(columns=[target])
#     y = df[target]

#     X = pd.get_dummies(X)

#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42
#     )

#     models = {
#         "Linear Regression": LinearRegression(),
#         "Random Forest": RandomForestRegressor()
#     }

#     results = []

#     for name, model in models.items():

#         model.fit(X_train, y_train)
#         pred = model.predict(X_test)

#         score = r2_score(y_test, pred)

#         results.append({
#             "Model": name,
#             "Score": score
#         })

#     leaderboard = pd.DataFrame(results).sort_values(
#         by="Score", ascending=False
#     )

#     return leaderboard