"""Original full-dimensional KMeans and visualization-only PCA."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
CLUSTER_SEED = 20261104

def fit_clusters(features, clusters=4):
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError('Clustering requires finite features')
    fitted = KMeans(n_clusters=clusters, n_init=20, random_state=CLUSTER_SEED, algorithm='lloyd', max_iter=300).fit(features)
    projection = PCA(n_components=2, svd_solver='full').fit(features)
    return (fitted.labels_, projection.transform(features), projection.explained_variance_ratio_)

def cluster_metrics(features, assignments, labels):
    labels = np.asarray(labels)
    distance = cdist(np.asarray(features, dtype=float), np.asarray(features, dtype=float))
    np.fill_diagonal(distance, np.inf)
    neighbors = np.argsort(distance, axis=1, kind='stable')[:, :5]
    purity = float((labels[neighbors] == labels[:, None]).mean())
    chance = float(((labels[:, None] == labels[None, :]).sum(1) - 1).mean() / (len(labels) - 1))
    generator = np.random.default_rng(CLUSTER_SEED)
    null = [adjusted_rand_score(generator.permutation(labels), assignments) for _ in range(20)]
    return dict(ari=float(adjusted_rand_score(labels, assignments)), nmi=float(normalized_mutual_info_score(labels, assignments)), knn5_purity=purity, knn5_excess=purity - chance, shuffled_ari=float(np.mean(null)))
