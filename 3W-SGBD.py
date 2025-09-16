import heapq
import os
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.spatial.distance import cdist
from scipy.stats import entropy
import matplotlib.pyplot as plt
import hdbscan
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
# ==============================
# ShadowGranularBallDetector
# ==============================
class ShadowGranularBallDetector:
    def __init__(self, theta=0.5, sigma=0.1, lambda_=0.1,
                 min_samples=5, max_points=50000, max_gbs=200,
                 hdbscan_min_cluster_size=3, random_state=1024,
                 verbose=True):
        self.theta = float(theta)
        self.sigma = float(sigma)
        self.lambda_ = float(lambda_)
        self.min_samples = int(min_samples)
        self.max_points = int(max_points)
        self.max_gbs = int(max_gbs)
        self.hdbscan_min_cluster_size = int(hdbscan_min_cluster_size)
        self.random_state = int(random_state)
        self.verbose = verbose

        self.scaler = None
        self.granular_balls = []
        self.gb_centers = None
        self.gb_radius = None
        self.gb_coverages = None
        self.gb_specificities = None
        self.alpha = None
        self.beta = None

    def fit(self, X):
        assert isinstance(X, np.ndarray) and X.ndim == 2
        N = X.shape[0]
        rng = np.random.default_rng(self.random_state)

        # 如果数据太大，下采样
        if N > self.max_points:
            idx = rng.choice(N, size=self.max_points, replace=False)
            X = X[idx, :]
            N = X.shape[0]

        # 归一化
        self.scaler = MinMaxScaler().fit(X)
        Xn = self.scaler.transform(X)

        # 初始化粒球
        center = Xn.mean(axis=0)
        radius = self._calculate_radius(Xn)
        initial_gb = {
            'data': Xn,
            'center': center,
            'radius': radius,
            'coverage': 1.0,
            'specificity': self._calculate_specificity(Xn, center, radius)
        }

        # 动态阈值（隶属度分布）
        eps_num = 1e-12
        memberships = np.exp(
            -(np.linalg.norm(Xn - center, axis=1) ** 2) / (2.0 * (radius ** 2) * (self.sigma ** 2) + eps_num)
        )
        mu = float(np.mean(memberships))
        sigma_m = float(np.std(memberships))
        alpha = max(0.0, mu - 2.0 * sigma_m)
        beta = min(1.0, mu + 2.0 * sigma_m)
        if alpha >= beta:
            alpha = float(np.percentile(memberships, 5))
            beta = float(np.percentile(memberships, 95))
            alpha = max(0.0, min(1.0, alpha))
            beta = max(0.0, min(1.0, beta))
        self.alpha, self.beta = alpha, beta

        # ==============================
        # 优先级队列分裂
        # ==============================
        self.granular_balls = []
        heap = []
        # 初始 loss
        initial_loss = self._calculate_global_loss([initial_gb])
        heapq.heappush(heap, (-initial_loss, initial_gb))

        while heap and len(self.granular_balls) < self.max_gbs:
            current_loss, gb = heapq.heappop(heap)
            current_loss = -current_loss  # 转为正数

            if gb['data'].shape[0] < self.min_samples:
                self.granular_balls.append(gb)
                continue

            sub_gbs = self._split_granular_ball(gb)
            if not sub_gbs:
                self.granular_balls.append(gb)
                continue

            # 计算分裂前后的损失
            new_loss = self._calculate_global_loss(sub_gbs)
            if new_loss < current_loss:
                for sub_gb in sub_gbs:
                    sub_loss = self._calculate_global_loss([sub_gb])
                    heapq.heappush(heap, (-sub_loss, sub_gb))
                if self.verbose:
                    print(f"[fit] split one ball -> add {len(sub_gbs)} new balls, heap={len(heap)}")
            else:
                self.granular_balls.append(gb)

        # 保存属性
        self.gb_centers = np.array([gb['center'] for gb in self.granular_balls])
        self.gb_radius = np.array([gb['radius'] for gb in self.granular_balls])
        self.gb_coverages = np.array([gb['coverage'] for gb in self.granular_balls])
        self.gb_specificities = np.array([gb['specificity'] for gb in self.granular_balls])

    def predict_scores(self, X):
        Xn = self.scaler.transform(X)
        distances = cdist(Xn, self.gb_centers)
        memberships = np.exp(-(distances**2) / (2 * (self.gb_radius**2) * self.sigma**2))
        scores = np.zeros(Xn.shape[0])

        for i in range(Xn.shape[0]):
            if np.any(memberships[i] >= self.beta):
                scores[i] = 0.0
                continue
            if np.all(memberships[i] <= self.alpha):
                dist_to_centers = distances[i]
                weights = self.gb_coverages / (self.gb_specificities + 1e-9)
                avg_dist = np.average(dist_to_centers / (self.gb_radius + 1e-9), weights=weights)
                scores[i] = np.clip(avg_dist, 0, 1)
                continue
            imp_mask = (memberships[i] > self.alpha) & (memberships[i] < self.beta)
            if np.any(imp_mask):
                dist_to_centers = distances[i, imp_mask]
                weights = self.gb_coverages[imp_mask] / (self.gb_specificities[imp_mask] + 1e-9)
                weights_score = 1 - memberships[i, imp_mask]
                avg_dist = np.average(weights_score * (dist_to_centers / self.gb_radius[imp_mask]), weights=weights)
                scores[i] = np.clip(avg_dist, 0, 1)
            else:
                scores[i] = 1.0
        return scores

    # 辅助函数
    def _calculate_radius(self, data):
        center = data.mean(axis=0)
        deviations = np.sqrt(np.sum((data - center)**2, axis=1))
        return np.mean(deviations) / self.lambda_

    def _calculate_specificity(self, data, center, radius):
        if data.shape[0] == 0:
            return 0.0
        sq = np.sum((data - center)**2, axis=1)
        rho = np.exp(-sq / (radius**2 + 1e-12))
        p = rho / (np.sum(rho) + 1e-12)
        return entropy(p + 1e-12)

    def _split_granular_ball(self, gb):
        try:
            clusterer = hdbscan.HDBSCAN(min_samples=self.min_samples,
                                        min_cluster_size=self.hdbscan_min_cluster_size)
            labels = clusterer.fit_predict(gb['data'])
            sub_gbs = []
            for lab in np.unique(labels):
                if lab == -1:
                    continue
                pts = gb['data'][labels == lab]
                if pts.shape[0] == 0:
                    continue
                center = pts.mean(axis=0)
                radius = self._calculate_radius(pts)
                sub_gbs.append({
                    'data': pts,
                    'center': center,
                    'radius': radius,
                    'coverage': pts.shape[0] / gb['data'].shape[0],
                    'specificity': self._calculate_specificity(pts, center, radius)
                })
            return sub_gbs
        except Exception as e:
            if self.verbose:
                print(f"[split] failed: {e}")
            return []

    def _calculate_global_loss(self, gbs):
        coverages = np.array([gb['coverage'] for gb in gbs])
        specificities = np.array([gb['specificity'] for gb in gbs])
        ec = -np.sum(coverages * np.log(coverages + 1e-9))
        es = np.sum(specificities)
        eps = np.max(coverages) / (np.max(specificities) + 1e-9)
        return self.theta * ec + eps * (1 - self.theta) * es

# ==============================
# 数据加载函数
# ==============================
def load_dataset_auto(path):
    if path.endswith(".mat"):
        dd = loadmat(path)
        tr = dd["trandata"]
        X = tr[:, :-1].astype(float)
        y = tr[:, -1].astype(int)
    elif path.endswith(".csv"):
        df = pd.read_csv(path)
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
    elif path.endswith(".npy"):
        arr = np.load(path)
        X, y = arr[:, :-1], arr[:, -1]
    else:
        raise RuntimeError("不支持的数据格式")
    return X, y

# ==============================
# 主程序
# ==============================
if __name__ == "__main__":
    dataset_path = "../Datasets/ecoli.mat"

    # 加载数据
    X, y = load_dataset_auto(dataset_path)

    # 初始化并拟合
    detector = ShadowGranularBallDetector(theta=0.5, sigma=0.1, lambda_=0.1, verbose=True)
    detector.fit(X)

    scores = detector.predict_scores(X)
    df = pd.DataFrame({"score": scores, "label": y})
    auc_val = roc_auc_score(y, scores)
    print(f"[main] ROC AUC = {auc_val:.4f}")

