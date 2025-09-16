#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sgbd_mvtec_optimized.py
优化后的 SGBD 用于 MVTec 异常检测
 - 使用 layer1..layer4 上采样后 concat（替换 unfold/fold）
 - PCA 改为保留方差（默认 0.95），用 IncrementalPCA 避免内存峰值
 - SGBD 增加 min_child_frac，拒绝产生大量微小粒球
 - α/β 用 mu ± 2*sigma（训练 membership 分布）
 - 评分基于 nearest-center distance，再用训练分位数映射到 [0,1]
 - 保存/加载缓存（train_feats / pca / detector）
"""
import os
import argparse
import random
import pickle
from collections import OrderedDict

import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet18, wide_resnet50_2

from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import IncrementalPCA, PCA
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from scipy.ndimage import gaussian_filter
from skimage.segmentation import mark_boundaries

import Datasets.mvtec as mvtec  # 你已有的 MVTec dataset 脚本

try:
    import hdbscan
except Exception as e:
    raise RuntimeError("请先安装 hdbscan: pip install hdbscan") from e

from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "16"  # CPU 核心数


# ---------------------------
# ShadowGranularBallDetector (改进版)
# ---------------------------
class ShadowGranularBallDetector:
    def __init__(self,
                 theta=0.5, sigma=0.1, lambda_=0.1,
                 min_samples=4, max_points=50000, max_gbs=200,
                 hdbscan_min_cluster_size=3, random_state=1024,
                 initial_k=5, fallback_kmeans_max=6,
                 accept_entropy_eps=0.02, loss_tol=1e-6,
                 min_child_frac=0.02):
        """
        min_child_frac: 拒绝产生占父簇比重低于该阈值的子簇（防止产生大量微小粒球）
        """
        self.theta = float(theta)
        self.sigma = float(sigma)
        self.lambda_ = float(lambda_)

        self.min_samples = int(min_samples)
        self.max_points = int(max_points)
        self.max_gbs = int(max_gbs)
        self.hdbscan_min_cluster_size = int(hdbscan_min_cluster_size)
        self.random_state = int(random_state)
        self.initial_k = int(initial_k)
        self.fallback_kmeans_max = int(fallback_kmeans_max)

        self.accept_entropy_eps = float(accept_entropy_eps)
        self.loss_tol = float(loss_tol)
        self.min_child_frac = float(min_child_frac)

        # detector state
        self.scaler = None
        self.granular_balls = []
        self.gb_centers = None
        self.gb_radius = None
        self.gb_coverages = None
        self.gb_specificities = None
        self.alpha = None
        self.beta = None

    def fit(self, X):
        """
        X: numpy array shape (N, D) -- 已经是降维后的特征（如果使用 PCA 则传入 PCA 后的特征）
        """
        assert isinstance(X, np.ndarray) and X.ndim == 2
        N = X.shape[0]
        rng = np.random.default_rng(self.random_state)
        if N > self.max_points:
            idx = rng.choice(N, size=self.max_points, replace=False)
            X = X[idx, :].copy()
            N = X.shape[0]

        # normalize
        self.scaler = MinMaxScaler().fit(X)
        Xn = self.scaler.transform(X)

        # initial KMeans partition (to get multiple starting balls)
        k_init = min(self.initial_k, max(1, N // max(50, self.min_samples)))
        try:
            if N > 20000:
                km = MiniBatchKMeans(n_clusters=max(1, k_init), random_state=self.random_state, batch_size=2048).fit(Xn)
            else:
                km = KMeans(n_clusters=max(1, k_init), random_state=self.random_state).fit(Xn)
            labels = km.labels_
        except Exception:
            labels = np.zeros(Xn.shape[0], dtype=int)
            k_init = 1

        gbs = []
        for cid in np.unique(labels):
            pts = Xn[labels == cid]
            if pts.shape[0] == 0:
                continue
            center = pts.mean(axis=0)
            radius = self._calculate_radius(pts)
            spec = self._calculate_specificity(pts, center, radius)
            gbs.append({
                'data': pts,
                'center': center,
                'radius': radius,
                'coverage': float(pts.shape[0]) / Xn.shape[0],
                'specificity': spec
            })

        # normalize coverage
        if len(gbs) > 0:
            tot_cov = sum([g['coverage'] for g in gbs])
            if tot_cov > 0:
                for g in gbs:
                    g['coverage'] = g['coverage'] / tot_cov

        self.granular_balls = gbs

        # degenerate -> single ball
        if len(self.granular_balls) == 0:
            center = Xn.mean(axis=0)
            radius = self._calculate_radius(Xn)
            self.granular_balls = [{
                'data': Xn,
                'center': center,
                'radius': radius,
                'coverage': 1.0,
                'specificity': self._calculate_specificity(Xn, center, radius)
            }]

        # compute membership distribution to set alpha/beta
        all_mems = []
        for gb in self.granular_balls:
            r = max(gb['radius'], 1e-9)
            d = np.sqrt(np.sum((Xn - gb['center'])**2, axis=1))
            mem = np.exp(-(d**2) / (r**2 + 1e-12))
            all_mems.append(mem)
        all_mems = np.concatenate(all_mems)
        mu, sigma = float(np.mean(all_mems)), float(np.std(all_mems))
        # robust α/β
        self.alpha = mu - 2.0 * sigma
        self.beta = mu + 2.0 * sigma

        # greedy recursive splitting with acceptance checks
        improved_any = True
        while improved_any and len(self.granular_balls) < self.max_gbs:
            improved_any = False
            current_loss = self._calculate_global_loss(self.granular_balls)
            # sort by descending number of points for stability
            order = np.argsort([-gb['data'].shape[0] for gb in self.granular_balls])
            for idx in order:
                if len(self.granular_balls) >= self.max_gbs:
                    break
                gb = self.granular_balls[idx]
                parent_n = gb['data'].shape[0]
                if parent_n < max(self.min_samples, self.hdbscan_min_cluster_size):
                    continue
                # don't split tiny coverage balls
                if gb['coverage'] < 1e-6:
                    continue
                if gb['coverage'] < 0.001:  # extremely small, skip splitting
                    continue

                # HDBSCAN split attempt (local)
                sub_gbs = self._split_granular_ball(gb)
                # fallback to local KMeans splits
                if not sub_gbs:
                    for k in range(2, min(self.fallback_kmeans_max, max(2, parent_n // max(1, self.min_samples))) + 1):
                        try:
                            km = MiniBatchKMeans(n_clusters=k, random_state=self.random_state, batch_size=2048).fit(gb['data'])
                            labs = km.labels_
                            uniq = np.unique(labs)
                            if len(uniq) <= 1:
                                continue
                            candidate = []
                            for u in uniq:
                                pts = gb['data'][labs == u]
                                if pts.shape[0] == 0:
                                    continue
                                # reject child too small relative to parent
                                if pts.shape[0] < max(self.min_samples, int(parent_n * self.min_child_frac)):
                                    candidate = []
                                    break
                                c = pts.mean(axis=0)
                                r = self._calculate_radius(pts)
                                candidate.append({
                                    'data': pts,
                                    'center': c,
                                    'radius': r,
                                    'coverage': float(pts.shape[0]) / Xn.shape[0],  # coverage wrt whole Xn
                                    'specificity': self._calculate_specificity(pts, c, r)
                                })
                            if len(candidate) > 1:
                                sub_gbs = candidate
                                break
                        except Exception:
                            sub_gbs = []
                if not sub_gbs:
                    continue

                # normalize new sub_gbs coverage to parent's coverage
                totcov = sum([c['coverage'] for c in sub_gbs])
                if totcov > 0:
                    scale = gb['coverage'] / totcov
                    for c in sub_gbs:
                        c['coverage'] *= scale

                # evaluate acceptance: global loss reduction OR local specificity gain
                temp_gbs = self.granular_balls[:idx] + sub_gbs + self.granular_balls[idx+1:]
                temp_loss = self._calculate_global_loss(temp_gbs)
                parent_spec = gb['specificity']
                weighted_child_spec = sum([(c['specificity'] * c['data'].shape[0]) for c in sub_gbs]) / max(1, sum([c['data'].shape[0] for c in sub_gbs]))
                delta_spec = parent_spec - weighted_child_spec

                # require per-child minimum coverage to avoid explosion
                min_child_cov_ok = all([(c['data'].shape[0] >= max(self.min_samples, int(parent_n * self.min_child_frac))) for c in sub_gbs])
                if not min_child_cov_ok:
                    continue

                if (current_loss - temp_loss > self.loss_tol) or (delta_spec > self.accept_entropy_eps):
                    # adopt split
                    self.granular_balls = temp_gbs
                    improved_any = True
                    break  # restart outer while
            # end for

        # finalize arrays
        self.gb_centers = np.stack([gb['center'] for gb in self.granular_balls], axis=0)
        self.gb_radius = np.array([max(gb['radius'], 1e-9) for gb in self.granular_balls])
        self.gb_coverages = np.array([max(gb['coverage'], 1e-12) for gb in self.granular_balls])
        self.gb_specificities = np.array([max(gb['specificity'], 1e-12) for gb in self.granular_balls])

    def predict_raw_nearest(self, X):
        """
        返回每个样本到最近粒球的归一化距离 metric: min(dist / radius)
        X: numpy array (N, D) (已经是 fit 使用相同的 PCA 输出)
        """
        assert self.scaler is not None and self.gb_centers is not None
        Xn = self.scaler.transform(X)
        dists = cdist(Xn, self.gb_centers, metric='euclidean')  # (N, M)
        # normalize by radius
        denom = (self.gb_radius[None, :] + 1e-12)
        normed = dists / denom
        nearest = np.min(normed, axis=1)
        return nearest  # larger => 更偏离已学正常簇（更异常）

    # ---------- helpers ----------
    def _calculate_global_loss(self, gbs):
        coverages = np.array([max(gb['coverage'], 1e-12) for gb in gbs])
        coverages = coverages / (coverages.sum() + 1e-12)
        specificities = np.array([max(gb['specificity'], 1e-12) for gb in gbs])
        ec = -np.sum(coverages * np.log(coverages + 1e-12))
        es = np.sum(specificities)
        eps = np.max(coverages) / (np.max(specificities) + 1e-12)
        return self.theta * ec + eps * (1.0 - self.theta) * es

    def _calculate_radius(self, data):
        center = data.mean(axis=0)
        deviations = np.sqrt(np.sum((data - center)**2, axis=1))
        base = np.mean(deviations) + 1e-12
        return max(base / max(self.lambda_, 1e-6), 1e-6)

    def _calculate_specificity(self, data, center, radius):
        if data.shape[0] == 0:
            return 0.0
        sq = np.sum((data - center)**2, axis=1)
        rho = np.exp(-sq / ((max(radius, 1e-6))**2))
        p = rho / (np.sum(rho) + 1e-12)
        return float(-(p * np.log(p + 1e-12)).sum())

    def _split_granular_ball(self, gb):
        """Try HDBSCAN to split gb.data. Return sublist or []"""
        try:
            # set min_cluster_size relative to data size but >=2
            parent_n = gb['data'].shape[0]
            mcs = max(2, min(self.hdbscan_min_cluster_size, int(max(2, parent_n * 0.05))))
            clusterer = hdbscan.HDBSCAN(min_samples=max(1, self.min_samples//2),
                                        min_cluster_size=mcs)
            labels = clusterer.fit_predict(gb['data'])
            uniq = [u for u in np.unique(labels) if u != -1]
            if len(uniq) <= 1:
                return []
            subs = []
            for u in uniq:
                pts = gb['data'][labels == u]
                if pts.shape[0] == 0:
                    continue
                # require child not too small relative to parent
                if pts.shape[0] < max(self.min_samples, int(parent_n * self.min_child_frac)):
                    return []  # reject this split
                c = pts.mean(axis=0)
                r = self._calculate_radius(pts)
                subs.append({
                    'data': pts,
                    'center': c,
                    'radius': r,
                    'coverage': float(pts.shape[0]) / gb['data'].shape[0],  # temporary, will be re-normalized
                    'specificity': self._calculate_specificity(pts, c, r)
                })
            return subs
        except Exception:
            return []

# ---------------------------
# 特征拼接 helper（上采样到最高分辨率后 concat，避免 unfold/fold）
# ---------------------------
def embedding_concat_upsample(l1, l2, l3, l4):
    """
    l1..l4: tensors shape (B, C, H_i, W_i)
    将 l2/l3/l4 上采样到 l1 的 H,W，再在 channel 维度 concat，返回 (B, Csum, H1, W1)
    """
    target_h, target_w = l1.shape[2], l1.shape[3]
    l2u = F.interpolate(l2, size=(target_h, target_w), mode='bilinear', align_corners=False)
    l3u = F.interpolate(l3, size=(target_h, target_w), mode='bilinear', align_corners=False)
    l4u = F.interpolate(l4, size=(target_h, target_w), mode='bilinear', align_corners=False)
    emb = torch.cat([l1, l2u, l3u, l4u], dim=1)
    return emb

def denormalize_img(x):
    mean = np.array([0.485, 0.456, 0.406]); std = np.array([0.229, 0.224, 0.225])
    img = x.transpose(1,2,0)
    img = ((img * std) + mean)
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img

def plot_example(img, score_map, gt_mask, save_dir, name):
    os.makedirs(save_dir, exist_ok=True)
    heat = (score_map * 255).astype(np.uint8)
    mask_pred = (score_map > 0.5).astype(np.uint8) * 255
    vis = mark_boundaries(denormalize_img(img), mask_pred, color=(1,0,0), mode='thick')
    fig, axs = plt.subplots(1,3, figsize=(12,4))
    axs[0].imshow(denormalize_img(img)); axs[0].axis('off'); axs[0].set_title('Image')
    axs[1].imshow(heat, cmap='jet'); axs[1].axis('off'); axs[1].set_title('Heatmap')
    axs[2].imshow(vis); axs[2].axis('off'); axs[2].set_title('Overlay')
    fig.tight_layout(); fig.savefig(os.path.join(save_dir, f'{name}.png'), dpi=120); plt.close(fig)

# ---------------------------
# 主流程
# ---------------------------
def parse_args():
    p = argparse.ArgumentParser('sgbd_mvtec_optimized')
    p.add_argument('--data_path', type=str, default='D:/dataset/mvtec_anomaly_detection')
    p.add_argument('--save_path', type=str, default='./sgbd_optimized')
    p.add_argument('--arch', choices=['resnet18','wide_resnet50_2'], default='wide_resnet50_2')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--pixels_per_image', type=int, default=1024)
    p.add_argument('--max_points', type=int, default=50000)
    p.add_argument('--pca_variance', type=float, default=0.95,
                   help='如果 <1 表示保留方差比例（推荐 0.95），如果 >=1 表示 n_components 整数')
    p.add_argument('--initial_k', type=int, default=5)
    p.add_argument('--hdbscan_min_cluster_size', type=int, default=3)
    p.add_argument('--min_samples', type=int, default=4)
    p.add_argument('--max_gbs', type=int, default=200)
    p.add_argument('--image_score_mode', choices=['max','mean','topk'], default='topk')
    p.add_argument('--topk_percent', type=float, default=0.01)
    p.add_argument('--fast_test', action='store_true')
    p.add_argument('--seed', type=int, default=1024)
    return p.parse_args()

def build_model(arch):
    try:
        if arch == 'resnet18':
            m = resnet18(weights=None)
        else:
            m = wide_resnet50_2(weights=None)
    except TypeError:
        # older torchvision
        if arch == 'resnet18':
            m = resnet18(pretrained=True)
        else:
            m = wide_resnet50_2(pretrained=True)
    return m

def main():
    args = parse_args()
    if args.fast_test:
        args.arch = 'resnet18'
        args.pixels_per_image = min(args.pixels_per_image, 256)
        args.max_points = min(args.max_points, 50000)
        args.pca_variance = min(args.pca_variance, 0.5) if args.pca_variance < 1 else min(args.pca_variance, 64)
        args.batch = min(args.batch, 8)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)
    print("Config:", args)

    # model
    model = build_model(args.arch)
    # try to load pretrained weights if available via modern API
    try:
        if args.arch == 'resnet18':
            model = resnet18(pretrained=True)
        else:
            model = wide_resnet50_2(pretrained=True)
    except Exception:
        pass

    model.to(device); model.eval()

    # hook outputs
    outputs = []
    def hook(module, input, output):
        outputs.append(output.detach())

    # register hooks for last block in each layer
    model.layer1[-1].register_forward_hook(hook)
    model.layer2[-1].register_forward_hook(hook)
    model.layer3[-1].register_forward_hook(hook)
    model.layer4[-1].register_forward_hook(hook)

    os.makedirs(args.save_path, exist_ok=True)
    fig, axes = plt.subplots(1,2, figsize=(18,8)); ax_img, ax_pix = axes
    all_img_auc = []; all_pix_auc = []

    for class_name in mvtec.CLASS_NAMES:
        print("\n===== CLASS:", class_name, "=====")
        train_ds = mvtec.MVTecDataset(args.data_path, class_name=class_name, is_train=True)
        test_ds  = mvtec.MVTecDataset(args.data_path, class_name=class_name, is_train=False)
        train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        test_loader  = DataLoader(test_ds,  batch_size=args.batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        cache_dir = os.path.join(args.save_path, 'cache'); os.makedirs(cache_dir, exist_ok=True)
        train_cache = os.path.join(cache_dir, f'train_feats_{class_name}.pkl')
        pca_cache = os.path.join(cache_dir, f'pca_{class_name}.pkl')
        det_cache = os.path.join(cache_dir, f'sgbd_{class_name}.pkl')
        stats_cache = os.path.join(cache_dir, f'stats_{class_name}.pkl')

        # 1) Extract train patch features (sample up to pixels_per_image per image)
        if os.path.exists(train_cache):
            train_feats = pickle.load(open(train_cache, 'rb'))
            print("Loaded train_feats:", train_feats.shape)
        else:
            feats = []
            with torch.no_grad():
                for x, _, _ in tqdm(train_loader, desc=f'Extract train {class_name}'):
                    outputs.clear()
                    x_dev = x.to(device)
                    _ = model(x_dev)
                    if len(outputs) < 4:
                        raise RuntimeError("hook outputs < 4")
                    l1, l2, l3, l4 = outputs[:4]; outputs.clear()
                    # upsample-concat
                    emb = embedding_concat_upsample(l1, l2, l3, l4)  # (B, Csum, H, W)
                    B, C, H, W = emb.shape
                    emb = emb.permute(0,2,3,1).contiguous().view(B, H*W, C)
                    P = H * W
                    for b in range(B):
                        if args.pixels_per_image >= P:
                            feats.append(emb[b].cpu().numpy())
                        else:
                            sel = np.random.choice(P, size=args.pixels_per_image, replace=False)
                            feats.append(emb[b, sel, :].cpu().numpy())
            train_feats = np.concatenate(feats, axis=0)
            print("Collected train_feats shape:", train_feats.shape)
            pickle.dump(train_feats, open(train_cache, 'wb'))

        # 2) PCA: either keep n_components (int) or keep variance (float<1)
        pca_model = None
        if args.pca_variance and args.pca_variance > 0:
            if os.path.exists(pca_cache):
                pca_model = pickle.load(open(pca_cache, 'rb'))
                train_feats_reduced = pca_model.transform(train_feats)
                print("Loaded PCA, reduced shape:", train_feats_reduced.shape)
            else:
                print("Fitting PCA (variance or components=%s)..." % str(args.pca_variance))
                # choose strategy: if >=1 interpret as n_components else explained variance
                if args.pca_variance >= 1:
                    n_comp = int(min(args.pca_variance, train_feats.shape[1]))
                    # if dataset large, use IncrementalPCA
                    if train_feats.shape[0] > 100000:
                        ipca = IncrementalPCA(n_components=n_comp, batch_size=5000)
                        for i in range(0, train_feats.shape[0], 5000):
                            ipca.partial_fit(train_feats[i:i+5000])
                        train_feats_reduced = ipca.transform(train_feats)
                        pca_model = ipca
                    else:
                        pca_model = PCA(n_components=n_comp, random_state=args.seed, svd_solver='randomized')
                        train_feats_reduced = pca_model.fit_transform(train_feats)
                else:
                    # float in (0,1) -> explained variance
                    target_var = float(args.pca_variance)
                    # to avoid heavy PCA for huge data, use IncrementalPCA with adaptive n_components
                    if train_feats.shape[0] > 100000:
                        # crude: compute small PCA to estimate number of components to reach var
                        tmp_n = min(train_feats.shape[1], 256)
                        pca_tmp = PCA(n_components=tmp_n, random_state=args.seed, svd_solver='randomized').fit(train_feats)
                        cum = np.cumsum(pca_tmp.explained_variance_ratio_)
                        try:
                            n_comp = int(np.searchsorted(cum, target_var) + 1)
                        except Exception:
                            n_comp = min(tmp_n, 128)
                        n_comp = max(8, n_comp)
                        ipca = IncrementalPCA(n_components=n_comp, batch_size=5000)
                        for i in range(0, train_feats.shape[0], 5000):
                            ipca.partial_fit(train_feats[i:i+5000])
                        pca_model = ipca
                        train_feats_reduced = ipca.transform(train_feats)
                    else:
                        pca_model = PCA(n_components=target_var, random_state=args.seed, svd_solver='randomized')
                        train_feats_reduced = pca_model.fit_transform(train_feats)
                pickle.dump(pca_model, open(pca_cache, 'wb'))
                print("PCA done. reduced shape:", train_feats_reduced.shape)
            fit_input = train_feats_reduced
        else:
            fit_input = train_feats

        # 3) Fit detector
        if os.path.exists(det_cache):
            try:
                detector = pickle.load(open(det_cache, 'rb'))
                print("Loaded detector cache.")
            except Exception:
                detector = None
        else:
            detector = None

        if detector is None:
            detector = ShadowGranularBallDetector(
                theta=0.5, sigma=0.1, lambda_=0.1,
                min_samples=args.min_samples, max_points=args.max_points,
                max_gbs=args.max_gbs, hdbscan_min_cluster_size=args.hdbscan_min_cluster_size,
                random_state=args.seed, initial_k=args.initial_k,
                fallback_kmeans_max=6, accept_entropy_eps=0.02, min_child_frac=0.02
            )
            print("Fitting SGBD (this may take a while)...")
            detector.fit(fit_input)
            print("SGBD fitted, final granules:", len(detector.granular_balls))
            try:
                pickle.dump(detector, open(det_cache, 'wb'))
            except Exception:
                pass

        # 3b) compute train-distance distribution stats for normalization
        if os.path.exists(stats_cache):
            stats = pickle.load(open(stats_cache, 'rb'))
            p_low, p_high = stats['p_low'], stats['p_high']
        else:
            # compute train nearest normalized distances
            train_nearest = detector.predict_raw_nearest(fit_input)
            # use robust percentiles to map into [0,1]
            p_low, p_high = np.percentile(train_nearest, [1.0, 99.0])
            if p_high - p_low < 1e-6:
                # fallback to mean +/- std
                mu, sd = float(np.mean(train_nearest)), float(np.std(train_nearest))
                p_low, p_high = mu - 3*sd, mu + 3*sd
            # ensure p_high>p_low
            if p_high <= p_low:
                p_low, p_high = np.min(train_nearest), np.max(train_nearest) + 1e-6
            stats = {'p_low': float(p_low), 'p_high': float(p_high)}
            try:
                pickle.dump(stats, open(stats_cache, 'wb'))
            except Exception:
                pass

        # 4) Test: per-image scoring
        pix_scores = []
        imgs = []
        gts = []
        labels = []
        with torch.no_grad():
            for x, y, mask in tqdm(test_loader, desc=f'Test {class_name}'):
                outputs.clear()
                x_dev = x.to(device)
                _ = model(x_dev)
                if len(outputs) < 4:
                    raise RuntimeError("hook outputs < 4")
                l1, l2, l3, l4 = outputs[:4]; outputs.clear()
                emb = embedding_concat_upsample(l1, l2, l3, l4)
                B, C, H, W = emb.shape
                emb = emb.permute(0,2,3,1).contiguous().view(B, H*W, C)
                for b in range(B):
                    vecs = emb[b].cpu().numpy()
                    if pca_model is not None:
                        try:
                            vecs_t = pca_model.transform(vecs)
                        except Exception:
                            # fallback to PCA via numpy dot (unlikely)
                            vecs_t = vecs
                    else:
                        vecs_t = vecs
                    # nearest normalized distances
                    d_near = detector.predict_raw_nearest(vecs_t)
                    # map to [0,1] using training percentiles
                    score_flat = (d_near - p_low) / (p_high - p_low + 1e-12)
                    score_flat = np.clip(score_flat, 0.0, 1.0)
                    of_map = score_flat.reshape(H, W)
                    score_map = torch.tensor(of_map, dtype=torch.float32)[None, None, ...]
                    target_h = x.size(2); target_w = x.size(3)
                    score_map = F.interpolate(score_map, size=(target_h, target_w), mode='bilinear', align_corners=False)
                    score_map = score_map.squeeze().numpy()
                    score_map = gaussian_filter(score_map, sigma=4)
                    pix_scores.append(score_map)
                imgs.extend(x.cpu().numpy())
                gts.extend(mask.cpu().numpy())
                labels.extend(y.cpu().numpy())

        pix_scores = np.stack(pix_scores, axis=0)
        imgs_np = np.stack(imgs, axis=0)
        gts_np = np.stack(gts, axis=0)
        labels = np.array(labels)

        # image pooling
        if args.image_score_mode == 'max':
            img_scores = pix_scores.reshape(pix_scores.shape[0], -1).max(axis=1)
        elif args.image_score_mode == 'mean':
            img_scores = pix_scores.reshape(pix_scores.shape[0], -1).mean(axis=1)
        else:
            flat = pix_scores.reshape(pix_scores.shape[0], -1)
            img_scores = []
            for i in range(flat.shape[0]):
                arr = np.sort(flat[i])[::-1]
                k = max(1, int(arr.size * args.topk_percent))
                img_scores.append(arr[:k].mean())
            img_scores = np.array(img_scores)

        # image AUC
        if len(np.unique(labels)) == 2:
            img_auc = roc_auc_score(labels, img_scores)
            fpr, tpr, _ = roc_curve(labels, img_scores)
            ax_img.plot(fpr, tpr, label=f'{class_name} img:{img_auc:.3f}')
            all_img_auc.append(img_auc)
            print(f"[{class_name}] image AUC: {img_auc:.4f}")
        else:
            print(f"[{class_name}] image labels degenerate, skip image AUC")

        # pixel AUC
        y_true = gts_np.flatten()
        y_score = pix_scores.flatten()
        if len(np.unique(y_true)) == 2:
            pix_auc = roc_auc_score(y_true, y_score)
            fpr_p, tpr_p, _ = roc_curve(y_true, y_score)
            ax_pix.plot(fpr_p, tpr_p, label=f'{class_name} pix:{pix_auc:.3f}')
            all_pix_auc.append(pix_auc)
            print(f"[{class_name}] pixel AUC: {pix_auc:.4f}")
            # threshold by PR-F1
            p, r, th = precision_recall_curve(y_true, y_score)
            with np.errstate(divide='ignore', invalid='ignore'):
                f1 = 2 * p * r / (p + r + 1e-12)
            thr = th[np.nanargmax(f1)] if th.size > 0 else 0.5
        else:
            thr = 0.5
            print(f"[{class_name}] pixel GT degenerate, skip pixel AUC")

        # save visualizations
        vis_dir = os.path.join(args.save_path, 'viz', args.arch, class_name)
        os.makedirs(vis_dir, exist_ok=True)
        for i in range(min(6, pix_scores.shape[0])):
            plot_example(imgs_np[i], pix_scores[i], gts_np[i], vis_dir, f'{class_name}_{i}')

    # summary
    if all_img_auc:
        mean_img = float(np.mean(all_img_auc))
        print("Average image AUC:", mean_img)
        ax_img.set_title(f'Average image AUC: {mean_img:.4f}')
        ax_img.legend(loc='lower right')
    if all_pix_auc:
        mean_pix = float(np.mean(all_pix_auc))
        print("Average pixel AUC:", mean_pix)
        ax_pix.set_title(f'Average pixel AUC: {mean_pix:.4f}')
        ax_pix.legend(loc='lower right')

    fig.tight_layout()
    fig.savefig(os.path.join(args.save_path, 'roc_all.png'), dpi=120)
    print("Saved results to:", args.save_path)

if __name__ == '__main__':
    main()
