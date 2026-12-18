"""Bloc 2 — Apprentissage automatique classique : unités (grille / superpixels),
extraction de caractéristiques, classifieurs, reconstruction de la carte de classes."""
import numpy as np
import cv2
from skimage.segmentation import slic
from skimage.feature import local_binary_pattern, hog
from joblib import Parallel, delayed

HUE_BINS, SAT_BINS, VAL_BINS, LBP_BINS, HOG_BINS = 12, 4, 4, 10, 9


# ----------------------------------------------------------------------------
# 1. Unités de classification
# ----------------------------------------------------------------------------
def unit_map(img, mode="slic", n_segments=150, compactness=10, grid=32):
    """Carte d'étiquettes d'unités (H,W) entiers contigus 0..n-1.
    mode='grid' : patchs carrés ; mode='slic' : superpixels qui suivent les contours."""
    H, W = img.shape[:2]
    if mode == "grid":
        gy, gx = np.arange(H) // grid, np.arange(W) // grid
        return (gy[:, None] * ((W + grid - 1) // grid) + gx[None, :]).astype(np.int32)
    # sigma=1 : lissage gaussien préalable, sinon le bruit fragmente les superpixels
    seg = slic(img, n_segments=n_segments, compactness=compactness, sigma=1,
               start_label=0, channel_axis=-1)
    _, inv = np.unique(seg, return_inverse=True)          # rend les indices contigus
    return inv.reshape(H, W).astype(np.int32)


# ----------------------------------------------------------------------------
# 2. Caractéristiques
# ----------------------------------------------------------------------------
def feature_names():
    names = []
    names += [f"lab_mean{i}" for i in range(3)] + [f"hsv_mean{i}" for i in range(3)]
    names += [f"lab_std{i}" for i in range(3)] + [f"hsv_std{i}" for i in range(3)]
    names += [f"hue_h{i}" for i in range(HUE_BINS)]
    names += [f"sat_h{i}" for i in range(SAT_BINS)] + [f"val_h{i}" for i in range(VAL_BINS)]
    names += ["grad_mean", "grad_std"] + [f"lbp{i}" for i in range(LBP_BINS)]
    names += [f"hog{i}" for i in range(HOG_BINS)]
    names += ["pos_x", "pos_y", "area"]
    return names


def feature_groups():
    """Indices de colonnes par famille de caractéristiques (pour les ablations)."""
    names = feature_names()
    pick = lambda *prefixes: [i for i, n in enumerate(names) if n.startswith(prefixes)]
    return {
        "couleur": pick("lab_", "hsv_", "hue_", "sat_", "val_"),
        "texture": pick("grad_", "lbp"),
        "hog": pick("hog"),
        "position": pick("pos_", "area"),
    }


def _mean_by_unit(L, channels, n, cnt):
    out = np.empty((n, channels.shape[-1]), dtype=np.float32)
    flat = L.ravel()
    for c in range(channels.shape[-1]):
        out[:, c] = np.bincount(flat, weights=channels[..., c].ravel(), minlength=n) / cnt
    return out


def _hist_by_unit(L, codes, nbins, n, cnt):
    h = np.bincount((L * nbins + codes).ravel(), minlength=n * nbins).reshape(n, nbins)
    return (h / cnt[:, None]).astype(np.float32)


def extract(img, mask=None, mode="slic", num_classes=12, **kw):
    """Retourne (X [n,d], L [H,W], y_major [n] ou None, purity [n] ou None)."""
    H, W = img.shape[:2]
    L = unit_map(img, mode, **kw)
    n = int(L.max()) + 1
    cnt = np.bincount(L.ravel(), minlength=n).astype(np.float32)
    cnt = np.maximum(cnt, 1)

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] /= 180.0
    hsv[..., 1:] /= 255.0
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # couleur : moyenne et écart-type par unité
    col = np.concatenate([lab, hsv], axis=-1)                       # 6 canaux
    mean = _mean_by_unit(L, col, n, cnt)
    mean2 = _mean_by_unit(L, col ** 2, n, cnt)
    std = np.sqrt(np.maximum(mean2 - mean ** 2, 0))

    # couleur : histogrammes H, S, V
    hq = np.minimum((hsv[..., 0] * HUE_BINS).astype(np.int64), HUE_BINS - 1)
    sq = np.minimum((hsv[..., 1] * SAT_BINS).astype(np.int64), SAT_BINS - 1)
    vq = np.minimum((hsv[..., 2] * VAL_BINS).astype(np.int64), VAL_BINS - 1)
    hist_h = _hist_by_unit(L, hq, HUE_BINS, n, cnt)
    hist_s = _hist_by_unit(L, sq, SAT_BINS, n, cnt)
    hist_v = _hist_by_unit(L, vq, VAL_BINS, n, cnt)

    # texture : amplitude du gradient (Sobel) + LBP uniforme
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = (np.sqrt(gx ** 2 + gy ** 2) / 1020.0)[..., None]
    g_mean = _mean_by_unit(L, mag, n, cnt)
    g_std = np.sqrt(np.maximum(_mean_by_unit(L, mag ** 2, n, cnt) - g_mean ** 2, 0))
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform").astype(np.int64)
    hist_lbp = _hist_by_unit(L, lbp, LBP_BINS, n, cnt)

    # forme / gradients orientés : HOG dense par cellules, moyenné par unité
    cell = max(H // 16, 8)
    hg = hog(gray, orientations=HOG_BINS, pixels_per_cell=(cell, cell),
             cells_per_block=(1, 1), feature_vector=False)
    hg = hg.reshape(hg.shape[0], hg.shape[1], HOG_BINS)
    hg = np.repeat(np.repeat(hg, cell, axis=0), cell, axis=1)
    hg = np.pad(hg, ((0, max(H - hg.shape[0], 0)), (0, max(W - hg.shape[1], 0)), (0, 0)),
                mode="edge")[:H, :W]
    hog_u = _mean_by_unit(L, hg.astype(np.float32), n, cnt)

    # position et taille
    yy, xx = np.mgrid[0:H, 0:W]
    pos = np.stack([xx / W, yy / H], axis=-1).astype(np.float32)
    pos_u = _mean_by_unit(L, pos, n, cnt)
    area = (cnt / (H * W))[:, None].astype(np.float32)

    X = np.concatenate([mean[:, :3], mean[:, 3:], std[:, :3], std[:, 3:],
                        hist_h, hist_s, hist_v, g_mean, g_std, hist_lbp,
                        hog_u, pos_u, area], axis=1).astype(np.float32)
    assert X.shape[1] == len(feature_names()), (X.shape, len(feature_names()))

    y_major = purity = None
    if mask is not None:
        joint = np.bincount((L * num_classes + mask.astype(np.int64)).ravel(),
                            minlength=n * num_classes).reshape(n, num_classes)
        y_major = joint.argmax(1).astype(np.uint8)
        purity = (joint.max(1) / cnt).astype(np.float32)
    return X, L, y_major, purity


def extract_many(X_imgs, Y_masks, indices, mode="slic", num_classes=12, n_jobs=-1, **kw):
    """Extraction parallèle. Retourne des listes par image : X, L, y_major, purity."""
    def one(i):
        m = None if Y_masks is None else np.asarray(Y_masks[i])
        return extract(np.asarray(X_imgs[i]), m, mode=mode, num_classes=num_classes, **kw)
    res = Parallel(n_jobs=n_jobs, batch_size=8)(delayed(one)(i) for i in indices)
    Xs, Ls, ys, ps = zip(*res)
    return list(Xs), list(Ls), list(ys), list(ps)


def save_feats(path, Xs, Ls, ys=None):
    """Sauvegarde les caractéristiques extraites (reprise possible après déconnexion Colab)."""
    sizes = np.array([len(a) for a in Xs])
    np.savez_compressed(
        path, X=np.concatenate(Xs), sizes=sizes, L=np.stack(Ls).astype(np.uint16),
        y=(np.concatenate(ys).astype(np.uint8) if ys is not None else np.zeros(0, np.uint8)))


def load_feats(path):
    d = np.load(path)
    cut = np.cumsum(d["sizes"])[:-1]
    Xs = np.split(d["X"], cut)
    Ls = [l.astype(np.int32) for l in d["L"]]
    ys = np.split(d["y"], cut) if len(d["y"]) else None
    return Xs, Ls, ys


# ----------------------------------------------------------------------------
# 3. Données d'entraînement et classifieurs
# ----------------------------------------------------------------------------
def stack(Xs, ys):
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0).astype(np.int64)
    img_id = np.concatenate([np.full(len(a), i) for i, a in enumerate(Xs)])
    return X, y, img_id


def balanced_subsample(y, per_class, seed=42):
    """Indices tirés au hasard, au plus `per_class` par classe (corrige le déséquilibre)."""
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) > per_class:
            idx = rng.choice(idx, per_class, replace=False)
        keep.append(idx)
    return np.sort(np.concatenate(keep))


def make_classifiers(seed=42):
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        # class_weight='balanced' + échantillonnage équilibré (cf. balanced_subsample)
        "SVM_RBF": make_pipeline(StandardScaler(),
                                 SVC(C=10, gamma="scale", class_weight="balanced")),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                               class_weight="balanced_subsample",
                                               random_state=seed),
        "kNN": make_pipeline(StandardScaler(),
                             KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1)),
        "HistGB": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                                 class_weight="balanced", random_state=seed),
    }


def unit_scores(clf, X, num_classes):
    """Scores par classe (n, num_classes), type probabilité, quel que soit le classifieur."""
    if hasattr(clf, "predict_proba"):
        s = clf.predict_proba(X)
    else:                                                   # SVM : softmax du score de décision
        d = clf.decision_function(X)
        d = d - d.max(axis=1, keepdims=True)
        e = np.exp(d)
        s = e / e.sum(axis=1, keepdims=True)
    classes = clf.classes_
    full = np.zeros((len(X), num_classes), dtype=np.float32)
    full[:, classes] = s
    return full


# ----------------------------------------------------------------------------
# 4. Carte de classes à partir des scores par unité
# ----------------------------------------------------------------------------
def paint(L, scores, sigma=0.0):
    """Peint les scores sur les pixels de chaque unité, lisse (filtre gaussien, vu en TP02)
    puis prend la classe la plus probable."""
    P = scores[L]                                           # (H, W, C)
    if sigma > 0:
        k = int(2 * round(3 * sigma) + 1)
        P = np.stack([cv2.GaussianBlur(P[..., c], (k, k), sigma)
                      for c in range(P.shape[-1])], axis=-1)
    return P.argmax(-1).astype(np.uint8)


def oracle_map(L, y_major):
    """Borne supérieure : chaque unité reçoit sa vraie classe majoritaire."""
    return y_major[L].astype(np.uint8)


def predict_maps(clf, Xs, Ls, num_classes, cols=None, sigma=0.0):
    """Prédit toutes les images d'un coup (un seul appel au classifieur), renvoie les cartes."""
    sizes = [len(a) for a in Xs]
    Xall = np.concatenate(Xs, axis=0)
    if cols is not None:
        Xall = Xall[:, cols]
    S = unit_scores(clf, Xall, num_classes)
    parts = np.split(S, np.cumsum(sizes)[:-1])
    return [paint(L, s, sigma) for L, s in zip(Ls, parts)]