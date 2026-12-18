"""Module commun du projet CV : classes, métriques, sauvegarde des résultats.

Utilisé à l'identique par les trois méthodes (Bloc 1 classique, Bloc 2 ML, Bloc 3 DL)
afin que la comparaison soit équitable.
"""
import json
import os
import numpy as np

IMG_SIZE = 256
MIN_AREA_FRAC = 0.01   # une classe est "présente" si elle couvre >= 1 % de l'image


# ----------------------------------------------------------------------------
# Configuration et remapping des classes
# ----------------------------------------------------------------------------
def load_config(project_dir):
    with open(os.path.join(project_dir, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def build_lut(kept_ids, n_original=104):
    """Table de correspondance : id FoodSeg103 -> id réduit.
    0 = fond, 1..K = ingrédients retenus, K+1 = autre."""
    other = len(kept_ids) + 1
    lut = np.full(n_original, other, dtype=np.uint8)
    lut[0] = 0
    for new_id, old_id in enumerate(kept_ids, start=1):
        lut[old_id] = new_id
    return lut


def remap_mask(mask, lut):
    return lut[mask]


# ----------------------------------------------------------------------------
# Métriques
# ----------------------------------------------------------------------------
class Evaluator:
    """Accumule les métriques image par image (pas besoin de tout garder en mémoire).

    num_classes = K + 2 (fond, K ingrédients, autre). Les ingrédients sont 1..K.
    """

    def __init__(self, num_classes):
        self.n = num_classes
        self.k = num_classes - 2
        self.cm = np.zeros((self.n, self.n), dtype=np.int64)
        # présence d'ingrédients (micro, et par classe)
        self.tp = np.zeros(self.n, dtype=np.int64)
        self.fp = np.zeros(self.n, dtype=np.int64)
        self.fn = np.zeros(self.n, dtype=np.int64)
        # IoU aliment/fond (aliment = tout sauf la classe 0)
        self.food_inter = 0
        self.food_union = 0
        self.n_images = 0

    def update(self, y_true, y_pred):
        y_true = np.asarray(y_true).astype(np.int64)
        y_pred = np.asarray(y_pred).astype(np.int64)
        assert y_true.shape == y_pred.shape, f"formes différentes : {y_true.shape} vs {y_pred.shape}"
        n = self.n
        self.cm += np.bincount(
            n * y_true.ravel() + y_pred.ravel(), minlength=n * n
        ).reshape(n, n)

        thr = MIN_AREA_FRAC * y_true.size
        c_true = np.bincount(y_true.ravel(), minlength=n)
        c_pred = np.bincount(y_pred.ravel(), minlength=n)
        p_true = c_true >= thr
        p_pred = c_pred >= thr
        # on ne compte que les ingrédients (1..K), pas fond ni autre
        sel = np.zeros(n, dtype=bool)
        sel[1:self.k + 1] = True
        self.tp += (p_true & p_pred & sel)
        self.fp += (~p_true & p_pred & sel)
        self.fn += (p_true & ~p_pred & sel)

        food_t = y_true != 0
        food_p = y_pred != 0
        self.food_inter += int(np.logical_and(food_t, food_p).sum())
        self.food_union += int(np.logical_or(food_t, food_p).sum())
        self.n_images += 1

    # -- résultats ----------------------------------------------------------
    def iou_per_class(self):
        tp = np.diag(self.cm).astype(float)
        fp = self.cm.sum(axis=0) - tp
        fn = self.cm.sum(axis=1) - tp
        denom = tp + fp + fn
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(denom > 0, tp / denom, np.nan)
        return iou

    def summary(self):
        iou = self.iou_per_class()
        ingr = iou[1:self.k + 1]
        tp, fp, fn = self.tp.sum(), self.fp.sum(), self.fn.sum()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return {
            "n_images": self.n_images,
            "pixel_accuracy": float(np.trace(self.cm) / max(self.cm.sum(), 1)),
            "miou_ingredients": float(np.nanmean(ingr)),
            "miou_all": float(np.nanmean(iou)),
            "iou_food_vs_background": float(self.food_inter / max(self.food_union, 1)),
            "presence_precision": float(prec),
            "presence_recall": float(rec),
            "presence_f1": float(f1),
            "iou_per_class": [None if np.isnan(v) else float(v) for v in iou],
        }


# ----------------------------------------------------------------------------
# Sauvegarde des résultats (un fichier JSON par méthode)
# ----------------------------------------------------------------------------
def save_results(project_dir, method_name, summary, extra=None):
    """Écrit results/<method_name>.json ; extra = infos libres (temps, paramètres...)."""
    out_dir = os.path.join(project_dir, "results")
    os.makedirs(out_dir, exist_ok=True)
    payload = dict(summary)
    payload["method"] = method_name
    if extra:
        payload["extra"] = extra
    path = os.path.join(out_dir, f"{method_name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def load_cache(project_dir, split, mmap=True):
    """Charge le cache commun : renvoie (X uint8 [N,256,256,3], Y uint8 [N,256,256])."""
    mode = "r" if mmap else None
    X = np.load(os.path.join(project_dir, "cache", f"X_{split}.npy"), mmap_mode=mode)
    Y = np.load(os.path.join(project_dir, "cache", f"Y_{split}.npy"), mmap_mode=mode)
    return X, Y
