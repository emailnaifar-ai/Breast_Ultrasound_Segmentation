# =====================================================================================
# [E3] EXPORT OF PER-IMAGE PROBABILITY MAPS -- paste as the last cell of the
# notebook (TEST_SEG is defined in cell 12). No retraining needed:
# to export the maps of an existing checkpoint, run the notebook with
# CKPT_TAG_OVERRIDE = "<run tag>" and SKIP_TRAIN_IF_CKPT = True (CKPT_DIR pointing to the
# attached checkpoint dataset), up to this cell.
#
# Writes {CKPT_DIR}/e3_probmaps/probmaps_<tag>.npz (float16 maps, packed masks):
#   prob_val / prob_test : (n, 384, 384) float16, the map used by the article for the
#                          threshold and for CRC (cache["prob"] after materialize(), i.e.
#                          the selected head with the selected boundary-fusion lambda)
#   gt_val / gt_test     : lesion masks, np.packbits along the last axis
#   name_val / name_test, map_shape, tag, and the operating values of the notebook
#   (nb_seg_threshold, nb_crc_lambda) so that e3_nested_crc_analysis.py can check that it
#   recomputes the same lambda on the original partition.
# Size: ~2 x 101 x 384 x 384 x 2 bytes = 60 MB before compression per run.
# =====================================================================================
import os
import numpy as np

E3_EXPORT = True
E3_DIR = f"{CKPT_DIR}/e3_probmaps"


def e3_export_maps(val_cache, test_cache, tag, extra=None):
    os.makedirs(E3_DIR, exist_ok=True)
    gv = np.asarray(val_cache["gt"]).astype(bool)
    gt_ = np.asarray(test_cache["gt"]).astype(bool)
    meta = {"nb_seg_threshold": float(np.mean(globals().get("OPT_THR", np.nan))),
            "nb_crc_lambda": float(np.mean(globals().get("LAM_OUTER", np.nan))),
            "nb_seg_head": str(val_cache.get("head", globals().get("SEG_HEAD", "sigmoid"))),
            "nb_lambda_bnd": float(val_cache.get("lambda_bnd", 0.0))}
    meta.update(extra or {})
    path = f"{E3_DIR}/probmaps_{tag}.npz"
    np.savez_compressed(
        path,
        prob_val=np.asarray(val_cache["prob"]).astype(np.float16),
        prob_test=np.asarray(test_cache["prob"]).astype(np.float16),
        gt_val=np.packbits(gv, axis=-1), gt_test=np.packbits(gt_, axis=-1),
        name_val=np.array([str(s) for s in val_cache["name"]]),
        name_test=np.array([str(s) for s in test_cache["name"]]),
        map_shape=np.array(gv.shape[1:]), tag=np.array(str(tag)),
        **{k: np.array(v) for k, v in meta.items()})
    print(f"  [E3] maps -> {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    return path


# Export for the checkpoint evaluated by this notebook session (paper pipeline).
# In E1 sessions, e1_notebook_cells.py also calls e3_export_maps() once per stopping rule,
# with the rule's own validation cache and its own threshold and CRC lambda (passed in extra).
if "VAL_SEG" in globals() and "TEST_SEG" in globals() and not globals().get("CV_MODE", False):
    e3_export_maps(VAL_SEG, TEST_SEG, tag=RUN_TAG)
