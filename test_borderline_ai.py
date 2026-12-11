# -*- coding: utf-8 -*-
"""borderline_ai: runners just under the sharpness line are AI-enhanced into their own
folder, the bib region keeps the original pixels, and nothing else changes.

Uses a fake "AI" (an inverted image) so it is easy to see which pixels came from where.

    python test_borderline_ai.py
"""

from test_support import *      # noqa: F401,F403
from test_support import chk, finish, make_engine, fresh_root, crisp_image, keypoints, run_photo, cv2, np


class FakeSR:
    """Stands in for RealESRGANer: upscales, then inverts, so AI pixels are recognisable."""
    tile_size = 0

    def __init__(self):
        self.calls = 0

    def enhance(self, img, outscale=4):
        self.calls += 1
        h, w = img.shape[:2]
        up = cv2.resize(img, (int(round(w * outscale)), int(round(h * outscale))), interpolation=cv2.INTER_LINEAR)
        return 255 - up, None


import threading                                     # noqa: E402

img = crisp_image(3000, 2000)
box = (1100.0, 300.0, 1900.0, 1900.0)


def engine(sharp, sr=True, protect=True):
    e = make_engine(fresh_root(), [("image_quality", "target_height", 1200),
                                   ("selection_filters", "min_sharpness_threshold", 250),
                                   ("selection_filters", "premium_min_sharpness", 0),
                                   ("borderline_ai", "protect_bib", protect)])
    e.cfg["debug"]["write_csv"] = True                 # crop coordinates are read from the report
    e._realesrgan = None
    e._realesrgan_lock = threading.Lock()
    e._borderline_sr = FakeSR() if sr else None
    e.get_subject_sharpness = lambda *a, **k: float(sharp)
    return e


# 1. borderline runner, AI available -> own folder, tagged name, nothing in A_Premium
e = engine(240)
out = run_photo(e, img, [box], [0.9], [keypoints(box)])
chk("borderline runner -> one crop in A_Premium_KI", len(out) == 1 and out[0].startswith("A_Premium_KI/"), out)
chk("...file name carries the KI tag", out and "_KI-runner00_" in out[0], out)
chk("...no crop in A_Premium", not any(o.startswith("A_Premium/") for o in out))
chk("...counted as quality_premium_ai", e.stats.get("quality_premium_ai") == 1 and not e.stats.get("blurred"), e.stats)
chk("...the AI ran once", e._borderline_sr.calls == 1)

# 2. bib region keeps original pixels, the rest is AI
res = cv2.imread(str(e.output_folder / out[0])).astype(np.float32)
H, W = res.shape[:2]
torso = res[int(H * 0.40):int(H * 0.50), int(W * 0.40):int(W * 0.60)]   # middle of the torso
head = res[int(H * 0.02):int(H * 0.08), int(W * 0.40):int(W * 0.60)]    # above the shoulders
# AI pixels are inverted: a crisp random image and its inverse both average ~127, so
# compare against the original crop region instead.
crop = img[int(e.report_rows[-1]["crop_y1"]):int(e.report_rows[-1]["crop_y2"]),
           int(e.report_rows[-1]["crop_x1"]):int(e.report_rows[-1]["crop_x2"])]
trim, x0, y0 = e._trim_to_aspect(crop)
honest = cv2.resize(trim, (W, H), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
ai = (255 - cv2.resize(trim, (W, H), interpolation=cv2.INTER_LINEAR)).astype(np.float32)


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


hs = (slice(int(H * 0.40), int(H * 0.50)), slice(int(W * 0.40), int(W * 0.60)))
hd = (slice(int(H * 0.02), int(H * 0.08)), slice(int(W * 0.40), int(W * 0.60)))
chk("torso (bib) follows the original pixels", corr(torso, honest[hs]) > 0.5, round(corr(torso, honest[hs]), 2))
chk("head follows the AI pixels", corr(head, ai[hd]) > 0.5, round(corr(head, ai[hd]), 2))

e = engine(240, protect=False)
out = run_photo(e, img, [box], [0.9], [keypoints(box)])
res = cv2.imread(str(e.output_folder / out[0])).astype(np.float32)
chk("protect_bib off: torso is AI too", corr(res[hs], ai[hs]) > 0.5)

# 3. under the band, or no GPU model -> exactly as before (blurred, nothing saved)
for label, eng in (("below the band (sharpness 200)", engine(200)), ("no CUDA model", engine(240, sr=False))):
    out = run_photo(eng, img, [box], [0.9], [keypoints(box)])
    chk(f"{label}: nothing saved, counted blurred", out == [] and eng.stats.get("blurred") == 1, (out, eng.stats))

# 4. a sharp runner is untouched by AI and lands in A_Premium
e = engine(400)
out = run_photo(e, img, [box], [0.9], [keypoints(box)])
chk("sharp runner -> A_Premium, AI not called", len(out) == 1 and out[0].startswith("A_Premium/")
    and e._borderline_sr.calls == 0, out)

# 5. a borderline runner that would not be Premium even at the line is still dropped
cut = (1400.0, 500.0, 3000.0, 1700.0)                    # cut by the right edge
e = engine(240)
out = run_photo(e, img, [cut], [0.9], [keypoints(cut)])
chk("borderline but cut off -> dropped, AI not called", out == [] and e._borderline_sr.calls == 0, out)
finish()
