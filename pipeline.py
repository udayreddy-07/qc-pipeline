"""QC pipeline: fetch from Apify + ONNX grade, write to Neon.
Runs as GitHub Actions cron (--once) or local loop.
    python pipeline.py --once    # single tick then exit (for CI)
    python pipeline.py           # loop forever (for local)
"""
import io, json, logging, math, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psycopg2
import psycopg2.extras
import requests
from PIL import Image
import onnxruntime as ort

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pipeline")

# ---- config ----
DATABASE_URL = os.environ.get("DATABASE_URL", "")
APIFY_TOKENS = [t.strip() for t in (os.environ.get("APIFY_TOKENS") or os.environ.get("APIFY_TOKEN") or "").split(",") if t.strip()]
FETCH_BATCH = max(1, min(20, int(os.environ.get("FETCH_BATCH", "8"))))
GRADE_BATCH = max(1, min(20, int(os.environ.get("GRADE_BATCH", "8"))))
PARALLEL_TOKENS = max(1, int(os.environ.get("PARALLEL_TOKENS", "5")))
PIPELINE_INTERVAL = max(60, int(os.environ.get("PIPELINE_INTERVAL", "300")))
MAX_FETCH_ROUNDS = max(1, int(os.environ.get("MAX_FETCH_ROUNDS", "5")))
MAX_GRADE_ROUNDS = max(1, int(os.environ.get("MAX_GRADE_ROUNDS", "20")))

if not DATABASE_URL:
    log.error("DATABASE_URL not set")
    sys.exit(1)

# ---- ONNX grader ----
TIERS = ['MAGENTA', 'GREEN', 'YELLOW', 'CYAN', 'WHITE']
NICHE = r'beauty|makeup|make-up|mua|skin ?care|skincare|fashion|style|stylist|outfit|ootd|lookbook|hair|nail|lipstick|serum|cosmetic|glam|grwm|jewel|saree|kurti|lehenga|ethnic|wardrobe|haul|aesthetic|model|lifestyle|fragrance|perfume'
OFF_NICHE = r'food|recipe|cook|chef|travel|comedy|funny|meme|prank|gaming|gamer|tech|crypto|trading|stock|motivat|quote|news|cricket|politic|devotion|bhakti|god|astro|education|study|teacher|coach|real ?estate|car|bike|pet|dog|cat'
UGC = r'ugc|unbox|honest review|product review|review|pr package|pr unboxing|haul|finds|amazon|meesho|myntra|flipkart|nykaa|link in bio|comment for link|affiliate|shop'
MEME = r'meme|text that says|screenshot|cartoon|illustration'
FACE = r'person|people|selfie|smiling|closeup|standing|sitting|woman|man|girl'
PRODUCT = r'bottle|jar|tube|cosmetics|lotion|cream|product|package|box|perfume'
CATS = ['digital creator', 'personal blog', 'blogger', 'artist', 'public figure', 'model', 'beauty', 'fashion',
        'makeup artist', 'video creator', 'entrepreneur', 'health/beauty', 'shopping & retail', 'clothing']

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

ASSET = Path(__file__).resolve().parent / "onnx_grader"
_sess = ort.InferenceSession(str(ASSET / "clip_visual_int8.onnx"), providers=["CPUExecutionProvider"])
_W = np.load(str(ASSET / "fusion_np.npz"))
_meta = json.load(open(ASSET / "fusion_meta.json"))
META_NAMES = _meta["meta_names"]
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/122 Safari/537.36"}
MAX_IMG = 8
log.info("ONNX model loaded")


def hits(pat, text):
    return len(re.findall(pat, text, flags=re.I))


def _preprocess(img, n=224):
    img = img.convert("RGB")
    w, h = img.size
    s = n / min(w, h)
    img = img.resize((max(n, round(w * s)), max(n, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - n) // 2, (h - n) // 2
    img = img.crop((l, t, l + n, t + n))
    a = (np.asarray(img, np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)


def _softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def _fetch_img(url):
    try:
        r = requests.get(url, headers=UA, timeout=12)
        if r.status_code == 200:
            return _preprocess(Image.open(io.BytesIO(r.content)))
    except Exception:
        pass
    return None


def meta_features(v):
    if not v or not v.get("ok"):
        return None
    f = {}
    fol = v.get("followers") or 0
    med = v.get("media") or []
    f["log_followers"] = math.log1p(fol)
    f["log_following"] = math.log1p(v.get("following") or 0)
    f["log_posts"] = math.log1p(v.get("posts") or 0)
    f["follow_ratio"] = min((v.get("following") or 0) / max(fol, 1), 5)
    f["posts_per_1k_fol"] = min((v.get("posts") or 0) / max(fol, 1) * 1000, 50)
    f["private"] = float(bool(v.get("is_private")))
    f["verified"] = float(bool(v.get("is_verified")))
    f["business"] = float(bool(v.get("is_business")))
    f["acct_creator"] = float(v.get("account_type") == 3)
    f["acct_business"] = float(v.get("account_type") == 2)
    f["has_link"] = float(bool(v.get("external_url") or v.get("bio_links")))
    hl = v.get("highlights") or []
    f["n_highlights"] = min(len(hl), 30) / 10
    f["n_media"] = len(med) / 12
    likes = [m["likes"] for m in med if m.get("likes") is not None]
    views = [m["views"] for m in med if m.get("views")]
    cmts = [m["comments"] for m in med if m.get("comments") is not None]
    f["eng_like_rate"] = math.log1p(np.median(likes) / max(fol, 1) * 1000) if likes else 0
    f["eng_cmt_rate"] = math.log1p(np.median(cmts) / max(fol, 1) * 1000) if cmts else 0
    f["eng_view_rate"] = math.log1p(np.median(views) / max(fol, 1) * 100) if views else 0
    f["likes_hidden"] = float(len(likes) < len(med) / 2) if med else 0
    f["reel_frac"] = np.mean([m.get("product") == "clips" for m in med]) if med else 0
    f["carousel_frac"] = np.mean([m.get("type") == 8 for m in med]) if med else 0
    f["paid_frac"] = np.mean([m.get("paid") or (m.get("sponsors") or 0) > 0 for m in med]) if med else 0
    ts = sorted(m["ts"] for m in med if m.get("ts"))
    now = datetime.now(timezone.utc).timestamp()
    f["days_since_post"] = math.log1p((now - ts[-1]) / 86400) if ts else 6
    f["days_per_post"] = math.log1p((ts[-1] - ts[0]) / 86400 / max(len(ts) - 1, 1)) if len(ts) > 1 else 4
    caps = [m.get("caption") or "" for m in med]
    alts = " ".join(m.get("alt") or "" for m in med)
    bio = (v.get("biography") or "") + " " + (v.get("full_name") or "")
    cat = (v.get("category") or "").lower()
    hlt = " ".join(hl)
    alltext = " ".join([bio, cat, hlt] + caps)
    f["cap_len"] = math.log1p(np.mean([len(c) for c in caps])) if caps else 0
    f["hashtags"] = math.log1p(np.mean([c.count("#") for c in caps])) if caps else 0
    f["mentions"] = math.log1p(np.mean([c.count("@") for c in caps])) if caps else 0
    f["niche_bio"] = min(hits(NICHE, bio + " " + cat), 5)
    f["niche_all"] = math.log1p(hits(NICHE, alltext))
    f["offniche_bio"] = min(hits(OFF_NICHE, bio + " " + cat), 5)
    f["offniche_all"] = math.log1p(hits(OFF_NICHE, alltext))
    f["ugc_name"] = float(bool(re.search(r"ugc", (v.get("_handle") or "") + bio, re.I)))
    f["ugc_all"] = math.log1p(hits(UGC, alltext))
    f["ugc_hl"] = min(hits(UGC, hlt), 5)
    f["meme_alt"] = math.log1p(hits(MEME, alts))
    f["face_alt"] = math.log1p(hits(FACE, alts))
    f["product_alt"] = math.log1p(hits(PRODUCT, alts))
    f["collab_bio"] = float(bool(re.search(r"collab|dm for|business|enquir|pr ", bio, re.I)))
    f["email_bio"] = float("@" in bio and "." in bio and bool(re.search(r"\S+@\S+\.\w+", bio)))
    for c in CATS:
        f["cat_" + c] = float(c in cat)
    f["cat_missing"] = float(not cat)
    return f


def grade_one(rec):
    v = dict(rec.get("profile") or {})
    v["_handle"] = rec.get("username", "")
    v.setdefault("ok", True)
    mf = meta_features(v)
    if mf is None:
        return None
    urls = [m["thumb"] for m in (v.get("media") or []) if m.get("thumb")][:MAX_IMG]
    if urls:
        with ThreadPoolExecutor(max_workers=8) as ex:
            tiles = [t for t in ex.map(_fetch_img, urls) if t is not None]
    else:
        tiles = []
    if tiles:
        x = np.stack(tiles).astype(np.float32)
        E = _sess.run(None, {"pixel_values": x})[0]
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
        lp = E @ _W["img_coef"].T + _W["img_intercept"]
        lp = np.log(_softmax(lp) + 1e-12).mean(0)
        pi = _softmax(lp)
        n_img = int(len(E))
    else:
        pi = np.full(len(TIERS), 1.0 / len(TIERS))
        n_img = 0
    xm = np.array([mf[k] for k in META_NAMES], np.float32)
    X = np.concatenate([xm, np.log(pi + 1e-6)])
    Xs = (X - _W["sc_mean"]) / _W["sc_scale"]
    P = _softmax(Xs @ _W["st_coef"].T + _W["st_intercept"])
    i = int(P.argmax())
    tier = TIERS[i]
    if tier == "WHITE":
        bio = (v.get("biography") or "") + " " + (v.get("full_name") or "") + " " + (v.get("category") or "")
        if re.search(NICHE, bio, re.I):
            tier = "YELLOW"
    return {"username": rec.get("username"), "tier": tier, "confidence": round(float(P[i]), 4),
            "probs": {t: round(float(P[j]), 4) for j, t in enumerate(TIERS)}, "n_images": n_img}


# ---- Apify fetch ----
ACTOR = "apify~instagram-profile-scraper"


def apify_fetch(usernames, token, timeout_sec=50):
    url = f"https://api.apify.com/v2/acts/{ACTOR}/run-sync-get-dataset-items?timeout={timeout_sec}&token={token}"
    r = requests.post(url, json={"usernames": usernames, "resultsLimit": 12}, timeout=timeout_sec + 15)
    r.raise_for_status()
    return r.json()


def slim_post(p):
    t = p.get("type", "")
    ptype = 8 if t == "Sidecar" else (2 if t == "Video" else 1)
    likes = p.get("likesCount")
    if likes is not None and likes < 0:
        likes = None
    comments = p.get("commentsCount")
    if comments is not None and comments < 0:
        comments = None
    ts = None
    ts_str = p.get("timestamp")
    if ts_str:
        try:
            ts = int(datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp())
        except (ValueError, TypeError):
            pass
    images = p.get("images") or []
    return {
        "type": ptype, "product": "clips" if t == "Video" else "feed",
        "likes": likes, "comments": comments,
        "views": p.get("videoViewCount") or p.get("videoPlayCount") or None,
        "ts": ts, "alt": p.get("alt", ""), "paid": bool(p.get("isSponsored")),
        "sponsors": 0, "caption": (p.get("caption") or "")[:400],
        "thumb": p.get("displayUrl") or (images[0] if images else None),
    }


def slim_profile(p):
    posts = p.get("latestPosts") or []
    ext_urls = p.get("externalUrls") or []
    media = [sp for sp in (slim_post(post) for post in posts[:12]) if sp.get("thumb")]
    return {
        "ok": True, "username": p.get("username", ""),
        "full_name": p.get("fullName", ""), "biography": p.get("biography", ""),
        "category": p.get("businessCategoryName", ""),
        "followers": p.get("followersCount") or 0, "following": p.get("followsCount") or 0,
        "posts": p.get("postsCount") or 0,
        "is_private": bool(p.get("private")), "is_verified": bool(p.get("verified")),
        "is_business": bool(p.get("isBusinessAccount")),
        "account_type": 2 if p.get("isBusinessAccount") else None,
        "external_url": (ext_urls[0].get("url", "") if ext_urls else "") or p.get("externalUrl", ""),
        "bio_links": len(ext_urls), "highlights": [], "media": media,
    }


# ---- Pipeline logic ----
def get_control(conn):
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute("SELECT fetch_enabled, grade_enabled FROM control WHERE id = 1")
    row = cur.fetchone()
    cur.close()
    return row or {"fetch_enabled": True, "grade_enabled": True}


def do_fetch(conn):
    if not APIFY_TOKENS:
        return None, None
    n_parallel = min(len(APIFY_TOKENS), PARALLEL_TOKENS)
    shuffled = list(APIFY_TOKENS)
    random.shuffle(shuffled)
    tokens = shuffled[:n_parallel]
    total_batch = FETCH_BATCH * n_parallel

    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute("""
        UPDATE creators SET status = 'fetching', updated_at = now()
        WHERE username IN (
            SELECT username FROM creators
            WHERE status = 'pending' OR (status = 'error' AND fetch_attempts < 3)
            ORDER BY fetch_attempts, username
            LIMIT %s FOR UPDATE SKIP LOCKED
        ) RETURNING username""", (total_batch,))
    rows = cur.fetchall()
    conn.commit()
    if not rows:
        cur.close()
        return None, None

    usernames = [r["username"] for r in rows]
    sub_batches = []
    for i, token in enumerate(tokens):
        names = usernames[i * FETCH_BATCH:(i + 1) * FETCH_BATCH]
        if names:
            sub_batches.append((token, names))

    ok = failed = 0
    detail = ""

    def run_sub(args):
        token, names = args
        try:
            return names, apify_fetch(names, token, 50), None
        except Exception as e:
            return names, None, e

    with ThreadPoolExecutor(max_workers=n_parallel) as ex:
        results = list(ex.map(run_sub, sub_batches))

    for names, items, error in results:
        if error or not items:
            failed += len(names)
            if not detail:
                detail = str(error)[:180]
            cur.execute("UPDATE creators SET status='pending', updated_at=now() WHERE username=ANY(%s) AND status='fetching'", (names,))
            conn.commit()
            continue
        by_name = {}
        for it in items:
            if it and it.get("username"):
                by_name[it["username"].lower()] = it
        for u in names:
            try:
                it = by_name.get(u.lower())
                if it and not it.get("error") and (it.get("followersCount") is not None or it.get("latestPosts")):
                    prof = slim_profile(it)
                    prof_str = json.dumps(prof, ensure_ascii=False).replace("\x00", "")
                    cur.execute("""UPDATE creators SET status='fetched', profile=%s::jsonb,
                        followers=COALESCE(%s, followers), fetched_at=now(), fetch_attempts=fetch_attempts+1,
                        error=NULL, updated_at=now() WHERE username=%s""",
                        (prof_str, prof.get("followers"), u))
                    ok += 1
                else:
                    err_msg = str(it.get("error", ""))[:180] if it and it.get("error") else "not returned"
                    cur.execute("UPDATE creators SET status='error', fetch_attempts=fetch_attempts+1, error=%s, updated_at=now() WHERE username=%s", (err_msg, u))
                    failed += 1
            except Exception as e:
                cur.execute("UPDATE creators SET status='error', fetch_attempts=fetch_attempts+1, error=%s, updated_at=now() WHERE username=%s", (str(e)[:180], u))
                failed += 1
        conn.commit()

    cur.execute("INSERT INTO runlog (kind, ok, failed, detail) VALUES ('fetch', %s, %s, %s)", (ok, failed, detail))
    conn.commit()
    cur.close()
    return ok, failed


def do_grade(conn):
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute("""
        UPDATE creators SET status='grading', updated_at=now()
        WHERE username IN (
            SELECT username FROM creators WHERE status='fetched'
            ORDER BY fetched_at LIMIT %s FOR UPDATE SKIP LOCKED
        ) RETURNING username, profile""", (GRADE_BATCH,))
    rows = cur.fetchall()
    conn.commit()
    if not rows:
        cur.close()
        return None, None

    ok = failed = 0
    for r in rows:
        try:
            g = grade_one({"username": r["username"], "profile": r["profile"]})
            if g and g.get("tier"):
                cur.execute("""UPDATE creators SET status='graded', tier=%s, confidence=%s,
                    probs=%s, graded_by='cloud-ci', graded_at=now(), error=NULL, updated_at=now()
                    WHERE username=%s""",
                    (g["tier"], g["confidence"], psycopg2.extras.Json(g.get("probs", {})), r["username"]))
                ok += 1
            else:
                cur.execute("UPDATE creators SET status='error', error='grade: no features' WHERE username=%s", (r["username"],))
                failed += 1
        except Exception as e:
            log.error(f"grade error {r['username']}: {e}")
            cur.execute("UPDATE creators SET status='fetched', error=%s WHERE username=%s", (str(e)[:180], r["username"]))
            failed += 1

    cur.execute("INSERT INTO runlog (kind, ok, failed, detail) VALUES ('grade', %s, %s, 'cloud-ci')", (ok, failed))
    conn.commit()
    cur.close()
    return ok, failed


def pipeline_tick():
    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = False
    try:
        ctrl = get_control(conn)

        if ctrl.get("fetch_enabled", True) and APIFY_TOKENS:
            total_ok = total_fail = 0
            for _ in range(MAX_FETCH_ROUNDS):
                result = do_fetch(conn)
                if result[0] is None:
                    break
                total_ok += result[0]
                total_fail += result[1]
            if total_ok or total_fail:
                log.info(f"FETCH: ok={total_ok} failed={total_fail}")
            else:
                log.info("FETCH: nothing pending")
        else:
            log.info("FETCH: disabled or no tokens")

        if ctrl.get("grade_enabled", True):
            total_ok = total_fail = 0
            for _ in range(MAX_GRADE_ROUNDS):
                result = do_grade(conn)
                if result[0] is None:
                    break
                total_ok += result[0]
                total_fail += result[1]
            if total_ok or total_fail:
                log.info(f"GRADE: ok={total_ok} failed={total_fail}")
            else:
                log.info("GRADE: nothing to grade")
        else:
            log.info("GRADE: disabled")
    finally:
        conn.close()


def main():
    once = "--once" in sys.argv
    log.info(f"Pipeline {'single run' if once else 'loop'} (grade_batch={GRADE_BATCH}, max_grade_rounds={MAX_GRADE_ROUNDS})")
    log.info(f"Apify tokens: {len(APIFY_TOKENS)}")

    if once:
        pipeline_tick()
        log.info("Done (single run)")
    else:
        tick = 0
        while True:
            tick += 1
            log.info(f"--- tick {tick} ---")
            try:
                pipeline_tick()
            except KeyboardInterrupt:
                raise
            except Exception as e:
                log.error(f"tick error: {e}")
            log.info(f"sleeping {PIPELINE_INTERVAL}s...")
            try:
                time.sleep(PIPELINE_INTERVAL)
            except KeyboardInterrupt:
                log.info("Stopped.")
                break


if __name__ == "__main__":
    main()
