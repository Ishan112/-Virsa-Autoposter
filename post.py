"""Virsacart AI Autoposter — Carousel-First + Strict Pre-Flight Pipeline:
1. Completes ALL local & AI work FIRST (dedup, 30-image indexing, renaming, local image validation,
   GitHub raw URL pre-flight, and Gemini caption generation).
2. Prioritizes multi-photo Carousel products (2-5 images) first and holds 1-photo products
   until the entire /images folder is 100% indexed (preventing split carousels).
3. Touches Meta Graph API ONLY at the very end once every asset & caption is verified.
"""
import os, sys, io, re, json, base64, time, datetime, urllib.parse
import requests
from PIL import Image, ImageOps

IG_USER_ID = os.environ["IG_USER_ID"]
IG_TOKEN = os.environ["IG_ACCESS_TOKEN"]
GEMINI_KEY = os.environ["GEMINI_API_KEY"]
FB_PAGE_ID = os.environ.get("FB_PAGE_ID", "").strip()
FB_PAGE_TOKEN = os.environ.get("FB_PAGE_TOKEN", "").strip()

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GRAPH = os.environ.get("GRAPH_VERSION", "v21.0")
HOST = os.environ.get("IG_API_HOST", "graph.facebook.com")
BRAND_NOTE = os.environ.get(
    "BRAND_NOTE",
    "Brand: Virsacart (virsacart.com) — Indian heritage store for silk sarees, ethnic wear, "
    "oxidised jewellery, traditional art & handcrafted decor. Tone: warm, aesthetic, trustworthy. "
    "CTA: Shop this piece at virsacart.com (link in bio)."
)
REPO = os.environ["GITHUB_REPOSITORY"]
BRANCH = os.environ.get("GITHUB_REF_NAME", "main")

IMG_DIR = "images"
STATE = "posted.json"
INDEX_FILE = "catalog_index.json"
EXT = (".jpg", ".jpeg")

MAX_CAROUSEL_ITEMS = 5
INDEX_BATCH_SIZE = 30
DUPLICATE_HAMMING_MAX = 3
DUPLICATE_COLOR_MAD_MAX = 8.0
SKU_PREFIX_RE = re.compile(r"^p(\d{3,})_([a-z0-9_]+)_(\d{2,})\.(jpg|jpeg)$", re.IGNORECASE)

CORE_HASHTAGS = [
    "#Virsacart", "#IndianHeritage", "#HandcraftedInIndia",
    "#EthnicElegance", "#IndianArtisans", "#VocalForLocal"
]


def _center_crop(img, frac=0.2):
    w, h = img.size
    return img.crop((int(w * frac), int(h * frac), int(w * (1.0 - frac)), int(h * (1.0 - frac))))


def compute_dhash(path, hash_size=8):
    with Image.open(path) as raw:
        img = ImageOps.exif_transpose(raw).convert("L")
        img = _center_crop(img)
        img = img.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = list(img.get_flattened_data() if hasattr(img, "get_flattened_data") else img.getdata())
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return f"{bits:016x}"


def compute_color_signature(path, grid_size=4):
    """Compact 4x4 RGB center-crop signature (hex) to distinguish color variants with similar dHashes."""
    with Image.open(path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        img = _center_crop(img).resize((grid_size, grid_size), Image.Resampling.LANCZOS)
        pixels = list(img.get_flattened_data() if hasattr(img, "get_flattened_data") else img.getdata())
    return bytes(c for rgb in pixels for c in rgb).hex()


def color_sig_distance(hex1, hex2):
    b1 = bytes.fromhex(hex1)
    b2 = bytes.fromhex(hex2)
    if len(b1) != len(b2) or not b1:
        return float("inf")
    return sum(abs(a - b) for a, b in zip(b1, b2)) / len(b1)


def is_duplicate_match(h1, csig1, h2, csig2):
    if hamming_distance(h1, h2) > DUPLICATE_HAMMING_MAX:
        return False
    if csig1 and csig2:
        return color_sig_distance(csig1, csig2) <= DUPLICATE_COLOR_MAD_MAX
    return True


def hamming_distance(hex1, hex2):
    return (int(hex1, 16) ^ int(hex2, 16)).bit_count()


def b64_small(path, px):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((px, px))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=68)
    return base64.b64encode(buf.getvalue()).decode()


def slugify(text):
    s = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return (s[:32].strip("_") or "heritage_item")


def load_json(path, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2, ensure_ascii=False)


def delete_image_file(fname, reason="processed"):
    path = os.path.join(IMG_DIR, fname)
    if os.path.exists(path):
        try:
            os.remove(path)
            print(f"Deleted from /{IMG_DIR} ({reason}): {fname}")
            return True
        except Exception as e:
            print(f"Warning: could not delete {fname}: {e}")
    return False


def verify_local_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            w, h = img.size
            return w >= 200 and h >= 200
    except Exception:
        return False


def is_url_ready_for_meta(url):
    """Strict pre-flight check so Meta Graph API never fails mid-carousel."""
    try:
        r = requests.head(url, timeout=15, allow_redirects=True)
        if r.status_code != 200:
            return False
        ctype = r.headers.get("Content-Type", "").lower()
        clen = int(r.headers.get("Content-Length", "1024"))
        return ("image" in ctype or "octet-stream" in ctype) and clen > 500
    except Exception:
        return False


_models_cache = None


def get_gemini_models():
    global _models_cache
    if _models_cache is not None:
        return _models_cache
    base = "https://generativelanguage.googleapis.com/v1beta"
    cands = [GEMINI_MODEL, "gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3-flash-preview"]
    try:
        r = requests.get(f"{base}/models", params={"key": GEMINI_KEY, "pageSize": 200}, timeout=60)
        for m in r.json().get("models", []):
            n = m["name"].split("/")[-1]
            bad = ("tts", "image", "live", "embedding", "audio", "robotics", "computer", "2.5")
            if ("generateContent" in m.get("supportedGenerationMethods", [])
                    and n.startswith("gemini") and not any(x in n for x in bad)):
                cands.append(n)
    except Exception as e:
        print("Model list fetch warning:", e)

    def rank(n):
        if n == GEMINI_MODEL:
            return 0
        if "3.5" in n and "flash" in n:
            return 1
        if "flash-lite" in n:
            return 2
        if "flash" in n:
            return 3
        return 4

    _models_cache = sorted(dict.fromkeys(cands), key=rank)
    return _models_cache


def parse_json_safely(raw):
    cleaned = raw.replace("```json", "").replace("```", "").strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned, strict=False)


def call_gemini_json(parts, timeout=180, temperature=0.05, max_tokens=8192):
    base = "https://generativelanguage.googleapis.com/v1beta"
    last = None
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
            "responseMimeType": "application/json",
        },
    }

    for model in get_gemini_models():
        for attempt in range(2):
            r = requests.post(
                f"{base}/models/{model}:generateContent",
                params={"key": GEMINI_KEY},
                timeout=timeout,
                json=payload,
            )
            if r.ok:
                try:
                    text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                    parsed = parse_json_safely(text)
                    print("Gemini model used:", model)
                    return parsed
                except Exception as e:
                    last = f"{model}: invalid JSON ({e})"
                    print("JSON parse warning, trying next model ->", last)
                    break
            elif r.status_code == 429 and attempt == 0:
                print(f"Rate limit (429) on {model}, waiting 25s before retry...")
                time.sleep(25)
                continue
            else:
                last = f"{model}: {r.status_code} {r.text[:220]}"
                print("Model failed ->", last)
                break
    raise RuntimeError(f"No Gemini model returned valid JSON. Last error: {last}")


def index_next_30_images(state, catalog, today_iso):
    """Returns (newly_renamed_set, remaining_unindexed_count)."""
    newly_renamed_this_run = set()

    # Only auto-purge files that were actually posted or retired as extra angles.
    # Never delete by filename solely because of a historical skipped_duplicate entry.
    for entry in state.get("posted", []):
        if entry.get("post_type") == "skipped_duplicate":
            continue
        f = entry.get("file")
        if f and os.path.exists(os.path.join(IMG_DIR, f)):
            delete_image_file(f, reason=entry.get("post_type", "already_logged"))

    # Keep separate reference lists:
    # - finalized_entries: posted & skipped_extra_angle items (can block any file, including unposted SKUs)
    # - active_indexed_entries: currently indexed unposted items (block unindexed uploads, never wipe each other out)
    # skipped_duplicate entries are intentionally excluded so deleted duplicates can never delete their originals.
    finalized_entries = []
    for entry in state.get("posted", []):
        if entry.get("post_type") == "skipped_duplicate":
            continue
        if entry.get("dhash"):
            finalized_entries.append((
                entry["dhash"],
                entry.get("color_sig"),
                entry.get("file", "posted_item"),
            ))

    active_indexed_entries = []
    catalog_records_by_file = {}
    file_aliases = {}
    catalog_dirty = False
    for p_info in catalog.get("products", {}).values():
        for img_rec in p_info.get("images", []):
            fname_rec = img_rec.get("file", "indexed_item")
            orig_rec = img_rec.get("original_file")
            catalog_records_by_file[fname_rec] = img_rec
            aliases = {fname_rec}
            if orig_rec:
                aliases.add(orig_rec)
            file_aliases[fname_rec] = aliases
            if img_rec.get("dhash") and p_info.get("status") != "posted":
                active_indexed_entries.append((
                    img_rec["dhash"],
                    img_rec.get("color_sig"),
                    fname_rec,
                ))

    all_files = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith(EXT))
    sku_files = [f for f in all_files if SKU_PREFIX_RE.match(f)]
    candidate_unindexed = [f for f in all_files if not SKU_PREFIX_RE.match(f)]

    unindexed_files = []
    file_hashes = {}
    file_color_sigs = {}
    accepted_entries = list(finalized_entries) + list(active_indexed_entries)

    # First pass: verify already-indexed SKU files only against finalized (posted/extra-angle) entries,
    # and backfill missing color_sig values without touching Gemini.
    for fname in sku_files:
        path = os.path.join(IMG_DIR, fname)
        try:
            h = compute_dhash(path)
            csig = compute_color_signature(path)
        except Exception as e:
            print(f"Unreadable image skipped: {fname} ({e})")
            continue

        self_aliases = file_aliases.get(fname, {fname})
        dup_of = None
        for kh, kcsig, kname in finalized_entries:
            if kname not in self_aliases and is_duplicate_match(h, csig, kh, kcsig):
                dup_of = kname
                break

        if dup_of:
            print(f"Duplicate blocked & deleted during scan: {fname} == {dup_of}")
            state["posted"].append({
                "file": fname,
                "dhash": h,
                "color_sig": csig,
                "date": today_iso,
                "post_type": "skipped_duplicate",
                "duplicate_of": dup_of
            })
            delete_image_file(fname, reason="duplicate_scan")
            continue

        file_hashes[fname] = h
        file_color_sigs[fname] = csig
        img_rec = catalog_records_by_file.get(fname)
        if img_rec is not None:
            if img_rec.get("color_sig") != csig:
                img_rec["color_sig"] = csig
                catalog_dirty = True
        else:
            accepted_entries.append((h, csig, fname))

    # Refresh active_indexed_entries in accepted_entries with backfilled color_sigs.
    accepted_entries = list(finalized_entries)
    for fname in sku_files:
        if fname in file_hashes:
            accepted_entries.append((file_hashes[fname], file_color_sigs[fname], fname))
    for p_info in catalog.get("products", {}).values():
        if p_info.get("status") == "posted":
            continue
        for img_rec in p_info.get("images", []):
            rf = img_rec.get("file")
            if img_rec.get("dhash") and rf not in file_hashes:
                accepted_entries.append((img_rec["dhash"], img_rec.get("color_sig"), rf or "indexed_item"))

    # Second pass: scan unindexed uploads against finalized + active indexed + earlier accepted uploads.
    for fname in candidate_unindexed:
        path = os.path.join(IMG_DIR, fname)
        try:
            h = compute_dhash(path)
            csig = compute_color_signature(path)
        except Exception as e:
            print(f"Unreadable image skipped: {fname} ({e})")
            continue

        dup_of = None
        for kh, kcsig, kname in accepted_entries:
            if kname != fname and is_duplicate_match(h, csig, kh, kcsig):
                dup_of = kname
                break

        if dup_of:
            print(f"Duplicate blocked & deleted during scan: {fname} == {dup_of}")
            state["posted"].append({
                "file": fname,
                "dhash": h,
                "color_sig": csig,
                "date": today_iso,
                "post_type": "skipped_duplicate",
                "duplicate_of": dup_of
            })
            delete_image_file(fname, reason="duplicate_scan")
            continue

        file_hashes[fname] = h
        file_color_sigs[fname] = csig
        accepted_entries.append((h, csig, fname))
        unindexed_files.append(fname)

    if catalog_dirty:
        save_json(INDEX_FILE, catalog)
    save_json(STATE, state)

    if not unindexed_files:
        print("Catalog 100% indexed! Zero un-indexed images left.")
        return newly_renamed_this_run, 0

    batch = unindexed_files[:INDEX_BATCH_SIZE]
    remaining_after_batch = len(unindexed_files) - len(batch)
    print(f"Indexing & renaming calm batch of {len(batch)} image(s) ({remaining_after_batch} remaining for future runs)...")

    existing_nums = [
        int(pid[1:]) for pid in catalog.get("products", {}).keys()
        if pid.startswith("p") and pid[1:].isdigit()
    ]
    next_prod_num = (max(existing_nums) + 1) if existing_nums else 1

    active_anchors = []
    for pid, pinfo in sorted(catalog.get("products", {}).items()):
        if pinfo.get("status") == "indexed":
            imgs = [im["file"] for im in pinfo.get("images", []) if os.path.exists(os.path.join(IMG_DIR, im["file"]))]
            if imgs:
                active_anchors.append((pid, pinfo.get("label", "item"), imgs[0]))

    parts = [
        {
            "text": (
                "You are a catalog indexing AI for Virsacart (Indian ethnic wear, silk sarees, oxidised jewellery & handcrafted decor).\n"
                "We have EXISTING indexed products (EXISTING_pXXX) and NEW un-indexed images (NEW_0, NEW_1, ...).\n"
                "TASK:\n"
                "1. Group ALL NEW images showing the EXACT SAME physical product unit/SKU together (all angles, poses, close-ups, lighting).\n"
                "2. If a NEW image matches an EXISTING_pXXX product, set 'existing_pid' to that 'pXXX'. Otherwise set 'existing_pid' to null.\n"
                "3. Order indices inside each group with the BEST, sharpest, most distinct angles FIRST.\n"
                "4. Give each group a short 2-4 word English 'label'.\n"
                "5. Every NEW index from 0 to " + str(len(batch) - 1) + " MUST appear in exactly one group.\n"
                "Return ONLY valid JSON:\n"
                '{"groups": [{"existing_pid": null, "label": "product name", "new_indices": [0, 2]}]}'
            )
        }
    ]

    for pid, lbl, anchor_file in active_anchors[-25:]:
        parts.append({"text": f"EXISTING_{pid} ({lbl}):"})
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64_small(os.path.join(IMG_DIR, anchor_file), 224)}})

    for idx, fname in enumerate(batch):
        parts.append({"text": f"NEW_{idx}:"})
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64_small(os.path.join(IMG_DIR, fname), 288)}})

    parsed = call_gemini_json(parts, timeout=180, temperature=0.05, max_tokens=8192)
    groups = parsed.get("groups", [])

    assigned = set()
    for g in groups:
        valid_idxs = [
            i for i in g.get("new_indices", [])
            if isinstance(i, int) and 0 <= i < len(batch) and i not in assigned
        ]
        if not valid_idxs:
            continue
        for i in valid_idxs:
            assigned.add(i)

        ex_pid = g.get("existing_pid")
        if ex_pid and ex_pid in catalog["products"]:
            pid = ex_pid
            label = catalog["products"][pid]["label"]
        else:
            pid = f"p{next_prod_num:03d}"
            next_prod_num += 1
            label = slugify(g.get("label", f"product_{pid}"))
            catalog["products"][pid] = {
                "product_id": pid,
                "label": label,
                "status": "indexed",
                "created_date": today_iso,
                "images": []
            }

        seq_start = len(catalog["products"][pid]["images"]) + 1
        for offset, i in enumerate(valid_idxs):
            old_name = batch[i]
            old_path = os.path.join(IMG_DIR, old_name)
            if not os.path.exists(old_path):
                continue
            ext = os.path.splitext(old_name)[1].lower() or ".jpg"
            new_name = f"{pid}_{label}_{seq_start + offset:02d}{ext}"
            new_path = os.path.join(IMG_DIR, new_name)
            os.rename(old_path, new_path)
            newly_renamed_this_run.add(new_name)
            print(f"Indexed & Renamed: {old_name} -> {new_name}")

            catalog["products"][pid]["images"].append({
                "file": new_name,
                "original_file": old_name,
                "dhash": file_hashes.get(old_name, ""),
                "color_sig": file_color_sigs.get(old_name, ""),
                "angle_rank": seq_start + offset
            })

    for i in range(len(batch)):
        if i not in assigned:
            old_name = batch[i]
            old_path = os.path.join(IMG_DIR, old_name)
            if not os.path.exists(old_path):
                continue
            pid = f"p{next_prod_num:03d}"
            next_prod_num += 1
            label = slugify(f"item_{pid}")
            ext = os.path.splitext(old_name)[1].lower() or ".jpg"
            new_name = f"{pid}_{label}_01{ext}"
            os.rename(old_path, os.path.join(IMG_DIR, new_name))
            newly_renamed_this_run.add(new_name)
            catalog["products"][pid] = {
                "product_id": pid,
                "label": label,
                "status": "indexed",
                "created_date": today_iso,
                "images": [{
                    "file": new_name,
                    "original_file": old_name,
                    "dhash": file_hashes.get(old_name, ""),
                    "color_sig": file_color_sigs.get(old_name, ""),
                    "angle_rank": 1
                }]
            }

    save_json(INDEX_FILE, catalog)
    save_json(STATE, state)
    return newly_renamed_this_run, remaining_after_batch


def make_caption(image_paths):
    is_carousel = len(image_paths) > 1
    carousel_hint = (
        f"These {len(image_paths)} images show different angles/details of the SAME product for an Instagram Carousel post. "
        "Include a subtle 'Swipe to see every intricate detail 👉' prompt in the story or CTA. "
        if is_carousel else ""
    )
    prompt = (
        "You are an expert Instagram growth copywriter for an Indian heritage, ethnic wear & handcrafted decor brand.\n"
        + carousel_hint +
        "Analyze the product image(s) carefully and return ONLY valid JSON with these exact 4 keys:\n"
        "{\n"
        '  "hook": "1 scroll-stopping opening line with 1-2 tasteful emojis that sparks curiosity or admiration",\n'
        '  "story": "3-4 rich, warm sentences describing the visible craftsmanship, colors, texture, cultural charm, and how/where to style or place it (do NOT invent unseen dimensions or prices)",\n'
        '  "cta": "2 short lines: first an engagement prompt (e.g., Save this for festive/home inspiration or tag someone who loves Indian craft), second the shopping CTA: Explore & shop at virsacart.com (link in bio) ✨",\n'
        '  "hashtags": ["#Tag1", "#Tag2", "... 14 to 18 relevant hashtags mixing specific product/craft tags, Indian ethnic/decor tags, and buyer-intent tags"]\n'
        "}\n"
        "Brand context:\n" + BRAND_NOTE
    )

    parts = [{"text": prompt}]
    for path in image_paths[:MAX_CAROUSEL_ITEMS]:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64_small(path, 768)}})

    try:
        data = call_gemini_json(parts, timeout=120, temperature=0.65, max_tokens=1536)

        hook = str(data.get("hook", "")).strip()
        story = str(data.get("story", "")).strip()
        cta = str(data.get("cta", "")).strip()
        raw_tags = data.get("hashtags", [])

        clean_tags = []
        seen_lower = set()
        for t in (raw_tags if isinstance(raw_tags, list) else str(raw_tags).split()):
            t = re.sub(r"[^A-Za-z0-9_#]", "", str(t).strip())
            if not t:
                continue
            if not t.startswith("#"):
                t = "#" + t
            if len(t) > 2 and t.lower() not in seen_lower:
                seen_lower.add(t.lower())
                clean_tags.append(t)

        for core in CORE_HASHTAGS:
            if core.lower() not in seen_lower and len(clean_tags) < 18:
                seen_lower.add(core.lower())
                clean_tags.append(core)

        if not hook:
            hook = "Timeless Indian craftsmanship, handcrafted to elevate your space ✨"
        if not story:
            story = (
                "Every detail reflects the warmth and artistry of traditional Indian heritage. "
                "Designed to bring authentic charm to your festive moments and everyday living."
            )
        if not cta:
            cta = "Save this post for inspiration & shop the collection at virsacart.com (link in bio) 🛍️"

        hashtag_block = " ".join(clean_tags[:18])
        return f"{hook}\n\n{story}\n\n{cta}\n\n.\n.\n{hashtag_block}"

    except Exception as e:
        print("Caption JSON fallback triggered due to error:", e)
        fallback_tags = " ".join(
            CORE_HASHTAGS + [
                "#IndianDecor", "#EthnicWearIndia", "#TraditionalCraft",
                "#HandloomLove", "#FestiveVibes", "#MadeInIndia",
                "#HomeDecorIndia", "#CulturalHeritage", "#ShopIndian"
            ]
        )
        return (
            "Timeless Indian artistry crafted with love and tradition ✨\n\n"
            "Bring home the authentic charm of heritage craftsmanship—thoughtfully curated "
            "to add warmth, grace, and cultural beauty to your collection.\n\n"
            "Save this piece for later & shop directly at virsacart.com (link in bio) 🛍️\n\n"
            ".\n.\n"
            f"{fallback_tags}"
        )


def log_ig_profile_audit():
    """Logs actual published grid posts vs Meta's cached media_count header."""
    try:
        r_prof = requests.get(
            f"https://{HOST}/{GRAPH}/{IG_USER_ID}",
            params={"fields": "username,media_count", "access_token": IG_TOKEN},
            timeout=30
        ).json()
        r_media = requests.get(
            f"https://{HOST}/{GRAPH}/{IG_USER_ID}/media",
            params={"fields": "id", "limit": 100, "access_token": IG_TOKEN},
            timeout=30
        ).json()
        live_grid_count = len(r_media.get("data", []))
        cached_count = r_prof.get("media_count", "unknown")
        print(f"IG Account Audit -> Live Published Grid Posts: {live_grid_count} | Meta Cached Header Count: {cached_count}")
    except Exception as e:
        print("IG audit info skipped:", e)


def wait_for_container(cid):
    for _ in range(18):
        s = requests.get(
            f"https://{HOST}/{GRAPH}/{cid}",
            params={"fields": "status_code", "access_token": IG_TOKEN},
            timeout=30
        ).json()
        status = s.get("status_code")
        if status == "FINISHED":
            return
        if status == "ERROR":
            raise RuntimeError(f"Container {cid} error: {s}")
        time.sleep(5)
    raise RuntimeError(f"Container {cid} timed out waiting for FINISHED status.")


def publish_single(image_url, caption):
    base = f"https://{HOST}/{GRAPH}/{IG_USER_ID}"
    r = requests.post(
        f"{base}/media",
        data={"image_url": image_url, "caption": caption, "access_token": IG_TOKEN},
        timeout=60
    )
    r.raise_for_status()
    cid = r.json()["id"]
    wait_for_container(cid)

    r = requests.post(
        f"{base}/media_publish",
        data={"creation_id": cid, "access_token": IG_TOKEN},
        timeout=60
    )
    r.raise_for_status()
    return r.json()["id"]


def publish_carousel(image_urls, caption):
    base = f"https://{HOST}/{GRAPH}/{IG_USER_ID}"
    child_ids = []

    for url in image_urls:
        r = requests.post(
            f"{base}/media",
            data={"image_url": url, "is_carousel_item": "true", "access_token": IG_TOKEN},
            timeout=60
        )
        r.raise_for_status()
        child_cid = r.json()["id"]
        wait_for_container(child_cid)
        child_ids.append(child_cid)

    r = requests.post(
        f"{base}/media",
        data={
            "media_type": "CAROUSEL",
            "children": ",".join(child_ids),
            "caption": caption,
            "access_token": IG_TOKEN
        },
        timeout=60
    )
    r.raise_for_status()
    parent_cid = r.json()["id"]
    wait_for_container(parent_cid)

    r = requests.post(
        f"{base}/media_publish",
        data={"creation_id": parent_cid, "access_token": IG_TOKEN},
        timeout=60
    )
    r.raise_for_status()
    return r.json()["id"]


def publish_to_facebook_page(image_urls, caption):
    if not (FB_PAGE_ID and FB_PAGE_TOKEN):
        return None
    base = f"https://{HOST}/{GRAPH}/{FB_PAGE_ID}"
    try:
        if len(image_urls) == 1:
            r = requests.post(
                f"{base}/photos",
                data={"url": image_urls[0], "message": caption, "access_token": FB_PAGE_TOKEN},
                timeout=60
            )
            r.raise_for_status()
            return r.json().get("post_id") or r.json().get("id")
        else:
            attached = []
            for url in image_urls:
                r = requests.post(
                    f"{base}/photos",
                    data={"url": url, "published": "false", "access_token": FB_PAGE_TOKEN},
                    timeout=60
                )
                r.raise_for_status()
                attached.append({"media_fbid": r.json()["id"]})
            r = requests.post(
                f"{base}/feed",
                data={
                    "message": caption,
                    "attached_media": json.dumps(attached),
                    "access_token": FB_PAGE_TOKEN
                },
                timeout=60
            )
            r.raise_for_status()
            return r.json().get("id")
    except Exception as e:
        print("Facebook Page cross-post warning (Instagram already succeeded):", e)
        return None


def main():
    # === PHASE 1: COMPLETE ALL LOCAL, CATALOG, VALIDATION & CAPTION WORK FIRST ===
    state = load_json(STATE, {"posted": []})
    catalog = load_json(INDEX_FILE, {"products": {}})
    today = datetime.date.today()
    today_iso = today.isoformat()

    # 1A. Deduplicate, purge already-posted files, & index/rename next 30 images
    newly_renamed, remaining_unindexed = index_next_30_images(state, catalog, today_iso)

    # 1B. Check daily quota (fixed 2 posts per day)
    target = 2
    todays_entries = [
        p for p in state["posted"]
        if p.get("date") == today_iso
        and p.get("post_type") not in ("skipped_duplicate", "skipped_extra_angle")
    ]
    unique_posts_today = len({p.get("media_id", p.get("file")) for p in todays_entries})
    if unique_posts_today >= target:
        print(f"Daily target {target} posts reached ({unique_posts_today} posted today). Pre-flight complete; skipping Graph API.")
        return

    # 1C. Build candidate list prioritizing multi-photo Carousels (2-5 images) first
    posted_pids = {p.get("product_id") for p in state["posted"] if p.get("product_id")}
    candidates = []

    for pid, pinfo in catalog.get("products", {}).items():
        if pid in posted_pids or pinfo.get("status") == "posted":
            continue
        existing_imgs = [
            im["file"] for im in pinfo.get("images", [])
            if os.path.exists(os.path.join(IMG_DIR, im["file"]))
        ]
        if not existing_imgs:
            continue
        candidates.append((pid, existing_imgs))

    # Sort: highest carousel count (capped at 5) first, then product ID order
    candidates.sort(key=lambda item: (-min(len(item[1]), MAX_CAROUSEL_ITEMS), item[0]))

    next_pid = None
    next_files = []

    for pid, existing_imgs in candidates:
        # Hold 1-photo products until the entire /images folder is 100% indexed
        if len(existing_imgs) == 1 and remaining_unindexed > 0:
            print(f"Holding 1-photo product {pid} until remaining {remaining_unindexed} un-indexed images finish scanning...")
            continue

        top_5 = existing_imgs[:MAX_CAROUSEL_ITEMS]
        if any(f in newly_renamed for f in top_5):
            print(f"Deferring {pid} until its newly renamed files are committed to GitHub...")
            continue

        if not all(verify_local_image(os.path.join(IMG_DIR, f)) for f in top_5):
            print(f"Skipping {pid}: one or more local images failed integrity/dimension check.")
            continue

        urls_check = [
            f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{IMG_DIR}/{urllib.parse.quote(f)}"
            for f in top_5
        ]
        if all(is_url_ready_for_meta(u) for u in urls_check):
            next_pid = pid
            next_files = existing_imgs
            break

    if not next_pid:
        print("No pre-committed ready product yet (waiting for commit or full catalog scan); saving progress for next run.")
        return

    grouped_files = next_files[:MAX_CAROUSEL_ITEMS]
    overflow_files = next_files[MAX_CAROUSEL_ITEMS:]
    product_label = catalog["products"][next_pid].get("label", next_pid)
    img_meta_map = {im["file"]: im for im in catalog["products"][next_pid].get("images", [])}

    grouped_paths = [os.path.join(IMG_DIR, f) for f in grouped_files]
    image_urls = [
        f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{IMG_DIR}/{urllib.parse.quote(f)}"
        for f in grouped_files
    ]

    # 1D. Generate & finalize AI caption BEFORE touching Graph API
    caption = make_caption(grouped_paths)
    if not caption or len(caption.strip()) < 20:
        raise RuntimeError("Pre-flight aborted before Graph API: caption validation failed.")

    # === PHASE 2: ALL PRE-FLIGHT CHECKS PASSED -> NOW APPROACH GRAPH API ===
    log_ig_profile_audit()
    print(f"All pre-flight checks passed! Publishing Product {next_pid} ({product_label}) -> {len(grouped_files)} image(s)...")

    if len(image_urls) > 1:
        media_id = publish_carousel(image_urls, caption)
    else:
        media_id = publish_single(image_urls[0], caption)

    fb_post_id = publish_to_facebook_page(image_urls, caption)
    if fb_post_id:
        print("Facebook Page post published:", fb_post_id)

    # === PHASE 3: RECORD & CLEAN UP ===
    for idx, fname in enumerate(grouped_files):
        meta = img_meta_map.get(fname, {})
        img_path = os.path.join(IMG_DIR, fname)
        entry = {
            "product_id": next_pid,
            "product_label": product_label,
            "file": fname,
            "original_file": meta.get("original_file", fname),
            "dhash": meta.get("dhash") or compute_dhash(img_path),
            "color_sig": meta.get("color_sig") or compute_color_signature(img_path),
            "date": today_iso,
            "media_id": media_id,
            "post_type": "carousel" if len(grouped_files) > 1 else "single",
            "carousel_index": idx
        }
        if fb_post_id:
            entry["fb_post_id"] = fb_post_id
        state["posted"].append(entry)
        delete_image_file(fname, reason="posted")

    for fname in overflow_files:
        meta = img_meta_map.get(fname, {})
        img_path = os.path.join(IMG_DIR, fname)
        state["posted"].append({
            "product_id": next_pid,
            "product_label": product_label,
            "file": fname,
            "original_file": meta.get("original_file", fname),
            "dhash": meta.get("dhash") or compute_dhash(img_path),
            "color_sig": meta.get("color_sig") or compute_color_signature(img_path),
            "date": today_iso,
            "media_id": media_id,
            "post_type": "skipped_extra_angle"
        })
        delete_image_file(fname, reason="rejected_extra_angle")

    catalog["products"][next_pid]["status"] = "posted"
    catalog["products"][next_pid]["posted_date"] = today_iso
    catalog["products"][next_pid]["media_id"] = media_id

    save_json(INDEX_FILE, catalog)
    save_json(STATE, state)
    print(f"Done! Product {next_pid} published & cleaned from /images. Media ID: {media_id}")


if __name__ == "__main__":
    try:
        main()
    except requests.HTTPError as e:
        print("HTTP error:", e.response.text)
        sys.exit(1)
    except Exception as e:
        print("ERROR:", e)
        sys.exit(1)
