"""Instagram + Optional Facebook Page daily auto-poster (Virsacart AI Edition):
- Computes & stores a persistent 64-bit visual fingerprint (dhash) for every image in posted.json
- Automatically blocks exact/renamed/re-uploaded duplicate photos across all past & current runs
- Uses Gemini Vision to detect ALL shots of the EXACT SAME product: posts best 5 as Carousel and
  marks leftover extra angles of that same product as skipped so the same item NEVER posts twice
- Automatically deletes posted & rejected images from /images while keeping their dhash in posted.json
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

IMG_DIR, STATE = "images", "posted.json"
EXT = (".jpg", ".jpeg")
MAX_CAROUSEL_ITEMS = 5
LOOKAHEAD_CANDIDATES = 40
DUPLICATE_HAMMING_MAX = 2

CORE_HASHTAGS = [
    "#Virsacart", "#IndianHeritage", "#HandcraftedInIndia",
    "#EthnicElegance", "#IndianArtisans", "#VocalForLocal"
]


def compute_dhash(path, hash_size=8):
    """Compute a 64-bit dHash on the center 60% product region."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    w, h = img.size
    img = img.crop((int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8)))
    img = img.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(img.getdata())
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return f"{bits:016x}"


def hamming_distance(hex1, hex2):
    return (int(hex1, 16) ^ int(hex2, 16)).bit_count()


def b64_small(path, px):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((px, px))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode()


def load_state():
    if os.path.exists(STATE):
        with open(STATE, "r", encoding="utf-8") as fp:
            return json.load(fp)
    return {"posted": []}


def save_state(s):
    with open(STATE, "w", encoding="utf-8") as fp:
        json.dump(s, fp, indent=2, ensure_ascii=False)


def delete_image_file(fname, reason="processed"):
    """Safely deletes an image from /images once its dhash is recorded in posted.json."""
    path = os.path.join(IMG_DIR, fname)
    if os.path.exists(path):
        try:
            os.remove(path)
            print(f"Deleted from /{IMG_DIR} ({reason}): {fname}")
            return True
        except Exception as e:
            print(f"Warning: could not delete {fname}: {e}")
    return False


def cleanup_already_logged_files(state):
    """Ensures any file already recorded in posted.json (posted or rejected) is removed from /images."""
    state_updated = False
    for entry in state.get("posted", []):
        f = entry.get("file")
        if not f:
            continue
        p = os.path.join(IMG_DIR, f)
        if os.path.exists(p):
            if not entry.get("dhash"):
                try:
                    entry["dhash"] = compute_dhash(p)
                    state_updated = True
                except Exception:
                    pass
            delete_image_file(f, reason=entry.get("post_type", "already_logged"))
    if state_updated:
        save_state(state)


def filter_visual_duplicates(pending_files, state, today_iso):
    known_hashes = []
    state_updated = False

    for entry in state.get("posted", []):
        f = entry.get("file")
        saved_hash = entry.get("dhash")
        if saved_hash:
            known_hashes.append((f or "unknown", saved_hash))
        elif f:
            p = os.path.join(IMG_DIR, f)
            if os.path.exists(p):
                try:
                    h = compute_dhash(p)
                    entry["dhash"] = h
                    known_hashes.append((f, h))
                    state_updated = True
                except Exception:
                    pass

    unique_pending = []
    pending_hashes = {}

    for fname in pending_files:
        path = os.path.join(IMG_DIR, fname)
        try:
            h = compute_dhash(path)
        except Exception as e:
            print(f"Skipping unreadable image {fname}: {e}")
            continue

        dup_of = None
        for existing_name, existing_hash in known_hashes:
            if hamming_distance(h, existing_hash) <= DUPLICATE_HAMMING_MAX:
                dup_of = existing_name
                break

        if dup_of:
            print(f"Duplicate rejected: '{fname}' matches '{dup_of}' (dhash={h})")
            state["posted"].append({
                "file": fname,
                "dhash": h,
                "date": today_iso,
                "post_type": "skipped_duplicate",
                "duplicate_of": dup_of
            })
            state_updated = True
            delete_image_file(fname, reason="rejected_duplicate")
        else:
            known_hashes.append((fname, h))
            pending_hashes[fname] = h
            unique_pending.append(fname)

    if state_updated:
        save_state(state)

    return unique_pending, pending_hashes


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


def call_gemini_multimodal(parts, timeout=120, json_mode=False, temperature=0.1, max_tokens=1024):
    base = "https://generativelanguage.googleapis.com/v1beta"
    last = None
    gen_cfg = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
    }
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": gen_cfg,
    }

    for model in get_gemini_models():
        r = requests.post(
            f"{base}/models/{model}:generateContent",
            params={"key": GEMINI_KEY},
            timeout=timeout,
            json=payload,
        )
        if r.ok:
            try:
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                print("Gemini model used:", model)
                return text
            except Exception as e:
                last = f"{model}: bad response {e}"
        else:
            last = f"{model}: {r.status_code} {r.text[:250]}"
            print("Model failed ->", last)
    raise RuntimeError(f"No Gemini model worked. Last error: {last}")


def parse_json_safely(raw):
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    cleaned = match.group(0) if match else raw.replace("```json", "").replace("```", "").strip()
    return json.loads(cleaned)


def group_same_product_images(pending_files):
    """Finds ALL photos of the EXACT SAME product as pending_files[0]."""
    candidates = pending_files[:LOOKAHEAD_CANDIDATES]
    if len(candidates) <= 1:
        return candidates, []

    parts = [
        {
            "text": (
                "You are a strict visual catalog auditor for an Indian ethnic & heritage e-commerce store. "
                "Image #0 is our anchor product photo. Inspect all numbered images below and identify ALL "
                "images that show the EXACT SAME physical product unit/SKU as Image #0 "
                "(front view, side angle, back view, close-up detail, or different pose holding that exact same item).\n"
                "STRICT RULES:\n"
                "- Put the most DISTINCT, best angles first in 'selected_indices' (up to 5 best shots).\n"
                "- If there are more than 5 photos of this exact same product, include ALL of their indices so extra angles get cleaned up.\n"
                "- NEVER include a different product, different idol/design, or different color/material variant.\n"
                "- Always start 'selected_indices' with 0.\n"
                "Return ONLY valid JSON in this exact schema:\n"
                '{"selected_indices": [0], "product_label": "short product name"}'
            )
        }
    ]

    for idx, fname in enumerate(candidates):
        path = os.path.join(IMG_DIR, fname)
        parts.append({"text": f"Image #{idx} (filename: {fname}):"})
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64_small(path, 384)}})

    try:
        raw = call_gemini_multimodal(parts, timeout=150, json_mode=True, temperature=0.1)
        parsed = parse_json_safely(raw)
        indices = parsed.get("selected_indices", [0])
        label = parsed.get("product_label", "product")

        valid_indices = []
        for i in indices:
            if isinstance(i, int) and 0 <= i < len(candidates) and i not in valid_indices:
                valid_indices.append(i)
        if 0 not in valid_indices:
            valid_indices.insert(0, 0)

        all_matching = [candidates[i] for i in valid_indices]
        grouped = all_matching[:MAX_CAROUSEL_ITEMS]
        overflow = all_matching[MAX_CAROUSEL_ITEMS:]
        print(f"AI Product Group ({label}): posting {len(grouped)} -> {grouped} | retiring {len(overflow)} extra angles -> {overflow}")
        return grouped, overflow
    except Exception as e:
        print("AI grouping fallback to single photo due to error:", e)
        return [candidates[0]], []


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
        raw = call_gemini_multimodal(parts, timeout=120, json_mode=True, temperature=0.65, max_tokens=1024)
        data = parse_json_safely(raw)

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
    state = load_state()
    today = datetime.date.today()

    # Delete any previously posted or rejected files still sitting in /images
    cleanup_already_logged_files(state)

    target = 2 + (today.toordinal() % 2)
    todays_entries = [
        p for p in state["posted"]
        if p.get("date") == today.isoformat()
        and p.get("post_type") not in ("skipped_duplicate", "skipped_extra_angle")
    ]
    unique_posts_today = len({p.get("media_id", p.get("file")) for p in todays_entries})
    if unique_posts_today >= target:
        print(f"Daily target {target} posts reached ({unique_posts_today} posted today).")
        return

    used = {p["file"] for p in state["posted"] if "file" in p}
    raw_pending = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith(EXT) and f not in used)
    if not raw_pending:
        print("No new images left in /images. Add more!")
        return

    pending, pending_hashes = filter_visual_duplicates(raw_pending, state, today.isoformat())
    if not pending:
        print("Only duplicate images were left; all rejected & deleted cleanly.")
        return

    grouped_files, overflow_files = group_same_product_images(pending)
    grouped_paths = [os.path.join(IMG_DIR, f) for f in grouped_files]
    image_urls = [
        f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{IMG_DIR}/{urllib.parse.quote(f)}"
        for f in grouped_files
    ]

    caption = make_caption(grouped_paths)
    print(f"Publishing {'CAROUSEL' if len(grouped_files) > 1 else 'SINGLE'} ({len(grouped_files)} photos):")
    print("Files:", grouped_files)
    print("Caption:\n", caption)

    if len(image_urls) > 1:
        media_id = publish_carousel(image_urls, caption)
    else:
        media_id = publish_single(image_urls[0], caption)

    fb_post_id = publish_to_facebook_page(image_urls, caption)
    if fb_post_id:
        print("Facebook Page post published:", fb_post_id)

    for idx, fname in enumerate(grouped_files):
        img_hash = pending_hashes.get(fname) or compute_dhash(os.path.join(IMG_DIR, fname))
        entry = {
            "file": fname,
            "dhash": img_hash,
            "date": today.isoformat(),
            "media_id": media_id,
            "post_type": "carousel" if len(grouped_files) > 1 else "single",
            "carousel_index": idx
        }
        if fb_post_id:
            entry["fb_post_id"] = fb_post_id
        state["posted"].append(entry)
        delete_image_file(fname, reason="posted")

    for fname in overflow_files:
        img_hash = pending_hashes.get(fname) or compute_dhash(os.path.join(IMG_DIR, fname))
        state["posted"].append({
            "file": fname,
            "dhash": img_hash,
            "date": today.isoformat(),
            "media_id": media_id,
            "post_type": "skipped_extra_angle"
        })
        delete_image_file(fname, reason="rejected_extra_angle")

    save_state(state)
    print("Done! Published Media ID:", media_id)


if __name__ == "__main__":
    try:
        main()
    except requests.HTTPError as e:
        print("HTTP error:", e.response.text)
        sys.exit(1)
    except Exception as e:
        print("ERROR:", e)
        sys.exit(1)
