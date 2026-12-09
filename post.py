"""Instagram daily auto-poster (Virsacart AI Edition):
- Scans /images for unposted JPEGs (flat folder, no subfolders needed)
- Uses Gemini Vision to detect angles/shots of the EXACT SAME product (capped at MAX_CAROUSEL_ITEMS)
- Publishes a Multi-Photo Carousel (2-5 photos) or Single Post (1 photo) via Meta Graph API
- Generates high-converting multi-paragraph Virsacart captions + dynamic hashtags from all product angles
- Logs every posted image in posted.json so nothing ever repeats
"""
import os, sys, io, re, json, base64, time, datetime, urllib.parse
import requests
from PIL import Image, ImageOps

IG_USER_ID = os.environ["IG_USER_ID"]
IG_TOKEN = os.environ["IG_ACCESS_TOKEN"]
GEMINI_KEY = os.environ["GEMINI_API_KEY"]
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
MAX_CAROUSEL_ITEMS = 5       # Strict limit: max 5 photos per carousel post
LOOKAHEAD_CANDIDATES = 40    # Inspect up to 40 pending photos to find all angles of the same product

CORE_HASHTAGS = [
    "#Virsacart", "#IndianHeritage", "#HandcraftedInIndia",
    "#EthnicElegance", "#IndianArtisans", "#VocalForLocal"
]


def b64_small(path, px):
    """Shrink a photo to px pixels and return base64 JPEG (keeps Gemini requests small)."""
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
    """Uses Gemini Vision to group photos belonging strictly to the EXACT SAME product as pending_files[0]."""
    candidates = pending_files[:LOOKAHEAD_CANDIDATES]
    if len(candidates) <= 1:
        return candidates

    parts = [
        {
            "text": (
                "You are a strict visual catalog auditor for an Indian ethnic & heritage e-commerce store. "
                "Image #0 is our anchor product photo. Inspect all numbered images below and identify ONLY "
                "the images that show the EXACT SAME physical product unit/SKU as Image #0 (such as front view, "
                "side angle, back view, close-up detail, or packaging of that exact same item).\n"
                "STRICT EXCLUSION RULES:\n"
                "- NEVER include a different product, different idol/design, or different color/material variant.\n"
                "- If only 2 or 3 images match Image #0, return ONLY those 2 or 3 indices—never pad with other items.\n"
                "- If NO other image matches Image #0, return ONLY [0].\n"
                f"- Cap the list at maximum {MAX_CAROUSEL_ITEMS} indices total, always starting with 0.\n"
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

        grouped = [candidates[i] for i in valid_indices[:MAX_CAROUSEL_ITEMS]]
        print(f"AI Product Group ({label}): {len(grouped)} photo(s) -> {grouped}")
        return grouped
    except Exception as e:
        print("AI grouping fallback to single photo due to error:", e)
        return [candidates[0]]


def make_caption(image_paths):
    """Generates a multi-paragraph high-converting caption + 15-18 targeted hashtags via structured JSON."""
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

        # Normalize & deduplicate hashtags (guaranteeing '#' prefix and 15-18 total tags)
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
        caption = f"{hook}\n\n{story}\n\n{cta}\n\n.\n.\n{hashtag_block}"
        return caption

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
    for _ in range(18):  # up to 90s for Meta servers to fetch & process media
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


def main():
    state = load_state()
    today = datetime.date.today()
    target = 2 + (today.toordinal() % 2)  # alternates 2 and 3 posts per day

    # Count unique posts published today (grouped carousel counts as 1 post)
    todays_entries = [p for p in state["posted"] if p.get("date") == today.isoformat()]
    unique_posts_today = len({p.get("media_id", p.get("file")) for p in todays_entries})
    if unique_posts_today >= target:
        print(f"Daily target {target} posts reached ({unique_posts_today} posted today).")
        return

    used = {p["file"] for p in state["posted"] if "file" in p}
    pending = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith(EXT) and f not in used)
    if not pending:
        print("No new images left in /images. Add more!")
        return

    grouped_files = group_same_product_images(pending)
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

    for idx, fname in enumerate(grouped_files):
        state["posted"].append({
            "file": fname,
            "date": today.isoformat(),
            "media_id": media_id,
            "post_type": "carousel" if len(grouped_files) > 1 else "single",
            "carousel_index": idx
        })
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
