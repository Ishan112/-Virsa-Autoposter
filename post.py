"""Instagram daily auto-poster: picks unposted images from /images,
writes a caption with Gemini (vision), publishes via Instagram Graph API."""
import os, sys, json, base64, time, datetime, urllib.parse
import requests

IG_USER_ID = os.environ["IG_USER_ID"]
IG_TOKEN = os.environ["IG_ACCESS_TOKEN"]
GEMINI_KEY = os.environ["GEMINI_API_KEY"]
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
GRAPH = os.environ.get("GRAPH_VERSION", "v21.0")
HOST = os.environ.get("IG_API_HOST", "graph.facebook.com")  # Unified/Facebook login token host
BRAND_NOTE = os.environ.get("BRAND_NOTE", "")  # e.g. "Brand: XYZ. Tone: friendly. Shop link in bio."
REPO = os.environ["GITHUB_REPOSITORY"]
BRANCH = os.environ.get("GITHUB_REF_NAME", "main")

IMG_DIR, STATE = "images", "posted.json"
EXT = (".jpg", ".jpeg")  # Instagram API only reliably accepts JPEG


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"posted": []}


def save_state(s):
    json.dump(s, open(STATE, "w"), indent=2)


def make_caption(path):
    data = base64.b64encode(open(path, "rb").read()).decode()
    prompt = (
        "You write Instagram captions for a product page. Look at this product image and write: "
        "a catchy first line, 2-3 short sentences describing the product (look, material, use, benefits) "
        "without inventing specs or prices you can't see, a call to action, and 8-12 relevant hashtags. "
        "Use a few emojis. Output only the caption. " + BRAND_NOTE
    )
    base = "https://generativelanguage.googleapis.com/v1beta"
    cands = [GEMINI_MODEL]
    try:
        r = requests.get(f"{base}/models", params={"key": GEMINI_KEY, "pageSize": 200}, timeout=60)
        for m in r.json().get("models", []):
            n = m["name"].split("/")[-1]
            bad = ("tts", "image", "live", "embedding", "audio", "robotics", "computer")
            if ("generateContent" in m.get("supportedGenerationMethods", [])
                    and n.startswith(("gemini", "gemma")) and not any(x in n for x in bad)):
                cands.append(n)
    except Exception as e:
        print("model list failed:", e)
    rank = lambda n: 0 if (n.startswith("gemini") and "flash" in n) else (1 if n.startswith("gemini") else 2)
    cands = sorted(dict.fromkeys(cands), key=rank)
    last = None
    for model in cands:
        r = requests.post(
            f"{base}/models/{model}:generateContent", params={"key": GEMINI_KEY}, timeout=120,
            json={"contents": [{"parts": [
                {"inline_data": {"mime_type": "image/jpeg", "data": data}},
                {"text": prompt}]}]},
        )
        if r.ok:
            try:
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                print("Caption model:", model)
                return text
            except Exception as e:
                last = f"{model}: bad response {e}"
        else:
            last = f"{model}: {r.status_code} {r.text[:300]}"
            print("Model failed ->", last)
    raise RuntimeError(f"No Gemini model worked. Last error: {last}")


def publish(image_url, caption):
    base = f"https://{HOST}/{GRAPH}/{IG_USER_ID}"
    r = requests.post(f"{base}/media", data={
        "image_url": image_url, "caption": caption, "access_token": IG_TOKEN}, timeout=60)
    r.raise_for_status()
    cid = r.json()["id"]
    for _ in range(12):  # wait until container is ready
        s = requests.get(f"https://{HOST}/{GRAPH}/{cid}", params={
            "fields": "status_code", "access_token": IG_TOKEN}, timeout=30).json()
        if s.get("status_code") == "FINISHED":
            break
        if s.get("status_code") == "ERROR":
            raise RuntimeError(f"Container error: {s}")
        time.sleep(5)
    r = requests.post(f"{base}/media_publish", data={
        "creation_id": cid, "access_token": IG_TOKEN}, timeout=60)
    r.raise_for_status()
    return r.json()["id"]


def main():
    state = load_state()
    today = datetime.date.today()
    target = 2 + (today.toordinal() % 2)  # alternates 2 and 3 posts per day
    done_today = sum(1 for p in state["posted"] if p["date"] == today.isoformat())
    if done_today >= target:
        print(f"Daily target {target} reached."); return

    used = {p["file"] for p in state["posted"]}
    pending = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith(EXT) and f not in used)
    if not pending:
        print("No new images left in /images. Add more!"); return

    f = pending[0]
    path = os.path.join(IMG_DIR, f)
    caption = make_caption(path)
    image_url = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{IMG_DIR}/{urllib.parse.quote(f)}"
    print("Posting", f, "\n", caption)
    media_id = publish(image_url, caption)
    state["posted"].append({"file": f, "date": today.isoformat(), "media_id": media_id})
    save_state(state)
    print("Done:", media_id)


if __name__ == "__main__":
    try:
        main()
    except requests.HTTPError as e:
        print("HTTP error:", e.response.text); sys.exit(1)
