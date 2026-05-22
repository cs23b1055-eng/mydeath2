"""
DataForge v5 — AI Dataset Platform with Smart Relevance Filtering
Text / Image / Audio / Video — separate pipelines, topic-filtered output
"""
import os, re, json, time, threading, hashlib, zipfile, uuid, warnings
import feedparser, requests, pandas as pd
from datetime import datetime
from collections import deque
from urllib.parse import urlparse, urlunparse, parse_qs, urlencode, quote_plus, urljoin
from flask import Flask, render_template, request, jsonify, send_file

warnings.filterwarnings("ignore")

try:
    from ddgs import DDGS; DDGS_OK=True
except: DDGS_OK=False
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _sia=SentimentIntensityAnalyzer(); VADER_OK=True
except: VADER_OK=False
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans; SK_OK=True
except: SK_OK=False
try:
    from bs4 import BeautifulSoup; BS4_OK=True
except: BS4_OK=False

app = Flask(__name__)
JOBS = {}
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── USER-AGENT POOL ─────────────────────────────────────────
UA_POOL = [
    # Chrome Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    # Chrome Mac
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_4) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    # Firefox
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:125.0) Gecko/20100101 Firefox/125.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14.4; rv:124.0) Gecko/20100101 Firefox/124.0",
    "Mozilla/5.0 (X11; Linux x86_64; rv:123.0) Gecko/20100101 Firefox/123.0",
    # Safari
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4_1) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4.1 Safari/605.1.15",
    # Edge
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 Edg/124.0.0.0",
    # Chrome Linux
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
]

import random

def _make_headers(ua=None, referer=None):
    """Build a realistic browser header set."""
    ua = ua or random.choice(UA_POOL)
    is_firefox = "Firefox" in ua
    h = {
        "User-Agent": ua,
        "Accept-Language": random.choice([
            "en-US,en;q=0.9",
            "en-GB,en;q=0.9,en-US;q=0.8",
            "en-US,en;q=0.8,de;q=0.5",
        ]),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Cache-Control": "max-age=0",
    }
    if referer:
        h["Referer"] = referer
    if not is_firefox:
        # Chromium sec-fetch headers
        h["Sec-Fetch-Dest"]  = "document"
        h["Sec-Fetch-Mode"]  = "navigate"
        h["Sec-Fetch-Site"]  = "none" if not referer else "cross-site"
        h["Sec-Fetch-User"]  = "?1"
        h["Sec-Ch-Ua"]       = '"Chromium";v="124", "Google Chrome";v="124", "Not-A.Brand";v="99"'
        h["Sec-Ch-Ua-Mobile"]  = "?0"
        h["Sec-Ch-Ua-Platform"] = '"Windows"'
    return h

# Per-domain sessions (reuse cookies across requests to same site)
_sessions = {}

def _get_session(domain):
    if domain not in _sessions:
        s = requests.Session()
        s.headers.update(_make_headers())
        _sessions[domain] = s
    return _sessions[domain]

def smart_get(url, timeout=14, stream=False, retries=3):
    """
    Requests with:
      - Per-domain session (cookie persistence)
      - UA rotation on retry
      - Exponential backoff on 429 / 503
      - Random jitter delays
    """
    domain = urlparse(url).netloc
    session = _get_session(domain)
    last_exc = None

    for attempt in range(retries):
        try:
            # Rotate UA on retries
            if attempt > 0:
                session.headers.update(_make_headers())
                wait = (2 ** attempt) + random.uniform(0.5, 2.0)
                time.sleep(wait)

            resp = session.get(
                url,
                timeout=timeout,
                stream=stream,
                allow_redirects=True,
                headers=_make_headers(referer=f"https://www.google.com/search?q={domain}"),
            )

            # Rate-limited — back off and retry
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", 5))
                time.sleep(min(retry_after, 30) + random.uniform(1, 3))
                continue

            # Temporarily unavailable — retry
            if resp.status_code == 503:
                time.sleep(4 + random.uniform(1, 3))
                continue

            # Hard block — no point retrying
            if resp.status_code in (401, 403, 404, 410):
                return resp

            # Random polite jitter between successful requests
            time.sleep(random.uniform(0.3, 1.2))
            return resp

        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError) as e:
            last_exc = e
            time.sleep(2 ** attempt + random.uniform(0, 1))

    raise requests.exceptions.RequestException(f"Failed after {retries} retries: {last_exc}")

# Legacy alias so existing code using HEADERS still works for non-critical spots
HEADERS = _make_headers()

IMAGE_EXTS = {".jpg",".jpeg",".png",".gif",".webp",".bmp",".tiff"}
AUDIO_EXTS = {".mp3",".wav",".ogg",".flac",".m4a",".aac",".opus"}
VIDEO_EXTS = {".mp4",".webm",".avi",".mov",".mkv",".flv",".m4v"}
SKIP_DOMAINS = {"twitter.com","facebook.com","instagram.com","youtube.com","tiktok.com","linkedin.com","t.co"}

SIZE_PRESETS = {
    "small":     {"max_links":15,  "max_depth":5},
    "medium":    {"max_links":40,  "max_depth":15},
    "large":     {"max_links":80,  "max_depth":40},
    "xl":        {"max_links":150, "max_depth":80},
    "unlimited": {"max_links":500, "max_depth":150},
}

# ─── RELEVANCE FILTER ───────────────────────────────────────
def is_relevant(topic_keywords, text_or_alt, filename="", min_score=0.3):
    """
    Check if a media file is relevant to the topic.
    Checks: alt text, filename, surrounding text.
    Returns True if relevant, False if unrelated noise.
    """
    if not topic_keywords: return True
    check_str = (text_or_alt + " " + filename).lower()
    if not check_str.strip(): return False  # no info = skip
    hits = sum(1 for kw in topic_keywords if kw.lower() in check_str)
    score = hits / max(len(topic_keywords), 1)
    return score >= min_score

def extract_keywords(topic):
    """Extract meaningful keywords from topic string"""
    stop = {"the","a","an","of","in","on","for","to","and","or","is","are","was",
            "what","how","why","when","where","tell","me","about","give","show","find"}
    words = re.findall(r'\b[a-zA-Z]{3,}\b', topic.lower())
    return [w for w in words if w not in stop]

# ─── URL UTILS ───────────────────────────────────────────────
def norm_url(url):
    try:
        p=urlparse(url)
        noise={"utm_source","utm_medium","utm_campaign","fbclid","gclid","ref"}
        qs={k:v for k,v in parse_qs(p.query).items() if k not in noise}
        return urlunparse((p.scheme,p.netloc,p.path,p.params,urlencode(qs,doseq=True),"")).rstrip("/")
    except: return url

def valid_url(url):
    if not url or not url.startswith("http"): return False
    try: return not any(d in urlparse(url).netloc for d in SKIP_DOMAINS)
    except: return False

def file_ext(url):
    try: return os.path.splitext(urlparse(url).path.split("?")[0])[1].lower()
    except: return ""

def norm_topic(t):
    t=t.strip()
    t=re.sub(r"^(tell me about|what is|what are|explain|give me|search for|find|show me|i want)\s+","",t,flags=re.I)
    return re.sub(r"[?.!]+$","",t).strip()

def decode_gnews(url):
    if "news.google.com/rss/articles/" not in url: return url
    try:
        import base64
        enc=url.split("/articles/")[-1].split("?")[0]+"=="
        dec=base64.urlsafe_b64decode(enc)
        s=dec.find(b"http")
        if s==-1: return url
        b=dec[s:]
        e=next((i for i,x in enumerate(b) if x<32 or x>126),len(b))
        return b[:e].decode("utf-8",errors="ignore")
    except: return url

# ─── LINK DISCOVERY ─────────────────────────────────────────
def discover(topic, mode="text", max_links=40, log=None):
    clean = norm_topic(topic)
    keywords = extract_keywords(clean)
    if log: log(f'🧠 Query: "{clean}" | Keywords: {", ".join(keywords[:5])}')

    seen, urls = [], []
    def add(lst, name):
        n=0
        for u in lst:
            u2 = norm_url(u)
            if u2 not in seen and valid_url(u2):
                seen.append(u2); urls.append(u2); n+=1
        if log and n>0: log(f"  ✓ {name}: +{n} ({len(urls)} total)")

    # Mode-specific search queries
    if mode == "audio":
        queries = [
            f"{clean} mp3 free download",
            f"{clean} audio recording wav",
            f"{clean} podcast audio",
            f"site:freesound.org {clean}",
            f"site:archive.org {clean} audio",
        ]
    elif mode == "video":
        queries = [
            f"{clean} mp4 download free",
            f"{clean} video clip webm",
            f"site:archive.org {clean} video",
            f"{clean} footage download",
        ]
    elif mode == "image":
        queries = [
            f"{clean} images photos",
            f"{clean} pictures dataset",
            f"site:flickr.com {clean}",
            f"{clean} photography",
        ]
    else:
        queries = [f"{clean} article news", f"{clean} research", f"{clean}"]

    # DuckDuckGo
    if DDGS_OK:
        for q in queries[:3]:
            try:
                with DDGS() as d:
                    results = list(d.text(q, max_results=40, safesearch="off"))
                    add([r.get("href","") or r.get("url","") for r in results], f"Search: {q[:35]}")
            except: pass

    # Google News (text only)
    if mode == "text":
        try:
            feed=feedparser.parse(f"https://news.google.com/rss/search?q={quote_plus(clean)}&hl=en")
            add([decode_gnews(e.get("link","")) for e in feed.entries[:60] if e.get("link")], "Google News RSS")
        except: pass
        try:
            r=smart_get(f"https://api.gdeltproject.org/api/v2/doc/doc?query={quote_plus(clean)}&mode=artlist&maxrecords=100&format=json",timeout=12)
            add([a.get("url","") for a in r.json().get("articles",[]) if a.get("url")], "GDELT")
        except: pass

    # Archive.org for audio/video
    if mode == "audio":
        try:
            r=smart_get(f"https://archive.org/search?query={quote_plus(clean)}&and[]=mediatype%3Aaudio&output=json&rows=40",timeout=10)
            add([f"https://archive.org/details/{i['identifier']}" for i in r.json().get("response",{}).get("docs",[]) if i.get("identifier")], "Archive.org Audio")
        except: pass
        try:
            r=smart_get(f"https://freesound.org/search/?q={quote_plus(clean)}&f=type:mp3",timeout=10)
            if BS4_OK:
                soup=BeautifulSoup(r.text,"lxml")
                add([urljoin("https://freesound.org",a["href"]) for a in soup.select("a[href*='/sounds/']") if a.get("href")], "Freesound.org")
        except: pass

    if mode == "video":
        try:
            r=smart_get(f"https://archive.org/search?query={quote_plus(clean)}&and[]=mediatype%3Amovies&output=json&rows=40",timeout=10)
            add([f"https://archive.org/details/{i['identifier']}" for i in r.json().get("response",{}).get("docs",[]) if i.get("identifier")], "Archive.org Video")
        except: pass

    # Reddit for any mode
    try:
        r=smart_get(f"https://www.reddit.com/search.json?q={quote_plus(clean)}&limit=25",timeout=8)
        add([p["data"].get("url","") for p in r.json()["data"]["children"] if not p["data"].get("is_self",True)], "Reddit")
    except: pass

    final = [u for u in urls if valid_url(u)][:max_links]
    if log: log(f"✅ {len(final)} unique links to crawl")
    return final, clean, keywords

# ─── FILE DOWNLOADER ─────────────────────────────────────────
def download_media(url, dest_folder, allowed_exts, topic_keywords, context_text="", min_relevance=0.3):
    """Download file ONLY if it's relevant to topic"""
    try:
        ext = file_ext(url)
        if not ext: return "", "no_ext"
        if ext not in allowed_exts: return "", "wrong_ext"

        # Check relevance from URL path + context
        url_text = urlparse(url).path.replace("-"," ").replace("_"," ")
        combined = url_text + " " + context_text
        if topic_keywords and not is_relevant(topic_keywords, combined, min_score=min_relevance):
            return "", "not_relevant"

        r = smart_get(url, timeout=20, stream=True)
        r.raise_for_status()

        # Verify content type matches
        ct = r.headers.get("content-type","").lower()
        if ext in AUDIO_EXTS and not any(x in ct for x in ["audio","octet","mpeg","ogg","flac","wav","mp3"]): return "", "wrong_content"
        if ext in VIDEO_EXTS and not any(x in ct for x in ["video","octet","mp4","webm","avi","mov"]): return "", "wrong_content"
        if ext in IMAGE_EXTS and not any(x in ct for x in ["image","octet"]): return "", "wrong_content"

        # Check size — skip tiny files (likely tracking pixels etc)
        size_header = int(r.headers.get("content-length", 0))
        if ext in IMAGE_EXTS and 0 < size_header < 5000: return "", "too_small"
        if ext in AUDIO_EXTS and 0 < size_header < 50000: return "", "too_small"
        if ext in VIDEO_EXTS and 0 < size_header < 100000: return "", "too_small"

        fname = f"file_{hashlib.md5(url.encode()).hexdigest()[:12]}{ext}"
        fpath = os.path.join(dest_folder, fname)
        if not os.path.exists(fpath):
            with open(fpath,"wb") as f:
                downloaded = 0
                for chunk in r.iter_content(65536):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if downloaded > 500 * 1024 * 1024:  # 500MB per file limit
                        break
        return fname, "ok"
    except Exception as e:
        return "", str(e)[:30]

# ─── PAGE CRAWLER ────────────────────────────────────────────
def crawl_page(url, mode, dest_folder, allowed_exts, topic_keywords,
               visited, base_domain, queue_urls, max_depth, pages_done, min_relevance=0.3):
    result = {"url":url,"title":"","text":"","media":[],"filtered_out":0}
    try:
        resp = smart_get(url, timeout=12)
        ct = resp.headers.get("content-type","").lower()

        # Direct media file URL
        ext = file_ext(url)
        if ext in allowed_exts:
            fname, reason = download_media(url, dest_folder, allowed_exts, topic_keywords, url, min_relevance)
            if fname:
                result["media"].append({"url":url,"filename":fname,"ext":ext,"alt":os.path.basename(url),"relevance":"direct"})
            return result

        if "text/html" not in ct: return result
        resp.raise_for_status()
    except: return result

    if not BS4_OK: return result
    soup = BeautifulSoup(resp.text, "lxml")

    # Title
    if soup.title: result["title"] = (soup.title.string or "").strip()

    # Page-level relevance check for media modes
    page_text = soup.get_text(" ", strip=True).lower()[:2000]
    page_relevant = not topic_keywords or is_relevant(topic_keywords, page_text, min_score=0.15)

    # ── TEXT mode ──
    if mode == "text":
        for tag in soup(["script","style","nav","footer","header","aside","noscript"]): tag.decompose()
        paras = [p.get_text(" ").strip() for p in soup.find_all(["p","h1","h2","h3","article","li"])]
        text = " ".join(p for p in paras if len(p)>30)
        # Filter: check text is relevant to topic
        if topic_keywords and not is_relevant(topic_keywords, text, min_score=0.1):
            result["filtered_out"] = 1
        else:
            result["text"] = text

    # ── IMAGE mode ──
    elif mode == "image":
        for img in soup.find_all("img"):
            src = img.get("src") or img.get("data-src") or img.get("data-lazy-src") or ""
            if not src: continue
            img_url = urljoin(url, src)
            ext2 = file_ext(img_url)
            if ext2 not in allowed_exts: continue
            alt = img.get("alt","").strip()
            # Check image relevance using alt text + surrounding text
            parent_text = (img.parent.get_text(" ")[:200] if img.parent else "")
            combined = alt + " " + parent_text + " " + result["title"]
            if topic_keywords and not is_relevant(topic_keywords, combined, min_score=0.2) and page_relevant:
                result["filtered_out"] = result.get("filtered_out",0) + 1
                continue
            if not page_relevant:
                result["filtered_out"] = result.get("filtered_out",0) + 1
                continue
            fname, reason = download_media(img_url, dest_folder, allowed_exts, topic_keywords, combined, min_relevance=0.0)
            if fname:
                result["media"].append({"url":img_url,"filename":fname,"ext":ext2,"alt":alt})

    # ── AUDIO / VIDEO mode ──
    elif mode in ("audio","video"):
        found = {}
        # <audio>, <video>, <source> tags
        for tag in soup.find_all(["audio","video","source"]):
            src = tag.get("src","")
            if src:
                full = urljoin(url,src)
                context = tag.get("title","") + " " + tag.get("alt","") + " " + result["title"]
                found[full] = context
        # <a> links to media files
        for a in soup.find_all("a", href=True):
            href = a.get("href","")
            full = urljoin(url, href)
            ext2 = file_ext(full)
            if ext2 in allowed_exts:
                context = a.get_text()[:100] + " " + result["title"]
                found[full] = context
        # data-src attributes
        for tag in soup.find_all(attrs={"data-src":True}):
            src = tag["data-src"]
            full = urljoin(url,src)
            if file_ext(full) in allowed_exts:
                found[full] = result["title"]

        if not page_relevant and not found:
            result["filtered_out"] = 1
            return result

        for mu, context in found.items():
            if not valid_url(mu): continue
            fname, reason = download_media(mu, dest_folder, allowed_exts, topic_keywords, context, min_relevance)
            if fname:
                result["media"].append({"url":mu,"filename":fname,"ext":file_ext(mu),"alt":context[:100]})
            elif reason == "not_relevant":
                result["filtered_out"] = result.get("filtered_out",0) + 1

    # ── Follow internal links ──
    if pages_done[0] < max_depth:
        for a in soup.find_all("a", href=True):
            href = a.get("href","").strip()
            if not href or href.startswith("#") or href.startswith("mailto:"): continue
            full = norm_url(urljoin(url, href))
            if valid_url(full) and urlparse(full).netloc == base_domain and full not in visited:
                queue_urls.append(full)

    return result

# ─── NLP ─────────────────────────────────────────────────────
def sentiment(text):
    if not VADER_OK: return "NEUTRAL",0.0,0.0,0.0,0.0
    s=_sia.polarity_scores(text); c=s["compound"]
    return ("POSITIVE" if c>=0.05 else "NEGATIVE" if c<=-0.05 else "NEUTRAL"),round(c,4),round(s["pos"],4),round(s["neg"],4),round(s["neu"],4)

def cluster_texts(texts, k=5):
    if not SK_OK or len(texts)<max(2,k): return [0]*len(texts),{i:f"topic_{i}" for i in range(k)}
    try:
        v=TfidfVectorizer(max_features=5000,stop_words="english",ngram_range=(1,2))
        X=v.fit_transform(texts); k2=min(k,len(texts))
        km=KMeans(n_clusters=k2,random_state=42,n_init=10); lbs=km.fit_predict(X)
        terms=v.get_feature_names_out()
        names={i:"_".join(terms[j] for j in c.argsort()[-3:][::-1]) for i,c in enumerate(km.cluster_centers_)}
        return lbs.tolist(),names
    except: return [0]*len(texts),{}

# ─── PIPELINE ────────────────────────────────────────────────
def run_pipeline(job_id, topic, mode, preset, num_clusters, delay, formats, text_formats, min_relevance):
    job=JOBS[job_id]; logs=job["logs"]
    def log(msg):
        logs.append({"ts":datetime.now().strftime("%H:%M:%S"),"msg":msg})
        job["last_update"]=time.time()

    try:
        cfg=SIZE_PRESETS.get(preset,SIZE_PRESETS["medium"])
        max_links=cfg["max_links"]; max_depth=cfg["max_depth"]

        job["status"]="running"
        log(f"🚀 DataForge v5 — {mode.upper()} pipeline")
        log(f"📋 Sites: {max_links} | Pages/site: {max_depth} | Filter: {int(min_relevance*100)}% relevance")

        allowed_exts = {"image":set(formats) if formats else IMAGE_EXTS,
                        "audio":set(formats) if formats else AUDIO_EXTS,
                        "video":set(formats) if formats else VIDEO_EXTS}.get(mode, set())

        if mode!="text": log(f"🔍 Formats: {', '.join(sorted(allowed_exts))}")

        # Output folders
        safe=re.sub(r"[^a-zA-Z0-9_]","_",norm_topic(topic))[:25]
        ts=datetime.now().strftime("%Y%m%d_%H%M%S")
        job_folder=os.path.join(OUTPUT_DIR,f"{mode}_{safe}_{ts}")
        os.makedirs(job_folder,exist_ok=True)
        media_folder=None
        if mode!="text":
            fname_map={"image":"images","audio":"audio","video":"videos"}
            media_folder=os.path.join(job_folder,fname_map[mode])
            os.makedirs(media_folder,exist_ok=True)

        # Discover
        seeds, clean, keywords = discover(topic, mode=mode, max_links=max_links, log=log)
        job["total_links"]=len(seeds)
        if not seeds: log("❌ No links found."); job["status"]="error"; return

        log(f"🕷️ Deep crawling {len(seeds)} sites...")
        log(f"🎯 Relevance filter active — keywords: {', '.join(keywords[:6])}")

        text_rows=[]; media_rows=[]; visited=set()
        total_pages=0; total_media=0; total_filtered=0
        pages_done=[0]; text_bytes=0

        for si, seed in enumerate(seeds):
            domain = urlparse(seed).netloc
            log(f"🌐 [{si+1}/{len(seeds)}] {domain}")
            q = deque([seed])
            site_pages=0; site_start=time.time()

            while q and site_pages<max_depth and (time.time()-site_start)<45:
                url=q.popleft()
                if url in visited: continue
                visited.add(url)
                try:
                    res=crawl_page(url,mode,media_folder or "",allowed_exts,keywords,
                                   visited,domain,q,max_depth,pages_done,min_relevance)
                except: res={"url":url,"title":"","text":"","media":[],"filtered_out":0}

                site_pages+=1; total_pages+=1; pages_done[0]+=1
                total_filtered+=res.get("filtered_out",0)

                if mode=="text" and len(res.get("text",""))>100:
                    sl,ss,sp,sn,snu=sentiment(res["text"])
                    text_rows.append({
                        "id":len(text_rows)+1,"topic":clean,"url":url,"domain":domain,
                        "title":res["title"],"text":res["text"],
                        "word_count":len(res["text"].split()),
                        "scraped_at":datetime.now().isoformat(),
                        "sentiment_label":sl,"sentiment_score":ss,
                        "sentiment_pos":sp,"sentiment_neg":sn,"sentiment_neu":snu,
                        "topic_cluster_id":0,"topic_label":"",
                    })
                    text_bytes+=len(res["text"].encode())

                for m in res.get("media",[]):
                    media_rows.append({
                        "id":len(media_rows)+1,"topic":clean,"page_url":url,"domain":domain,
                        "file_url":m["url"],"filename":m["filename"],"format":m["ext"],
                        "description":m.get("alt",""),"downloaded_at":datetime.now().isoformat(),
                    })
                    total_media+=1

            pct_filtered = round(total_filtered/(total_filtered+total_media+1)*100)
            log(f"  → {site_pages}pg | +{total_media} files | 🚫 {total_filtered} filtered ({pct_filtered}% noise removed)")
            job["scraped"]=total_pages
            job["progress"]=round((si+1)/len(seeds)*85)
            time.sleep(delay)

        # ── Save text ──
        stats_domains={}
        if mode=="text":
            if not text_rows: log("❌ No relevant text found."); job["status"]="error"; return
            log(f"🧩 Clustering {len(text_rows)} articles...")
            txts=[r["text"] for r in text_rows]
            cids,cnames=cluster_texts(txts,k=num_clusters)
            for i,r in enumerate(text_rows):
                r["topic_cluster_id"]=cids[i]
                r["topic_label"]=cnames.get(cids[i],f"topic_{cids[i]}")
            df=pd.DataFrame(text_rows)
            if "csv" in text_formats or not text_formats:
                p=os.path.join(job_folder,"text_dataset.csv"); df.to_csv(p,index=False)
                log(f"💾 text_dataset.csv — {len(df)} articles, {os.path.getsize(p)/(1024*1024):.1f} MB")
            if "json" in text_formats or not text_formats:
                p=os.path.join(job_folder,"text_dataset.json"); df.to_json(p,orient="records",indent=2,force_ascii=False)
                log(f"💾 text_dataset.json — {os.path.getsize(p)/(1024*1024):.1f} MB")
            stats_domains=df["domain"].value_counts().head(5).to_dict()
            job["stats"]={"pages":len(text_rows),"words":int(df["word_count"].sum()),
                          "size_mb":round(text_bytes/1e6,2),"zip_mb":0,
                          "sentiment_pos":int((df["sentiment_label"]=="POSITIVE").sum()),
                          "sentiment_neg":int((df["sentiment_label"]=="NEGATIVE").sum()),
                          "sentiment_neu":int((df["sentiment_label"]=="NEUTRAL").sum()),
                          "filtered":total_filtered,"top_domains":stats_domains}
        else:
            df=pd.DataFrame(media_rows) if media_rows else pd.DataFrame()
            mname={"image":"image_dataset","audio":"audio_dataset","video":"video_dataset"}[mode]
            if not df.empty:
                p=os.path.join(job_folder,f"{mname}.csv"); df.to_csv(p,index=False)
                log(f"💾 {mname}.csv — {len(df)} files")
                p2=os.path.join(job_folder,f"{mname}.json"); df.to_json(p2,orient="records",indent=2,force_ascii=False)
                log(f"💾 {mname}.json — metadata")
                stats_domains=df["domain"].value_counts().head(5).to_dict()
            actual=len(os.listdir(media_folder)) if media_folder and os.path.exists(media_folder) else 0
            total_size_mb=sum(os.path.getsize(os.path.join(media_folder,f)) for f in os.listdir(media_folder) if os.path.exists(os.path.join(media_folder,f)))/(1024*1024) if media_folder and os.path.exists(media_folder) else 0
            log(f"✅ {actual} {mode} files downloaded ({total_size_mb:.1f} MB) | {total_filtered} irrelevant files blocked")
            job["stats"]={"pages":total_pages,"images":actual if mode=="image" else 0,
                          "audio_files":actual if mode=="audio" else 0,"video_files":actual if mode=="video" else 0,
                          "size_mb":round(total_size_mb,2),"zip_mb":0,"filtered":total_filtered,
                          "top_domains":stats_domains}

        job["progress"]=92
        log("📦 Zipping everything...")
        zip_name=f"{mode}_{safe}_{ts}.zip"; zip_path=os.path.join(OUTPUT_DIR,zip_name)
        with zipfile.ZipFile(zip_path,"w",zipfile.ZIP_DEFLATED) as zf:
            for root,dirs,files in os.walk(job_folder):
                for f in files:
                    fp=os.path.join(root,f); zf.write(fp,os.path.relpath(fp,OUTPUT_DIR))
        zip_mb=os.path.getsize(zip_path)/(1024*1024)
        if job["stats"]: job["stats"]["zip_mb"]=round(zip_mb,2)
        job["status"]="done"; job["filename"]=zip_name; job["filepath"]=zip_path; job["progress"]=100
        log(f"🎉 Done! {zip_name} ({zip_mb:.1f} MB) — {total_filtered} irrelevant files filtered out")

    except Exception as e:
        import traceback; log(f"❌ {str(e)}"); log(traceback.format_exc()[:500])
        job["status"]="error"

# ─── ROUTES ──────────────────────────────────────────────────
@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/start",methods=["POST"])
def start():
    d=request.json; topic=d.get("topic","").strip()
    if not topic: return jsonify({"error":"Topic required"}),400
    mode=d.get("mode","text"); preset=d.get("size_preset","medium")
    clusters=int(d.get("num_clusters",5)); delay=float(d.get("delay",0.3))
    formats=d.get("formats",[]); text_formats=d.get("text_formats",["csv","json"])
    min_relevance=float(d.get("min_relevance",0.3))
    jid=str(uuid.uuid4())[:8]
    JOBS[jid]={"status":"starting","logs":[],"progress":0,"scraped":0,
               "total_links":0,"filename":None,"filepath":None,"stats":None,"last_update":time.time()}
    threading.Thread(target=run_pipeline,
        args=(jid,topic,mode,preset,clusters,delay,formats,text_formats,min_relevance),
        daemon=True).start()
    return jsonify({"job_id":jid})

@app.route("/api/status/<jid>")
def status(jid):
    j=JOBS.get(jid)
    if not j: return jsonify({"error":"Not found"}),404
    return jsonify({"status":j["status"],"progress":j["progress"],"scraped":j["scraped"],
                    "total_links":j["total_links"],"logs":j["logs"][-80:],
                    "filename":j["filename"],"stats":j["stats"]})

@app.route("/api/download/<jid>")
def download(jid):
    j=JOBS.get(jid)
    if not j or not j.get("filepath"): return jsonify({"error":"Not ready"}),404
    return send_file(j["filepath"],as_attachment=True,download_name=j["filename"],mimetype="application/zip")

if __name__=="__main__":
    print("="*50); print("  DataForge v5 — http://localhost:5000"); print("="*50)
    app.run(debug=False,host="0.0.0.0",port=5000,threaded=True)