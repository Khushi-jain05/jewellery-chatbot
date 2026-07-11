# -*- coding: utf-8 -*-
"""
Universal Jewellery Website Chatbot (Gradio + Groq)

This is the Render/VS Code-ready version of the original Colab notebook.
ONLY deployment-related things were changed (API key from env var instead of
getpass, launch() bound to 0.0.0.0/$PORT instead of share=True, removed
Colab-only magics/imports). All chatbot/scraper/search/recommendation logic
is 100% untouched.
"""

import os
import re
import json
import time
import queue
import io
from urllib.parse import urljoin, urlparse
from urllib import robotparser
import urllib.request

import requests
import pandas as pd
from bs4 import BeautifulSoup
from PIL import Image

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from playwright.async_api import async_playwright
from groq import Groq
import numpy as np

import gradio as gr

# DEPLOYMENT NOTE: PyTorch/CLIP (sentence_transformers), cv2 and rembg are NOT
# imported here at module load. Importing them (and loading the ~1.7GB CLIP
# model) at startup delays binding the web port by minutes and blows past the
# RAM of a small Render instance, so the container is killed before it opens a
# port and Render fails the deploy with "no open ports detected". They are now
# imported lazily inside the image-search functions, so the app boots fast and
# only pays that cost the first time someone actually uses image search.

# ============================================================================
# 3. Configuration
# ----------------------------------------------------------------------------
# CHANGED FOR DEPLOYMENT: getpass.getpass() only works in an interactive
# notebook cell. On Render there's no terminal to type into, so the key must
# come from an environment variable instead. Set GROQ_API_KEY in the Render
# dashboard -> Environment tab (see deployment notes at the end of this file).
# ============================================================================

MAX_CRAWL_SECONDS = 350
MAX_PAGES = 700
MAX_PRODUCT_IMAGES_TO_EMBED = 1000
REQUEST_TIMEOUT = 35

POLICY_KEYWORDS = ['return', 'refund', 'shipping', 'delivery', 'faq', 'policy', 'terms',
                    'warranty', 'care', 'about', 'contact', 'exchange', 'payment', 'certificate', 'appraisal']
PRODUCT_URL_HINTS = ['product', 'ring', 'necklace', 'earring', 'bracelet', 'pendant', 'bangle', 'chain', 'collection', 'shop', 'category']

GROQ_API_KEY = os.environ.get('GROQ_API_KEY')
if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY environment variable is not set. "
        "On Render: Dashboard -> your service -> Environment -> Add Environment Variable."
    )
client = Groq(api_key=GROQ_API_KEY)
GROQ_MODEL = 'openai/gpt-oss-120b'

WEBSITE_URL = None
print('Config set. Enter the target store URL in the app UI once it launches below.')

# ============================================================================
# 4. Scraper (unchanged)
# ============================================================================

def get_robots_parser(base_url):
    rp = robotparser.RobotFileParser()
    robots_url = urljoin(base_url, '/robots.txt')
    try:
        req = urllib.request.Request(robots_url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'})
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode('utf-8', errors='ignore')
        rp.parse(raw.splitlines())
    except Exception as e:
        print(f'Could not fetch robots.txt ({type(e).__name__}: {str(e)[:100]}) - proceeding without robots restrictions.')
        rp = None
    return rp

def allowed_by_robots(rp, url):
    if rp is None:
        return True
    try:
        return rp.can_fetch('*', url)
    except Exception:
        return True

def extract_jsonld_products(soup, page_url):
    products = []
    for tag in soup.find_all('script', type='application/ld+json'):
        try:
            data = json.loads(tag.string or '{}')
        except Exception:
            continue
        candidates = data if isinstance(data, list) else [data]
        for item in candidates:
            if not isinstance(item, dict):
                continue
            graph = item.get('@graph') if isinstance(item.get('@graph'), list) else None
            entries = graph if graph else [item]
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                if entry.get('@type') in ('Product', ['Product']):
                    offers = entry.get('offers', {})
                    if isinstance(offers, list):
                        offers = offers[0] if offers else {}
                    price = offers.get('price') or offers.get('lowPrice')
                    image = entry.get('image')
                    if isinstance(image, list):
                        image = image[0] if image else None
                    products.append({
                        'name': entry.get('name'),
                        'description': (entry.get('description') or '')[:400],
                        'price': price,
                        'currency': offers.get('priceCurrency', 'INR'),
                        'image': image,
                        'url': entry.get('url') or page_url,
                        'category': entry.get('category'),
                        'sku': entry.get('sku'),
                    })
    return products

def extract_og_fallback(soup, page_url):
    def meta(prop):
        t = soup.find('meta', property=prop) or soup.find('meta', attrs={'name': prop})
        return t['content'] if t and t.has_attr('content') else None
    title = meta('og:title')
    image = meta('og:image')
    price = meta('product:price:amount') or meta('og:price:amount')
    if title and (image or price):
        return [{
            'name': title, 'description': (meta('og:description') or '')[:400],
            'price': price, 'currency': meta('product:price:currency') or 'INR',
            'image': image, 'url': page_url, 'category': None, 'sku': None,
        }]
    return []

def visible_text(soup, limit=3000):
    for tag in soup(['script', 'style', 'noscript', 'svg']):
        tag.decompose()
    text = ' '.join(soup.stripped_strings)
    return re.sub(r'\s+', ' ', text)[:limit]

def is_policy_page(url, title):
    blob = (url + ' ' + (title or '')).lower()
    return any(k in blob for k in POLICY_KEYWORDS)

REALISTIC_UA = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                 '(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36')

def link_priority(link):
    l = link.lower()
    if any(h in l for h in PRODUCT_URL_HINTS) or any(k in l for k in POLICY_KEYWORDS):
        return 0
    return 1

async def crawl_site(start_url, max_seconds=None, max_pages=None, verbose=True):
    max_seconds = max_seconds or MAX_CRAWL_SECONDS
    max_pages = max_pages or MAX_PAGES
    domain = urlparse(start_url).netloc
    rp = get_robots_parser(start_url)
    seen = set()
    q = queue.Queue()
    q.put(start_url)
    products, pages = [], []
    start_time = time.time()
    fail_count = 0

    async with async_playwright() as p:
        browser = await p.chromium.launch(args=['--disable-blink-features=AutomationControlled'])
        ctx = await browser.new_context(user_agent=REALISTIC_UA, viewport={'width': 1366, 'height': 900},
                                         locale='en-IN')
        await ctx.add_init_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        page_obj = await ctx.new_page()

        while not q.empty() and len(seen) < max_pages:
            if time.time() - start_time > max_seconds:
                print(f'Time budget ({max_seconds}s) reached - stopping crawl with {len(seen)} pages visited.')
                break
            url = q.get()
            if url in seen:
                continue
            if urlparse(url).netloc != domain:
                continue
            if not allowed_by_robots(rp, url):
                continue
            seen.add(url)
            try:
                resp = await page_obj.goto(url, timeout=REQUEST_TIMEOUT * 1000, wait_until='domcontentloaded')
                await page_obj.wait_for_timeout(800)
                html = await page_obj.content()
            except Exception as e:
                fail_count += 1
                if verbose:
                    print(f'  [skip] {url} -> {type(e).__name__}: {str(e)[:150]}')
                continue

            soup = BeautifulSoup(html, 'lxml')
            title = soup.title.string.strip() if soup.title and soup.title.string else ''

            if verbose and len(seen) % 10 == 1:
                print(f'  [{len(seen)}] {title[:60]!r} <- {url}')

            found_products = extract_jsonld_products(soup, url) or extract_og_fallback(soup, url)
            products.extend(found_products)

            if is_policy_page(url, title) or not found_products:
                pages.append({'url': url, 'title': title, 'text': visible_text(soup)})

            new_links = set()
            for a in soup.find_all('a', href=True):
                link = urljoin(url, a['href']).split('#')[0]
                if urlparse(link).netloc == domain and link not in seen:
                    new_links.add(link)
            for link in sorted(new_links, key=link_priority):
                q.put(link)

        await browser.close()

    if verbose:
        print(f'({fail_count} page loads failed out of {len(seen)} attempted)')
    return products, pages, seen

PRODUCT_COLUMNS = ['name', 'description', 'price', 'currency', 'image', 'url', 'category', 'sku']
TAG_COLUMNS = ['gender', 'metal', 'stone', 'occasion']

def dedupe_and_build_products(raw_products):
    seen_keys = set()
    products = []
    for p in raw_products:
        key = (p.get('name'), p.get('price'), p.get('image'))
        if key in seen_keys or not p.get('name'):
            continue
        seen_keys.add(key)
        try:
            p['price'] = float(re.sub(r'[^0-9.]', '', str(p['price']))) if p.get('price') else None
        except Exception:
            p['price'] = None
        products.append(p)
    return pd.DataFrame(products, columns=PRODUCT_COLUMNS) if products else pd.DataFrame(columns=PRODUCT_COLUMNS)

products_df = pd.DataFrame(columns=PRODUCT_COLUMNS + TAG_COLUMNS)
print('Product table will be populated once a website URL is submitted in the app UI.')

# ============================================================================
# 5. Basic product tagging (unchanged)
# ============================================================================

GENDER_KEYWORDS = {'women': ['women', "women's", 'her', 'bridal', 'earring', 'necklace', 'mangalsutra'],
                    'men': ['men', "men's", 'his', 'cufflink', 'bracelet for men']}
METAL_KEYWORDS = ['gold', 'silver', 'platinum', 'rose gold', 'white gold', 'diamond']

METAL_DISPLAY_GROUPS = {
    'gold': ['gold', 'white gold', 'rose gold'],
    'silver': ['silver'],
    'platinum': ['platinum'],
    'diamond': ['diamond'],
}
DISPLAY_METAL_CATEGORIES = list(METAL_DISPLAY_GROUPS.keys())
STONE_KEYWORDS = ['diamond', 'ruby', 'emerald', 'sapphire', 'pearl', 'cubic zirconia', 'kundan', 'polki']
OCCASION_KEYWORDS = ['wedding', 'bridal', 'anniversary', 'birthday', 'engagement', 'daily wear', 'festive', 'party']

def tag_row(row):
    blob = ' '.join(str(row.get(c, '')) for c in ['name', 'description', 'category']).lower()
    gender = next((g for g, kws in GENDER_KEYWORDS.items() if any(k in blob for k in kws)), 'unisex')
    metal = next((m for m in METAL_KEYWORDS if m in blob), None)
    stone = next((s for s in STONE_KEYWORDS if s in blob), None)
    occasion = next((o for o in OCCASION_KEYWORDS if o in blob), None)
    return pd.Series({'gender': gender, 'metal': metal, 'stone': stone, 'occasion': occasion})

def tag_products(df):
    if df.empty:
        for c in TAG_COLUMNS:
            df[c] = pd.Series(dtype='object')
        return df
    return pd.concat([df, df.apply(tag_row, axis=1)], axis=1)

# ============================================================================
# 6. RAG index for policies / FAQ (unchanged)
# ============================================================================

tfidf, policy_matrix, policy_meta = None, None, []

def build_policy_index(policy_pages):
    policy_texts = [p['text'] for p in policy_pages if p['text']]
    meta = [p for p in policy_pages if p['text']]
    if policy_texts:
        vec = TfidfVectorizer(stop_words='english', max_features=5000)
        matrix = vec.fit_transform(policy_texts)
        return vec, matrix, meta
    return None, None, []

def retrieve_policy_context(query, top_k=3):
    if tfidf is None:
        return []
    qvec = tfidf.transform([query])
    sims = cosine_similarity(qvec, policy_matrix)[0]
    top_idx = sims.argsort()[::-1][:top_k]
    return [policy_meta[i]['text'][:800] for i in top_idx if sims[i] > 0.05]

# ============================================================================
# 7. Product retrieval for chat (unchanged)
# ============================================================================

def find_matching_products(query, top_n=8):
    if products_df.empty:
        return products_df
    df = products_df.copy()
    q = query.lower()

    price_match = re.search(r'under\s*(?:rs\.?|rupees|inr)?\s*[₹]?\s*([\d,]+)', q)
    if price_match:
        limit = float(price_match.group(1).replace(',', ''))
        df = df[df['price'].notna() & (df['price'] <= limit)]

    for metal in ['rose gold', 'white gold', 'platinum', 'silver', 'diamond', 'gold']:
        if metal in q:
            if metal == 'gold':
                df = df[df['metal'].isin(METAL_DISPLAY_GROUPS['gold'])]
            else:
                df = df[df['metal'] == metal]
            break
    for stone in STONE_KEYWORDS:
        if stone in q:
            df = df[df['stone'] == stone]
            break
    if 'men' in q and 'women' not in q:
        df = df[df['gender'] == 'men']
    if 'women' in q or 'bridal' in q:
        df = df[df['gender'].isin(['women', 'unisex'])]

    if len(df) == len(products_df):
        mask = df.apply(lambda r: any(w in (str(r['name']) + str(r['description'])).lower()
                                       for w in q.split() if len(w) > 3), axis=1)
        if mask.any():
            df = df[mask]
    return df.head(top_n)

# ============================================================================
# 8. Groq-powered chat function (unchanged)
# ============================================================================

SYSTEM_PROMPT = (
    "You are a friendly jewellery store assistant chatbot, similar to the Blue Nile support widget. "
    "Only use the PRODUCT DATA and POLICY CONTEXT given to you - never invent prices, materials, or policies. "
    "If nothing relevant was found, say so honestly and ask a clarifying question. Keep answers short and warm."
)

def chat_with_bot(user_message, chat_history):
    matched = find_matching_products(user_message)
    policy_ctx = retrieve_policy_context(user_message)

    product_block = '\n'.join(
        f"- {r['name']} | Rs {r['price']} | metal: {r.get('metal')} | stone: {r.get('stone')} | {r.get('url')}"
        for _, r in matched.iterrows()
    ) if not matched.empty else 'No matching products found in scraped catalog.'

    policy_block = '\n---\n'.join(policy_ctx) if policy_ctx else 'No relevant policy text found.'

    context_msg = f"PRODUCT DATA:\n{product_block}\n\nPOLICY CONTEXT:\n{policy_block}"

    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]
    messages += chat_history[-6:]
    messages.append({'role': 'user', 'content': f"{user_message}\n\n[CONTEXT]\n{context_msg}"})

    resp = client.chat.completions.create(model=GROQ_MODEL, messages=messages, temperature=0.4)
    reply = resp.choices[0].message.content
    return reply, matched

# ============================================================================
# 9. Image-similarity index (unchanged)
# ============================================================================

CLIP_MODEL_NAME = 'clip-ViT-L-14'
_clip_model = None

def get_clip_model():
    """Load the CLIP model on first use instead of at import time (see the
    deployment note near the top imports). Keeps startup fast/light so the web
    port binds immediately; the heavy model only loads when image search runs."""
    global _clip_model
    if _clip_model is None:
        from sentence_transformers import SentenceTransformer
        print(f'Loading CLIP model {CLIP_MODEL_NAME} (first image request - this can take a while)...')
        _clip_model = SentenceTransformer(CLIP_MODEL_NAME)
    return _clip_model

def download_image(url, timeout=8):
    try:
        r = requests.get(url, timeout=timeout)
        return Image.open(io.BytesIO(r.content)).convert('RGB')
    except Exception:
        return None

def build_image_index(df):
    idx_list, embeddings = [], []
    candidates = df[df['image'].notna()].head(MAX_PRODUCT_IMAGES_TO_EMBED) if not df.empty else df
    print(f'Downloading & embedding up to {len(candidates)} product images...')
    for idx, row in candidates.iterrows():
        img = download_image(row['image'])
        if img is None:
            continue
        emb = get_clip_model().encode(img, convert_to_numpy=True)
        embeddings.append(emb)
        idx_list.append(idx)
    if embeddings:
        print(f'Built image index with {len(idx_list)} product photos.')
        return idx_list, np.vstack(embeddings)
    print('No product images could be embedded yet (site may block hotlinking, or had no images).')
    return [], None

image_index, image_embeddings = [], None

# ============================================================================
# 9b. Background/hand removal + material classifier (unchanged)
# ============================================================================

def _skin_mask(rgb_arr):
    import cv2
    ycrcb = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2YCrCb)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    return cv2.inRange(ycrcb, lower, upper)

MIN_CROP_DIM = 260

def crop_to_jewellery(pil_image, pad_frac=0.06, min_area_frac=0.015):
    import cv2
    from rembg import remove as rembg_remove
    rgb = pil_image.convert('RGB')
    arr = np.array(rgb)
    h, w = arr.shape[:2]

    try:
        cut = rembg_remove(rgb)
        alpha = np.array(cut)[:, :, 3]
        fg_mask = (alpha > 30).astype(np.uint8) * 255
    except Exception:
        fg_mask = np.full((h, w), 255, dtype=np.uint8)

    skin = _skin_mask(arr)
    jewel_mask = cv2.bitwise_and(fg_mask, cv2.bitwise_not(skin))

    kernel = np.ones((7, 7), np.uint8)
    jewel_mask = cv2.morphologyEx(jewel_mask, cv2.MORPH_CLOSE, kernel)
    jewel_mask = cv2.morphologyEx(jewel_mask, cv2.MORPH_OPEN, kernel)

    ys, xs = np.where(jewel_mask > 0)
    if len(xs) < min_area_frac * h * w:
        ys, xs = np.where(fg_mask > 0)
    if len(xs) == 0:
        return rgb

    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad_x, pad_y = int((x1 - x0) * pad_frac), int((y1 - y0) * pad_frac)
    x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    x1, y1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
    cropped = rgb.crop((x0, y0, x1, y1))

    cw, ch = cropped.size
    if 0 < min(cw, ch) < MIN_CROP_DIM:
        scale = MIN_CROP_DIM / min(cw, ch)
        cropped = cropped.resize((max(1, int(cw * scale)), max(1, int(ch * scale))), Image.LANCZOS)
    return cropped

MATERIAL_PROMPT_TEMPLATES = {
    'gold': [
        'a macro close-up photo of a yellow gold jewellery piece, warm yellow metal',
        'a close-up product photo of solid yellow gold jewellery, gleaming warm gold metal',
    ],
    'white gold': [
        'a macro close-up photo of a white gold jewellery piece, cool silvery-white metal',
        'a close-up product photo of white gold jewellery, pale cool-toned polished metal',
    ],
    'rose gold': [
        'a macro close-up photo of a rose gold jewellery piece, pinkish warm-toned metal',
        'a close-up product photo of rose gold jewellery, soft pink-copper coloured metal',
    ],
    'platinum': [
        'a macro close-up photo of a platinum jewellery piece, bright cool grey-white metal',
        'a close-up product photo of platinum jewellery, dense heavy bright white metal',
    ],
    'silver': [
        'a macro close-up photo of a sterling silver jewellery piece, bright white metal',
        'a close-up product photo of silver jewellery, shiny light grey-white metal',
    ],
    'diamond': [
        'a macro close-up photo of diamond jewellery, clear sparkling faceted stones',
        'a close-up product photo of a diamond-studded jewellery piece, brilliant clear gemstones',
    ],
    'pearl': [
        'a macro close-up photo of a pearl jewellery piece, smooth round lustrous white pearl',
        'a close-up product photo of a pearl earring or necklace, glossy round cream-white pearl',
    ],
    'ruby': [
        'a macro close-up photo of ruby jewellery, deep red faceted gemstone',
        'a close-up product photo of a ruby-set jewellery piece, vivid red sparkling stone',
    ],
    'emerald': [
        'a macro close-up photo of emerald jewellery, deep green faceted gemstone',
        'a close-up product photo of an emerald-set jewellery piece, rich green sparkling stone',
    ],
    'sapphire': [
        'a macro close-up photo of sapphire jewellery, deep blue faceted gemstone',
        'a close-up product photo of a sapphire-set jewellery piece, vivid blue sparkling stone',
    ],
    'cubic zirconia': [
        'a macro close-up photo of cubic zirconia jewellery, clear synthetic sparkling stone',
        'a close-up product photo of cubic zirconia jewellery, bright clear faux-diamond stone',
    ],
    'kundan': [
        'a macro close-up photo of kundan jewellery, gold-foil set uncut polished gemstone',
        'a close-up product photo of traditional Indian kundan jewellery, glass stones in gold foil',
    ],
    'polki': [
        'a macro close-up photo of polki jewellery, uncut natural diamonds set in gold',
        'a close-up product photo of traditional Indian polki jewellery, raw uncut diamond stones',
    ],
}
_material_labels = list(MATERIAL_PROMPT_TEMPLATES.keys())
_material_text_embs = None

def get_material_text_embs():
    """Lazily compute the CLIP text embeddings for each material prompt on first
    image classification, so importing the module stays cheap and fast."""
    global _material_text_embs
    if _material_text_embs is None:
        model = get_clip_model()
        _material_text_embs = np.vstack([
            model.encode(MATERIAL_PROMPT_TEMPLATES[label], convert_to_numpy=True).mean(axis=0)
            for label in _material_labels
        ])
    return _material_text_embs

def classify_material_type(pil_image, temperature=0.05):
    q_emb = get_clip_model().encode(pil_image, convert_to_numpy=True).reshape(1, -1)
    sims = cosine_similarity(q_emb, get_material_text_embs())[0]
    scaled = sims / temperature
    probs = np.exp(scaled - scaled.max())
    probs = probs / probs.sum()
    order = probs.argsort()[::-1]
    return [(_material_labels[i], float(probs[i]) * 100) for i in order]

classify_metal_type = classify_material_type

SIM_FLOOR = 0.55
SIM_CEIL = 0.95

def calibrate_similarity(raw_sim):
    pct = (raw_sim - SIM_FLOOR) / (SIM_CEIL - SIM_FLOOR)
    return float(np.clip(pct, 0, 1) * 100)

print('Image-search module ready (CLIP model loads lazily on the first image request).')

def search_by_image(pil_image, top_k=6, min_match_pct=55, metal_bonus=0.06, metal_conf_trust=60):
    if image_embeddings is None:
        return products_df.head(0), [], pil_image

    cropped = crop_to_jewellery(pil_image)
    material_probs = classify_material_type(cropped)
    predicted_label, predicted_conf = material_probs[0]

    q_emb = get_clip_model().encode(cropped, convert_to_numpy=True).reshape(1, -1)
    raw_sims = cosine_similarity(q_emb, image_embeddings)[0]

    rows = products_df.loc[image_index].copy()
    rows['raw_sim'] = raw_sims

    if predicted_conf >= metal_conf_trust:
        if predicted_label in METAL_KEYWORDS:
            bonus_mask = rows['metal'] == predicted_label
        else:
            bonus_mask = rows['stone'] == predicted_label
        rows['raw_sim'] = rows['raw_sim'] + np.where(bonus_mask, metal_bonus, 0.0)

    rows['match_pct'] = rows['raw_sim'].apply(calibrate_similarity)
    rows = rows.sort_values('match_pct', ascending=False)
    rows = rows[rows['match_pct'] >= min_match_pct]
    return rows.head(top_k), material_probs, cropped

# ============================================================================
# 10. Recommendation filter (unchanged)
# ============================================================================

GOLD_FINISH_MAP = {'yellow gold': 'gold', 'white gold': 'white gold', 'rose gold': 'rose gold'}

def recommend_products(max_budget, gender, metal, stone=None, occasion=None, gold_finish=None, top_n=10):
    if products_df.empty:
        return products_df
    df = products_df.copy()
    if max_budget:
        df = df[df['price'].notna() & (df['price'] <= max_budget)]
    if gender and gender != 'Any':
        df = df[df['gender'].isin([gender.lower(), 'unisex'])]
    if metal and metal != 'Any':
        metal_l = metal.lower()
        if metal_l == 'gold':
            if gold_finish and gold_finish != 'Any':
                df = df[df['metal'] == GOLD_FINISH_MAP.get(gold_finish.lower(), 'gold')]
            else:
                df = df[df['metal'].isin(METAL_DISPLAY_GROUPS['gold'])]
        else:
            df = df[df['metal'] == metal_l]
    if stone and stone != 'Any':
        df = df[df['stone'] == stone.lower()]
    if occasion and occasion != 'Any':
        df = df[df['occasion'] == occasion.lower()]
    return df.sort_values('price').head(top_n) if not df.empty else df

# ============================================================================
# 10b. Catalog loading pipeline (unchanged)
# ============================================================================

async def load_catalog(url, verbose=True):
    global WEBSITE_URL, raw_products, policy_pages, visited
    global products_df, tfidf, policy_matrix, policy_meta
    global image_index, image_embeddings

    url = (url or '').strip()
    if not url:
        raise ValueError('Please enter a website URL.')
    if not url.startswith('http'):
        url = 'https://' + url
    WEBSITE_URL = url

    if verbose:
        print('Starting crawl of', WEBSITE_URL, '... (time-boxed to', MAX_CRAWL_SECONDS, 'seconds)')
    raw_products, policy_pages, visited = await crawl_site(WEBSITE_URL)
    if verbose:
        print(f'Done. Visited {len(visited)} pages. Found {len(raw_products)} product entries '
              f'and {len(policy_pages)} info/policy pages.')

    products_df = dedupe_and_build_products(raw_products)
    products_df = tag_products(products_df)

    tfidf, policy_matrix, policy_meta = build_policy_index(policy_pages)

    image_index, image_embeddings = build_image_index(products_df)

    if products_df.empty and not policy_meta:
        return (f"Heads up - I couldn't find any products or policy pages on {WEBSITE_URL}. "
                f"Double-check the URL, or the site may be blocking automated crawlers.")
    return f"Loaded {len(products_df)} products and {len(policy_meta)} policy/FAQ pages from {WEBSITE_URL}."

# ============================================================================
# 11. Gradio UI (unchanged except the final demo.launch(...) call)
# ============================================================================

QUICK_CATEGORIES = [c.title() for c in DISPLAY_METAL_CATEGORIES]

CUSTOM_CSS = """
.sa-header {
    background: linear-gradient(135deg, #6C4AB6 0%, #8C6FD1 100%);
    color: #fff; padding: 14px 20px; border-radius: 14px 14px 0 0;
    font-family: 'Segoe UI', sans-serif; font-size: 18px; font-weight: 600;
    text-align: center; margin-bottom: 0;
}
#sa-chatbot { border-radius: 0 0 14px 14px !important; }
.chip button {
    border-radius: 999px !important;
    background: #F3EEFD !important;
    color: #6C4AB6 !important;
    border: 1px solid #D9C9F5 !important;
    font-size: 13px !important;
    padding: 6px 14px !important;
}
.chip button:hover { background: #E4D6FA !important; }
.product-grid {
    display: flex; flex-wrap: wrap; gap: 10px; margin-top: 8px;
}
.product-card {
    display: block; width: 140px; text-decoration: none; color: inherit;
    background: #fff; border: 1px solid #eee; border-radius: 12px;
    padding: 8px; font-family: 'Segoe UI', sans-serif; box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    position: relative;
}
.product-card img {
    width: 100%; height: 100px; object-fit: cover; border-radius: 8px; display: block;
}
.pc-name { font-weight: 600; font-size: 12.5px; margin-top: 6px; line-height: 1.2; }
.pc-sub { color: #888; font-size: 11px; margin-top: 2px; }
.pc-price { font-weight: 700; font-size: 13px; margin-top: 4px; color: #222; }
.pc-match {
    position: absolute; top: 6px; right: 6px;
    background: #2E7D32; color: #fff; font-size: 10.5px; font-weight: 700;
    padding: 2px 7px; border-radius: 999px;
}
.pc-match.low { background: #B26A00; }
.metal-summary {
    font-family: 'Segoe UI', sans-serif; font-size: 13.5px; margin: 6px 0 4px 0;
    padding: 8px 12px; background: #F3EEFD; border-radius: 10px; color: #4A3A78;
}
"""

def render_cards_html(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return ""
    cards = []
    for _, r in df.iterrows():
        img = r.get('image') or ''
        name = (r.get('name') or 'Untitled')[:40]
        gender = r.get('gender') or 'unisex'
        price = r.get('price')
        price_str = f"Rs {price:,.0f}" if pd.notna(price) else "Price on request"
        url = r.get('url') or '#'
        match_html = ""
        if 'match_pct' in r and pd.notna(r['match_pct']):
            pct = r['match_pct']
            low_cls = "" if pct >= 90 else " low"
            match_html = f"<div class='pc-match{low_cls}'>{pct:.0f}% match</div>"
        cards.append(
            f"<a class='product-card' href='{url}' target='_blank'>"
            f"<img src='{img}' onerror=\"this.style.display='none'\"/>"
            f"{match_html}"
            f"<div class='pc-name'>{name}</div>"
            f"<div class='pc-sub'>for {gender}</div>"
            f"<div class='pc-price'>{price_str}</div>"
            f"</a>"
        )
    return "<div class='product-grid'>" + "".join(cards) + "</div>"


async def do_start(name, email, url):
    display_name = (name or '').strip() or 'there'
    clean_url = (url or '').strip()

    if not clean_url:
        yield (
            gr.update(), gr.update(), [], [],
            gr.update(value="\u26a0\ufe0f Please enter the jewellery store's website URL before starting.", visible=True),
            gr.update(interactive=True),
        )
        return

    yield (
        gr.update(), gr.update(), [], [],
        gr.update(value=f"\U0001f50d Crawling **{clean_url}** and building the catalog - this can take a few minutes, please wait...", visible=True),
        gr.update(interactive=False),
    )

    try:
        summary = await load_catalog(clean_url)
    except Exception as e:
        yield (
            gr.update(), gr.update(), [], [],
            gr.update(value=f"\u274c Couldn't load that site ({e}). Double-check the URL and try again.", visible=True),
            gr.update(interactive=True),
        )
        return

    greeting = (
        f"Hi {display_name}! \U0001f44b I'm your shopping assistant for {WEBSITE_URL}. {summary} "
        f"Ask me about products, prices, or store policies - or tap a category below to get quick recommendations."
    )
    history = [{"role": "assistant", "content": greeting}]
    yield (
        gr.update(visible=False), gr.update(visible=True), history, history,
        gr.update(value="", visible=False),
        gr.update(interactive=True),
    )


def user_send(message, history):
    history = list(history or [])
    if not message or not message.strip():
        return "", history, history
    history.append({"role": "user", "content": message})
    reply, matched = chat_with_bot(message, history)
    cards_html = render_cards_html(matched)
    bot_content = reply + (("\n\n" + cards_html) if cards_html else "")
    history.append({"role": "assistant", "content": bot_content})
    return "", history, history


def on_image_search(pil_image):
    if pil_image is None:
        return "", None, ""
    results, material_probs, cropped = search_by_image(pil_image)

    summary = ""
    if material_probs:
        top_label, top_conf = material_probs[0]
        summary = (
            f"<div class='metal-summary'><b>Detected type:</b> {top_label.title()} "
            f"({top_conf:.0f}% confidence)</div>"
        )
        second_label, second_conf = material_probs[1]
        if top_conf < 40 and (top_conf - second_conf) < 10:
            summary = (
                f"<div class='metal-summary'><b>Detected type:</b> {top_label.title()} "
                f"({top_conf:.0f}%) - could also be {second_label.title()} ({second_conf:.0f}%). "
                f"Try a closer, more evenly-lit photo for a clearer read.</div>"
            )

    cards_html = render_cards_html(results)
    if not cards_html:
        cards_html = (
            "<i>No confident match found in the catalog. Try a closer, well-lit photo of "
            "just the ornament against a plain background.</i>"
        )
    return summary, cropped, cards_html


def on_recommend(budget, gender, metal, stone, occasion, gold_finish):
    results = recommend_products(budget, gender, metal, stone, occasion, gold_finish)
    html = render_cards_html(results)
    return html if html else "<i>No matching products found.</i>"


with gr.Blocks(css=CUSTOM_CSS, title="Shopping Assistant") as demo:
    gr.HTML("<div class='sa-header'> Shopping Assistant</div>")

    with gr.Column(visible=True) as intro_col:
        gr.Markdown("### Welcome! Tell us which store to shop, and a bit about you:")
        url_box = gr.Textbox(
            label="Jewellery Store Website URL",
            placeholder="e.g. https://www.giva.co",
        )
        name_box = gr.Textbox(label="Name", placeholder="Enter your name")
        email_box = gr.Textbox(label="Email", placeholder="Enter your email")
        start_btn = gr.Button("Start", variant="primary")
        load_status = gr.Markdown(visible=False)

    with gr.Column(visible=False) as main_col:
        state_history = gr.State([])

        with gr.Tabs():
            with gr.Tab(" Chat"):
                chatbot = gr.Chatbot(
                    height=420, elem_id="sa-chatbot",
                    show_label=False, sanitize_html=False,
                )
                with gr.Row(elem_id="chip-row"):
                    chip_buttons = [
                        gr.Button(cat, elem_classes="chip") for cat in QUICK_CATEGORIES
                    ]
                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Type a message...", show_label=False, scale=8
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

            with gr.Tab("Search by Image"):
                gr.Markdown(
                    "Tip: for the best match, frame just the ornament (fill the frame, "
                    "plain background, good light). We'll auto-remove background/hand for you, "
                    "but a clean photo still helps."
                )
                image_in = gr.Image(type="pil", label="Upload a photo, use camera, or paste from clipboard")
                with gr.Row():
                    crop_preview = gr.Image(type="pil", label="What we actually matched on", interactive=False)
                    metal_summary_out = gr.HTML()
                image_results = gr.HTML()
                image_in.change(
                    on_image_search, inputs=image_in,
                    outputs=[metal_summary_out, crop_preview, image_results],
                )

            with gr.Tab(" Recommendation"):
                budget_in = gr.Number(label="Max budget (Rs)", value=50000)
                gender_in = gr.Dropdown(["Any", "Women", "Men", "Unisex"], value="Any", label="Gender")
                metal_in = gr.Dropdown(
                    ["Any"] + [c.title() for c in DISPLAY_METAL_CATEGORIES], value="Any", label="Metal"
                )
                gold_finish_in = gr.Dropdown(
                    ["Any", "Yellow Gold", "White Gold", "Rose Gold"], value="Any",
                    label="Gold Finish (only applies if Metal = Gold)",
                )
                stone_in = gr.Dropdown(["Any"] + STONE_KEYWORDS, value="Any", label="Stone")
                occasion_in = gr.Dropdown(["Any"] + OCCASION_KEYWORDS, value="Any", label="Occasion")
                reco_btn = gr.Button("Get Recommendations", variant="primary")
                reco_out = gr.HTML()
                reco_btn.click(
                    on_recommend,
                    inputs=[budget_in, gender_in, metal_in, stone_in, occasion_in, gold_finish_in],
                    outputs=reco_out,
                )

    start_btn.click(
        do_start, inputs=[name_box, email_box, url_box],
        outputs=[intro_col, main_col, state_history, chatbot, load_status, start_btn],
    )

    send_btn.click(user_send, inputs=[msg_box, state_history], outputs=[msg_box, state_history, chatbot])
    msg_box.submit(user_send, inputs=[msg_box, state_history], outputs=[msg_box, state_history, chatbot])

    for _btn in chip_buttons:
        _btn.click(
            lambda history, cat=_btn.value: user_send(cat, history),
            inputs=[state_history], outputs=[msg_box, state_history, chatbot],
        )

# ============================================================================
# CHANGED FOR DEPLOYMENT:
# Colab used demo.launch(share=True, debug=False) - `share=True` spins up a
# temporary public gradio.live tunnel because Colab itself has no public URL.
# Render already gives your service its own public URL, and Render tells your
# app which port to bind via the $PORT environment variable - so on Render we
# bind to 0.0.0.0 and that port instead. share=True is not needed and Render
# blocks outbound tunnel setups from `share=True` anyway.
# ============================================================================
if __name__ == "__main__":
    demo.queue()  # keeps long-running crawl/chat calls from blocking each other
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=False,
        debug=False,
    )