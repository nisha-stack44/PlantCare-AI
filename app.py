import html
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = "best_model.keras"
CLASS_PATH = "class_names.json"
INFO_PATH = "disease_info.json"
IMG_SIZE = 224
LOW_CONF = 0.60  # below this, show a "not sure" warning
MODELS_COMPARED = 4
HELPLINE = "16123"  # Agriculture (Krishi) Call Centre, Department of Agricultural Extension

st.set_page_config(page_title="PlantCare AI", page_icon="🌿", layout="wide")

CSS = """
<style>
.stApp {background: #F4FAF5;}
.block-container {padding-top: 3rem; max-width: 100%; padding-left: 3rem; padding-right: 3rem;}

/* Sidebar */
[data-testid="stSidebar"] {background: #E3F1E4;}
[data-testid="stSidebar"] * {color: #1B2B1F;}
[data-testid="stSidebar"] details {background: #F4FAF5; border: 1px solid #C8E0CA; border-radius: 12px;}
[data-testid="stSidebar"] details summary {font-weight: 700;}
.about-text {font-size: 0.92rem; line-height: 1.6;}
.about-text p {margin: 0 0 10px 0;}
.callbox {background: #fff; border: 1px solid #A5D6A7; border-radius: 14px; padding: 12px 14px; margin: 10px 0;}
.callbox .ct {font-weight: 700; margin-bottom: 4px;}
.callbox .cn {font-size: 1.6rem; font-weight: 700; color: #1B5E20; line-height: 1.2;}
.callbox .cb {font-size: 0.85rem; line-height: 1.5;}

/* Hero */
.hero {background: #2E7D32; color: #fff; border-radius: 22px; padding: 26px 30px;
       margin-bottom: 18px; box-shadow: 0 6px 18px rgba(46,125,50,0.25);}
.hero h1 {color: #fff; margin: 0; font-size: 2.2rem; padding: 0;}
.hero p {margin: 6px 0 0 0; font-size: 1.05rem; opacity: 0.95; color: #fff;}

/* Stat tiles */
.stat {background: #fff; border: 1px solid #DCEBDD; border-radius: 18px; padding: 16px 10px;
       text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,0.05); margin-bottom: 16px;}
.stat .n {font-size: 2.2rem; font-weight: 600; color: #1B5E20; line-height: 1.1;}
.stat .l {font-size: 1rem; color: #1B2B1F;}

/* Uploader */
[data-testid="stFileUploader"] section {background: #fff; border: 2px dashed #81C784;
       border-radius: 18px; padding: 18px 22px;}
[data-testid="stFileUploader"] label p {color: #1B2B1F;}

/* Section titles */
.sec {font-size: 1.15rem; color: #1B2B1F; margin: 22px 0 10px 0;}

/* How it works */
.step {background: #fff; border: 1px solid #DCEBDD; border-radius: 18px; padding: 16px 20px;
       min-height: 130px; box-shadow: 0 2px 8px rgba(0,0,0,0.05); color: #1B2B1F;
       transition: transform .15s ease, box-shadow .15s ease;}
.step:hover {transform: translateY(-2px); box-shadow: 0 6px 16px rgba(0,0,0,0.12);}
.step .ic {font-size: 1.6rem; margin-bottom: 6px;}
.step .st {font-size: 1.05rem; font-weight: 600;}
.step .sb {font-size: 0.95rem;}

/* Crop chips */
.chip {display: inline-block; background: #C8E6C9; color: #1B5E20; border-radius: 999px;
       padding: 6px 20px; margin: 0 8px 10px 0; font-size: 1rem;}

/* Tips */
.tips {background: #FFFDE7; border: 1px solid #FFF59D; color: #6B5600; border-radius: 16px;
       padding: 14px 20px; margin-top: 14px;}
.tips .tt {font-size: 1.1rem; font-weight: 600; margin-bottom: 4px;}

/* Result cards */
.card {border-radius: 14px; padding: 14px 18px; margin-bottom: 12px;
       box-shadow: 0 2px 8px rgba(0,0,0,0.08); transition: transform .15s ease, box-shadow .15s ease;}
.card:hover {transform: translateY(-2px); box-shadow: 0 6px 16px rgba(0,0,0,0.12);}
.card .label {font-size: 0.8rem; text-transform: uppercase; letter-spacing: .05em; opacity: .75;}
.card .value {font-size: 1.5rem; font-weight: 700; margin-top: 2px;}
.c-neutral {background: #F1F8F2; color: #1B2B1F; border: 1px solid #DCEBDD;}
.c-good {background: #E8F5E9; color: #1B5E20; border: 1px solid #A5D6A7;}
.c-bad {background: #FFF3E0; color: #BF360C; border: 1px solid #FFCC80;}
.c-warn {background: #FFFDE7; color: #8D6E00; border: 1px solid #FFF59D;}
.info {border-radius: 14px; padding: 14px 18px; margin-bottom: 12px; background: #fff;
       border: 1px solid #E0E0E0; box-shadow: 0 2px 8px rgba(0,0,0,0.06); min-height: 120px;
       transition: transform .15s ease, box-shadow .15s ease; color: #1B2B1F;}
.info:hover {transform: translateY(-2px); box-shadow: 0 6px 16px rgba(0,0,0,0.12);}
.info .t {font-weight: 700; font-size: 1.02rem; margin-bottom: 6px;}
.info .b {font-size: 0.93rem; line-height: 1.5;}
.bar-row {display: flex; align-items: center; gap: 12px; margin: 8px 0;}
.bar-name {width: 230px; font-size: 0.92rem; color: #1B2B1F;}
.bar-track {flex: 1; background: #E3EEE4; border-radius: 8px; height: 14px;}
.bar-fill {background: #43A047; height: 14px; border-radius: 8px;}
.bar-pct {width: 56px; text-align: right; font-size: 0.9rem; color: #1B2B1F;}
.footer {text-align: center; color: #6b7a6e; font-size: 0.85rem; margin-top: 30px;
         padding-top: 14px; border-top: 1px solid #DCEBDD;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Text in both languages
# ---------------------------------------------------------------------------
TXT = {
    "en": {
        "lang_label": "Language",
        "about_title": "ℹ️ About",
        "about_html": """
<div class="about-text">
<p><b>PlantCare AI</b> started with a simple question: what if anyone with a phone
could find out what is wrong with a sick plant, without waiting days for an expert?</p>

<p>Many farmers and home gardeners notice spots, curling or discolouration on a leaf
but are not sure what it means, and by the time they find out, the problem has often
spread. We built this tool to close that gap. You upload a photo of a single leaf,
and in a few seconds the app tells you which plant it thinks it is, whether the leaf
looks healthy or diseased, and how confident it is in that answer.</p>

<p>It does not stop at a label. For every disease it knows, you also get plain-language
notes on the likely causes, a suggested way to treat it, and a few habits that help
stop it from coming back.</p>

<p>Under the hood, a ResNet50 deep learning model, trained on the PlantVillage dataset,
looks at the leaf and picks from 38 classes across 14 crops. We compared four models
before choosing the one that performed best.</p>

<p>A small honest note: the model is good, but it is not a doctor. If it says it is not
sure, trust that and try a clearer photo. For serious or fast-spreading problems,
please talk to a local agriculture expert too.</p>

<p>Made with care as a CSE-466 Python-Based Project at East Delta University.</p>
</div>
""",
        "howto_title": "### 📋 How to use",
        "howto": "1. Upload a leaf\n2. Wait a moment\n3. Read the advice",
        "corner_title": "### 🌾 Farmer's corner",
        "signs_title": "🔍 Signs to watch for",
        "signs": [
            "Spots that are brown, black or yellow on the leaves",
            "Leaves that curl, wilt or dry out at the edges",
            "A white or grey powdery coating on the surface",
            "Yellowing between the veins",
            "Sticky leaves, or tiny insects hiding underneath",
        ],
        "signs_note": "Take a quick look at your plants every few days. The earlier you "
                      "spot a problem, the easier it is to stop it from spreading.",
        "care_title": "🌱 Quick care habits",
        "care": [
            "Water at the base of the plant, not over the leaves",
            "Leave some space between plants so air can move through",
            "Pick off sick leaves as soon as you see them",
            "Wipe your tools clean after working on an infected plant",
            "Keep diseased leaves out of your compost",
            "Change the crop in each plot from season to season when you can",
        ],
        "photo_title": "📸 Taking a good photo",
        "photo": [
            "Choose one leaf that shows the problem clearly",
            "Daylight works best, so skip the flash",
            "Get close and hold the camera steady",
            "A plain background helps the model focus",
            "If the result looks unsure, simply take another photo",
        ],
        "expert_title": "🧑\u200d🌾 When to ask an expert",
        "expert": [
            "The problem is spreading quickly through the field",
            "Many plants are affected, not just one or two",
            "The app stays unsure even with a clear photo",
            "Your crop is not on the supported list",
        ],
        "expert_note": "Show the expert your photo and the result from this app. "
                       "It saves them time and helps them help you.",
        "season_title": "🗓️ Season tips",
        "season": [
            "**Rainy and humid weather:** fungus and bacteria spread fastest now, causing leaf spots, "
            "blight and mildew. Check plants more often and avoid splashing water on the leaves.",
            "**Cool, damp mornings with heavy dew:** blights love these conditions. "
            "Water early in the day so leaves can dry out.",
            "**Hot, dry spells:** watch for powdery mildew and tiny mites, especially on the "
            "underside of leaves. Water deeply at the base.",
            "**After harvest:** clear away old plant waste so diseases do not carry over to the next crop.",
        ],
        "season_note": "Timing differs by crop and area, so your local agriculture office knows best.",
        "call_title": "📞 Need to talk to a person?",
        "call_body": "Call the Agriculture Call Centre to speak with an agricultural expert, "
                     "or visit your upazila agriculture office. Call charges may apply.",
        "hero_sub": "Upload a leaf photo and find out what is wrong in seconds.",
        "stat_classes": "Disease classes",
        "stat_crops": "Crops",
        "stat_models": "Models compared",
        "uploader": "Upload a plant leaf image",
        "spinner": "Analysing the leaf...",
        "uploaded_caption": "Uploaded image",
        "plant": "Plant",
        "condition": "Condition",
        "detected": "Disease detected",
        "confidence": "Confidence",
        "low_conf": "The model is not very sure about this result. "
                    "Try a clearer, closer photo of a single leaf.",
        "desc": "Description and symptoms",
        "solution": "Suggested solution",
        "causes": "Possible causes",
        "prevention": "Prevention",
        "top3": "#### Top 3 predictions",
        "caption": "This is general guidance only. For serious cases, please consult a "
                   "local agriculture expert or call {n}.",
        "en_only": "",
        "how_title": "How it works",
        "s1_t": "1. Upload", "s1_b": "Add a clear leaf photo.",
        "s2_t": "2. Analyse", "s2_b": "The model checks the leaf.",
        "s3_t": "3. Get advice", "s3_b": "Causes, solution, prevention.",
        "crops_title": "Supported crops",
        "tips_title": "💡 Tips for best results",
        "tips_body": "One leaf per photo · Good natural light · Close and in focus",
        "footer": "PlantCare AI · CSE-466 Python-Based Project · East Delta University",
    },
    "bn": {
        "lang_label": "ভাষা",
        "about_title": "ℹ️ সম্পর্কে",
        "about_html": """
<div class="about-text">
<p><b>PlantCare AI</b> শুরু হয়েছিল একটা সহজ প্রশ্ন থেকে: যার হাতে একটা ফোন আছে, সে যদি
বিশেষজ্ঞের জন্য কয়েক দিন অপেক্ষা না করেই অসুস্থ গাছের সমস্যাটা বুঝে নিতে পারত?</p>

<p>অনেক কৃষক আর শখের মালী পাতায় দাগ, কুঁকড়ে যাওয়া বা রং বদলানো দেখেন, কিন্তু ঠিক বুঝতে পারেন
না এর মানে কী। বুঝতে বুঝতে অনেক সময় রোগ ছড়িয়ে পড়ে। সেই ফাঁকটা কমাতেই এই টুলটা বানানো।
আপনি একটি পাতার ছবি দিন, আর কয়েক সেকেন্ডের মধ্যে অ্যাপ বলে দেবে এটি কোন গাছ বলে মনে হচ্ছে,
পাতাটি সুস্থ না রোগাক্রান্ত, আর উত্তরটা নিয়ে সে কতটা নিশ্চিত।</p>

<p>শুধু নাম বলেই থেমে যায় না। প্রতিটি রোগের জন্য আপনি সহজ ভাষায় পাবেন সম্ভাব্য কারণ,
চিকিৎসার একটি প্রস্তাবিত উপায় আর রোগটা যেন ফিরে না আসে সেজন্য কিছু অভ্যাস।</p>

<p>ভেতরে কাজ করছে PlantVillage ডেটাসেটে প্রশিক্ষিত একটি ResNet50 ডিপ লার্নিং মডেল। সে ১৪টি ফসলের
৩৮টি ক্লাস থেকে উত্তর বেছে নেয়। সেরা ফল পাওয়ার জন্য আমরা চারটি মডেল তুলনা করেছি।</p>

<p>একটা কথা সৎভাবে বলা ভালো: মডেলটি বেশ ভালো, কিন্তু সে ডাক্তার নয়। সে নিজে অনিশ্চিত বললে
সেটা মেনে নিন আর আরও পরিষ্কার ছবি তুলুন। গুরুতর বা দ্রুত ছড়ানো সমস্যায় স্থানীয় কৃষি
কর্মকর্তার সঙ্গেও কথা বলুন।</p>

<p>ইস্ট ডেল্টা ইউনিভার্সিটির CSE-466 পাইথন-ভিত্তিক প্রজেক্ট হিসেবে যত্ন নিয়ে তৈরি।</p>
</div>
""",
        "howto_title": "### 📋 কীভাবে ব্যবহার করবেন",
        "howto": "১. পাতার ছবি দিন\n২. একটু অপেক্ষা করুন\n৩. পরামর্শ পড়ুন",
        "corner_title": "### 🌾 কৃষকের কোণ",
        "signs_title": "🔍 যেসব লক্ষণ খেয়াল করবেন",
        "signs": [
            "পাতায় বাদামি, কালো বা হলুদ দাগ",
            "পাতা কুঁকড়ে যাওয়া, নেতিয়ে পড়া বা কিনারা শুকিয়ে যাওয়া",
            "পাতার উপরে সাদা বা ধূসর গুঁড়োর মতো আবরণ",
            "শিরার মাঝখানের অংশ হলুদ হয়ে যাওয়া",
            "পাতা আঠালো লাগা, অথবা নিচে ছোট পোকা লুকিয়ে থাকা",
        ],
        "signs_note": "কয়েক দিন পরপর গাছগুলো একটু দেখে নিন। সমস্যা যত আগে ধরা পড়ে, "
                      "ছড়ানো থামানো তত সহজ হয়।",
        "care_title": "🌱 সহজ যত্নের অভ্যাস",
        "care": [
            "পাতায় নয়, গাছের গোড়ায় পানি দিন",
            "গাছের মাঝে একটু ফাঁক রাখুন, যাতে বাতাস চলাচল করতে পারে",
            "অসুস্থ পাতা চোখে পড়লেই তুলে ফেলুন",
            "রোগাক্রান্ত গাছে কাজ করার পর যন্ত্রপাতি পরিষ্কার করে নিন",
            "রোগাক্রান্ত পাতা কম্পোস্টে দেবেন না",
            "সম্ভব হলে প্রতি মৌসুমে একই জমিতে ফসল বদলে চাষ করুন",
        ],
        "photo_title": "📸 ভালো ছবি তোলার উপায়",
        "photo": [
            "যে পাতায় সমস্যাটা পরিষ্কার বোঝা যায় সেটি বেছে নিন",
            "দিনের আলোতে তুলুন, ফ্ল্যাশ ব্যবহার করবেন না",
            "কাছ থেকে তুলুন আর ক্যামেরা স্থির রাখুন",
            "সাদামাটা ব্যাকগ্রাউন্ড হলে মডেলের জন্য সুবিধা হয়",
            "ফলাফল অনিশ্চিত মনে হলে আরেকটা ছবি তুলুন",
        ],
        "expert_title": "🧑\u200d🌾 কখন বিশেষজ্ঞের সাহায্য নেবেন",
        "expert": [
            "ক্ষেতে সমস্যাটা দ্রুত ছড়িয়ে পড়ছে",
            "একটা-দুটো নয়, অনেক গাছ আক্রান্ত",
            "পরিষ্কার ছবি দেওয়ার পরও অ্যাপ নিশ্চিত হতে পারছে না",
            "আপনার ফসলটি সাপোর্ট তালিকায় নেই",
        ],
        "expert_note": "বিশেষজ্ঞকে আপনার ছবি আর এই অ্যাপের ফলাফল দেখান। এতে তাঁর সময় বাঁচে, "
                       "আপনাকেও ভালোভাবে সাহায্য করতে পারেন।",
        "season_title": "🗓️ মৌসুম অনুযায়ী পরামর্শ",
        "season": [
            "**বর্ষা ও আর্দ্র আবহাওয়া:** এ সময় ছত্রাক ও ব্যাকটেরিয়া সবচেয়ে দ্রুত ছড়ায়, ফলে পাতায় দাগ, "
            "ধসা ও মিলডিউ দেখা দেয়। গাছ আরও ঘনঘন দেখুন আর পাতায় পানি ছিটানো এড়িয়ে চলুন।",
            "**ঠান্ডা ও শিশিরে ভেজা সকাল:** এমন পরিবেশে ধসা রোগ সহজে বসে। দিনের শুরুতে পানি দিন, "
            "যাতে পাতা শুকিয়ে যেতে পারে।",
            "**গরম ও শুকনো সময়:** পাউডারি মিলডিউ আর ক্ষুদ্র মাইটের দিকে নজর রাখুন, বিশেষ করে "
            "পাতার নিচের দিকে। গোড়ায় ভালোভাবে পানি দিন।",
            "**ফসল তোলার পর:** পুরোনো গাছের অবশিষ্টাংশ সরিয়ে ফেলুন, যাতে রোগ পরের ফসলে না যায়।",
        ],
        "season_note": "ফসল ও এলাকাভেদে সময় আলাদা হয়, তাই স্থানীয় কৃষি অফিস সবচেয়ে ভালো বলতে পারবে।",
        "call_title": "📞 কারও সঙ্গে কথা বলতে চান?",
        "call_body": "কৃষি বিশেষজ্ঞের সঙ্গে কথা বলতে কৃষি কল সেন্টারে ফোন করুন, অথবা আপনার "
                     "উপজেলা কৃষি অফিসে যান। কলের খরচ প্রযোজ্য হতে পারে।",
        "hero_sub": "পাতার একটি ছবি দিন, কয়েক সেকেন্ডেই জানুন কী সমস্যা হয়েছে।",
        "stat_classes": "রোগের ক্লাস",
        "stat_crops": "ফসল",
        "stat_models": "মডেল তুলনা করা হয়েছে",
        "uploader": "পাতার ছবি আপলোড করুন",
        "spinner": "পাতাটি বিশ্লেষণ করা হচ্ছে...",
        "uploaded_caption": "আপলোড করা ছবি",
        "plant": "গাছ",
        "condition": "অবস্থা",
        "detected": "শনাক্ত হওয়া রোগ",
        "confidence": "নিশ্চয়তা",
        "low_conf": "মডেল এই ফলাফল নিয়ে খুব নিশ্চিত নয়। একটি পাতার আরও পরিষ্কার ও কাছ থেকে তোলা ছবি দিয়ে আবার চেষ্টা করুন।",
        "desc": "বিবরণ ও লক্ষণ",
        "solution": "প্রস্তাবিত সমাধান",
        "causes": "সম্ভাব্য কারণ",
        "prevention": "প্রতিরোধ",
        "top3": "#### সেরা ৩টি পূর্বাভাস",
        "caption": "এটি শুধু সাধারণ পরামর্শ। গুরুতর ক্ষেত্রে স্থানীয় কৃষি কর্মকর্তার সঙ্গে কথা বলুন "
                   "অথবা {n} নম্বরে ফোন করুন।",
        "en_only": "এই রোগের বিস্তারিত পরামর্শ আপাতত ইংরেজিতে দেওয়া আছে।",
        "how_title": "কীভাবে কাজ করে",
        "s1_t": "১. আপলোড", "s1_b": "পাতার একটি পরিষ্কার ছবি দিন।",
        "s2_t": "২. বিশ্লেষণ", "s2_b": "মডেল পাতাটি পরীক্ষা করে।",
        "s3_t": "৩. পরামর্শ", "s3_b": "কারণ, সমাধান ও প্রতিরোধ।",
        "crops_title": "সাপোর্ট করা ফসল",
        "tips_title": "💡 ভালো ফলাফলের টিপস",
        "tips_body": "প্রতি ছবিতে একটি পাতা · ভালো প্রাকৃতিক আলো · কাছ থেকে ও পরিষ্কার ফোকাসে",
        "footer": "PlantCare AI · CSE-466 পাইথন-ভিত্তিক প্রজেক্ট · ইস্ট ডেল্টা ইউনিভার্সিটি",
    },
}


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32)
    arr = tf.keras.applications.resnet50.preprocess_input(arr)
    return np.expand_dims(arr, 0)


def card(label, value, kind="neutral"):
    return (f'<div class="card c-{kind}"><div class="label">{html.escape(str(label))}</div>'
            f'<div class="value">{html.escape(str(value))}</div></div>')


def info_card(icon, title, body):
    return (f'<div class="info"><div class="t">{icon} {html.escape(title)}</div>'
            f'<div class="b">{html.escape(str(body))}</div></div>')


def stat(number, label):
    return (f'<div class="stat"><div class="n">{html.escape(str(number))}</div>'
            f'<div class="l">{html.escape(label)}</div></div>')


def step(icon, title, body):
    return (f'<div class="step"><div class="ic">{icon}</div>'
            f'<div class="st">{html.escape(title)}</div>'
            f'<div class="sb">{html.escape(body)}</div></div>')


def bullets(items):
    return "\n".join(f"- {x}" for x in items)


model = load_model()
class_names = load_json(CLASS_PATH)
info = load_json(INFO_PATH)
crops = sorted({v["plant"] for v in info.values()})
crop_bn = {v["plant"]: v.get("plant_bn", v["plant"]) for v in info.values()}

# ---------- Sidebar ----------
with st.sidebar:
    choice = st.radio("Language / ভাষা", ["English", "বাংলা"], horizontal=True)
    lang = "bn" if choice == "বাংলা" else "en"
    T = TXT[lang]

    with st.expander(T["about_title"], expanded=False):
        st.markdown(T["about_html"], unsafe_allow_html=True)

    st.markdown(T["howto_title"])
    st.markdown(T["howto"])

    st.markdown(T["corner_title"])

    with st.expander(T["signs_title"]):
        st.markdown(bullets(T["signs"]) + "\n\n" + T["signs_note"])

    with st.expander(T["care_title"]):
        st.markdown(bullets(T["care"]))

    with st.expander(T["photo_title"]):
        st.markdown(bullets(T["photo"]))

    with st.expander(T["expert_title"]):
        st.markdown(bullets(T["expert"]) + "\n\n" + T["expert_note"])

    with st.expander(T["season_title"]):
        st.markdown(bullets(T["season"]) + "\n\n" + T["season_note"])

    st.markdown(
        f'<div class="callbox"><div class="ct">{T["call_title"]}</div>'
        f'<div class="cn">{HELPLINE}</div>'
        f'<div class="cb">{T["call_body"]}</div></div>',
        unsafe_allow_html=True,
    )


def field(d, key):
    """Return the Bangla text if available (and Bangla is on), else English."""
    if lang == "bn" and d.get(f"{key}_bn"):
        return d[f"{key}_bn"]
    return d[key]


# ---------- Hero ----------
st.markdown(
    f'<div class="hero"><h1>🌿 PlantCare AI</h1><p>{html.escape(T["hero_sub"])}</p></div>',
    unsafe_allow_html=True,
)

# ---------- Stat tiles ----------
s1, s2, s3 = st.columns(3, gap="medium")
s1.markdown(stat(len(class_names), T["stat_classes"]), unsafe_allow_html=True)
s2.markdown(stat(len(crops), T["stat_crops"]), unsafe_allow_html=True)
s3.markdown(stat(MODELS_COMPARED, T["stat_models"]), unsafe_allow_html=True)

file = st.file_uploader(T["uploader"], type=["jpg", "jpeg", "png"],
                        label_visibility="collapsed")

if file is not None:
    image = Image.open(file)

    with st.spinner(T["spinner"]):
        probs = model.predict(preprocess(image), verbose=0)[0]

    top = np.argsort(probs)[::-1][:3]
    best = class_names[top[0]]
    conf = float(probs[top[0]])
    d = info[best]
    healthy = d["disease"] == "Healthy"

    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.image(image, caption=T["uploaded_caption"], use_container_width=True)

    with right:
        st.markdown(card(T["plant"], field(d, "plant")), unsafe_allow_html=True)
        st.markdown(
            card(T["condition"] if healthy else T["detected"], field(d, "disease"),
                 "good" if healthy else "bad"),
            unsafe_allow_html=True,
        )
        st.markdown(
            card(T["confidence"], f"{conf * 100:.1f}%", "good" if conf >= LOW_CONF else "warn"),
            unsafe_allow_html=True,
        )
        st.progress(conf)
        if conf < LOW_CONF:
            st.warning(T["low_conf"])

    st.markdown("---")

    if lang == "bn" and not d.get("description_bn"):
        st.caption(T["en_only"])

    if healthy:
        st.success(field(d, "description"))
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(info_card("📄", T["desc"], field(d, "description")),
                        unsafe_allow_html=True)
            st.markdown(info_card("🛠️", T["solution"], field(d, "solution")),
                        unsafe_allow_html=True)
        with c2:
            st.markdown(info_card("🦠", T["causes"], field(d, "causes")),
                        unsafe_allow_html=True)
            st.markdown(info_card("🛡️", T["prevention"], field(d, "prevention")),
                        unsafe_allow_html=True)

    st.markdown(T["top3"])
    rows = ""
    for i in top:
        o = info[class_names[i]]
        name = html.escape(f"{field(o, 'plant')}: {field(o, 'disease')}")
        pct = float(probs[i]) * 100
        rows += (f'<div class="bar-row"><div class="bar-name">{name}</div>'
                 f'<div class="bar-track"><div class="bar-fill" style="width:{max(pct, 0.5):.1f}%"></div></div>'
                 f'<div class="bar-pct">{pct:.1f}%</div></div>')
    st.markdown(rows, unsafe_allow_html=True)

    st.caption(T["caption"].format(n=HELPLINE))
else:
    # ---------- Home page content ----------
    st.markdown(f'<div class="sec">{html.escape(T["how_title"])}</div>', unsafe_allow_html=True)
    h1, h2, h3 = st.columns(3, gap="medium")
    h1.markdown(step("🖼️", T["s1_t"], T["s1_b"]), unsafe_allow_html=True)
    h2.markdown(step("🧠", T["s2_t"], T["s2_b"]), unsafe_allow_html=True)
    h3.markdown(step("🩺", T["s3_t"], T["s3_b"]), unsafe_allow_html=True)

    st.markdown(f'<div class="sec">{html.escape(T["crops_title"])}</div>', unsafe_allow_html=True)
    chips = "".join(
        f'<span class="chip">{html.escape(crop_bn[c] if lang == "bn" else c)}</span>'
        for c in crops
    )
    st.markdown(chips, unsafe_allow_html=True)

    st.markdown(
        f'<div class="tips"><div class="tt">{T["tips_title"]}</div>'
        f'{html.escape(T["tips_body"])}</div>',
        unsafe_allow_html=True,
    )

st.markdown(f'<div class="footer">{html.escape(T["footer"])}</div>', unsafe_allow_html=True)
