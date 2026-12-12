import html, re

import altair as alt
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

BASE = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"
LABELS = ["World", "Sports", "Business", "Sci/Tech"]
ICONS = ["🌍", "⚽", "💼", "🔬"]
MAROON, ORANGE, PINK, DARK = "#861041", "#F39813", "#F6D0DA", "#2B1B22"

EXAMPLE = (
    "Oil prices rose sharply today as investors worried about supply, "
    "while stock markets closed lower across Asia and Europe."
)

RESULTS = [
    ("TF-IDF + SVM", 0.904, "Task 3"), ("TF-IDF + LogReg", 0.901, "Task 3"),
    ("TF-IDF + NB", 0.897, "Task 3"), ("Count + NB", 0.896, "Task 3"),
    ("Count + SVM", 0.890, "Task 3"), ("Count + LogReg", 0.889, "Task 3"),
    ("BiLSTM", 0.876, "Task 4"), ("LSTM", 0.871, "Task 4"),
    ("GRU", 0.869, "Task 4"), ("RNN", 0.843, "Task 4"),
]

STEPS = [
    ("1. Data", "AG News articles in four topics, perfectly balanced classes."),
    ("2. Cleaning", "Lowercase, remove links and symbols, remove stopwords, lemmatize."),
    ("3. Task 3", "Count Vectorizer and TF-IDF with N-grams (1,2), tuned with GridSearchCV."),
    ("4. Task 4", "RNN, LSTM, GRU and BiLSTM on tokenized, padded text."),
    ("5. Result", "TF-IDF + Linear SVM was the best, so it powers this app."),
]

st.set_page_config(page_title="AG News Classifier", page_icon="📰", layout="wide", initial_sidebar_state="collapsed")

# Keep the original palette; use a compact, centered application layout.
CSS = """
<style>
:root { --wine:#861041; --orange:#F39813; --pink:#F6D0DA; --ink:#2B1B22; --muted:#775c66; --line:#eddce2; }
@keyframes arrive { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:translateY(0); } }
@keyframes pop { from { opacity:0; transform:scale(.94); } to { opacity:1; transform:scale(1); } }
@keyframes floatIcon { 0%,100% { transform:translateY(0); } 50% { transform:translateY(-5px); } }
@keyframes glow { 0%,100% { background-position:0% 50%; } 50% { background-position:100% 50%; } }
@keyframes reveal { from { opacity:0; } to { opacity:1; } }
.stApp { background:radial-gradient(ellipse at 50% 0%,#f6d0da75,transparent 46%),#fdf7f9; color:var(--ink); }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { visibility:hidden; }
[data-testid="stAppViewContainer"] .main .block-container, [data-testid="stMainBlockContainer"], .block-container {
 max-width:1080px; width:100%; margin:0 auto; padding:2.5rem 2rem 2.3rem; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2, [data-testid="stMarkdownContainer"] h3 { color:var(--ink); }
[data-testid="stCaptionContainer"] p { color:var(--muted) !important; font-size:.79rem; line-height:1.5; }
[data-testid="stVerticalBlockBorderWrapper"]:has(> div), [data-testid="stVerticalBlock"][style*="border"] { border-color:var(--line); }
/* Native Streamlit bordered containers: preserve layout and widget accessibility. */
[data-testid="stVerticalBlockBorderWrapper"] > div:has(> [data-testid="stVerticalBlock"]),
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .panel-title) { border-radius:18px; }
/* Centered presentation-style heading; scoped rules override Streamlit defaults. */
.demo-header { display:flex; flex-direction:column; align-items:center; justify-content:center;
  width:100%; text-align:center !important; padding:16px 12px 20px; animation:arrive .65s ease-out both; }
.demo-mark { width:76px; height:76px; margin:0 auto 19px; border-radius:25px; display:grid; place-items:center;
  background:linear-gradient(140deg,#861041,#a92759,#F39813); background-size:200% 200%;
  animation:glow 9s ease infinite, floatIcon 4s ease-in-out infinite; color:white; font-size:38px; box-shadow:0 10px 26px #86104126; }
.demo-header .eyebrow { display:block; width:100%; text-align:center !important; color:var(--wine);
  font-family:"Segoe UI",Arial,sans-serif; font-weight:750; font-size:clamp(.78rem,1.4vw,.92rem);
  letter-spacing:.19em; line-height:1.5; text-transform:uppercase; margin:0 auto 12px; }
[data-testid="stMarkdownContainer"] .demo-header h1, .demo-header h1 {
  display:block; width:100%; text-align:center !important; color:var(--wine) !important;
  font-family:"Aptos Display","Segoe UI",Arial,sans-serif !important; font-size:clamp(2.3rem,5.4vw,4.05rem) !important;
  font-weight:800 !important; letter-spacing:-.045em !important; line-height:1.1 !important;
  margin:0 auto 12px !important; padding:0 !important; text-wrap:balance; }
[data-testid="stMarkdownContainer"] .demo-header p, .demo-header p {
  width:100%; text-align:center !important; color:var(--muted) !important;
  font-family:"Segoe UI",Arial,sans-serif; font-size:clamp(1rem,2vw,1.19rem) !important;
  line-height:1.55; font-weight:500; margin:0 auto !important; padding:0 !important; text-wrap:balance; }
.demo-header .header-accent { width:56px; height:4px; border-radius:10px;
  background:linear-gradient(90deg,var(--wine),var(--orange)); margin:18px auto 0; }
/* Self-contained comparison chart: no Vega/Altair rendering required. */
@keyframes comparisonGrow { from { transform:scaleX(0); } to { transform:scaleX(1); } }
.comparison-chart { width:100%; margin:7px auto 2px; color:var(--ink); font-family:"Segoe UI",Arial,sans-serif; }
.comparison-legend { display:flex; flex-wrap:wrap; justify-content:center; gap:9px 20px; margin:3px 0 15px; }
.comparison-legend-item { display:flex; align-items:center; gap:7px; font-size:.78rem; color:var(--muted); }
.comparison-legend-item i { width:10px; height:10px; border-radius:3px; display:inline-block; flex-shrink:0; }
.comparison-row, .comparison-axis { display:grid; grid-template-columns:minmax(96px, 1fr) minmax(0, 3.8fr) 49px; gap:12px; align-items:center; }
.comparison-row { margin:0 0 10px; }
.comparison-model { font-size:.82rem; font-weight:650; line-height:1.25; overflow-wrap:anywhere; }
.comparison-track { height:20px; position:relative; overflow:hidden; border-radius:5px;
  background:repeating-linear-gradient(to right,transparent 0,transparent calc(25% - 1px),#e7cdd6 calc(25% - 1px),#e7cdd6 25%),#f5e8ed; }
.comparison-fill { height:100%; border-radius:5px; transform-origin:left; animation:comparisonGrow .7s cubic-bezier(.2,.7,.25,1) both; }
.comparison-value { font-weight:750; font-size:.82rem; text-align:right; font-variant-numeric:tabular-nums; color:var(--wine); }
.comparison-ticks { display:flex; justify-content:space-between; color:var(--muted); font-size:.69rem; font-variant-numeric:tabular-nums; }
.comparison-axis-label { text-align:center; color:var(--muted); font-size:.72rem; margin-top:8px; }
@media(max-width:650px) { .comparison-row,.comparison-axis { grid-template-columns:minmax(82px,1fr) minmax(0,2.2fr) 42px; gap:7px; }
 .comparison-model,.comparison-value { font-size:.72rem; } .comparison-track { height:16px; } .demo-header { padding-top:8px; } }
.topic-strip { display:flex; justify-content:center; gap:9px; flex-wrap:wrap; margin:5px auto 14px; }
.topic-chip { display:flex; gap:7px; align-items:center; padding:7px 15px; border-radius:100px; background:#fff9fb; border:1px solid var(--line); color:var(--ink); font-size:.79rem; font-weight:650; animation:arrive .45s ease both; transition:transform .2s,border-color .2s; }
.topic-chip:nth-child(2) { animation-delay:.06s; } .topic-chip:nth-child(3) { animation-delay:.12s; } .topic-chip:nth-child(4) { animation-delay:.18s; }
.topic-chip:hover { transform:translateY(-3px); border-color:var(--orange); }
/* Centered segmented navigation instead of a full-width website nav. */
.stTabs [data-baseweb="tab-list"] { width:fit-content; max-width:100%; margin:0 auto 15px; padding:5px; gap:4px; background:#f5e5eb; border:1px solid var(--line); border-radius:15px; }
.stTabs [data-baseweb="tab"] { border-radius:10px; height:42px; padding:0 23px; color:var(--muted); font-weight:700; transition:background .2s,color .2s; }
.stTabs [data-baseweb="tab"] p { color:inherit; font-size:.86rem; font-weight:700; }
.stTabs [aria-selected="true"] { color:white !important; background:var(--wine); box-shadow:0 3px 8px #86104122; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
.stTabs [data-baseweb="tab-panel"] { padding:0; animation:arrive .35s ease-out both; }
.section-head { text-align:center; margin:3px 0 7px; animation:arrive .45s ease both; }
.section-head h2 { color:var(--wine); font-size:1.36rem; padding:0; margin:4px 0; letter-spacing:-.035em; }
.section-head p { color:var(--muted); font-size:.84rem; margin:0; }
.panel-title { display:flex; align-items:center; gap:10px; margin:0 0 6px; }
.panel-icon { background:#f9e5ec; border-radius:11px; width:36px; height:36px; display:grid; place-items:center; flex:0 0 36px; font-size:17px; }
.panel-title strong { display:block; color:var(--wine); font-size:.98rem; line-height:1.35; }
.panel-title small { display:block; color:var(--muted); font-size:.75rem; line-height:1.5; }
/* Panels are actual Streamlit containers, not disconnected HTML wrappers. */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .panel-title), [data-testid="stVerticalBlockBorderWrapper"][style*="border"], [data-testid="stVerticalBlock"][style*="border"] { background:#fffafb; border:1px solid var(--line) !important; border-radius:18px !important; box-shadow:0 5px 20px #86104108; }
[data-testid="stTextArea"] textarea { background:#fff; color:var(--ink); font-size:.94rem; line-height:1.65; }
[data-testid="stTextArea"] [data-baseweb="textarea"] { border-radius:12px; border-color:#e6cbd5; background:#fff; }
[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within { border-color:var(--wine); box-shadow:0 0 0 3px #86104112; }
.stButton button { border-radius:10px; min-height:40px; border:1px solid #e6cbd5; background:#fff7fa; color:var(--wine); font-weight:700; transition:transform .18s, background .18s, box-shadow .18s; }
.stButton button p { color:inherit; font-weight:700; }
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] { background:var(--wine); border-color:var(--wine); color:white; box-shadow:0 4px 12px #86104122; }
.stButton button:hover { transform:translateY(-2px); background:#f6d0da; color:var(--wine); border-color:var(--wine); }
.stButton button[kind="primary"]:hover, .stButton button[data-testid="stBaseButton-primary"]:hover { background:#a51d53; color:white; }
.stButton button:focus-visible { outline:3px solid var(--orange); outline-offset:2px; }
.prediction { display:flex; gap:14px; align-items:center; padding:17px 20px; color:white; border-radius:15px; background:linear-gradient(115deg,#861041,#a8285e); position:relative; overflow:hidden; animation:pop .42s ease-out both; }
.prediction::after { content:""; width:145px; height:145px; border:20px solid #ffffff0d; border-radius:50%; position:absolute; right:-35px; top:-45px; pointer-events:none; }
.prediction .ico { width:58px; height:58px; flex:0 0 58px; border-radius:17px; background:#ffffff1c; display:grid; place-items:center; font-size:31px; animation:floatIcon 3.2s ease-in-out infinite; }
.prediction .result-label { color:#f6d0da; font-size:.69rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
.prediction .result-name { color:white; font-size:1.75rem; font-weight:800; line-height:1.15; }
.prediction .result-meta { color:#fce4eb; font-size:.74rem; margin-top:3px; }
.chart-note { color:var(--muted); font-size:.75rem; line-height:1.5; }
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] { animation:reveal .65s ease both; }
[data-testid="stExpander"] details { border:1px solid var(--line); background:#fff9fb; border-radius:12px; color:var(--ink); }
[data-testid="stExpander"] summary { color:var(--wine); }
.metric-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:5px 0 12px; }
.mini-metric { padding:16px 12px; text-align:center; border:1px solid var(--line); border-radius:16px; background:#fffafb; animation:arrive .45s ease both; box-shadow:0 4px 16px #86104108; }
.mini-metric:nth-child(2) { animation-delay:.07s; } .mini-metric:nth-child(3) { animation-delay:.14s; }
.mini-metric b { display:block; color:var(--wine); font-size:1.65rem; letter-spacing:-.05em; line-height:1.25; }
.mini-metric small { color:var(--muted); font-size:.75rem; }
.pipeline { display:grid; gap:10px; max-width:780px; margin:0 auto; }
.step { display:flex; align-items:center; gap:15px; background:#fff9fb; border:1px solid var(--line); padding:13px 17px; border-radius:14px; animation:arrive .5s ease both; transition:transform .2s,border-color .2s; }
.step:hover { transform:translateY(-2px); border-color:var(--orange); }
.step-number { width:38px; height:38px; flex:0 0 38px; border-radius:12px; background:#f6d0da; color:var(--wine); font-size:.83rem; font-weight:800; display:grid; place-items:center; }
.step:last-child .step-number { background:var(--orange); color:var(--ink); }
.step b { color:var(--wine); display:block; font-size:.92rem; } .step span { color:var(--muted); font-size:.81rem; line-height:1.4; }
.app-foot { text-align:center; color:var(--muted); font-size:.72rem; border-top:1px solid var(--line); padding:15px 0 0; margin-top:12px; }
@media(max-width:650px) { .block-container,[data-testid="stMainBlockContainer"] { padding:1.8rem .9rem 1.5rem !important; } .stTabs [data-baseweb="tab"] { padding:0 10px; } .stTabs [data-baseweb="tab"] p { font-size:.76rem; } .metric-grid { gap:6px; } .mini-metric { padding:12px 5px; } .mini-metric b { font-size:1.35rem; } .topic-chip { padding:6px 10px; } }
@media(prefers-reduced-motion:reduce) { *,*::before,*::after { animation:none !important; transition:none !important; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

def clean_text(text, stop, lemmatizer):
    text = html.unescape(text.replace("\\", " ")).lower()
    text = re.sub(r"<.*?>|http\S+|\b(?:quot|lt|gt|amp)\b|#\d+;", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(lemmatizer.lemmatize(w) for w in text.split() if w not in stop and len(w) > 1)


@st.cache_resource(show_spinner="Training the model (first run only)...")
def load_all():
    for pkg in ["stopwords", "wordnet"]:
        nltk.download(pkg, quiet=True)
    stop, lemmatizer = set(stopwords.words("english")), WordNetLemmatizer()
    cols = ["class", "title", "description"]
    train = pd.read_csv(BASE + "train.csv", names=cols)
    test = pd.read_csv(BASE + "test.csv", names=cols)
    for d in (train, test):
        d["text"] = d["title"] + " " + d["description"]

    data = train.drop_duplicates(subset="text").groupby("class").sample(4000, random_state=42)
    X = data["text"].apply(clean_text, args=(stop, lemmatizer))

    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LinearSVC(C=0.5))
    model.fit(X, data["class"] - 1)

    pred = model.predict(test["text"].apply(clean_text, args=(stop, lemmatizer)))
    cm = confusion_matrix(test["class"] - 1, pred)

    uni_vec = CountVectorizer(ngram_range=(1, 1), min_df=2)
    uni_counts = uni_vec.fit_transform(X).sum(axis=0).A1
    unigrams = pd.Series(uni_counts, index=uni_vec.get_feature_names_out()).nlargest(12)

    bi_vec = CountVectorizer(ngram_range=(2, 2), min_df=2)
    bi_counts = bi_vec.fit_transform(X).sum(axis=0).A1
    bigrams = pd.Series(bi_counts, index=bi_vec.get_feature_names_out()).nlargest(12)

    words = (data["text"].str.split().str.len() // 5 * 5).value_counts().sort_index()
    classes = (train["class"] - 1).map(dict(enumerate(LABELS))).value_counts().reindex(LABELS)
    return model, stop, lemmatizer, cm, bigrams, unigrams, words, classes



def panel_title(icon, title, subtitle=""):
    st.markdown(
        f'<div class="panel-title"><div class="panel-icon">{icon}</div>'
        f'<div><strong>{title}</strong><small>{subtitle}</small></div></div>',
        unsafe_allow_html=True,
    )


def section(title, subtitle):
    st.markdown(f'<div class="section-head"><h2>{title}</h2><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def bar(df, x, y, color=MAROON, **kw):
    return alt.Chart(df).mark_bar(color=color, cornerRadiusEnd=5).encode(x=x, y=y, **kw)


def draw(chart, height=220):
    chart = (chart.properties(height=height)
             .configure(background="transparent", padding=5)
             .configure_view(stroke=None)
             .configure_axis(labelColor=DARK, titleColor="#775c66", labelFontSize=11,
                             titleFontSize=11, gridColor="#eddce2", gridOpacity=.65,
                             domain=False, tickColor="#eddce2", labelPadding=5)
             .configure_legend(labelColor=DARK, titleColor=DARK, labelFontSize=11,
                               orient="bottom", titleFontSize=11))
    st.altair_chart(chart, use_container_width=True, theme=None)


def comparison_markup():
    """Render the original reported accuracies without an Altair dependency for this chart."""
    parts = ['<div class="comparison-chart" role="group" aria-label="Task 3 versus Task 4 test accuracy">',
             '<div class="comparison-legend">',
             f'<span class="comparison-legend-item"><i style="background:{MAROON}"></i>Task 3 · Classical models</span>',
             f'<span class="comparison-legend-item"><i style="background:{ORANGE}"></i>Task 4 · Recurrent networks</span></div>']
    for i, (name, accuracy, task) in enumerate(sorted(RESULTS, key=lambda item: item[1], reverse=True)):
        color = MAROON if task == "Task 3" else ORANGE
        pct = accuracy * 100
        label = html.escape(name)
        parts.append(f'<div class="comparison-row" role="img" aria-label="{label}, {task}, {pct:.1f}% test accuracy">'
                     f'<div class="comparison-model">{label}</div>'
                     f'<div class="comparison-track"><div class="comparison-fill" style="width:{pct:.1f}%;background:{color};animation-delay:{i*.045:.3f}s"></div></div>'
                     f'<div class="comparison-value">{pct:.1f}%</div></div>')
    parts.append('<div class="comparison-axis" aria-hidden="true"><span></span>'
                 '<div class="comparison-ticks"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>'
                 '<span></span></div><div class="comparison-axis-label">Test accuracy</div></div>')
    return "".join(parts)


def show_comparison():
    st.markdown(comparison_markup(), unsafe_allow_html=True)


def show_prediction(cleaned, model):
    if not cleaned.strip():
        st.info("Enter a news text to see the prediction.")
        return
    if not model[0].transform([cleaned]).nnz:
        st.warning("Enter a longer English news text with recognizable words.")
        return
    scores = model.decision_function([cleaned])[0]
    k = int(scores.argmax())
    st.markdown(
        f'<div class="prediction"><div class="ico">{ICONS[k]}</div>'
        f'<div><div class="result-label">Predicted topic</div>'
        f'<div class="result-name">{LABELS[k]}</div>'
        '<div class="result-meta">TF-IDF · Linear SVM</div></div></div>',
        unsafe_allow_html=True,
    )
    df = pd.DataFrame({"Topic": LABELS, "Score": scores})
    score_chart = bar(df, alt.X("Score:Q", title="Decision score"),
                      alt.Y("Topic:N", sort="-x", title=None),
                      tooltip=["Topic:N", alt.Tooltip("Score:Q", format=".3f")])
    score_chart = score_chart.encode(color=alt.condition(
        alt.datum.Topic == LABELS[k], alt.value(MAROON), alt.value(ORANGE)))
    draw(score_chart, 145)
    st.caption("Higher scores indicate the preferred topic. Scores are SVM margins, not probabilities.")
    with st.expander("View cleaned text"):
        st.code(cleaned, language=None)


def use_example():
    st.session_state.news_input = EXAMPLE
    st.session_state.classified_text = EXAMPLE


def clear_news():
    st.session_state.news_input = ""
    st.session_state.classified_text = ""


def classify_news():
    st.session_state.classified_text = st.session_state.news_input


# A compact app-style heading, rather than a full-width landing page.
st.markdown('''<div class="demo-header">
<div class="demo-mark">📰</div><div class="eyebrow">NLP PROJECT · AG NEWS</div>
<h1>AG News Classifier</h1><p>Four news topics. One intelligent classifier.</p><div class="header-accent" aria-hidden="true"></div></div>''',
            unsafe_allow_html=True)
st.markdown('<div class="topic-strip">' + ''.join(
    f'<div class="topic-chip"><span>{ico}</span>{label}</div>'
    for ico, label in zip(ICONS, LABELS)) + '</div>', unsafe_allow_html=True)

model, stop, lemmatizer, cm, bigrams, unigrams, words, classes = load_all()

if "news_input" not in st.session_state:
    st.session_state.news_input = EXAMPLE
if "classified_text" not in st.session_state:
    st.session_state.classified_text = EXAMPLE

tab1, tab2, tab3 = st.tabs(["🔎 Classify", "📊 Insights", "🧠 Our solution"])

with tab1:
    section("Try the classifier", "Explore a sample or enter your own English news text.")
    left, right = st.columns([1, 1], gap="medium")
    with left:
        with st.container(border=True):
            panel_title("✎", "News input", "Enter a headline or a short article")
            st.text_area("News text", height=210, key="news_input",
                         placeholder="Paste your English news text here...", label_visibility="collapsed")
            st.button("Classify news  →", type="primary", use_container_width=True,
                      on_click=classify_news)
            a, b = st.columns(2)
            with a:
                st.button("Load example", use_container_width=True, on_click=use_example)
            with b:
                st.button("Clear", use_container_width=True, on_click=clear_news)
            st.caption("The classifier accepts English text and predicts one of the four AG News topics.")
    with right:
        with st.container(border=True):
            panel_title("◎", "Classification result", "Prediction and decision scores")
            submitted = st.session_state.classified_text
            if submitted.strip():
                if submitted != st.session_state.news_input:
                    st.caption("Showing the last submitted text. Select Classify news to update.")
                show_prediction(clean_text(submitted, stop, lemmatizer), model)
            else:
                st.markdown('<div class="mini-metric"><b>◎</b><small>Your prediction will appear here</small></div>',
                            unsafe_allow_html=True)
                st.info("Enter news text and select Classify news to get started.")

with tab2:
    section("Model & data insights", "Compare the experiments and explore the AG News dataset.")
    # A full-width comparison chart with a zero-based percentage scale.
    # HTML/CSS keeps this chart visible even if the Vega renderer has trouble.
    with st.container(border=True):
        panel_title("▥", "Task 3 vs Task 4", "Reported test accuracy · model comparison")
        show_comparison()
        st.caption("Classical models led the reported results; news topics have strong keyword signals.")
    with st.container(border=True):
        panel_title("▦", "Confusion matrix", "TF-IDF + Linear SVM · current trained model")
        m = pd.DataFrame(cm, index=LABELS, columns=LABELS).rename_axis("Actual").reset_index()
        m = m.melt("Actual", var_name="Predicted", value_name="Count")
        base = alt.Chart(m).encode(x=alt.X("Predicted:N", sort=LABELS, axis=alt.Axis(labelAngle=0)),
                                   y=alt.Y("Actual:N", sort=LABELS))
        heat = base.mark_rect(cornerRadius=4, stroke="#fffafb", strokeWidth=2).encode(
            color=alt.Color("Count:Q", scale=alt.Scale(range=[PINK, MAROON]),
                            legend=alt.Legend(title="Count")), tooltip=["Actual", "Predicted", "Count"])
        nums = base.mark_text(fontWeight="bold", fontSize=12).encode(
            text="Count:Q", color=alt.condition("datum.Count > 800", alt.value("white"), alt.value(DARK)))
        draw(heat + nums, 265)
        st.caption("Diagonal cells are correct predictions; off-diagonal cells show classification errors.")
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            panel_title("◫", "Class balance", "Full training dataset")
            cd = classes.rename_axis("Topic").reset_index(name="Articles")
            draw(bar(cd, alt.X("Articles:Q", title="Articles", axis=alt.Axis(format="~s")),
                     alt.Y("Topic:N", sort=LABELS, title=None), MAROON,
                     tooltip=["Topic", "Articles"]), 185)
            st.caption("30,000 training articles per topic in the full dataset.")
    with right:
        with st.container(border=True):
            panel_title("≋", "Words per article", "Training sample · grouped into five-word bins")
            w = words.rename_axis("Words").reset_index(name="Articles")
            draw(bar(w, alt.X("Words:O", title="Words per article", axis=alt.Axis(labelAngle=-45)),
                     alt.Y("Articles:Q", title="Articles"), ORANGE, tooltip=["Words", "Articles"]), 185)
            st.caption("Most articles are short, which suits bag-of-words models.")
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            panel_title("Aa", "Most frequent words", "Top 12 unigrams · cleaned training sample")
            ug = unigrams.rename_axis("Word").reset_index(name="Count")
            draw(bar(ug, alt.X("Count:Q", title="Occurrences"), alt.Y("Word:N", sort="-x", title=None),
                     MAROON, tooltip=["Word", "Count"]), 280)
    with right:
        with st.container(border=True):
            panel_title("A+", "Most frequent bigrams", "Top 12 two-word combinations")
            bg = bigrams.rename_axis("Bigram").reset_index(name="Count")
            draw(bar(bg, alt.X("Count:Q", title="Occurrences"), alt.Y("Bigram:N", sort="-x", title=None),
                     ORANGE, tooltip=["Bigram", "Count"]), 280)
            st.caption("Bigrams add context that individual words can miss.")

with tab3:
    section("How our solution works", "From raw articles to a trained news classifier.")
    st.markdown('<div class="metric-grid">' + ''.join(
        f'<div class="mini-metric"><b>{value}</b><small>{label}</small></div>'
        for label, value in [("Training sample", "16,000"), ("Test articles", "7,600"),
                             ("Best reported accuracy", "90.4%")]) + '</div>', unsafe_allow_html=True)
    pipeline = '<div class="pipeline">'
    for i, (title, info) in enumerate(STEPS, 1):
        pipeline += (f'<div class="step" style="animation-delay:{i * .07:.2f}s">'
                     f'<div class="step-number">{i:02}</div>'
                     f'<div><b>{title.split(". ", 1)[-1]}</b><span>{info}</span></div></div>')
    st.markdown(pipeline + '</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-head"><p>Built for the NLP course · Task 3 classical baselines vs Task 4 recurrent networks.</p></div>',
                unsafe_allow_html=True)

st.markdown('<div class="app-foot">AG News Classifier &nbsp; · &nbsp; NLP Course Project &nbsp; · &nbsp; TF-IDF + Linear SVM</div>',
            unsafe_allow_html=True)
