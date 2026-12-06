"""Streamlit demo: fight detection on CCTV video with the RWF-2000 motion model.

Run:  streamlit run app.py   (or double-click run.bat)
"""
import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
DEMO = HERE / "demo" / "demo_input.mp4"
RES = HERE / "results"

st.set_page_config(page_title="Fight Detection CCTV", layout="wide")
# Right-to-left layout for the Arabic interface; inputs, code, tables and sliders stay left-to-right
st.markdown("""<style>
.stApp, [data-testid="stSidebar"] { direction: rtl; }
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li, .stApp label { text-align: right; }
.stApp input, .stApp textarea, .stApp code, .stApp pre, .stApp [data-baseweb="select"],
.stApp [data-testid="stDataFrame"], .stApp [data-testid="stTable"], .stApp [data-testid="stSlider"],
.stApp [data-testid="stFileUploaderDropzone"], .stApp [data-testid="stVegaLiteChart"], .stApp video { direction: ltr; }
[data-baseweb="tab-highlight"] { display: none; }
[data-baseweb="tab"][aria-selected="true"] { box-shadow: inset 0 -2px 0 #ff4b4b; }
</style>""", unsafe_allow_html=True)
st.title("كشف القتالات بكاميرات المراقبة")
st.caption("MobileNetV2 + BiLSTM على فرق الفريمات (الحركة). متدرّب على RWF-2000، وهي مقاطع كاميرات مراقبة حقيقية. "
           "دقة الاختبار 84.0%، وعلى Hockey Fights 96.7%.")


@st.cache_resource(show_spinner="جاري تحميل النموذج...")
def get_runner():
    import fight_detector as fd  # heavy import (TensorFlow), only once
    return fd, fd.FastRunner(fd.load_model())


tab_try, tab_how, tab_results = st.tabs(["جرّب فيديو", "كيف بيشتغل", "النتائج"])

with tab_try:
    left, right = st.columns([1, 1])
    with left:
        up = st.file_uploader("ارفع فيديو من كاميرا مراقبة", type=["mp4", "avi", "mov", "mkv", "webm"])
        use_demo = st.checkbox("أو استعمل فيديو الـ demo (6 مقاطع من بيانات الاختبار: عادي ثم قتال، 3 مرات)",
                               value=up is None)
        threshold = st.slider("حد الإنذار (احتمال القتال)", 0.3, 0.9, 0.5, 0.05)
        run = st.button("حلّل الفيديو", type="primary")

    if run:
        if up is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix)
            tmp.write(up.read())
            tmp.close()
            src = tmp.name
        elif use_demo and DEMO.exists():
            src = str(DEMO)
        else:
            st.warning("ارفع فيديو أو اختار فيديو الـ demo.")
            st.stop()

        fd, runner = get_runner()
        out_dir = Path(tempfile.mkdtemp())
        out_video = out_dir / "annotated.webm"
        bar = st.progress(0.0, text="جاري التحليل...")
        timeline, alerts = fd.analyze_video(runner, src, out_path=str(out_video), threshold=threshold,
                                            alert_dir=str(out_dir / "alerts"),
                                            progress=lambda p: bar.progress(p, text=f"جاري التحليل... {p:.0%}"))
        bar.empty()
        st.session_state["result"] = (timeline, alerts, str(out_video), threshold)

    if "result" in st.session_state:
        timeline, alerts, out_video, thr = st.session_state["result"]
        with right:
            st.subheader(f"عدد الإنذارات: {len(alerts)}")
            if Path(out_video).exists():
                st.video(out_video)
        if timeline:
            df = pd.DataFrame(timeline, columns=["الثانية", "احتمال القتال"]).set_index("الثانية")
            df["حد الإنذار"] = thr
            st.markdown("**احتمال القتال على طول الفيديو**")
            st.line_chart(df, height=230)
        else:
            st.info("الفيديو أقصر من 5 ثواني تقريباً، والموديل بيحتاج 16 فريم (حوالي 5 ثواني) ليبلّش.")
        if alerts:
            st.markdown("**الإنذارات** (هاد الشكل يلي بيوصل للباك إند)")
            cols = st.columns(min(len(alerts), 3))
            for i, a in enumerate(alerts):
                with cols[i % len(cols)]:
                    if a.get("snapshot") and Path(a["snapshot"]).exists():
                        st.image(a["snapshot"], caption=f"الثانية ⁦{a['video_time_sec']}⁩ | ثقة ⁦{a['confidence']:.0%}⁩")
            st.code(json.dumps([{k: v for k, v in a.items() if k != "snapshot"} for a in alerts],
                               ensure_ascii=False, indent=2), language="json")
    else:
        with right:
            st.info("اختار فيديو واكبس «حلّل الفيديو». التحليل على المعالج بياخد تقريباً دقيقة لفيديو طوله دقيقة.")

with tab_how:
    st.markdown("""
### المشكلة
بالسجن في عشرات الكاميرات، وما في حدا بيقدر يراقبها كلها طول الوقت. النظام بيراقب الفيديو،
وأول ما يشوف قتال بيبعت إنذار فيه رقم الكاميرا والوقت وصورة، لحتى يتحرك الحارس بسرعة.

### الفكرة الأساسية: الموديل بيشوف الحركة، مش الصورة
- أول محاولة كانت على الصور العادية، والدقة على الاختبار كانت **69%** بس. الموديل كان عم يحفظ **المكان والأشخاص** بدل الحركة.
- الحل: بدل الصورة، منعطيه **الفرق بين كل فريم والفريم يلي بعده**. الأشياء الثابتة بتصير سودا، والحركة بس هي يلي بتضوي.
- بنفس المعمارية ونفس الداتا، الدقة طلعت لـ **84%**.

### المعمارية
| المرحلة | التفاصيل |
|---|---|
| المدخل | 16 فريم كل 0.32 ثانية (حوالي 5 ثواني)، بحجم 128×128، ثم 15 فريم حركة |
| ميزات كل فريم | MobileNetV2 مدرّب مسبقاً على ImageNet، داخل TimeDistributed |
| الزمن | BiLSTM بـ 128 وحدة |
| المخرج | Dense ثم sigmoid: احتمال القتال |
| التدريب | مرحلتين: الـ backbone مجمّد، وبعدين Fine-tuning لآخر 30 طبقة بـ lr 3e-5 |
| Augmentation | قلب أفقي، وعكس الزمن، وتغيير الإضاءة |

### التشغيل الحي
- الفريمات بتنسحب **حسب الوقت** (كل 0.32 ثانية)، فبيشتغل على أي كاميرا مهما كان الـ FPS.
- **كاشف تغيّر المشهد:** إذا الصورة كلها تغيّرت فجأة (ضو انطفى أو الكاميرا تحركت)، بيبلّش من جديد بدل ما يعتبرها حركة.
- **إنذارين متتاليين** فوق الحد قبل ما يطلع إنذار، و**8 ثواني تهدئة** بين كل إنذارين.
""")

with tab_results:
    st.markdown("""
#### RWF-2000 (الاختبار الرسمي: 400 مقطع ما شافهم الموديل أبداً)
| الموديل | دقة الاختبار | كشف القتال (Recall) | كشف العادي |
|---|---|---|---|
| صور عادية (RGB) | 69.25% | 63.0% | 75.5% |
| **الحركة (فرق الفريمات)** | **84.0%** | **83.0%** | **85.0%** |
| دمج الاثنين | 78.0% | 72.5% | 83.5% |

#### مقارنة مع موديلات ورقة RWF-2000
| الموديل | الدقة |
|---|---|
| ConvLSTM | 77.0% |
| I3D (صور + حركة) | 81.5% |
| C3D | 82.75% |
| **موديلنا** | **84.0%** |
| Flow Gated Network (الأفضل بالورقة) | 87.25% |

ملاحظة: موديلات الورقة متدرّبة من الصفر، ونحنا استعملنا MobileNetV2 مدرّب مسبقاً على ImageNet.

#### Hockey Fights
دقة الاختبار **96.67%** (150 مقطع)، بنفس المعمارية.
""")
    imgs = [("motion_model_confusion_matrix.png", "Confusion Matrix: موديل الحركة"),
            ("motion_stage1_training_curves.png", "التدريب: المرحلة الأولى"),
            ("motion_stage2_finetune_curves.png", "التدريب: Fine-tuning"),
            ("rgb_model_confusion_matrix.png", "Confusion Matrix: موديل الصور (للمقارنة)")]
    cols = st.columns(2)
    for i, (f, cap) in enumerate(imgs):
        p = RES / "rwf2000" / f
        if p.exists():
            cols[i % 2].image(str(p), caption=cap, use_container_width=True)
