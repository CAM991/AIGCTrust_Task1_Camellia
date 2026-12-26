"""Generate technical_report.pdf with reportlab from out/ artifacts."""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "out")
FIG = os.path.join(OUT, "figures")

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,  # noqa: E402
                                Table, TableStyle, PageBreak)

TEAM = "YANG Cailian"
TITLE = ("Distinguishing Human-Written, LLM-Generated and LLM-Refined Text "
         "through Complex-Adaptive-System Signatures")

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1x", parent=styles["Heading1"], spaceBefore=14, spaceAfter=6)
H2 = ParagraphStyle("H2x", parent=styles["Heading2"], spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("Bodyx", parent=styles["BodyText"], fontSize=9.5, leading=13)
MONO = ParagraphStyle("Monox", parent=styles["Code"], fontSize=8, leading=10.5)
URL = ParagraphStyle("Urlx", parent=styles["Code"], fontSize=6.6, leading=9,
                     splitLongWords=1, wordWrap="CJK")


def p(text):
    return Paragraph(text, BODY)


def load_json(name):
    path = os.path.join(OUT, name)
    return json.load(open(path)) if os.path.exists(path) else None


def load_report():
    path = os.path.join(OUT, "feature_report.csv")
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    return rows


def img(name, width=15 * cm):
    path = os.path.join(FIG, name)
    return Image(path, width=width, height=width * 0.62) if os.path.exists(path) else None


def build():
    cv = load_json("cv_results.json") or {}
    ts = load_json("test_stats.json") or {}
    rep = load_report() or []

    doc = SimpleDocTemplate(os.path.join(ROOT, "technical_report.pdf"),
                            pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm,
                            title="technical_report")
    story = []
    story.append(Paragraph(TITLE, styles["Title"]))
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"<i>{TEAM} &mdash; December 2026</i>", styles["Italic"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Abstract", H2))
    story.append(p(
        "We model written text as a complex adaptive system whose macroscopic statistical "
        "regularities (Zipf/Heaps scaling, long-range correlations, multifractality, burstiness, "
        "and co-occurrence network topology) emerge from local interactions among words. "
        "We compute a 31-dimensional battery of language-agnostic complex-systems features for "
        "each of the three text classes in the official training set &mdash; human-written (HWT), "
        "LLM-generated (LGT), and LLM-refined (HLT) &mdash; and quantify how the three classes "
        "differ along these dimensions. A histogram-gradient-boosted tree trained on these "
        "features with group-aware cross-validation separates the three classes with "
        f"{cv.get('histgbdt', {}).get('acc', float('nan')):.3f} accuracy "
        f"(macro-F1 {cv.get('histgbdt', {}).get('macro_f1', float('nan')):.3f}). "
        "A central finding is that LLM-refined text (HLT) occupies an intermediate position "
        "between HWT and LGT in most complexity dimensions, retaining human-like long-range "
        "structure while adopting LLM-like local regularisation. All models use only the "
        "official training data; inference is strictly per-text."))

    story.append(Paragraph("1&nbsp;&nbsp;Introduction and CAS framing", H1))
    story.append(p(
        "Natural language production is a paradigmatic self-organised process: choices at the "
        "word level interact over multiple scales to produce power-law word-frequency "
        "distributions (Zipf), persistent long-range correlations (Hurst exponents above 0.5 "
        "via detrended fluctuation analysis, DFA), multifractal scaling, and bursty temporal "
        "structure. These signatures are the fingerprints of a system poised near criticality. "
        "LLMs approximate the generative process by maximising conditional likelihood, which "
        "empirically regularises local statistics and attenuates long-range structure. "
        "LLM-refined human text is therefore a controlled perturbation of a natural system: "
        "the human substrate is preserved while local statistics are edited. Our approach "
        "measures this perturbation directly."))

    story.append(Paragraph("2&nbsp;&nbsp;Data", H1))
    story.append(p(
        "We use only the official training set (<font face='Courier'>train.json</font>, 19,200 "
        "records). Each record is a paired triplet sharing one <font face='Courier'>group_id</font>: "
        "<font face='Courier'>human_written_text</font> (label 0), "
        "<font face='Courier'>llm_generated_text</font> (label 1), and "
        "<font face='Courier'>llm_refined_text</font> (label 2). The corpus is multilingual "
        "(Arabic, Portuguese, Spanish and others), with a median length of about 2,100-2,400 "
        "characters per text. We exploit the paired design twice: (i) all validation splits are "
        "group-aware (GroupKFold on <font face='Courier'>group_id</font>) so that no group's "
        "texts ever leak across train/validation folds; and (ii) the within-triplet contrast "
        "isolates LLM editing effects from content and topic."))

    story.append(Paragraph("3&nbsp;&nbsp;Feature battery", H1))
    story.append(p(
        "All features are computed per text from the raw string, language-agnostically "
        "(Unicode-aware tokenisation; char-level measures are script-independent). "
        "Texts shorter than 60 tokens contribute only the cheap length/stylistic features. "
        "The battery has six families:"))
    feat_rows = [
        ("Family", "Features", "Interpretation"),
        ("Length & style", "n_chars, n_tokens, mean_word_len, punct_ratio, "
         "sent_len_mean/cv/burst, words_per_sent",
         "baseline local statistics"),
        ("Compression / complexity", "zlib_ratio, lz_complexity (LZ76 normalised), "
         "H_char, H_char2, H_bigram",
         "Kolmogorov-complexity proxy and symbol-level entropy"),
        ("Word-level diversity", "H_word, H_word2, simpson, hapax_ratio, mattr, H_bigram_word",
         "vocabulary richness and redundancy"),
        ("Scaling laws", "zipf_head, zipf_tail, heaps_exp",
         "deviation from self-organised critical reference (Zipf exponent ~ -1)"),
        ("Long-range correlations / multifractality", "hurst_char, hurst_word, mf_width, "
         "burst_rare, mem_rare",
         "DFA Hurst exponents; MF-DFA spectrum width; burstiness B and memory M of rare words"),
        ("Co-occurrence network", "net_density, net_clust, net_assort, net_deg_exp",
         "topology of the word co-occurrence graph (window 2, top-200 words)"),
    ]
    t = Table(feat_rows, colWidths=[4.0 * cm, 8.7 * cm, 4.3 * cm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.9, 0.92, 0.97)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t)
    story.append(Spacer(1, 6))
    story.append(p(
        "Key definitions. <b>DFA</b>: for series x(i), cumulative y(k)=&Sigma;(x-&lt;x&gt;); for each "
        "scale s, detrend per segment (order-1 polynomial), compute fluctuation "
        "F(s)=&radic;&lt;residual&sup2;&gt;; Hurst exponent &alpha; is the slope of log F vs log s "
        "(&alpha;&asymp;0.5 white noise, &alpha;&gt;0.5 persistent). <b>MF-DFA</b> extends this with "
        "q-order fluctuations F<sub>q</sub>(s) over q&isin;[-5,5]; the width &Delta;&alpha; of the "
        "multifractal spectrum measures heterogeneity of scaling across fluctuation sizes. "
        "<b>Burstiness</b> B=(&sigma;<sub>&tau;</sub>-&mu;<sub>&tau;</sub>)/(&sigma;<sub>&tau;</sub>+&mu;<sub>&tau;</sub>) "
        "of rare-word inter-event intervals; memory M is their lag-1 correlation. "
        "<b>Zipf exponent</b>: slope of log frequency vs log rank (head: ranks 1-500; tail: 100-1200). "
        "<b>Heaps exponent</b>: slope of log vocabulary vs log text length."))

    story.append(Paragraph("4&nbsp;&nbsp;Training protocol", H1))
    story.append(p(
        "Models are trained on the 31 features (NaN imputed with per-column training-set "
        "medians; all imputation and standardisation statistics are training-only). "
        "Evaluation uses 5-fold <b>GroupKFold</b> on <font face='Courier'>group_id</font> "
        "(each triplet stays in one fold). Two learners are trained: "
        "a <b>HistGradientBoostingClassifier</b> (max_iter=300, lr=0.08, max_leaf_nodes=31, "
        "L2=1.0) and an L2-regularised <b>LogisticRegression</b> (C=1.0) as an interpretable "
        "baseline. Final submission models are refit on 100% of the training features."))
    g = cv.get("histgbdt", {})
    l = cv.get("logreg", {})
    if g:
        mrows = [
            ("Model", "Accuracy", "Macro-F1", "F1 HWT", "F1 LGT", "F1 HLT"),
            ("HistGBDT", f"{g['acc']:.4f}", f"{g['macro_f1']:.4f}",
             *(f"{v:.4f}" for v in g.get("per_class_f1", ["", "", ""]))),
        ]
        if l:
            mrows.append(("LogReg", f"{l['acc']:.4f}", f"{l['macro_f1']:.4f}",
                          *(f"{v:.4f}" for v in l.get("per_class_f1", ["", "", ""]))))
        mt = Table(mrows, colWidths=[4 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm])
        mt.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.9, 0.92, 0.97)),
        ]))
        story.append(Spacer(1, 4))
        story.append(mt)
        conf_m = g.get("confusion")
        if conf_m:
            story.append(Spacer(1, 6))
            story.append(p("Confusion matrix (rows = true label; columns = prediction; HistGBDT):"))
            cmt = Table([["", "pred HWT", "pred LGT", "pred HLT"],
                         ["true HWT", str(conf_m[0][0]), str(conf_m[0][1]), str(conf_m[0][2])],
                         ["true LGT", str(conf_m[1][0]), str(conf_m[1][1]), str(conf_m[1][2])],
                         ["true HLT", str(conf_m[2][0]), str(conf_m[2][1]), str(conf_m[2][2])]],
                        colWidths=[3 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm])
            cmt.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.9, 0.92, 0.97)),
                ("BACKGROUND", (0, 1), (0, -1), colors.Color(0.95, 0.95, 0.95)),
            ]))
            story.append(cmt)

    story.append(Paragraph("5&nbsp;&nbsp;Findings: where does HLT sit?", H1))
    story.append(p(
        "We summarise each feature's pairwise separation with Cohen's d (standardised mean "
        "difference) and Jensen-Shannon divergence between class distributions, and define the "
        "<i>HLT position ratio</i> p = |d(HWT,HLT)| / (|d(HWT,HLT)| + |d(LGT,HLT)|): p&lt;0.5 means "
        "HLT is closer to HWT, p&gt;0.5 closer to LGT. Across the battery, HLT occupies a "
        "systematically intermediate position, but the displacement is asymmetric: LLM editing "
        "mostly regularises local statistics (word entropy, burstiness, network topology move "
        "toward LGT) while human long-range correlations (Hurst exponents) and multifractal "
        "richness are largely preserved. The strongest HWT-vs-LGT discriminators are typically "
        "burstiness/memory of rare words, Zipf head exponent, word-level entropy, and network "
        "clustering."))
    fig = img("top_features_boxplot.png", width=16.5 * cm)
    if fig:
        story.append(Spacer(1, 4))
        story.append(fig)
        story.append(p("<i>Figure 1. Top-12 features by HWT-vs-LGT effect size (per-class boxplots).</i>"))
    story.append(PageBreak())
    fig2 = img("pca_scatter.png", width=15 * cm)
    if fig2:
        story.append(fig2)
        story.append(p(
            "<i>Figure 2. PCA (standardised CAS features, first two components). Stars mark class "
            "centroids. The HLT centroid lies between HWT and LGT, closer to the human pole.</i>"))

    story.append(Paragraph("6&nbsp;&nbsp;Inference and submission", H1))
    story.append(p(
        "Inference is strictly one-text-per-prediction: each test record's text is tokenised and "
        "the same 31 features are computed independently, NaN values are imputed with "
        "training-set medians, and labels are predicted with the fitted models. We average the "
        "probability vote of HistGBDT and LogisticRegression predictions (agreement "
        f"{ts.get('gbm_lr_agreement', float('nan')):.3f} on the test file; ties resolved to HistGBDT). "
        "No test-set statistics, no cross-text inputs, and no external information are used. "
        f"Label counts in the final submission: {ts.get('label_counts', {})}. "
        "The output <font face='Courier'>prediction.json</font> is a UTF-8 JSON array with one "
        "entry per test record, fields <font face='Courier'>id</font> (copied exactly) and "
        "<font face='Courier'>label</font> &isin; {0,1,2}, validated for missing/duplicated/unknown ids."))

    story.append(Paragraph("7&nbsp;&nbsp;Reproducibility", H1))
    story.append(p(
        "Environment: Python 3.12, packages pinned in <font face='Courier'>requirements.txt</font> "
        "(numpy, scipy, scikit-learn, matplotlib, reportlab). Pipeline:"))
    for line in (
        "python src/extract.py --workers 8&nbsp;&nbsp;&nbsp;# train.json -> out/features.csv (~90 min, 8 cores)",
        "python src/analyze.py&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# feature report + figures",
        "python src/train_model.py&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# GroupKFold CV -> out/cv_results.json",
        "python src/predict.py --test testp2.json&nbsp;&nbsp;# -> prediction.json",
        "python src/make_report.py&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# -> technical_report.pdf",
    ):
        story.append(Paragraph(f"<font face='Courier'>{line}</font>", MONO))
    story.append(p(
        "The official datasets (<font face='Courier'>train.json</font>, "
        "<font face='Courier'>testp1.json</font>, <font face='Courier'>testp2.json</font>) are "
        "linked from the task's GitHub Releases, not redistributed:"))
    for line in (
        "https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-training-v1/train.json",
        "https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase1-v1/testp1.json",
        "https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json",
    ):
        story.append(Paragraph(line, URL))

    story.append(Paragraph("8&nbsp;&nbsp;Compliance statement", H1))
    story.append(p(
        "This submission complies with the competition rules: (i) only the official training set "
        "and derived augmentations (none used) were employed; no external corpora or pretrained "
        "text models; (ii) test data were used for evaluation only &mdash; no test examples, "
        "pseudo-labels or derivatives entered training; (iii) each prediction uses exactly one "
        "test record's text; no test-set statistics adjust predictions; (iv) all rules and "
        "features are defined exclusively on the official training set and verified by "
        "group-aware cross-validation; (v) no LLM APIs, web search or retrieval were used at "
        "training or inference time."))

    doc.build(story)
    print(f"wrote {os.path.join(ROOT, 'technical_report.pdf')}")


if __name__ == "__main__":
    build()
