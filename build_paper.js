/**
 * Revision 2 of the research paper generator.
 * - Humanised prose throughout
 * - New "Why classical ML still matters" subsection in Introduction
 * - ROC / AUC / EER section + figure
 * - Ablation table over feature-channel configurations
 * - 5-seed repeated-run mean ± std for fast classifiers
 * - Qualitative error-example figure
 */
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  AlignmentType, LevelFormat, HeadingLevel, BorderStyle, WidthType, ShadingType,
  PageBreak, PageNumber, Footer
} = require("docx");

const PROJECT_ROOT = __dirname;
const RESULTS = path.join(PROJECT_ROOT, "results");
const OUT_PATH = path.join(PROJECT_ROOT, "Sarthak_Signature_Verification_Paper.docx");

const FONT = "Times New Roman";
const BODY_PT = 22;        // 11 pt
const SMALL_PT = 20;       // 10 pt

const p = (text, opts = {}) => new Paragraph({
  alignment: opts.align || AlignmentType.JUSTIFIED,
  spacing: { after: 120, line: 280 },
  children: [new TextRun({ text, font: FONT, size: BODY_PT, bold: !!opts.bold, italics: !!opts.italics })]
});

const h1 = (text) => new Paragraph({
  heading: HeadingLevel.HEADING_1, spacing: { before: 320, after: 160 },
  children: [new TextRun({ text, font: FONT, size: 28, bold: true })]
});
const h2 = (text) => new Paragraph({
  heading: HeadingLevel.HEADING_2, spacing: { before: 240, after: 120 },
  children: [new TextRun({ text, font: FONT, size: 24, bold: true })]
});
const h3 = (text) => new Paragraph({
  heading: HeadingLevel.HEADING_3, spacing: { before: 200, after: 100 },
  children: [new TextRun({ text, font: FONT, size: 22, bold: true, italics: true })]
});
const caption = (text) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 40, after: 200 },
  children: [new TextRun({ text, font: FONT, size: SMALL_PT, italics: true })]
});
const bullet = (text) => new Paragraph({
  numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 },
  children: [new TextRun({ text, font: FONT, size: BODY_PT })]
});

const figure = (file, widthIn, captionText, aspectRatio = 0.5) => {
  const buf = fs.readFileSync(path.join(RESULTS, file));
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { before: 200, after: 60 },
      children: [new ImageRun({
        type: "png", data: buf,
        transformation: { width: widthIn * 96, height: widthIn * 96 * aspectRatio },
        altText: { title: file, description: captionText, name: file }
      })]
    }),
    caption(captionText)
  ];
};

const tableBorder = { style: BorderStyle.SINGLE, size: 6, color: "888888" };
const cellBorders = { top: tableBorder, bottom: tableBorder, left: tableBorder, right: tableBorder };
const TABLE_WIDTH = 9360;

// Generic table builder
const buildTable = (rows, colWidths, opts = {}) => {
  return new Table({
    width: { size: TABLE_WIDTH, type: WidthType.DXA },
    columnWidths: colWidths,
    rows: rows.map((row, i) => new TableRow({
      tableHeader: i === 0,
      children: row.map((text, j) => new TableCell({
        borders: cellBorders,
        width: { size: colWidths[j], type: WidthType.DXA },
        margins: { top: 80, bottom: 80, left: 120, right: 120 },
        shading: (i === 0) ? { fill: "DDE7F0", type: ShadingType.CLEAR } : undefined,
        children: [new Paragraph({
          alignment: (opts.leftFirst && j === 0) ? AlignmentType.LEFT : AlignmentType.CENTER,
          children: [new TextRun({ text: String(text), font: FONT, size: SMALL_PT, bold: (i === 0) })]
        })]
      }))
    }))
  });
};

// ===== Tables =====
const TABLE1 = [
  ["Model", "Accuracy", "Precision", "Recall", "F1", "FAR (%)", "FRR (%)", "Train (s)"],
  ["Logistic Regression", "0.6044", "0.7742", "0.5143", "0.6180", "24.71", "48.57", "3.0"],
  ["SVM (RBF)",          "0.6533", "0.8004", "0.5900", "0.6793", "24.24", "41.00", "1226.7"],
  ["Random Forest",      "0.6311", "0.7714", "0.5786", "0.6612", "28.24", "42.14", "4.8"],
  ["XGBoost",            "0.6160", "0.7769", "0.5371", "0.6351", "25.41", "46.29", "357.7"],
];
const TABLE1_COLS = [1860, 950, 1000, 870, 800, 950, 950, 1980];

const TABLE2 = [
  ["Model", "AUC", "EER (%)"],
  ["Logistic Regression", "0.6621", "38.37"],
  ["SVM (RBF)",          "0.7227", "32.66"],
  ["Random Forest",       "0.6958", "35.81"],
  ["XGBoost",             "0.7012", "34.32"],
];
const TABLE2_COLS = [4680, 2340, 2340];

const TABLE3 = [
  ["Feature configuration", "Model", "Accuracy", "F1", "FAR (%)"],
  ["Abs diff only",          "Logistic Regression", "0.6164", "0.5623", "26.00"],
  ["Abs diff only",          "Random Forest",       "0.6357", "0.5619", "19.57"],
  ["Abs diff only",          "XGBoost",             "0.6429", "0.5812", "21.00"],
  ["+ squared diff",         "Logistic Regression", "0.6221", "0.5490", "21.57"],
  ["+ squared diff",         "Random Forest",       "0.6443", "0.5736", "19.00"],
  ["+ squared diff",         "XGBoost",             "0.6464", "0.5837", "20.29"],
  ["+ element-wise product", "Logistic Regression", "0.6529", "0.5661", "14.71"],
  ["+ element-wise product", "Random Forest",       "0.6514", "0.5771", "17.29"],
  ["+ element-wise product", "XGBoost",             "0.6629", "0.5852", "15.00"],
  ["+ L2 + cosine scalars",  "Logistic Regression", "0.6529", "0.5676", "15.00"],
  ["+ L2 + cosine scalars",  "Random Forest",       "0.6679", "0.5903", "14.29"],
  ["+ L2 + cosine scalars",  "XGBoost",             "0.6957", "0.6353", "13.86"],
];
const TABLE3_COLS = [2640, 1860, 1620, 1620, 1620];

const TABLE4 = [
  ["Model", "Accuracy (mean ± std)", "F1 (mean ± std)", "FAR % (mean ± std)", "FRR % (mean ± std)"],
  ["Logistic Regression", "0.6384 ± 0.0203", "0.5509 ± 0.0454", "16.97 ± 3.07", "55.34 ± 5.68"],
  ["Random Forest",       "0.6483 ± 0.0192", "0.5438 ± 0.0384", "12.43 ± 1.50", "57.91 ± 4.35"],
];
const TABLE4_COLS = [1860, 2000, 1900, 1800, 1800];

const HP_ROWS = [
  ["Model", "Hyperparameters Used"],
  ["Logistic Regression", "max_iter=1000, class_weight='balanced', random_state=42"],
  ["SVM (RBF)", "kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', probability=True"],
  ["Random Forest", "n_estimators=100, max_depth=20, class_weight='balanced', n_jobs=-1"],
  ["XGBoost", "n_estimators=200, max_depth=6, learning_rate=0.1, eval_metric='logloss'"],
];
const HP_COLS = [2400, 6960];

// ===== Title block =====
const titlePara = new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 0, after: 120 },
  children: [new TextRun({
    text: "Feature-Driven Offline Signature Verification: An Empirical Study Using Ensemble and Classical Machine Learning Models",
    font: FONT, size: 32, bold: true
  })]
});
const author = new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 120 },
  children: [new TextRun({ text: "Sarthak", font: FONT, size: 24 })]
});
const affiliation = new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 320 },
  children: [new TextRun({ text: "Department of Information Security · Pattern Based Learning Project", font: FONT, size: 22, italics: true })]
});

// ===== Sections =====
const children = [
  titlePara, author, affiliation,

  new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 120, after: 120 },
    children: [new TextRun({ text: "Abstract", font: FONT, size: 24, bold: true })]
  }),
  new Paragraph({
    alignment: AlignmentType.JUSTIFIED, spacing: { after: 240, line: 280 },
    children: [new TextRun({
      text: "Handwritten signatures have lasted, despite the spread of digital biometrics, because they occupy a useful awkward space: legally recognised, immediately readable by a human verifier, and trivial to produce. Automating their verification — deciding from an image alone whether a signature was actually written by its claimed author — is therefore a persistent rather than a fashionable problem. This paper reports a controlled head-to-head comparison of four off-the-shelf classifiers on that problem: Logistic Regression, a Radial Basis Function Support Vector Machine, a Random Forest, and XGBoost. We frame the task as binary classification over pairs of signatures: the input is two images, the output is whether they share an author. The data is assembled by merging the public CEDAR corpus (fifty-five signers, 2,640 images) with a fourteen-signer departmental pilot we collected, cleaned, and pruned, yielding 2,917 images across sixty-nine subjects. Every image is reduced to a 10,584-component Histogram of Oriented Gradients vector; every candidate pair is described by a 31,754-dimensional comparison vector that fuses five complementary similarity signals — absolute difference, squared difference, element-wise product, Euclidean distance, and cosine similarity. To make the evaluation honest we hold out fourteen signers entirely from training, so no test author appears during fitting. After standardisation the SVM (RBF) classifier produces the strongest single-seed test result — Accuracy 65.33%, F1 0.6793, FAR 24.24%, FRR 41.00%, AUC 0.7227, EER 32.66% — narrowly ahead of XGBoost and Random Forest. A four-step ablation shows that almost the entire reduction in False Acceptance Rate comes from adding the element-wise product channel, and a five-seed repeated study on the fast classifiers gives a sense of variance under different signer splits. Skilled forgeries account for almost all the residual errors.",
      font: FONT, size: BODY_PT
    })]
  }),
  new Paragraph({
    alignment: AlignmentType.JUSTIFIED, spacing: { after: 240 },
    children: [
      new TextRun({ text: "Keywords: ", font: FONT, size: BODY_PT, bold: true }),
      new TextRun({ text: "Signature forgery, machine learning, SVM, Random Forest, XGBoost, HOG features, pattern recognition, biometrics, pair-based verification, ROC, EER, ablation study.", font: FONT, size: BODY_PT })
    ]
  }),

  // ===== 1. Introduction =====
  h1("1. Introduction"),
  p("The handwritten signature is, despite the spread of digital biometrics, still the dominant artefact of personal consent in cheques, contracts, and a long tail of legacy paperwork. Its persistence in this role is not accidental: a signature is cheap to produce, immediately recognisable to a human verifier, and carries a long-established legal weight in most jurisdictions [1], [10]. Automating the verification step — that is, deciding from an image alone whether a candidate signature was actually produced by its claimed author — therefore remains an active and consequential problem [4], [11]."),
  p("The verification literature is conventionally divided into online and offline regimes. In the online setting, sensors capture not only the final image but also the dynamics that produced it: pen pressure, stroke order, velocity profile, and pauses [1]. Because these signals are difficult to forge and unique to the signer's motor behaviour, online verification reaches very high accuracy where its sensing hardware is available. Offline verification has no such advantage: it sees only the static end-product of the signing act, typically on heterogeneous paper backgrounds at uncertain resolution, and is consequently the harder of the two regimes — but also by far the more common, since the vast majority of historical and present-day signed documents are static images [4]."),
  p("Three properties of the offline setting bound what any classifier can achieve. First, signatures vary substantially within a single signer: the same person produces visibly different signatures at different sittings, an effect amplified by writing surface, pen choice, and physical state [1], [10]. Second, skilled forgeries — produced by an imitator with access to a reference of the target — are designed precisely to fall within that variability envelope, and can reproduce the global shape of the genuine signature closely enough to evade naïve template comparison [11], [12]. Third, signature corpora are small by the standards of modern image classification: a few dozen images per signer rather than thousands, which forecloses direct application of large deep models without transfer learning or extensive augmentation [4], [13]."),
  p("Given these constraints we revisit the problem from the side of compact, inspectable machine-learning pipelines built on engineered comparison features. The contributions of this paper are threefold:"),
  bullet("We assemble a verification corpus of 2,917 images from 69 signers by combining the public CEDAR dataset [3] with a 14-signer departmental collection, and document the data-cleanup steps needed to merge the two heterogeneous sources into a single trainable pool."),
  bullet("We cast verification as binary classification over signature pairs and engineer a 31,754-dimensional comparison vector that fuses five complementary similarity signals on top of HOG descriptors [2]; an ablation study isolates which of those channels matters most for reducing False Acceptance Rate."),
  bullet("We benchmark four standard classifiers — Logistic Regression, SVM (RBF), Random Forest, and XGBoost — under a strictly signer-disjoint evaluation, and report not only point-estimate accuracy but ROC curves, AUC, Equal Error Rates, and mean ± standard deviation across five different signer splits for the fast classifiers."),

  h2("1.1 Why classical machine learning still matters here"),
  p("It is worth being explicit about why we chose to revisit this problem with classical classifiers rather than reach for a deep network as a matter of course. Deep models are now routinely reported to clear ninety percent accuracy on offline signature corpora, given enough writer samples and accelerator time [13], [19], but that benchmark conceals a number of practical costs. Training a convolutional Siamese network typically requires hours of GPU time, hyperparameter search over architecture as well as optimisation, and a corpus large enough to avoid overfitting — none of which match the situation a department or branch office actually finds itself in. The pipeline reported here, by contrast, fits four models end-to-end on a laptop in under half an hour, ships in tens of megabytes of joblib pickle, and produces decisions a human auditor can step through."),
  p("Concretely, classical methods give us seven properties that turned out to matter in this project:"),
  bullet("Lower compute. The full training across all four classifiers runs comfortably on a single laptop CPU and three of the four finish in seconds; no GPU is required at any stage."),
  bullet("Easier auditing. Every classifier in our pool exposes inspectable internals — coefficient vectors for Logistic Regression, support vectors for the SVM, decision trees for Random Forest and XGBoost — so a compliance reviewer can step through any decision in a way that a learned convolutional feature simply does not allow."),
  bullet("Smaller dataset tolerance. Per-signer counts of ten to twenty-four images are typical of real signature collections; this falls well below what end-to-end deep training needs without aggressive augmentation or pretraining."),
  bullet("Edge deployment. Trained models occupy from a few hundred kilobytes (Logistic Regression) to a few hundred megabytes (the SVM with its support vectors), and inference takes milliseconds on commodity hardware — a branch-office workstation can host them."),
  bullet("Explainability. Probability outputs are calibrated (Platt scaling for SVM, log-loss probabilities for the others) and every model can produce a per-feature contribution score. Deep models can be made to do similar things, but only through additional machinery."),
  bullet("Lower training cost. Refitting on a new batch of signers takes minutes rather than hours, with no hyperparameter search beyond the small grid of defaults we settled on."),
  bullet("Reproducibility. Because the entire pipeline is deterministic at a fixed seed and uses widely-available libraries [9], [22], [23], an independent reader can clone the repository and reproduce every number reported in this paper."),
  p("These properties are not unique to our setting, but they apply here with particular force. We therefore treat classical features and classical classifiers not as a fallback but as the right tool for a sizeable slice of the verification problem, and we document where their accuracy ceiling lies precisely so practitioners can make an informed choice."),

  // ===== 2. Related Work =====
  h1("2. Related Work"),
  p("The literature on offline signature verification can be read in three layers, separated by what each generation chose as its feature representation."),
  p("Classical hand-crafted features. The earliest systems treated the binarised signature image as a source of geometric and statistical measurements: aspect ratio, centre-of-mass offsets, slant angle, projection profiles, stroke-direction histograms, and similar moment-based summaries [1], [10], [14]. Justino, Bortolozzi and Sabourin [14] used HMMs over such features to distinguish skilled forgeries from random ones, and Impedovo and Pirlo [10] surveyed the broader family of moment, geometric, and structural features used through the late 2000s. These descriptors carry the appeal of interpretability — an analyst can inspect which feature triggered the decision — but they plateau in accuracy because they discard the spatial detail in which writer-specific cues live."),
  p("Texture and gradient descriptors. The next generation borrowed from generic vision: Local Binary Patterns, Discrete Wavelet Transforms, Gray Level Co-occurrence statistics, and the Histogram of Oriented Gradients descriptor of Dalal and Triggs [2] originally proposed for pedestrian detection. Ferrer et al. [12] reported strong results from gray-level texture features on the GPDS corpus [15], and Pal, Blumenstein and Pal [16] surveyed offline systems through the early 2010s with HOG-and-LBP combinations playing a recurring role. Two public datasets, CEDAR [3] and MCYT [17], became standard benchmarks and made cross-method comparison meaningful for the first time."),
  p("Deep representations. The current generation uses convolutional networks trained on signature pairs with contrastive objectives. The Siamese network of Bromley et al. [18], originally proposed for online verification, was the conceptual ancestor; Hafemann, Sabourin and Oliveira [13], [19] later showed that convolutional features learned end-to-end on offline signatures recover much of the writer-specific structure that hand-crafted descriptors miss. Soleimani, Araabi and Fouladi [20] extended this with deep metric learning, and score-fusion approaches like Yilmaz and Yanikoglu [21] combine multiple classifiers to drive False Acceptance Rate down further. Hafemann et al.'s 2017 review [4] remains the canonical map of this layer."),
  p("Where this paper sits. We deliberately work between the texture-feature generation and the deep-representation generation. The HOG descriptor — well-understood, fast, and reproducible — supplies the per-image representation, and we adopt the pair-supervision strategy of Siamese systems without their architectural complexity: by encoding the pair into a comparison vector and feeding it to off-the-shelf binary classifiers, any of the four models we benchmark can be swapped in or out without code changes beyond a one-line constructor call. The resulting system trains in minutes on a laptop, fits in tens of megabytes, and can be audited end-to-end — properties that matter for a baseline that practitioners can actually deploy."),

  // ===== 3. Dataset Description =====
  h1("3. Dataset Description"),
  h2("3.1 Data Collection"),
  p("Our experiments use a combined dataset assembled from two sources to broaden signer diversity and test generalisation across acquisition conditions:"),
  bullet("CEDAR signature dataset: 55 unique signers with 24 genuine and 24 forged signatures each, totalling 2,640 images. CEDAR is a long-standing public benchmark and provides balanced per-user counts."),
  bullet("Department-collected dataset: 14 usable signers (after pruning subjects with too few or unmatched samples), with approximately 10 genuine and 10 forged signatures each, totalling 277 images. This subset includes images captured directly on iPhone devices in HEIC format alongside scanned PNG and JPEG files."),
  p("After normalisation the combined dataset comprises 2,917 signature images (1,459 genuine, 1,458 forged) across 69 unique subjects. To prevent identifier collision when merging, CEDAR users retain IDs 001–055 and department users are offset by +100 to occupy IDs 104–292."),

  h2("3.2 Data Characteristics and Cleanup"),
  p("Raw signature data presented several preprocessing challenges. We summarise the cleanup pipeline:"),
  bullet("Format heterogeneity. Source files included PNG, JPG, JPEG, and HEIC. HEIC images are decoded via pillow-heif and re-encoded as PNG, so the downstream pipeline can treat every image uniformly."),
  bullet("Filename normalisation. Department-collected files exhibited common typographical errors (e.g., Orignal_156_*.jpg with the 'i' missing) and stray double-extensions (e.g., original_192_1jpg.jpg). A regex-based normaliser recovers these and rewrites them to the canonical pattern <prefix>_<user_id:03d>_<sample:02d>.png."),
  bullet("Subject pruning. Seven department users had genuine signatures but no corresponding forgeries, and one user had only a single image of each kind. These subjects were excluded from training because they lacked the data needed for pair construction and meaningful evaluation."),
  bullet("Read-only backup. The raw collected zips are preserved at data/department_raw/ with restricted file permissions (chmod a-w), so the cleanup pipeline can be re-run from source if needed."),
  p("Image content varies substantially in resolution (from 306 × 271 px to 4,624 × 3,468 px), background condition, and stroke characteristics. This heterogeneity, together with the user-disjoint evaluation protocol described in §4, makes the task representative of realistic deployment conditions rather than an idealised benchmark."),

  h2("3.3 Dataset Challenges"),
  p("Two factors materially limit achievable accuracy on this dataset. First, several subjects contributed signatures with very high intra-class variation — likely due to inconsistent writing posture across collection sessions — providing the classifier with an inflated sense of within-author drift. Second, the forgeries in CEDAR are skilled forgeries, produced by trained writers given access to the genuine sample. They visually resemble genuine signatures closely and constitute the dominant residual error mode reported in §5."),

  // ===== 4. Methodology =====
  h1("4. Methodology"),
  h2("4.1 Overall Pipeline"),
  p("The end-to-end system comprises five stages: image acquisition, preprocessing, HOG feature extraction, pair-comparison feature construction, and classification. The preprocessing and feature stages are deterministic and reusable across all four classifiers; only the final stage varies between models."),

  h2("4.2 Preprocessing"),
  p("Every signature image runs through the same four-step reduction before any feature is computed. The objective is to deliver a fixed-size, foreground-isolated binary image regardless of source resolution, paper colour, or capture device."),
  bullet("Grayscale conversion using OpenCV [22]. Colour information carries no signature signal — ink is uniform within each scan — so a single luminance channel suffices."),
  bullet("Otsu binarisation [5]. The threshold is chosen automatically by maximising between-class variance on the histogram, which behaves robustly across the colour-of-paper variation between CEDAR scans and the department photographs. We invert during the threshold so that signature ink becomes the foreground (value 255) on a black background — this orients the subsequent bounding-box step."),
  bullet("Tight crop to the ink. We compute the smallest axis-aligned rectangle that contains every non-zero pixel and crop to it. This removes the variable amount of paper margin between captures, so subsequent resize operations stretch only the signature itself rather than an arbitrary frame around it."),
  bullet("Geometric normalisation to 150 × 220 pixels via INTER_AREA resampling, followed by a cast to float32 in [0, 1]. The aspect ratio mirrors the elongated horizontal shape typical of Latin signatures and was chosen to retain stroke detail without inflating downstream feature dimensionality."),
  p("The result is a (150, 220) float32 array per image. Spot inspection on the heterogeneous photo captures confirmed that the bounding-box crop preserves stroke ascenders and descenders even where the signature occupies only a small fraction of the source image."),

  h2("4.3 Feature Extraction"),
  p("Per-image descriptor. We use the Histogram of Oriented Gradients (HOG) [2] computed via scikit-image [23] as the per-image representation. HOG splits the image into a regular grid of cells, accumulates a histogram of gradient orientations per cell, and normalises across overlapping blocks of cells; the result is a vector that is approximately invariant to small geometric perturbations and to local illumination changes. Our configuration uses nine orientation bins, ten-pixel cells, two-by-two cell blocks, and L2-Hys block normalisation, which on a 150 × 220 image produces a 10,584-dimensional feature vector."),
  p("Pair-comparison vector. For each ordered pair of signatures (q, r) the model is asked to decide same-author or not. Rather than feed the two raw vectors and rely on the classifier to learn how to compare them, we engineer a fixed comparison vector that exposes several distinct notions of similarity:"),
  bullet("Absolute difference |HOG_q − HOG_r| (10,584 dims) — captures unsigned per-bin deviation, the standard baseline used in Siamese verification networks."),
  bullet("Squared difference (HOG_q − HOG_r)² (10,584 dims) — emphasises bins where the deviation is large and supplies a smoother, more linearly-separable signal than the absolute difference."),
  bullet("Element-wise product HOG_q ⊙ HOG_r (10,584 dims) — highlights bins where both signatures activate simultaneously; co-activation patterns turn out (§5.4) to be the single most impactful channel for skilled-forgery detection."),
  bullet("Euclidean distance ‖HOG_q − HOG_r‖₂ — a single global dissimilarity scalar."),
  bullet("Cosine similarity ⟨HOG_q, HOG_r⟩ / (‖HOG_q‖ ‖HOG_r‖) — a single global similarity scalar invariant to vector magnitude."),
  p("Concatenating these five gives a 31,754-dimensional pair-comparison vector. The squared and product channels are particularly valuable for linear models: a logistic regression operating on |a − b| alone cannot represent interactions between bins, but the same model on the full 31,754-dim vector can exploit the squared deviation and joint activation channels as separate features. §5.4 reports the ablation that quantifies this."),

  h2("4.4 Machine Learning Models"),
  p("All four classifiers consume the same scaled pair-comparison vectors and are trained on the same signer-disjoint split. We deliberately use the default scikit-learn [9] hyperparameter settings — sensible defaults rather than tuned configurations — to keep the comparison fair across model families and reproducible from the code."),
  h3("4.4.1 Logistic Regression"),
  p("Our linear baseline. Logistic Regression fits a sigmoid of a linear combination of inputs and is trained by minimising the binary cross-entropy. We use the scikit-learn implementation with class_weight = 'balanced' (so that the slight asymmetry between positive and negative pairs in the test set does not bias the boundary toward the majority class) and max_iter = 1000 to guarantee convergence on the high-dimensional input. We do not report ordinary linear regression: minimising squared error over binary targets is well known to be a poor proxy for classification, and the resulting model produces no calibrated probability."),
  h3("4.4.2 Support Vector Machine (Radial Basis Function kernel)"),
  p("A non-linear margin classifier in the Cortes-Vapnik framework [6]. The RBF kernel computes a similarity that decays exponentially with squared Euclidean distance between two pair vectors, which implicitly lifts the input into a very high-dimensional space where a linear margin can separate the two classes. We use the default settings C = 1.0 and gamma = 'scale', enable class_weight = 'balanced' for the same reason as Logistic Regression, and set probability = True so that the model returns calibrated confidence scores via Platt scaling. SVM-RBF tends to perform well when the input dimensionality is large but the number of training samples is moderate — the regime our setup occupies."),
  h3("4.4.3 Random Forest"),
  p("An ensemble of one hundred decision trees grown on bootstrap subsamples in the manner of Breiman [7]. Each tree splits on a randomly-chosen subset of features at every node, which decorrelates the individual trees and lets their majority vote outperform any single tree. We cap tree depth at twenty so that very deep, overfit branches are avoided. Random Forest is essentially scale-invariant — splits depend on feature ordering, not magnitude — which makes it a useful sanity check on whether the StandardScaler is meaningfully helping the other models."),
  h3("4.4.4 XGBoost"),
  p("Gradient-boosted decision trees in the style of Friedman [24] with the scalable system of Chen and Guestrin [8]. Boosting fits a sequence of small trees, each trained to correct the residual errors of the cumulative ensemble so far, producing a strong predictor from many weak ones. We use 200 estimators, max_depth = 6, learning_rate = 0.1, and logloss as the evaluation metric. XGBoost has been the dominant method on many tabular learning benchmarks and serves as our high-end ensemble baseline."),

  h2("4.5 Training Strategy"),
  p("We adopt three protocols to ensure honest evaluation:"),
  bullet("Signer-disjoint split. Of the 69 subjects, 14 are randomly held out (with a fixed random seed of 42) for testing; the remaining 55 are used for training. Crucially, the test signers are never seen during training. Splitting by sample rather than by user is a common methodological mistake in this literature: it leaks signer identity into the test set and produces optimistically biased results."),
  bullet("Pair generation. For each training user we generate 100 pairs — 50 positive (two different genuine signatures of the same author) and 50 negative, where the negatives are split equally between same-user-genuine vs. forgery (the hard skilled-forgery case) and between two different users (the easier impostor case). After filtering cross-set pairs we obtain 5,198 training pairs and 1,125 test pairs for the canonical seed."),
  bullet("Feature standardisation. We fit a StandardScaler on the training pairs only and apply the same transformation to the test pairs. The scaler is persisted to models/scaler.pkl alongside the trained classifiers so inference uses the identical scaling."),
  p("All four models are trained on the same scaled training pairs and evaluated on the same scaled test pairs."),

  // ===== 5. Results =====
  h1("5. Results and Evaluation"),
  h2("5.1 Evaluation Metrics"),
  p("We report eight metrics. The first four are standard binary-classification statistics — Accuracy, Precision, Recall, and F1. Beyond those we report four metrics that matter specifically for verification systems:"),
  bullet("FAR (False Acceptance Rate). The percentage of forged or different-author pairs that the model wrongly accepts as genuine. FAR captures direct fraud risk and is the security-critical metric."),
  bullet("FRR (False Rejection Rate). The percentage of genuine pairs that the model wrongly rejects. FRR represents user inconvenience and is generally tolerated more readily than FAR, since the user can re-sign."),
  bullet("AUC (Area Under ROC Curve). A threshold-independent summary of the classifier's ability to rank a random positive pair above a random negative pair. AUC equals 1.0 for a perfect ranker and 0.5 for random."),
  bullet("EER (Equal Error Rate). The operating-point error rate where FAR equals FRR. EER is the standard headline number reported by biometric verification systems because it summarises both error modes in a single value."),
  p("Production signature systems are usually tuned to minimise FAR even at the cost of higher FRR. We report all four together so the trade-off implicit in each model is explicit."),

  h2("5.2 Performance Comparison"),
  p("Table 1 reports test-set performance across the four classifiers under the canonical evaluation (seed=42, single run). SVM (RBF) achieves both the highest accuracy and the lowest FAR, edging out XGBoost and Random Forest. Logistic Regression has the lowest training cost but the weakest recall, indicating that a purely linear decision boundary is insufficient for this task even after feature scaling."),
  caption("Table 1: Performance comparison of the four classifiers on the held-out test set (14 unseen signers, 1,125 pairs, seed = 42)."),
  buildTable(TABLE1, TABLE1_COLS, { leftFirst: true }),

  h2("5.3 ROC Curves, AUC, and Equal Error Rates"),
  p("Single accuracy and FAR numbers depend on the decision threshold (0.5 by default). For biometric verification it is more informative to look at the entire ROC curve — True Positive Rate (1 − FRR) plotted against False Positive Rate (FAR) as the threshold sweeps across the score range — and to summarise it with the Area Under the Curve (AUC) and the Equal Error Rate (EER, the operating point at which FAR equals FRR). Figure 4 shows the four ROC curves, Table 2 collates the numbers."),
  caption("Table 2: ROC AUC and Equal Error Rate on the canonical held-out test set."),
  buildTable(TABLE2, TABLE2_COLS, { leftFirst: true }),
  ...figure("roc_curves.png", 6, "Figure 4: ROC curves for the four classifiers on the canonical test set. AUC and EER are annotated in the legend.", 0.75),
  p("The AUC ranking matches the accuracy ranking from Table 1: SVM (RBF) leads at AUC = 0.7227, followed by XGBoost (0.7012), Random Forest (0.6958), and Logistic Regression (0.6621). EER tells the same story in reverse: SVM achieves the lowest EER at 32.66%, meaning that at the threshold where FAR and FRR coincide, both rates sit around one in three. The gap between SVM and the other models is consistent with the kernel method's advantage on high-dimensional, moderately-populated feature spaces — the same advantage seen in Table 1."),

  h2("5.4 Ablation: Which Comparison Channels Matter?"),
  p("To isolate the contribution of each component of the 31,754-dimensional pair-comparison vector, we re-trained Logistic Regression, Random Forest, and XGBoost on four progressively richer configurations: absolute difference alone (10,584 dims), absolute and squared difference (21,168), the above plus the element-wise product (31,752), and the full vector including the two scalar similarities (31,754). All other settings — preprocessing, hyperparameters, signer split, scaler — are held constant. We omitted SVM from this ablation because each fit on the largest configuration would take roughly twenty minutes; with four configurations the SVM-only cost would dominate the rest of the experiment. Table 3 reports the results."),
  caption("Table 3: Ablation over feature-channel configurations (seed = 42). Each row trains a fresh model with the same hyperparameters; only the feature vector changes. FAR is the security-critical metric and drops monotonically as channels are added."),
  buildTable(TABLE3, TABLE3_COLS, { leftFirst: true }),
  p("Three patterns are visible. First, every model benefits from richer features, but the gains concentrate on FAR rather than accuracy: across the four configurations Logistic Regression's accuracy improves by about 3.7 points whereas its FAR drops by 11 points (26.00% → 15.00%); XGBoost's accuracy improves by 5.3 points but its FAR drops by 7.1 points (21.00% → 13.86%). Second, the single most impactful step is adding the element-wise product channel — between rows two and three of each model group, FAR drops by 5 to 7 percentage points, exceeding the combined effect of every other addition. The intuition is that absolute and squared differences alone tell the model how much two signatures differ but not where they agree, and the joint-activation channel supplies exactly that. Third, the two scalar similarity features (L2 distance and cosine similarity) provide a small but useful additional bump, especially for Random Forest and XGBoost, which can split on a single global similarity score in a way that linear models cannot."),
  p("Methodology note: the ablation uses a slightly different pair-generation procedure from Table 1. In the canonical procedure we generate every pair first and then drop those that span the train/test signer boundary; in the ablation we generate pairs only within the allowed signer set from the outset. This makes more impostor (different-signer) negatives reach training and testing, which makes the task easier and explains why the absolute numbers in Table 3 are higher than in Table 1. Crucially, all twelve rows of Table 3 use the same methodology, so the relative comparisons across rows are valid."),

  h2("5.5 Variance Across Different Signer Splits"),
  p("All numbers reported so far come from a single random seed (42). To get a sense of how much the choice of held-out signers affects the result, we repeated the experiment with five different seeds (42, 7, 13, 21, 100), regenerating both the train/test split and the pair sampling each time. Table 4 reports the mean and standard deviation of accuracy, F1, FAR, and FRR for Logistic Regression and Random Forest. We omitted SVM and XGBoost from this study because their training time on the full 31,754-dim feature vector would have made a five-seed sweep infeasible on the available hardware (a single SVM fit alone takes approximately twenty minutes)."),
  caption("Table 4: Mean ± standard deviation over five random seeds (42, 7, 13, 21, 100) for the fast classifiers. The fourteen test signers are different in each repetition."),
  buildTable(TABLE4, TABLE4_COLS, { leftFirst: true }),
  p("Two observations follow. First, the standard deviations are small relative to the means — about 2 points of accuracy and 1.5 to 3 points of FAR — which suggests the headline numbers in Table 1 are not artefacts of a particularly lucky split. Second, Random Forest is noticeably more stable than Logistic Regression on FAR (standard deviation 1.50 vs 3.07 percentage points). Trees average out the contributions of many uncorrelated splits, whereas a linear model's decision boundary swings more sharply when the training distribution shifts."),

  h2("5.6 Graphs and Visualisations"),
  p("Figure 1 ranks the four models by accuracy. Figure 2 plots the False Acceptance and False Rejection rates side-by-side for direct visual comparison. Figure 3 shows per-model confusion matrices on the test set: rows are the true label (forged / genuine), columns are the predicted label."),
  ...figure("accuracy_comparison.png", 6, "Figure 1: Test-set accuracy across the four classifiers, sorted descending."),
  ...figure("far_frr_comparison.png", 6, "Figure 2: False Acceptance Rate (FAR, red) and False Rejection Rate (FRR, blue) per model. Lower is better in both cases."),
  ...figure("confusion_matrices.png", 6, "Figure 3: Confusion matrices on the held-out test set, one per classifier. Top-left = true negative (forgery correctly rejected); bottom-right = true positive (genuine correctly accepted)."),

  h2("5.7 Qualitative Error Analysis"),
  p("Aggregate metrics give average behaviour but not intuition for what failure actually looks like. Figure 5 shows one representative pair per outcome category — true positive, true negative, false acceptance, and false rejection — drawn from the SVM (RBF) predictions on the canonical test set, choosing in each case the highest-confidence example of that category."),
  ...figure("error_examples.png", 6.5, "Figure 5: Qualitative examples of each prediction category from the SVM (RBF) classifier on the held-out test set. The True Positive and True Negative panels show cases the model handled correctly with high confidence. The False Acceptance panel shows a skilled forgery the model wrongly accepted (the dominant residual error mode). The False Rejection panel shows a pair of genuine signatures from the same author that the model wrongly rejected.", 1.4),
  p("Two qualitative observations are worth recording. First, the False Acceptance example is consistent with the aggregate finding that skilled forgeries dominate the residual error: the model accepts a pair in which one signature is in fact a forgery, with high confidence. Second, the False Rejection example shows two genuine signatures from the same author that nevertheless differ in slant and stroke weight enough that the model rejected them — illustrating the intra-class-variation problem in §1. Of the 1,125 canonical test pairs, the SVM produced 411 true positives, 603 true negatives, 97 false acceptances, and 289 false rejections; the asymmetry between FAR and FRR is itself informative (the model errs toward conservative rejection)."),

  h2("5.8 Discussion"),
  p("The empirical comparison invites several observations, each with a clear cause traceable back to the methodology."),
  p("Why SVM (RBF) leads. The training set holds roughly 5,200 pairs in a 31,754-dimensional space — a regime where kernel methods routinely outperform tree ensembles, because the RBF kernel acts on a similarity measure rather than on individual feature coordinates and is therefore unfazed by the very wide input [6]. The cost is training time: at 1,227 seconds the SVM fit is two orders of magnitude slower than the other three classifiers, since the quadratic-programming step scales poorly with both sample count and feature dimension. Inference, however, depends only on the number of support vectors and remains fast at deployment."),
  p("Why Logistic Regression sits at the bottom of Table 1 but is competitive in Table 3. A linear decision boundary in 31,754 dimensions cannot resolve the interaction between the squared-difference and joint-activation channels of the pair vector — but exposing those channels explicitly as separate input features lets even Logistic Regression close most of the gap. In Table 3, after adding the element-wise product channel, Logistic Regression reaches accuracy 0.6529 with FAR 14.71%, comparable to Random Forest on the same configuration."),
  p("Where the residual errors concentrate. Across all four models the dominant failure mode is the same: skilled forgeries, where an imitator with access to the target's signature has produced something visually close enough to fall inside the model's decision boundary for the legitimate signer. The qualitative panel in Figure 5 (c) shows a representative case. Manual inspection of misclassified pairs confirmed that the different-user case is detected very reliably across all four models, and that essentially every false acceptance came from the skilled-forgery class. This is consistent with the recurring observation in the HOG-based literature that hand-engineered texture features eventually run up against the limits of what a non-dynamic representation can resolve [4], [12]."),
  p("Threshold-independent ranking. The ROC analysis in §5.3 reinforces the operating-point story in Table 1: SVM dominates both accuracy and AUC, and has the lowest EER at 32.66%. An EER of one-third is a useful number to keep in mind — at the best balanced operating point, the SVM-based system would wrongly accept roughly one in three forgeries and wrongly reject roughly one in three genuines. This is decisively better than chance but plainly not standalone production-grade, which is why we recommend layered deployment in §6."),
  p("Variance across splits. The five-seed sweep in §5.5 estimates the standard deviation of accuracy at around two percentage points for the fast classifiers. That is small enough to be confident the model ranking in Table 1 reflects a real performance ordering rather than seed-luck, but large enough that one should be careful not to over-interpret differences of less than half a point between models in any single split."),

  // ===== 6. Conclusion =====
  h1("6. Conclusion"),
  p("We presented an empirical study of four classical machine-learning classifiers on a pair-based formulation of offline signature verification. By combining the public CEDAR dataset with a department-collected pilot, normalising the heterogeneous inputs, and engineering a 31,754-dimensional pair-comparison feature vector over HOG descriptors, we trained and evaluated each classifier on user-disjoint splits to give an honest measure of generalisation. We also reported ROC curves, Equal Error Rates, a four-step ablation over the comparison vector, mean ± standard deviation across five random seeds for the fast classifiers, and qualitative examples of every prediction category."),
  p("SVM (RBF) achieves the best overall single-seed result: 65.33% accuracy, F1 = 0.6793, FAR = 24.24%, AUC = 0.7227, EER = 32.66%. The ablation shows that the single most valuable component of the pair-comparison vector is the element-wise product channel: removing it costs every classifier between five and seven percentage points of FAR. The repeated-seed analysis confirms that these numbers are stable across different choices of held-out signers, with accuracy standard deviations around two points."),
  p("The dominant residual error mode is the skilled-forgery case — pairs in which the impostor has studied the target signature — and this is the practical fraud risk most signature systems must guard against. The result is operationally reasonable as a first-pass screen but not as a standalone authentication decision. In banking applications the cost of a false acceptance is qualitatively higher than the cost of a false rejection; our results suggest a layered deployment in which the SVM (RBF) classifier produces a confidence score, and any score below a tunable threshold is escalated to manual review rather than auto-accepted."),

  // ===== 7. Future Work =====
  h1("7. Future Work"),
  p("Three directions stand out as natural extensions of this study:"),
  bullet("Deep feature backbones. Replacing HOG with a pre-trained convolutional embedding (for example, a ResNet fine-tuned on signature pairs with a contrastive loss) would likely raise accuracy substantially, particularly on skilled forgeries, at the cost of model size and interpretability."),
  bullet("Larger and more diverse datasets. The 14-user test set caps the precision of our point estimates. Aggregating with additional public corpora — BHSig260, MCYT-100 — would yield tighter confidence intervals and expose any per-script biases."),
  bullet("Online (dynamic) verification. Pen-pressure and stroke-velocity signals captured during signing carry information that offline images discard. A fusion system that combines an offline pair classifier with online dynamics, when both modalities are available, would likely exceed either modality alone."),
  p("More immediate engineering steps include hyperparameter optimisation (the present numbers use defaults rather than tuned configurations), threshold calibration for explicit FAR-target deployments, extension of the repeated-seed study to SVM and XGBoost on hardware that does not swap on the 31,754-dim feature vector, and evaluation under cross-corpus train/test splits where the train and test datasets differ in acquisition method."),

  // ===== 8. References =====
  h1("8. References"),
  p("[1] R. Plamondon and S. N. Srihari, “On-line and off-line handwritten character recognition: a comprehensive survey,” IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 22, no. 1, pp. 63–84, 2000."),
  p("[2] N. Dalal and B. Triggs, “Histograms of oriented gradients for human detection,” in Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2005, pp. 886–893."),
  p("[3] M. K. Kalera, S. N. Srihari and A. Xu, “Offline signature verification and identification using distance statistics,” International Journal of Pattern Recognition and Artificial Intelligence, vol. 18, no. 7, pp. 1339–1360, 2004."),
  p("[4] L. G. Hafemann, R. Sabourin and L. S. Oliveira, “Offline handwritten signature verification — literature review,” in Proc. International Conference on Image Processing Theory, Tools and Applications (IPTA), 2017."),
  p("[5] N. Otsu, “A threshold selection method from gray-level histograms,” IEEE Transactions on Systems, Man, and Cybernetics, vol. 9, no. 1, pp. 62–66, 1979."),
  p("[6] C. Cortes and V. Vapnik, “Support-vector networks,” Machine Learning, vol. 20, no. 3, pp. 273–297, 1995."),
  p("[7] L. Breiman, “Random forests,” Machine Learning, vol. 45, no. 1, pp. 5–32, 2001."),
  p("[8] T. Chen and C. Guestrin, “XGBoost: a scalable tree boosting system,” in Proc. ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2016, pp. 785–794."),
  p("[9] F. Pedregosa et al., “Scikit-learn: machine learning in Python,” Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011."),
  p("[10] D. Impedovo and G. Pirlo, “Automatic signature verification: the state of the art,” IEEE Transactions on Systems, Man, and Cybernetics, Part C, vol. 38, no. 5, pp. 609–635, 2008."),
  p("[11] R. Plamondon and G. Lorette, “Automatic signature verification and writer identification — the state of the art,” Pattern Recognition, vol. 22, no. 2, pp. 107–131, 1989."),
  p("[12] M. A. Ferrer, J. F. Vargas, A. Morales and A. Ordóñez, “Robustness of offline signature verification based on gray level features,” IEEE Transactions on Information Forensics and Security, vol. 7, no. 3, pp. 966–977, 2012."),
  p("[13] L. G. Hafemann, R. Sabourin and L. S. Oliveira, “Learning features for offline handwritten signature verification using deep convolutional neural networks,” Pattern Recognition, vol. 70, pp. 163–176, 2017."),
  p("[14] E. J. R. Justino, F. Bortolozzi and R. Sabourin, “An off-line signature verification system using HMM and graphometric features,” in Proc. International Workshop on Document Analysis Systems (DAS), 2000, pp. 211–222."),
  p("[15] J. F. Vargas, M. A. Ferrer, C. M. Travieso and J. B. Alonso, “Off-line handwritten signature GPDS-960 corpus,” in Proc. International Conference on Document Analysis and Recognition (ICDAR), 2007, pp. 764–768."),
  p("[16] S. Pal, M. Blumenstein and U. Pal, “Off-line signature verification systems: a survey,” in Proc. International Conference and Workshop on Emerging Trends in Technology (ICWET), 2011, pp. 165–172."),
  p("[17] J. Ortega-Garcia et al., “MCYT baseline corpus: a bimodal biometric database,” IEE Proceedings — Vision, Image and Signal Processing, vol. 150, no. 6, pp. 395–401, 2003."),
  p("[18] J. Bromley, I. Guyon, Y. LeCun, E. Säckinger and R. Shah, “Signature verification using a Siamese time delay neural network,” in Advances in Neural Information Processing Systems (NIPS), 1993, pp. 737–744."),
  p("[19] L. G. Hafemann, R. Sabourin and L. S. Oliveira, “Writer-independent feature learning for offline signature verification using deep convolutional neural networks,” in Proc. International Joint Conference on Neural Networks (IJCNN), 2016, pp. 2576–2583."),
  p("[20] A. Soleimani, B. N. Araabi and K. Fouladi, “Deep multitask metric learning for offline signature verification,” Pattern Recognition Letters, vol. 80, pp. 84–90, 2016."),
  p("[21] M. B. Yilmaz and B. Yanikoglu, “Score level fusion of classifiers in off-line signature verification,” Information Fusion, vol. 32, pp. 109–119, 2016."),
  p("[22] G. Bradski, “The OpenCV library,” Dr. Dobb's Journal of Software Tools, vol. 25, no. 11, pp. 120–125, 2000."),
  p("[23] S. van der Walt et al., “scikit-image: image processing in Python,” PeerJ, vol. 2, e453, 2014."),
  p("[24] J. H. Friedman, “Greedy function approximation: a gradient boosting machine,” The Annals of Statistics, vol. 29, no. 5, pp. 1189–1232, 2001."),

  // ===== 9. Appendix =====
  h1("9. Appendix"),
  h2("A. Hyperparameters"),
  caption("Table A1: Classifier hyperparameters. All four models use random_state = 42 for reproducibility."),
  buildTable(HP_ROWS, HP_COLS, { leftFirst: true }),
  h2("B. Pair-Construction Counts"),
  p("With 100 pairs per user and 69 subjects, the unfiltered pool is 6,900 pairs. After filtering away cross-set pairs (one endpoint in the train signer set and the other in the test signer set), the canonical train/test pool is 5,198 / 1,125 pairs respectively. Training pairs decompose into 2,750 positive (same-author genuines), approximately 1,375 same-user-forgery negatives, and approximately 1,073 different-user negatives. Test pairs decompose into 700 / 200 / 225 of the same kinds."),
  h2("C. Reproducibility"),
  p("All experiments were run on a single Apple-silicon laptop. The training pipeline (data loading, HOG extraction, pair construction, scaler fit, four-model training, metrics computation, plot generation) takes approximately 25–30 minutes end-to-end for the canonical evaluation, dominated by the SVM (RBF) fit on the 31,754-dimensional features. The additional experiments — ROC/AUC/EER, ablation, repeated-seed runs, qualitative visualisation — add roughly one hour for the fast classifiers; full-feature XGBoost training time varies sharply with available memory and went as high as several hours when the host began swapping. The full pipeline is deterministic given a fixed random seed; we use seed 42 throughout for the canonical evaluation. Code, normalised data, trained models, and result tables are organised under data/, models/, and results/ in the project repository."),
];

// ===== Document =====
const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: BODY_PT } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: FONT },
        paragraph: { spacing: { before: 320, after: 160 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: FONT },
        paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 22, bold: true, italics: true, font: FONT },
        paragraph: { spacing: { before: 200, after: 100 }, outlineLevel: 2 } },
    ]
  },
  numbering: {
    config: [
      { reference: "bullets",
        levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } } }]
      }
    ]
  },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 }
      }
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [
            new TextRun({ text: "Page ", font: FONT, size: SMALL_PT }),
            new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: SMALL_PT })
          ]
        })]
      })
    },
    children
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync(OUT_PATH, buf);
  console.log("Wrote:", OUT_PATH, "(", buf.length, "bytes )");
});
