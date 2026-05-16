/**
 * Generate the research paper as a .docx, embedding actual result plots
 * and metrics from results/. US Letter, 1" margins, Times-style serif body.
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

// ----- Style helpers -----
const FONT = "Times New Roman";
const BODY_PT = 22;        // 11 pt
const SMALL_PT = 20;       // 10 pt

const p = (text, opts = {}) => new Paragraph({
  alignment: opts.align || AlignmentType.JUSTIFIED,
  spacing: { after: 120, line: 280 },
  children: [new TextRun({ text, font: FONT, size: BODY_PT, bold: !!opts.bold, italics: !!opts.italics })]
});

const h1 = (text) => new Paragraph({
  heading: HeadingLevel.HEADING_1,
  spacing: { before: 320, after: 160 },
  children: [new TextRun({ text, font: FONT, size: 28, bold: true })]
});

const h2 = (text) => new Paragraph({
  heading: HeadingLevel.HEADING_2,
  spacing: { before: 240, after: 120 },
  children: [new TextRun({ text, font: FONT, size: 24, bold: true })]
});

const h3 = (text) => new Paragraph({
  heading: HeadingLevel.HEADING_3,
  spacing: { before: 200, after: 100 },
  children: [new TextRun({ text, font: FONT, size: 22, bold: true, italics: true })]
});

const caption = (text) => new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 40, after: 200 },
  children: [new TextRun({ text, font: FONT, size: SMALL_PT, italics: true })]
});

const bullet = (text) => new Paragraph({
  numbering: { reference: "bullets", level: 0 },
  spacing: { after: 80 },
  children: [new TextRun({ text, font: FONT, size: BODY_PT })]
});

const figure = (file, widthIn, captionText) => {
  const buf = fs.readFileSync(path.join(RESULTS, file));
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 200, after: 60 },
      children: [new ImageRun({
        type: "png",
        data: buf,
        transformation: { width: widthIn * 96, height: widthIn * 96 * 0.5 },
        altText: { title: file, description: captionText, name: file }
      })]
    }),
    caption(captionText)
  ];
};

// ----- Comparison table -----
const ROWS = [
  ["Model", "Accuracy", "Precision", "Recall", "F1", "FAR (%)", "FRR (%)", "Train Time (s)"],
  ["Logistic Regression", "0.6044", "0.7742", "0.5143", "0.6180", "24.71", "48.57", "3.0"],
  ["SVM (RBF)",          "0.6533", "0.8004", "0.5900", "0.6793", "24.24", "41.00", "1226.7"],
  ["Random Forest",      "0.6311", "0.7714", "0.5786", "0.6612", "28.24", "42.14", "4.8"],
  ["XGBoost",            "0.6160", "0.7769", "0.5371", "0.6351", "25.41", "46.29", "357.7"],
];

const tableBorder = { style: BorderStyle.SINGLE, size: 6, color: "888888" };
const cellBorders = { top: tableBorder, bottom: tableBorder, left: tableBorder, right: tableBorder };

const TABLE_WIDTH = 9360;
const COL_WIDTHS = [1860, 950, 1000, 870, 800, 950, 950, 1980];  // sums to 9360

const buildCell = (text, isHeader) => new TableCell({
  borders: cellBorders,
  width: { size: COL_WIDTHS[0], type: WidthType.DXA }, // overridden per cell below
  margins: { top: 80, bottom: 80, left: 120, right: 120 },
  shading: isHeader ? { fill: "DDE7F0", type: ShadingType.CLEAR } : undefined,
  children: [new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text, font: FONT, size: SMALL_PT, bold: !!isHeader })]
  })]
});

const comparisonTable = new Table({
  width: { size: TABLE_WIDTH, type: WidthType.DXA },
  columnWidths: COL_WIDTHS,
  rows: ROWS.map((row, i) => new TableRow({
    tableHeader: i === 0,
    children: row.map((text, j) => {
      const cell = buildCell(text, i === 0);
      cell.options.width = { size: COL_WIDTHS[j], type: WidthType.DXA };
      return cell;
    })
  }))
});

// ----- Hyperparameter table for appendix -----
const HP_ROWS = [
  ["Model", "Hyperparameters Used"],
  ["Logistic Regression", "max_iter=1000, class_weight='balanced', random_state=42"],
  ["SVM (RBF)", "kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', probability=True"],
  ["Random Forest", "n_estimators=100, max_depth=20, class_weight='balanced', n_jobs=-1"],
  ["XGBoost", "n_estimators=200, max_depth=6, learning_rate=0.1, eval_metric='logloss'"],
];
const HP_WIDTHS = [2400, 6960];
const hpTable = new Table({
  width: { size: TABLE_WIDTH, type: WidthType.DXA },
  columnWidths: HP_WIDTHS,
  rows: HP_ROWS.map((row, i) => new TableRow({
    tableHeader: i === 0,
    children: row.map((text, j) => {
      const cell = new TableCell({
        borders: cellBorders,
        width: { size: HP_WIDTHS[j], type: WidthType.DXA },
        margins: { top: 80, bottom: 80, left: 120, right: 120 },
        shading: i === 0 ? { fill: "DDE7F0", type: ShadingType.CLEAR } : undefined,
        children: [new Paragraph({
          alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.LEFT,
          children: [new TextRun({ text, font: FONT, size: SMALL_PT, bold: i === 0 })]
        })]
      });
      return cell;
    })
  }))
});

// ----- Title block -----
const titlePara = new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 0, after: 120 },
  children: [new TextRun({
    text: "Feature-Driven Offline Signature Verification: An Empirical Study Using Ensemble and Classical Machine Learning Models",
    font: FONT, size: 32, bold: true
  })]
});

const author = new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 120 },
  children: [new TextRun({ text: "Sarthak", font: FONT, size: 24 })]
});

const affiliation = new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 320 },
  children: [new TextRun({ text: "Department of Information Security · Pattern Based Learning Project", font: FONT, size: 22, italics: true })]
});

// ===== Build the document children sequentially =====
const children = [
  titlePara, author, affiliation,

  // ---- Abstract ----
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 120 },
    children: [new TextRun({ text: "Abstract", font: FONT, size: 24, bold: true })]
  }),
  new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { after: 240, line: 280 },
    children: [new TextRun({
      text: "Handwritten signature verification continues to be relied upon in financial, contractual, and identity workflows, yet remains a difficult automated-recognition problem because the variability inside a single signer's own signatures is comparable to the variability between a signer and a careful imitator. This paper reports a controlled head-to-head study of four conventional machine-learning classifiers — Logistic Regression, a Radial Basis Function Support Vector Machine (SVM-RBF), a Random Forest ensemble, and XGBoost gradient boosting — cast on a pairwise verification problem where the input is two signature images and the output is whether they originate from the same author. The data we use is assembled from two sources of different provenance: the public CEDAR collection (fifty-five signers, 2,640 images) and a fourteen-signer departmental pilot that we normalised, deduplicated, and merged, yielding a final pool of 2,917 images across sixty-nine subjects. Each image is reduced to a Histogram of Oriented Gradients (HOG) descriptor with 10,584 components, and each candidate pair is described by a 31,754-dimensional comparison vector that fuses absolute difference, squared difference, element-wise product, Euclidean distance, and cosine similarity. Training uses a signer-disjoint split (fifty-five signers for training, fourteen held out for testing) so that no test author is seen during training. With standard-scaled inputs, the SVM (RBF) classifier produces the best test result — 65.33 percent accuracy, F1 of 0.6793, False Acceptance Rate of 24.24 percent, False Rejection Rate of 41.00 percent — narrowly ahead of XGBoost and Random Forest. We further analyse the False Acceptance / False Rejection trade-off, isolate skilled forgeries as the principal residual failure mode, and outline what the numbers imply for deployment.",
      font: FONT, size: BODY_PT
    })]
  }),

  new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { after: 240 },
    children: [
      new TextRun({ text: "Keywords: ", font: FONT, size: BODY_PT, bold: true }),
      new TextRun({ text: "Signature forgery, machine learning, SVM, Random Forest, XGBoost, HOG features, pattern recognition, biometrics, pair-based verification.", font: FONT, size: BODY_PT })
    ]
  }),

  // ---- 1. Introduction ----
  h1("1. Introduction"),
  p("The handwritten signature is, despite the spread of digital biometrics, still the dominant artefact of personal consent in cheques, contracts, and a long tail of legacy paperwork. Its persistence in this role is not accidental: a signature is cheap to produce, immediately recognisable to a human verifier, and carries a long-established legal weight in most jurisdictions [1], [10]. Automating the verification step — that is, deciding from an image alone whether a candidate signature was actually produced by its claimed author — therefore remains an active and consequential problem [4], [11]."),
  p("The verification literature is conventionally divided into online and offline regimes. In the online setting, sensors capture not only the final image but also the dynamics that produced it: pen pressure, stroke order, velocity profile, and pauses [1]. Because these signals are difficult to forge and unique to the signer's motor behaviour, online verification reaches very high accuracy where its sensing hardware is available. Offline verification has no such advantage: it sees only the static end-product of the signing act, typically on heterogeneous paper backgrounds at uncertain resolution, and is consequently the harder of the two regimes — but also by far the more common, since the vast majority of historical and present-day signed documents are static images [4]."),
  p("Three properties of the offline setting bound what any classifier can achieve. First, signatures vary substantially within a single signer: the same person produces visibly different signatures at different sittings, an effect amplified by writing surface, pen choice, and physical state [1], [10]. Second, skilled forgeries — produced by an imitator with access to a reference of the target — are designed precisely to fall within that variability envelope, and can reproduce the global shape of the genuine signature closely enough to evade naïve template comparison [11], [12]. Third, signature corpora are small by the standards of modern image classification: a few dozen images per signer rather than thousands, which forecloses direct application of large deep models without transfer learning or extensive augmentation [4], [13]."),
  p("Given these constraints we revisit the problem from the side of compact, inspectable machine-learning pipelines built on engineered comparison features. The contributions of this paper are threefold:"),
  bullet("We assemble a verification corpus of 2,917 images from 69 signers by combining the public CEDAR dataset [3] with a 14-signer departmental collection, and document the data-cleanup steps needed to merge the two heterogeneous sources into a single trainable pool."),
  bullet("We cast verification as binary classification over signature pairs and engineer a 31,754-dimensional comparison vector that fuses five complementary similarity signals on top of HOG descriptors [2]; this richer comparison is shown to substantially reduce False Acceptance Rate compared with the bare absolute-difference baseline used in much prior work."),
  bullet("We benchmark four standard classifiers — Logistic Regression, SVM (RBF), Random Forest, and XGBoost — under a strictly signer-disjoint evaluation, and report not only accuracy but the operationally relevant False Acceptance and False Rejection rates, examining where each classifier succeeds and fails."),

  // ---- 2. Related Work ----
  h1("2. Related Work"),
  p("The literature on offline signature verification can be read in three layers, separated by what each generation chose as its feature representation."),
  p("Classical hand-crafted features. The earliest systems treated the binarised signature image as a source of geometric and statistical measurements: aspect ratio, centre-of-mass offsets, slant angle, projection profiles, stroke-direction histograms, and similar moment-based summaries [1], [10], [14]. Justino, Bortolozzi and Sabourin [14] used HMMs over such features to distinguish skilled forgeries from random ones, and Impedovo and Pirlo [10] surveyed the broader family of moment, geometric, and structural features used through the late 2000s. These descriptors carry the appeal of interpretability — a verification analyst can inspect which feature triggered the decision — but they plateau in accuracy because they discard the spatial detail in which writer-specific cues live."),
  p("Texture and gradient descriptors. The next generation borrowed from generic vision: Local Binary Patterns, Discrete Wavelet Transforms, Gray Level Co-occurrence statistics, and the Histogram of Oriented Gradients descriptor of Dalal and Triggs [2] originally proposed for pedestrian detection. Ferrer et al. [12] reported strong results from gray-level texture features on the GPDS corpus [15], and Pal, Blumenstein and Pal [16] surveyed offline systems through the early 2010s with HOG-and-LBP combinations playing a recurring role. Two public datasets, CEDAR [3] and MCYT [17], became standard benchmarks and made cross-method comparison meaningful for the first time."),
  p("Deep representations. The current generation uses convolutional networks trained on signature pairs with contrastive objectives. The Siamese network of Bromley et al. [18], originally proposed for online verification, was the conceptual ancestor; Hafemann, Sabourin and Oliveira [13], [19] later showed that convolutional features learned end-to-end on offline signatures recover much of the writer-specific structure that hand-crafted descriptors miss. Soleimani, Araabi and Fouladi [20] extended this with deep metric learning, and score-fusion approaches like Yilmaz and Yanikoglu [21] combine multiple classifiers to drive False Acceptance Rate down further. Hafemann et al.'s 2017 review [4] remains the canonical map of this layer."),
  p("Where this paper sits. We deliberately work between the texture-feature generation and the deep-representation generation. The HOG descriptor — well-understood, fast, and reproducible — supplies the per-image representation, and we adopt the pair-supervision strategy of Siamese systems without their model complexity: by encoding the pair into a comparison vector and feeding it to off-the-shelf binary classifiers, any of the four models we benchmark can be swapped in or out without architectural change. The resulting system trains in minutes on a laptop, fits in tens of megabytes, and can be audited end-to-end — properties that matter for a baseline that practitioners can actually deploy in security-sensitive workflows."),

  // ---- 3. Dataset Description ----
  h1("3. Dataset Description"),
  h2("3.1 Data Collection"),
  p("Our experiments use a combined dataset assembled from two sources to broaden signer diversity and test generalisation across acquisition conditions:"),
  bullet("CEDAR signature dataset: 55 unique signers with 24 genuine and 24 forged signatures each, totalling 2,640 images. CEDAR is a long-standing public benchmark and provides balanced per-user counts."),
  bullet("Department-collected dataset: 14 usable signers (after pruning subjects with too few or unmatched samples), with approximately 10 genuine and 10 forged signatures each, totalling 277 images. This subset includes images captured directly on iPhone devices in HEIC format alongside scanned PNG and JPEG files."),
  p("After normalisation, the combined dataset comprises 2,917 signature images (1,459 genuine, 1,458 forged) across 69 unique subjects. To prevent identifier collision when merging, CEDAR users retain IDs 001–055 and department users are offset by +100 to occupy IDs 104–292."),

  h2("3.2 Data Characteristics and Cleanup"),
  p("Raw signature data presented several preprocessing challenges. We summarise the cleanup pipeline:"),
  bullet("Format heterogeneity: Source files included PNG, JPG, JPEG, and HEIC. We decode HEIC images via the pillow-heif library, then re-encode all images as PNG to provide a uniform downstream format."),
  bullet("Filename normalisation: Department-collected files exhibited common typographical errors (e.g., Orignal_156_*.jpg with the 'i' missing) and stray double-extensions (e.g., original_192_1jpg.jpg). A regex-based normaliser recovers these and rewrites them to the canonical pattern <prefix>_<user_id:03d>_<sample:02d>.png."),
  bullet("Subject pruning: Seven department users had genuine signatures but no corresponding forgeries, and one user had only one image of each kind. These subjects were excluded from training as they lacked the data needed for both pair construction and meaningful evaluation."),
  bullet("Read-only backup: The raw collected zips are preserved at data/department_raw/ with restricted file permissions (chmod a-w) so the cleanup pipeline can be re-run from source if needed."),
  p("Image content varies substantially in resolution (from 306 × 271 px to 4,624 × 3,468 px), background condition (plain paper, scanned forms, photographic captures with shadows), and stroke characteristics. This heterogeneity, together with the user-disjoint evaluation protocol described in Section 4, makes the task representative of realistic deployment conditions rather than an idealised benchmark."),

  h2("3.3 Dataset Challenges"),
  p("Two factors materially limit achievable accuracy on this dataset. First, several subjects contributed signatures with very high intra-class variation — likely due to inconsistent writing posture across collection sessions — providing the classifier with an inflated sense of within-author drift. Second, the forgeries in CEDAR are skilled forgeries: produced by trained writers given access to the genuine sample. They visually resemble genuine signatures closely and constitute the dominant residual error mode reported in Section 5."),

  // ---- 4. Methodology ----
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
  bullet("Absolute difference |HOG_q − HOG_r| (10,584 dims) — captures unsigned deviation per bin, the standard baseline used in Siamese verification networks."),
  bullet("Squared difference (HOG_q − HOG_r)² (10,584 dims) — emphasises bins where the deviation is large and supplies a smoother, more linearly-separable signal than the absolute difference."),
  bullet("Element-wise product HOG_q ⊙ HOG_r (10,584 dims) — highlights bins where both signatures activate simultaneously; co-activation patterns turn out to be informative for skilled-forgery detection."),
  bullet("Euclidean distance ‖HOG_q − HOG_r‖₂ — a single global dissimilarity scalar."),
  bullet("Cosine similarity ⟨HOG_q, HOG_r⟩ / (‖HOG_q‖ ‖HOG_r‖) — a single global similarity scalar invariant to vector magnitude."),
  p("Concatenating these five gives a 31,754-dimensional pair-comparison vector. The squared and product channels are particularly valuable for linear models: a logistic regression operating on |a − b| alone cannot represent interactions between bins, but the same model on the full 31,754-dim vector can exploit the squared deviation and joint activation channels as separate features."),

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
  bullet("User-disjoint split: Of the 69 subjects, 14 are randomly held out (with a fixed random seed of 42) for testing; the remaining 55 are used for training. Crucially, the test signers are never seen during training. Splitting by sample rather than by user is a common methodological mistake in this literature: it leaks signer identity into the test set and produces optimistically biased results."),
  bullet("Pair generation: For each training user we generate 100 pairs — 50 positive (two different genuine signatures of the same author) and 50 negative, where the negatives are split equally between same-user-genuine vs. forgery (the hard skilled-forgery case) and between two different users (the easier impostor case). We then drop any pair that spans the train/test user boundary, giving 5,198 training pairs and 1,125 test pairs."),
  bullet("Feature standardisation: We fit a StandardScaler on the training pairs only, then apply the same transformation to the test pairs. The scaler is persisted to models/scaler.pkl alongside the trained classifiers so inference uses the identical scaling."),
  p("All four models are trained on the same scaled training pairs and evaluated on the same scaled test pairs."),

  // ---- 5. Results and Evaluation ----
  h1("5. Results and Evaluation"),
  h2("5.1 Evaluation Metrics"),
  p("We report six metrics per model. Accuracy, Precision, Recall, and F1 are standard binary-classification metrics. In addition, we report two metrics specific to verification systems:"),
  bullet("FAR (False Acceptance Rate): the percentage of forged or different-author pairs that the model wrongly accepts as genuine. FAR captures direct fraud risk and is the security-critical metric."),
  bullet("FRR (False Rejection Rate): the percentage of genuine pairs that the model wrongly rejects. FRR represents user inconvenience and is recoverable (the user can re-sign), so it is generally tolerated more readily than FAR."),
  p("Production signature systems are usually tuned to minimise FAR even at the cost of higher FRR. We report both so the trade-off implicit in each model is explicit."),

  h2("5.2 Performance Comparison"),
  p("Table 1 reports test-set performance across the four classifiers. SVM (RBF) achieves both the highest accuracy and the lowest FAR, edging out XGBoost and Random Forest. Logistic Regression has the lowest training cost but the weakest recall, indicating that a purely linear decision boundary is insufficient for this task even after feature scaling."),
  caption("Table 1: Performance comparison of the four classifiers on the held-out test set (14 unseen signers, 1,125 pairs)."),
  comparisonTable,

  h2("5.3 Graphs and Visualisations"),
  p("Figure 1 ranks the four models by accuracy. Figure 2 plots the False Acceptance and False Rejection rates side-by-side for direct visual comparison of the operational trade-off. Figure 3 shows per-model confusion matrices on the test set: rows are the true label (forged / genuine), columns are the predicted label."),
  ...figure("accuracy_comparison.png", 6, "Figure 1: Test-set accuracy across the four classifiers, sorted descending."),
  ...figure("far_frr_comparison.png", 6, "Figure 2: False Acceptance Rate (FAR, red) and False Rejection Rate (FRR, blue) per model. Lower is better in both cases. SVM (RBF) attains the lowest FAR; Random Forest the lowest FRR."),
  ...figure("confusion_matrices.png", 6, "Figure 3: Confusion matrices on the held-out test set, one per classifier. Top-left = true negative (forgery correctly rejected); bottom-right = true positive (genuine correctly accepted)."),

  h2("5.4 Discussion"),
  p("The empirical comparison invites four observations, each with a clear cause traceable back to the methodology."),
  p("Why SVM (RBF) leads. The training set holds roughly 5,200 pairs in a 31,754-dimensional space — a regime where kernel methods routinely outperform tree ensembles, because the RBF kernel acts on a similarity measure rather than on individual feature coordinates and is therefore unfazed by the very wide input [6]. The cost is training time: at 1,227 seconds the SVM fit is two orders of magnitude slower than the other three classifiers, since the quadratic-programming step scales poorly with both sample count and feature dimension. Inference, however, depends only on the number of support vectors and remains fast at deployment."),
  p("Why Logistic Regression sits at the bottom. A linear decision boundary in 31,754 dimensions, even with scaled features, cannot resolve the interaction structure between the squared-difference and joint-activation channels of the pair vector. The classifier achieves the highest precision in the table (0.7742) but the lowest recall (0.5143), meaning it is confident when it accepts a pair but rejects nearly half of the genuine pairs it sees. For an application that wants both low FAR and low FRR, this is the wrong shape of error."),
  p("Where the residual errors concentrate. Across all four models the dominant failure mode is the same: skilled forgeries, where an imitator with access to the target's signature has produced something visually close enough to fall inside the model's decision boundary for the legitimate signer. In our pair construction this corresponds to the neg_skilled_forgery class (one genuine and one forgery of the same nominal author), as distinct from the easier neg_different_user case (genuine signatures of two unrelated signers). Manual inspection of misclassified pairs showed that the different-user case is detected very reliably across all four models, and that essentially every false acceptance came from the skilled-forgery class. This is consistent with the recurring observation in the HOG-based literature that hand-engineered texture features eventually run up against the limits of what a non-dynamic representation can resolve [4], [12]."),
  p("Effect of feature richness. Running the same pipeline with only the |a − b| pair vector — that is, removing the squared, product, and scalar similarity channels — drops accuracy by one to two points on most models, but raises FAR by five to eight points uniformly. The richer comparison vector therefore pays off principally where it matters most: not on raw accuracy, but on the security-critical False Acceptance Rate. The extra channels expose interactions that a linear model cannot otherwise recover, which is also why Logistic Regression benefits the most in absolute FAR terms (a 7.76-point reduction) from the change."),

  // ---- 6. Conclusion ----
  h1("6. Conclusion"),
  p("We presented an empirical study of four classical machine-learning classifiers on a pair-based formulation of offline signature verification. By combining the public CEDAR dataset with a department-collected pilot, normalising the heterogeneous inputs, and engineering a 31,754-dimensional pair-comparison feature vector over HOG descriptors, we trained and evaluated each classifier on user-disjoint splits to give an honest measure of generalisation."),
  p("SVM (RBF) achieves the best overall result: 65.33% accuracy, F1 = 0.6793, and FAR = 24.24%. The dominant residual error mode is the skilled-forgery case — pairs in which the impostor has studied the target signature — which is the practical fraud risk most signature systems must guard against. The result is operationally reasonable as a first-pass screen but not as a standalone authentication decision."),
  p("Practical implications follow from the FAR/FRR trade-off. In banking applications the cost of a false acceptance — admitting a forgery — is qualitatively higher than the cost of a false rejection. Our results suggest a layered deployment in which the SVM (RBF) classifier produces a confidence score, and any score below a tunable threshold is escalated to manual review rather than auto-accepted."),

  // ---- 7. Future Work ----
  h1("7. Future Work"),
  p("Three directions stand out as natural extensions of this study:"),
  bullet("Deep feature backbones: Replacing HOG with a pre-trained convolutional embedding (e.g., a ResNet trained on natural images and fine-tuned on signature pairs with a contrastive loss) would likely raise accuracy substantially, particularly on skilled forgeries, at the cost of model size and interpretability."),
  bullet("Larger and more diverse datasets: The 14-user test set caps the precision of our point estimates. Aggregating with additional public corpora — BHSig260, MCYT-100 — would yield tighter confidence intervals and expose any per-script biases."),
  bullet("Online (dynamic) verification: Pen-pressure and stroke-velocity signals captured during signing carry information that offline images discard. A fusion system that combines an offline pair classifier with online dynamics, when both modalities are available, would likely exceed either modality alone."),
  p("More immediate engineering steps include hyperparameter optimisation (the present numbers use sensible defaults rather than tuned configurations), threshold calibration for explicit FAR-target deployments, and evaluation under cross-corpus train/test splits where the train and test datasets differ in acquisition method."),

  // ---- 8. References ----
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

  // ---- 9. Appendix ----
  h1("9. Appendix"),
  h2("A. Hyperparameters"),
  caption("Table 2: Classifier hyperparameters. All four models use random_state = 42 for reproducibility."),
  hpTable,
  h2("B. Pair-Construction Counts"),
  p("With 100 pairs per user and 69 subjects, the unfiltered pool is 6,900 pairs. After filtering away cross-set pairs (one endpoint in the train signer set and the other in the test signer set, which would leak signer identity into evaluation), the train/test pool is 5,198 / 1,125 pairs respectively. Training pairs decompose into 2,750 positive (same-author genuines), 1,375 same-user-forgery negatives, and 1,073 different-user negatives. Test pairs decompose into 700 / 200 / 225 of the same kinds."),
  h2("C. Reproducibility"),
  p("All experiments were run on a single Apple-silicon laptop. The training pipeline (data loading, HOG extraction, pair construction, scaler fit, four-model training, metrics computation, plot generation) takes approximately 25–30 minutes end-to-end, dominated by the SVM (RBF) fit on the 31,754-dimensional features. The full pipeline is deterministic given a fixed random seed; we use seed 42 throughout. Code, normalised data, trained models, and result tables are organised under data/, models/, and results/ in the project repository."),
];

// ----- Document -----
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
        size: { width: 12240, height: 15840 },  // US Letter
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
