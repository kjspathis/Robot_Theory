# P07 — AnyGrasp: CoG-aware dense grasp perception

## Reference
- full: Hao-Shu Fang, Chenxi Wang, Hongjie Fang et al. (9 συγγραφείς, corresponding: Cewu Lu) · 2023 · IEEE Transactions on Robotics (T-RO), vol. 39, no. 5, pp. 3929–3945, DOI 10.1109/TRO.2023.3281153 (επιβεβαίωση: Crossref metadata του DOI + arXiv comment «Paper accepted to T-RO») · arXiv 2212.08333 **v2** (6 Jun 2023· v1 16 Dec 2022) · https://arxiv.org/abs/2212.08333 · project: https://graspnet.net/anygrasp.html · code: https://github.com/graspnet/anygrasp_sdk — κλειστό binary SDK (`gsnet.so`, `tracker.so`), license ανά μηχάνημα (feature id) μέσω φόρμας, «Due to the IP issue»· χωρίς αρχείο LICENSE (GitHub API: license = null)· ανοικτές εναλλακτικές κατά README: graspnet-baseline, graspness_unofficial (έλεγχος 2026-11-18).
- short_title: AnyGrasp: CoG-aware dense grasp perception
- read: full text v2 (PDF, 16 σελ.): §I–VIII, Appendix A (Object Collection), Appendix B (λίστα videos S1–S11· τα videos δεν προβλήθηκαν). Επιπλέον: v1 για διαφορές (το ablation §VII-B «Influence of the Stable Score» ΔΕΝ υπάρχει στο v1), GraspNet-1Billion (CVPR'20) §3.3 Eq. 2 + Tab. 2 για τα labels, SDK README/USAGE.md.

## Overview
- what: Dense 7-DoF grasp detection από single-view point cloud (GSNet + CoG-aware «stable score») και grasp tracking μέσω temporal association· έξοδος G=[R t w], score.
- problem: Parallel-gripper grasping σε unstructured/δυναμικές σκηνές θέλει γρήγορη, πυκνή, χρονικά συνεπή 7-DoF αντίληψη· sampling-evaluation αργή/αραιή, sim-trained ευάλωτη σε θόρυβο φθηνών depth sensors (§I p.1–2· §III-D p.4).
- prior_work: GPD [6], 6-DOF GraspNet [8]: sampling-evaluation, «several seconds», «tens of grasp poses» (§II-A p.2). Dex-Net 4.0 [7]: sim-trained, απαιτεί ακριβή depth camera (§III-D p.4). Tracking [26],[39]: συνέπεια μόνο σε image frame (§II-A).
- insight_design: Άνθρωποι κοιτούν το COG, υποθέτοντας το κέντρο του αντικειμένου (§III-B p.3) → δίκτυο προβλέπει normalized απόσταση gripper plane–COG → score·(1−stable) (§IV-B1 p.6). Γειτονικά viewpoints ≈ κίνηση → association labels (§IV-A p.5).
- C1: GSNet-based dense 7-DoF detector με επιπλέον stable-score head (12×5×2+12 έξοδοι/seed) και depth 0.5 cm, εκπαιδευμένος σε real data 144 αντικειμένων (§IV-A–B1 p.4–6).
- C2: Temporal association module: 256-D feature ανά grasp, cosine correspondence matrix, supervised contrastive loss· labels από γειτονικά viewpoints στατικών σκηνών (Eq. 4–7, §IV-B2–3 p.5–6).
- C3: Real-robot αξιολόγηση (>300 unseen objects, σύγκριση με ανθρώπους, fish catching) + αναλύσεις sim vs real data και annotation density (§VI–VII, Tab. I, Fig. 13–16).
- evidence: Bin picking >300 unseen objects (UR5): attempt-centric success 93.3% vs Dex-Net 4.0 72.2% vs human 93.9% (Tab. I p.9). Fish catching: 75.5% vs nearest-grasp heuristic 62.5% (Fig. 10b, §VI-B p.11–12). Μακρύ/βαρύ αντικείμενο: in-hand slippages 16/25 → 11/25 με stable score (§VII-B p.13).
- sources: arXiv v2: §I–III p.1–4· §IV p.4–7· Tab. I p.9· Fig. 10 p.11· §VI-B p.12· §VII-B p.13· DOI 10.1109/TRO.2023.3281153.

## Process
- global_input: Partial single-view point cloud (XYZ σε m· voxel 0.005 m (training)· RGB μόνο tracking) από D415/D435 (overhead) ή L515 (wrist) (§IV-C, §V-A).
- global_output: Ranked 7-DoF grasps G=[R t w] + score (top-100 μετά post-processing)· στο tracking ο συσχετισμένος G*ₜ. Καμία grip force.
- diagram_nodes:
  1. Point cloud Pᵗ
  2. Backbone + graspness
  3. Grasp/stable head
  4. Rescore + post-process
  5. Temporal association
  6. Planner / servo
- diagram_edges:
  - Point cloud Pᵗ -> Backbone + graspness : XYZ, voxel 5 mm
  - Backbone + graspness -> Grasp/stable head : M=1024 seed features
  - Grasp/stable head -> Rescore + post-process : scores, widths, stable
  - Point cloud Pᵗ -> Rescore + post-process : partial cloud (collision)
  - Rescore + post-process -> Planner / servo : top-100 G=[R t w]
  - Grasp/stable head -> Temporal association : seed/grasp features, poses
  - Point cloud Pᵗ -> Temporal association : RGB, K=16/seed
  - Temporal association -> Temporal association : buffer features t−1 (feedback)
  - Temporal association -> Planner / servo : tracked G*ₜ
  - Planner / servo -> Point cloud Pᵗ : νέα wrist view (loop)
  - [training only] GraspNet-1B++ labels -> Grasp/stable head : force-closure + stable GT
  - [training only] GraspNet-1B++ labels -> Temporal association : association GT (Eq. 5)
- steps:

| step/module | input signals | operation / equation | output signals |
|---|---|---|---|
| 1. Backbone + MLP (GSNet, 3D conv) | Point cloud P (N×3 XYZ, m) | Per-point features· MLP → objectness mask, graspness heatmap | Point features, objectness, graspness |
| 2. Graspable FPS + PVS | Point features, objectness, graspness | FPS M=1024 seeds· MLP: 300 view scores → καλύτερη view | M seed features, approach view |
| 3. Cylinder grouping + MLP head | Seed features κατά μήκος της view | 12 rotations × 5 depths × (score, width) + 12 stable | Scores/widths (12×5), stable s_st (12, depth-shared) |
| 4. Rescore + post-process | Scores, s_st, partial point cloud | score·(1−s_st)· top-100 collision (gripper = 3 cubes)· gripper centering | Ranked G=[R t w] (top-100), 80 ms/100 grasps |
| 5. Temporal association | Seed/grasp/color features, poses M×12, buffer t−1 | RGB cylinder (K=16)→MLP· concat→MLP→f∈R²⁵⁶· cosine (Eq. 6) | M×M correspondence → tracked G*ₜ |
| 6. Dynamic loop (Alg. 1) | G*ₜ, buffer 10 poses, robot TCP pose | Momentum → G̃*ₜ· pregrasp 3.5 cm· close αν Δt<5.5cm, Δxy<2cm, ΔR<20° | Servo target ή gripper.close() |

- training: Targets: antipodal/force-closure scores (GraspNet-1B), mesh-based stable score, association d≤σ (Eq. 5). Geometry: from scratch, softmax+smooth-L1, Adam 1e-3. Μετά frozen· temporal: SupCon (Eq. 7) σε γειτονικά views. Stable-score loss: Δεν αναφέρεται ρητά.
- inference: Ανά frame ένα point cloud → geometry module → score·(1−s_st) → G=[R t w] → top-100 collision+centering → planner: reachable (approach <25° από κατακόρυφο), max score. Tracking: features vs buffer, top correspondence· 7 Hz.
- sources: §III-A Eq. 1–3 p.3· §IV-A–D p.4–7 (Fig. 1–3, Eq. 4–7)· §V-B, Alg. 1 p.7–9· §VI-B p.12· GraspNet-1B §3.3 Eq. 2 (labels s=1.1−μ).

## Limitations
- rows:

| tag | limitation (+locator) | why it exists | when / what it affects |
|---|---|---|---|
| [Σ] | CoG από «solid rigid body with uniform density» (§IV-A p.4) | Συγγραφείς: «the center cannot be precisely computed only from visual perception» | Μη ομοιόμορφα (μπανάνα: ωρίμανση, μίσχος): Δεν αξιολογήθηκε |
| [Σ] | Slip παραμένει: 11/25 με stable score (§VII-B p.13)· ~½ fish failures slip (§VI-B p.12) | Ψάρια: «small friction in the water»· αιτία των 11/25: Δεν αναφέρεται | Χαμηλό μ ή μεγάλο φορτίο: demonstrated failure παρά «καλό» pose |
| [Ε] | Χωρίς m, μ, force: stable score normalized proxy· labels force-closure (§IV-A, Eq. 1) | Διαίρεση με max απόσταση ανά αντικείμενο· GraspNet-1B s=1.1−μ χωρίς βαρύτητα | Torsional F≥3mgd/(4μa): ίδιο score ελαφρύ/βαρύ· grip force μπανάνας: Δεν αξιολογήθηκε |
| [Ε] | Ασθενής evidence: 1 αντικείμενο, 25 attempts/συνθήκη, μάζα/μήκος μη αναφερόμενα (§VII-B) | Ablation προστέθηκε μόλις στο v2· 16 vs 11/25: Fisher p≈0.26 (δικός μας υπολογισμός) | Γενίκευση σε κυρτά, μη ομοιόμορφα αντικείμενα (μπανάνα): Δεν αξιολογήθηκε |

- future_work_authors [Σ]: Tactile perception για slip detection και in-hand adjustment (§VII-E p.14)· grasp adjustment με visual/tactile feedback, μεταφορά σε άλλα robotic hands (§VIII p.14)· αξιοποίηση feedback αποτυχημένων trials (§VI-A p.10).
- our_test [Ε]: Μπανάνες + 3D-printed replicas ίδιας γεωμετρίας, ballast στην άκρη (CoM shift). AnyGrasp δίνει ίδιο pose (geometry-only input)· μέτρηση rotational slip/ελάχιστης force vs grasp στο μετρημένο CoM. Slip↑ μόνο στα shifted → επιβεβαιώνει· ίσο → διαψεύδει.
- takeaway: Συμπέρασμα υπό προϋποθέσεις: αν πυκνότητα ομοιόμορφη και τριβή επαρκής, το stable score μείωσε slips (16→11/25, n=25)· για μπανάνα δεν δίνει CoM, μάζα, force.
- sources: §IV-A p.4· §VI-A p.10· §VI-B, Fig. 12 p.12· §VII-B, Fig. 15 p.13· §VII-E, §VIII p.14· v1 vs v2· SDK USAGE.md (2026-11-18).

## Synthesis line
- adds: CoG-proximity stable score μέσα σε dense learned 7-DoF detector + tracking · assumes: ομοιόμορφη πυκνότητα, κάθετη μεταφορά, force-closure labels χωρίς βαρύτητα/μάζα · leaves_open: πραγματικό CoM, μάζα, grip force, torsional slip, feedback
- banana_relevance:
  - estimates mass? **Όχι** — κανένας όρος μάζας· έξοδος G=[R t w] (Eq. 1, §III-A p.3).
  - CoM? **Όχι ρητά** — μόνο learned normalized απόσταση gripper plane–COG, με COG υπό «uniform density» (§IV-A p.4· §IV-B1 p.6)· δεν εξάγονται συντεταγμένες CoM.
  - sets grasp pose? **Ναι** — 7-DoF G=[R t w], ranking με score·(1−stable score) (§IV-B1 p.6).
  - sets grip force? **Όχι** — w = «minimum gripper width» (§III-A p.3)· SDK GraspGroup χωρίς πεδίο force (USAGE.md)· ρύθμιση force του Robotiq-85: Δεν αναφέρεται.
  - has a torque term? **Όχι ρητός** — μόνο γεωμετρικό proxy («the gravity moment is more balanced», §IV-A p.4). [Ε] Με κάθετο gripper (Fig. 1), η απόσταση COG–gripper plane ≈ μοχλοβραχίονας d της ροπής γύρω από τον άξονα σύσφιξης (premise: δική μας ανάγνωση του Fig. 1· το «gripper plane» δεν ορίζεται τυπικά).
