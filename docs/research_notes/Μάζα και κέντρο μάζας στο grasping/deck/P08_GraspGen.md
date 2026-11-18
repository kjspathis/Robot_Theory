# P08 — GraspGen (diffusion grasp generator + on-generator discriminator)

## Reference
- full: Murali, A., Sundaralingam, B., Chao, Y.-W. et al. (10 συγγραφείς, NVIDIA) · 2025 (arXiv) / 2026 (συνέδριο) · ICRA 2026: επιβεβαιωμένο από το GitHub README ("Paper accepted to ICRA'26", BibTeX `booktitle = ICRA`, 2026) και τη σελίδα NVIDIA Research (Conference paper, ICRA, June 2026). Η σελίδα των πρακτικών IEEE δεν εντοπίστηκε, το arXiv δεν έχει journal-ref και η σελίδα του project γράφει ακόμη "arXiv preprint" · arXiv:2507.13097v1 (μοναδική έκδοση, 17 Jul 2025) · https://arxiv.org/abs/2507.13097
- short_title: GraspGen: diffusion grasps, on-generator discriminator
- read: πλήρες κείμενο v1 (PDF, 21 σελ.): §1–5 και Appendix §6.1–6.10, όλα τα Fig. 1–14 και Tab. 1–6 (τα figures ελέγχθηκαν και οπτικά). Το camera-ready του ICRA ΔΕΝ διαβάστηκε. Για το release ελέγχθηκαν το README/LICENSE του GitHub NVlabs/GraspGen, οι κάρτες HF (models, dataset) και το GraspDataGen @8e09005 (βλ. Παράρτημα)

## Overview
- what: Object-centric 6-DoF grasping: DDPM σε SO(3)×R³ με PTv3 encoder παράγει grasp poses· MLP discriminator (on-generator training) τα βαθμολογεί/φιλτράρει. Έξοδος: poses + scores.
- problem: Το learning-based 6-DoF grasping δεν είναι turnkey: SOTA <20% στο FetchBench, 8% grasp failures στο OK-Robot (§1). Contact-point μέθοδοι δεν γενικεύουν σε grippers· discriminators εκπαιδεύονται offline.
- prior_work: SE(3)-DiffusionFields (Urain'23): EBM/SMLD, αργό sampling, γνωστά αντικείμενα (§2, §3.1). 6-DOF GraspNet: discriminator με μνήμη O(N×B) (§6.6.2). Contact-GraspNet/M2T2: μόνο συμμετρικά grippers (§4.4). Τα αρνητικά του ACRONYM δεν συγκρούονται ποτέ (§3.2).
- insight_design: Παρατήρηση: samples του generator ≠ offline κατανομή (ελαφρές συγκρούσεις, outliers· EMD>0, Fig. 6). Insight: ο discriminator πρέπει να δει τα λάθη του generator. Design: sim-labeling των samples, BCE, frozen encoder (§3.2).
- C1: On-Generator Training: discriminator σε ~7K αντικείμενα × 2K grasps του generator, επισημασμένα σε sim (Alg. 1, §3.2). AUC 0.947 έναντι 0.886 offline (Fig. 6).
- C2: Generator: DDPM σε SO(3)×R³ (Lie algebra), PTv3 encoder, κ-normalization από στατιστικά dataset, T=10, χωριστοί schedulers trans/rot (§3.1, Fig. 2, Tab. 5).
- C3: Dataset 53.1M grasps, 8,515 Objaverse (CC-BY) meshes, 3 grippers (Franka, Robotiq-2F-140, suction 30 mm), θετικά και αρνητικά labels (§3.3, Tab. 3).
- evidence: Franka-ACRONYM, 815 test αντικείμενα: precision–coverage AUC 0.947 έναντι M2T2 0.636, DexDiffuser 0.344, SE3-Diff 0.200 (Fig. 3). FetchBench task success 41.2% (complete PC) έναντι M2T2 33.4, CGN 26.1, oracle 49.4 (Fig. 4). UR10 real: 81.3% έναντι AnyGrasp 63.7, M2T2 52.6 (Tab. 1, n Δεν αναφέρεται).
- sources: arXiv v1 §3.1–3.3 (pp.3–5), Alg. 1, Fig. 2–6· §4.1–4.5 (pp.5–9), Tab. 1, 3· App. §6.6 (Fig. 10–11).

## Process
- global_input: Segmented object point cloud X [1×N×3], mean-centered (depth από RealSense/FoundationStereo + μάσκα SAM2, §4.5)· πλήθος samples B· threshold. Το N Δεν αναφέρεται στο paper.
- global_output: B grasp poses [B×4×4] SE(3) + sigmoid score [B×1] (Fig. 2)· top-K στον planner. Χωρίς width/grip force.
- diagram_nodes:
  - Object PC
  - PTv3 encoder
  - Diffusion denoiser
  - Discriminator MLP
  - Threshold / top-K
  - cuRobo planner
- diagram_edges:
  - Object PC -> PTv3 encoder : N×3 centered points
  - PTv3 encoder -> Diffusion denoiser : object embedding
  - (external) noise, timestep -> Diffusion denoiser : noise B×4×4, t
  - Diffusion denoiser -> Diffusion denoiser : T=10 denoising loop
  - Diffusion denoiser -> Discriminator MLP : grasps B×4×4
  - PTv3 encoder -> Discriminator MLP : frozen embedding
  - Discriminator MLP -> Threshold / top-K : scores B×1
  - Threshold / top-K -> cuRobo planner : top-100 poses
  - (training only) Diffusion denoiser -> Isaac sim : generated grasps Ĝ
  - (training only) Isaac sim -> Discriminator MLP : on-generator labels Ĝ±
- steps:

| step/module | input signals | operation / equation | output signals |
|---|---|---|---|
| 1. Perception (εκτός μοντέλου) | depth (RealSense/FoundationStereo), μάσκα SAM2 | μάσκα→3D, mean-centering· στο training augmentations (§6.9) | X [1×N×3] |
| 2. Object encoder (PTv3) | X | serialization + point transformer (§3.1) | object embedding (διάσταση Δεν αναφέρεται) |
| 3. Noise-prediction net (Diffusion-Transformer) | g̃ [B×4×4], t [B×1], embedding | MLP(g̃)+PE(t)+embedding → attention blocks: φ(t,g̃,X) | predicted noise ε̂ (trans, rot) |
| 4. DDPM reverse loop | ε̂, schedulers trans/rot, κ | T=10 βήματα σε Lie algebra, de-normalization με κ | grasps [B×4×4] |
| 5. Discriminator | grasp (SO(3)×R³), frozen embedding | concat → MLP → sigmoid (§3.2) | score [B×1] |
| 6. Filter → planner | scores, threshold, B | threshold, top-K (100)· cuRobo κόβει IK/collision | εκτελέσιμο grasp pose |

- training: Generator: L=‖ε−φ(t,g̃,X)‖² μόνο στα θετικά G+· encoder και denoiser εκπαιδεύονται· κ από το dataset. Discriminator: BCE στα on-generator Ĝ± (επισημασμένα σε sim), encoder frozen, εκπαιδεύεται μόνο το MLP. Aug: viewpoints, subsampling, seg-noise, partial/complete 50/50.
- inference: Segmented PC → encoder → B noise samples, T=10 reverse βήματα → score από discriminator → threshold/top-K (real: top-100) → cuRobo φιλτράρει IK/collision → εκτέλεση με Robotiq-2F-140. Μάζα, CoM και δύναμη δεν μπαίνουν πουθενά.
- sources: §3.1–3.2 (pp.3–5), Fig. 2, Alg. 1· §4.1 Fig. 5· §4.5 (pp.8–9)· §6.9–6.10 (pp.20–21), Fig. 13–14.

## Limitations
- rows:

| tag | limitation (+locator) | why it exists | when / what it affects |
|---|---|---|---|
| [Σ] | Εξάρτηση από depth και instance segmentation· αστοχία σε cuboids (§5, p.9) | Είσοδος object-centric PC· λίγα box-like δεδομένα (κατά τους συγγραφείς) | Demonstrated μόνο ποιοτικά: θορυβώδη PCs, κουτιά |
| [Σ] | ~3K GPU-hours V100 για data generation + training (§5, p.9) | Μαζική επισήμανση σε sim + δεύτερος γύρος on-generator simulation | Το re-labeling με ρεαλιστική μάζα/CoM είναι ακριβό· Δεν αξιολογήθηκε |
| [Ε] | Paper χωρίς μάζα, g, μ, πυκνότητα (§3.3)· release: 1 kg, χωρίς g, μ=1 | Shake/tug τύπου ACRONYM· CoM από γεωμετρία (ομοιόμορφη πυκνότητα, κώδικας) | Off-CoM/βαριά άκρα: Δεν αξιολογήθηκε· FleX→PhysX + shapes: AUC 0.947→0.843 (Fig. 10a) |
| [Ε] | Καμία έξοδος grip force/width· το n των real δοκιμών Δεν αναφέρεται (Tab. 1) | Έξοδος μόνο SE(3) pose + score (Fig. 2)· τα ποσοστά δείχνουν ~7–21 δοκιμές/συνθήκη | Εύθραυστα (μώλωπες μπανάνας)· η δύναμη μένει στον controller· χαμηλή στατιστική ισχύς |

- future_work_authors [Σ]: Training σε περισσότερα box-like δεδομένα «in a next version» (§5, p.9). Για το FetchBench χρειάζονται «more advanced reasoning policies», εκτός scope (§4.1, p.7). Για μάζα, CoM, δύναμη: Δεν αναφέρεται.
- our_test [Ε]: Αντίγραφα μπανάνας ίδιας γεωμετρίας, CoM μετατοπισμένο (βαρίδιο άκρου, d=0/2/4 cm). GraspGen top-1 vs CoM-centered grasp: success, rotational slip. Ίδια poses/scores ενώ slip αυξάνει με d ⇒ επιβεβαιώνει· σταθερό success ⇒ διαψεύδει.
- takeaway: Συμπέρασμα υπό προϋποθέσεις: ισχυρός γεωμετρικός generator/ranker για grasp poses (sim + real). Για μπανάνες χρειάζονται εξωτερική εκτίμηση μάζας/CoM και έλεγχος grip force.
- sources: §5 (p.9)· §3.3 (p.5)· Fig. 2, 10· Tab. 1· GraspDataGen grasp_sim.py L754/826/976/1018/1157, object.py L23.

## Synthesis line
- adds: discriminator εκπαιδευμένος πάνω στα λάθη του ίδιου του generator · assumes: αρκεί η γεωμετρία· shake labels χωρίς πραγματική μάζα/CoM/τριβή · leaves_open: μάζα, CoM, grip force, εύθραυστα ή μη-ομοιόμορφα αντικείμενα
- banana_relevance:
  - estimates mass? Όχι. Είσοδος μόνο το PC (Fig. 2)· το §3.3 δεν λέει τίποτα· στο release η μάζα είναι σταθερή 1 kg (grasp_sim.py L754).
  - CoM? Όχι. Δεν είναι ούτε είσοδος ούτε έξοδος (Fig. 2)· στο release το CoM το υπολογίζει το PhysX από τη γεωμετρία [Ε].
  - sets grasp pose? Ναι: SE(3) poses + score (Fig. 2, §3.1–3.2).
  - sets grip force? Όχι, δεν υπάρχει έξοδος δύναμης ή width (Fig. 2). Στο sim release ο gripper κλείνει με position target στο όριο του joint (L1128).
  - torque term? Όχι ρητό στο paper. Στο release η tug force ασκείται χωρίς σημείο εφαρμογής και με zero_torque (L1157), οπότε ροπή προκύπτει μόνο έμμεσα από τον μοχλοβραχίονα CoM–επαφής [Ε].
  - Μπανάνες: στο paper καμία (κείμενο και figures: mug, mustard, box, bowl, can, apple/pepper). Στο release: 27 Objaverse meshes με "banana/plantain" στον τίτλο (25 train / 2 valid, Franka split) και το παράδειγμα `objects/banana.obj` του GraspDataGen.

## Παράρτημα (εκτός template, για τον editor): paper vs release, licenses, ασυνέπειες

**Τι λέει το paper και τι κάνει ο κώδικας.** Το GraspDataGen κυκλοφόρησε 30 Sep 2025, ΜΕΤΑ το dataset (HF, 18 Mar 2025) και το paper (17 Jul 2025). Τα docs του λένε μόνο ότι το `full_graspgen_object_scales.json` "can be used to generate the same type of training set used in the GraspGen paper" (docs/workflows/graspgen.md L23). Άρα το ότι το δημοσιευμένο dataset φτιάχτηκε με τις ίδιες ρυθμίσεις μένει μη επιβεβαιωμένο.

| Θέμα | Paper (arXiv v1) | Release: GraspDataGen @8e09005 (2025-10-03) / GraspGen README / HF |
|---|---|---|
| Simulator | "Isaac simulator" (§3.3, παραπέμπει σε Isaac Gym)· "Isaac Sim" (Tab. 3)· PhysX (§6.6.1) | Isaac Lab + PhysX (docs/components/grasp-sim.md) |
| Μάζα | Δεν αναφέρεται | `mass=1.0` (grasp_sim.py L754 → UsdPhysics MassAPI `physics:mass`, mesh_utils.py L93–94), ανεξάρτητα από το object_scale |
| Βαρύτητα | Δεν αναφέρεται | Αντικείμενο `disable_gravity=True` (L826)· `build_simulation_context(gravity_enabled=False, sim_cfg=…)` (L976). Επειδή περνιέται sim_cfg, το Isaac Lab (v2.2 source) αγνοεί το flag και κρατά το default g=9.81, που χρησιμοποιείται μόνο για την κλιμάκωση του tug [Ε] |
| Διαταραχή | "shaking motion" (§3.3), παράμετροι: Δεν αναφέρεται | 1.0 s κλείσιμο, μετά 5 tugs × 0.5 s κατά +z, (0,±2,1), (±2,0,1), όλα κανονικοποιημένα (L33–35, parse L203–218)· F = 1.0·|g|·m (L1015–1018) ≈ 9.81 N [Ε]· torque = 0 (L1035, L1157) |
| Τριβή | Δεν αναφέρεται | static = dynamic = 1.0 (object.py L23· grasp_sim.py L745–746) |
| CoM / πυκνότητα | Δεν αναφέρεται | Πουθενά δεν ορίζεται centerOfMass (grep), οπότε το PhysX υπολογίζει CoM από collision geometry (`convexDecomposition`, object.py L22) με ομοιόμορφη πυκνότητα [Ε] |
| Κριτήριο success | "stable contact configuration after the shaking motion" (§3.3) | Μη μηδενική net contact force και στους δύο finger colliders μετά τα tugs (L1165–1169) |
| Δύναμη λαβής | Δεν αναφέρεται | Position target στο κλειστό joint limit (L1128)· `ImplicitActuatorCfg(stiffness=None, damping=None)` (L784–791), άρα οι τιμές έρχονται από το gripper USD. Ρητή δύναμη δεν ορίζεται |
| Μέγεθος dataset | 53.1M, ≈17M/gripper, 8,515 objects (§3.3, Tab. 3) | README/HF: "over 57 million grasps", 8,515 objects. Το per-object JSON έχει μόνο `scale`, `object_in_gripper`, `transforms`, χωρίς μάζα ή τριβή |
| On-generator training | Κεντρική συνεισφορά (Alg. 1) | README: "not released for the discriminator training (yet)"· το suction checkpoint εκπαιδεύτηκε χωρίς on-generator training |
| I/O μοντέλου | N Δεν αναφέρεται | Model card HF: N=2048 points, έξοδος [B,4,4] + score 0–1 [B,1] |

**Licenses.** Code (NVlabs/GraspGen): NVIDIA License, μόνο non-commercial "research or evaluation" (LICENSE §3.3). Checkpoints (HF adithyamurali/GraspGenModels): ίδια NVIDIA License. Dataset (HF nvidia/PhysicalAI-Robotics-GraspGen): CC-BY-4.0. GraspDataGen: Apache-2.0. Τα meshes είναι Objaverse υπό CC-BY (§3.3).

**Ασυνέπειες / κριτικά σημεία [Ε]:**
- Ο headline αριθμός του Fig. 3 (AUC 0.94668) είναι ίδιος με το "Training Set: ACRONYM" του Fig. 10a. Άρα η κύρια σύγκριση στο Franka έγινε με μοντέλο εκπαιδευμένο στο ACRONYM (FleX). Το μοντέλο που εκπαιδεύτηκε στο νέο dataset πιάνει 0.843 στο ίδιο test και 0.909 έναντι 0.912 στο δικό του (Fig. 10).
- Κείμενο και figures διαφωνούν: oracle task 49.2% (§4.1) έναντι 49.4 (Fig. 4). Το "+16.9%" έναντι CGN δεν βγαίνει από το Fig. 4 (15.1 μονάδες task, 19.1 grasp). Για την ίδια σύγκριση του Fig. 3 γράφεται ">48%" στο §4.1 και "37%" στο §4.4.
- Tab. 1: το "Overall" είναι μη σταθμισμένος μέσος όρος των 4 συνθηκών (αριθμητικός έλεγχος: (90.5+83.3+80.0+71.4)/4 = 81.3). Οι παρονομαστές φαίνονται μικροί (shelf 5/7, 1/7, 3/7) και στο basket ασύμβατοι μεταξύ μεθόδων (80.0% έναντι 42.9%).
- Οι ισχυρισμοί του README "20 Hz before TensorRT" και "17% improvement" δεν υπάρχουν στο paper (το paper δίνει μόνο 21× λιγότερη μνήμη, §6.6.2).
- Στο real robot τα baselines χρειάστηκαν χειροκίνητες μετατοπίσεις στο point cloud: για M2T2 στροφή 90° και crop, για AnyGrasp offset κατά z (§4.5), και για M2T2 χρησιμοποιήθηκε το Franka μοντέλο με −10 cm (§6.4).
