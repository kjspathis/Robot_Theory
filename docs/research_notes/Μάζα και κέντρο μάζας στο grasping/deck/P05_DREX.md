# P05 — D-REX: ταυτοποίηση μάζας → grip force

## Reference
- full: Lou H., Zhang M., Geng H. et al. (12 συγγραφείς, μεταξύ τους Abbeel, Malik, Seita, Y. Wang) · 2026 · ICLR 2026 (poster). Επιβεβαιώθηκε με τρεις τρόπους: σελίδα proceedings ICLR 2026 (proceedings.iclr.cc), arXiv comment "ICLR 2026 Poster", header του PDF "Published as a conference paper at ICLR 2026" · arXiv:2603.01151**v1** (1 Mar 2026· είναι η μόνη έκδοση) · https://arxiv.org/abs/2603.01151 · ακριβής τίτλος: "D-REX: Differentiable Real-to-Sim-to-Real Engine for Learning Dexterous Grasping" · code: github.com/louhz/D-rex. Το README το δηλώνει "official ICLR 2026 repo" (φάκελοι system_id/, policy/, learn_from_human/, example_data/· το GitHub δεν αναγνωρίζει license· την εκτέλεση του κώδικα δεν την ελέγξαμε). Στο abstract και στο §7 (p.10) οι συγγραφείς δηλώνουν ότι code και dataset υπάρχουν στο supplementary και στο site.
- short_title: D-REX: μάζα → grip force
- read: πλήρες κείμενο v1 (arXiv HTML v1 + PDF v1, 38 σ.)· όλα τα §1–§9 και το Appendix A.1–A.11. Το Fig. 5 και το Fig. 7 διαβάστηκαν από raster του PDF: στο Fig. 7 οι τιμές είναι τυπωμένες πάνω στις μπάρες, στο Fig. 5 είναι ≈ από το plot. Διαβάστηκαν επίσης το project page και το README του repo.

## Overview
- what: GS digital twin + differentiable engine (MJX+GradSim) ταυτοποιούν μάζα από video ενός robot push· policy υπό συνθήκη μάζας δίνει joint targets + grip force (LEAP).
- problem: Sim-trained dexterous policies υποθέτουν σωστή μάζα· VLM priors πέφτουν έξω 1.4–5.1× (Tab. 1)· position-only policies αγνοούν τη δύναμη κατά της βαρύτητας → slip (§4.4).
- prior_work: GradSim: χειροκίνητες εξωτερικές δυνάμεις (§4.2, p.6)· Chen et al. 2025b: motor torque sensing (A.9)· finite differences: κακή κλιμάκωση (§1)· DexGraspNet 2.0, Human2Sim2Robot: ≈0.1 kg, χωρίς force control → αποτυχία στα βαριά (A.6).
- insight_design: Παρατήρηση: ίδιες robot εντολές σε sim και real (§4.2) → insight: γνωστή διέγερση → design: diff-sim trajectory matching + force head f̂=m·g/n_active (Eq. 10). [Ε] Η δύναμη δεν μετριέται (penalty contact, Eq. 3).
- C1: End-to-end ταυτοποίηση μάζας με differentiable sim από video (FoundationPose poses) και robot control signals, χωρίς GT μάζα ή contact points (§4.2, Eq. 1–7, pp.4–6).
- C2: Μεταφορά human video → robot demos (HaMeR, MCC-HO, Dex-Retargeting) και hybrid position+force policy υπό συνθήκη μάζας, f̂=m·g/n_active (§4.3–4.4, Eq. 8–11, pp.6–7).
- C3: Real αξιολόγηση: mass ID σε 6 αντικείμενα + 3 density replicas· grasping 8 αντικειμένων έναντι 2 baselines· έναντι DR policy (§5, Tab. 1–3, 9).
- evidence: Mass ID (Allegro push, real): σφάλμα 4.8–12.0%, 6 αντικείμενα 59–726 g (Tab. 1)· replicas 95/82, 129/125, 207/218 g (Tab. 2). Real grasping, 8 αντικείμενα 37–726 g: μέσος 86% vs DexGraspNet 2.0 76%, Human2Sim2Robot 45% (Fig. 7)· Symbol Y 9,10,9/10 vs CrossDex 4,7,9/10 (Tab. 9).
- sources: §1, §4.2–4.4 (pp.4–7), Eq. 1/10· Tab. 1–3 (pp.7–8)· Fig. 7 (p.9)· Tab. 9 (p.33)· A.6 (p.35)· A.9 (pp.36–37).

## Process
- global_input: Scene/object RGB video (~300–340 frames, κινητό)· human demo RGB video· real push: D435i RGB-D → FoundationPose s_t∈R⁷· commanded robot actions· VLM (GPT-4o) mass prior.
- global_output: m̂ (g)· MJCF digital twin· policy ∈R¹⁹: 16 LEAP joint targets, 2 contact scores, 1 grip force → current limit.
- diagram_nodes:
  1. GS Real2Sim
  2. Diff-sim mass ID
  3. Demo retargeting
  4. GraspMLP (2-phase)
  5. LEAP deployment
- diagram_edges:
  - Videos I_s, I_o (external) -> GS Real2Sim : RGB ~300 frames
  - GS Real2Sim -> Diff-sim mass ID : mesh K, MJCF
  - VLM GPT-4o (external) -> Diff-sim mass ID : αρχική μάζα m₀
  - Real push, Allegro (external) -> Diff-sim mass ID : s_t^real, robot commands
  - Diff-sim mass ID -> Diff-sim mass ID : ∇_m L_traj (loop)
  - Human videos (external) -> Demo retargeting : HaMeR/MCC-HO poses
  - Demo retargeting -> GraspMLP (2-phase) : joint targets A_t
  - GS Real2Sim -> GraspMLP (2-phase) : PE(vertices)
  - Diff-sim mass ID -> GraspMLP (2-phase) : μάζα m̂
  - GraspMLP (2-phase) -> GraspMLP (2-phase) : MuJoCo r_env, f_env (loop)
  - GraspMLP (2-phase) -> LEAP deployment : 16 joints, f̂
  - FoundationPose + CuRobo (external) -> LEAP deployment : wrist pose / IK
- steps:

| step/module | input signals | operation / equation | output signals |
|---|---|---|---|
| 1. GS Real2Sim (COLMAP+3DGS+2DGS, §4.1, A.2.1) | I_s, I_o: ~300–340 RGB frames | 2DGS→depth→TSDF→marching cubes· 3DGS για rendering· VLM→MJCF | mesh K (1.3–6.8·10⁴ vertices), MJCF, m₀ |
| 2. Diff-sim mass ID (MJX+GradSim, PBD, §4.2, A.2.3) | K, robot commands, s_t^real∈R⁷ (FoundationPose), Allegro push | min_m Σ‖s_t^sim(m)−s_t^real‖² (Eq. 1)· semi-implicit Euler (Eq. 5)· autodiff (Eq. 7) | m̂ (g)· CoM/I από Eq. 12–13, όχι learnable |
| 3. Demo retargeting (§4.3) | human RGB video I_t | HaMeR+MCC-HO → h_t, o_t (Eq. 8)· Dex-Retargeting (Eq. 9) | A_t∈R¹⁶ joint targets· ~200–5000 demos/αντικείμενο (A.2.5) |
| 4. GraspMLP (MLP 3×256 + pooling, §4.4, Tab. 6) | PE(vertices) ⊕ m̂ | heads Â∈R¹⁶, r̂∈R² (sigmoid), f̂∈[0,1]· στόχος f=m·g/n_active (Eq. 10) | 19-D output |
| 5. Deployment (Franka + LEAP, A.2.6, A.2.8) | point cloud, m̂, FoundationPose object pose | wrist: MCC-HO + CuRobo IK (Eq. 30)· f̂ → actuator current limit | grasp· open-loop δύναμη, χωρίς F/T ή tactile |

- training: Mass ID: ενημερώνεται μόνο η m (k_e, k_d σταθερά)· init 2 g (A.3.2)· ~200 epochs, 5–20 min (τα βαριά έως 2000). GraspMLP: Phase 1 MSE(a)+BCE(r)+MSE(f) με labels=1· Phase 2 MuJoCo rollouts, 0.8·BCE+0.3·MSE, f_env=clip(m·g·n/f_max) (Alg. 2).
- inference: Offline: reconstruction 30–35 min + mass ID. Online: point cloud + m̂ → GraspMLP (~0.5 s/pose) → 16 joint targets + normalized force → LEAP current limit (≈ γραμμικό current→force)· wrist μέσω CuRobo· χωρίς feedback.
- sources: §4.1–4.4 (pp.4–7), Eq. 1–11· §5.4 (p.10)· A.1 (pp.19–20)· A.2.3–A.2.8 (pp.22–28), Alg. 1–2 (pp.25–26), Tab. 6 (p.27)· A.2.10 (pp.29–30).

## Limitations
- rows:

| tag | limitation (+locator) | why it exists | when / what it affects |
|---|---|---|---|
| [Σ] | Μόνο rigid-body· η μάζα μόνη learnable παράμετρος· policies object-specific (A.4 p.34· A.9 p.37) | Απομόνωση αιτιακού ρόλου μάζας· μετρήσιμο GT (A.4)· demos ανά αντικείμενο | Deformable/μη ομοιόμορφα, νέα αντικείμενα· push-ID σε εύθραυστα: Δεν αξιολογήθηκε |
| [Ε] | CoM/I όχι learnable: ίση μάζα/vertex ⇒ CoM = centroid κορυφών (Eq. 12· A.2.3) | Όλη η μάζα σε κάθε particle για αριθμητική σταθερότητα (A.2.3, p.22) | Μπανάνα: το CoM offset αγνοείται σε ID και force· untested |
| [Ε] | f̂=m·g/n_active χωρίς μ, torque, safety factor (Eq. 10, p.6) | Στόχος μόνο στατικό βάρος· Alg. 2 l.19: m·g·n/f_max (ασυνέπεια) | Fig. 5: A 75% στο GT 134 g, 95% στα 145 g ⇒ υπο-δύναμη; |
| [Ε] | 10 trials (Tab. 9)· trials Fig. 7/Tab. 3: Δεν αναφέρεται | Baselines reimplemented: H2S2R χωρίς closed-loop fabric (A.2.8)· CrossDex εκτός DR range | Κέρδη ίσως υπερεκτιμημένα· D-REX χάνει στο A (75 vs 90%, Fig. 7) |

- future_work_authors [Σ]: Ρητό future work δεν δηλώνεται. Ως "path to general policies": το mass module ως plug-in σε category-level/multi-object policies (A.3.4 p.32· A.4 p.34)· friction/stiffness/damping δηλώνονται "outside the scope" (A.4 p.34).
- our_test [Ε]: Replicas μπανάνας ίδιας μάζας, CoM μετατοπισμένο ±3 cm. Μετράμε: (α) πόλωση m̂ (sim CoM σταθερό), (β) rotational slip/success με f̂ vs torque-aware 3mgd/(4μa). Πτώση μόνο στα shifted → επιβεβαιώνει· ίσα → διαψεύδει.
- takeaway: Συμπέρασμα υπό προϋποθέσεις: σε rigid, ομοιόμορφα αντικείμενα που αντέχουν push, η ταυτοποιημένη μάζα βελτιώνει το grasping· στη μπανάνα λείπουν CoM, torque, όριο μώλωπα.
- sources: A.3.4 (p.32), A.4 (pp.33–34), A.9 (p.37)· Eq. 10, Alg. 2 (p.26)· Fig. 5, 7· Tab. 1 (υπολογ./δηλωμ. %): A 8.2/9.0, Lego 10.2/8.6, Domino 10.4/9.3

## Synthesis line
- adds: Real mass ID μέσω diff-sim → mass-conditioned grip force σε dexterous χέρι · assumes: Rigid σώμα, ίση μάζα/vertex, αντέχει push, demos ανά αντικείμενο, σταθερά k_e,k_d · leaves_open: CoM, torque στον άξονα λαβής, εύθραυστα/deformable, closed-loop force
- banana_relevance: mass: ναι (Eq. 1 p.5· Tab. 1–2 p.7) · CoM: όχι, υπολογίζεται από τη γεωμετρία και δεν μαθαίνεται (Eq. 12 p.20· A.2.3 p.22· A.4 p.34) · grasp pose: μερικώς· 16 finger joints από demos υπό συνθήκη m, wrist από MCC-HO + CuRobo, όχι CoM-aware (Eq. 10 p.6· A.2.8 p.28) · grip force: ναι, f̂=m·g/n_active → LEAP current limit, open-loop (Eq. 10· A.2.6 p.27· A.2.10 p.30) · torque term: όχι (Eq. 10· το A.6 p.35 κρατά μόνο ένα γ≥1 για "wrench distribution")
