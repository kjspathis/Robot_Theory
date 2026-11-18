# P01 — DeliGrasp: LLM ιδιότητες → adaptive grasp

## Reference
- full: William Xie, Maria Valentini, Jensen Lavering, Nikolaus Correll · 2024 (τόμος PMLR 2025) · CoRL 2024, PMLR 270:1290–1309 (επιβεβαιωμένο: σελίδα proceedings.mlr.press/v270/xie25a.html· το arXiv δεν έχει comment) · arXiv 2403.07832v3 (6 Sep 2024) · https://arxiv.org/abs/2403.07832
- short_title: DeliGrasp: LLM ιδιότητες → δύναμη λαβής
- read: full text v3 (arXiv HTML + PDF, 21 σελ.): §1–5, App. A, A.1 (Tab.5–7), A.2, A.3–A.5 (prompts)· project page· repo README + perception code. Σελίδες/Fig. = PDF v3 (HTML Fig.2/3/4 = PDF Fig.3/5/6). Κώδικας: github.com/deligrasp/deligrasp (MIT, "project snapshot", push 2024-10-15). Ασυνέπειες v3: "υποεκτίμηση μάζας μόνο σε 1 αντικείμενο" (p.8) αλλά Tab.5 δείχνει 3 (raspberry 5/6 g, toy 50/74 g, avocado 200/204 g)· "query once" (§3.2 p.5) vs "mode of 10" (§5 p.10)· μεγάλο avocado 307 g (p.8) vs 306 g (Tab.4).

## Overview
- what: GPT-4 εκτιμά από κείμενο μάζα m, τριβή μ, σταθερά ελατηρίου k· γράφει Python policy που κλείνει τον gripper μέχρι F_c > F_min = m*g/μ*.
- problem: LLM-supervised grasping θεωρεί το "pick" τετριμμένο, αγνοεί δύναμη και καταστρέφει ευαίσθητα αντικείμενα· κλασικοί adaptive grasp controllers θέλουν ειδικό hardware/sensors και δοκιμάστηκαν σε λίγα αντικείμενα (§1 p.1–2).
- prior_work: LLM μέθοδοι [9–11] (GenCHiP, PhysObjects): όχι force-adaptive λαβή· GenCHiP: force constraints για κίνηση, όχι gripper-object (§2 p.2–3). Ding [12], Al-Mohammed [13]: custom sensors, expert tuning· επαναϋλοποιημένοι (current sensing) συνθλίβουν raspberry 0/10 (Tab.2).
- insight_design: Τα LLMs έχουν περισσότερο pretraining σε φυσικές ιδιότητες παρά σε κώδικα/rewards (§2 p.3) → ζητούν m, μ, k αντί για F → first-principles F_min + Alg.1. Ablation DG-D (άμεσο F): 70% vs 80% (Tab.2).
- C1: Pipeline LLM → (m*, μ*, k*) → F_min = m*g/μ* (Eq.1) + Alg.1 adaptive κλείσιμο, μόνο με sensing ρεύματος κινητήρα (§3.1–3.2 p.4–5).
- C2: Benchmark 12 delicate/deformable αντικειμένων 0.8–900 g, με κριτήρια "invalidating deformation" ανά αντικείμενο (Tab.1 p.3).
- C3: PhysObjects finetuning + CoT μειώνουν σφάλμα μάζας (Tab.4, 7)· μετρημένο k ως compliance sensor για ωρίμανση avocado/tomato (§4.2, Fig.6 p.10).
- evidence: 12 αντικείμενα ×10 trials, UR5+MAGPIE, χειροκίνητο scoring, χωρίς CI: DG 80.0%, DG-D 70.0%, In-Motion 0.5N 55.0%, In-Place 2N 32.5%, Visual 29.2%, F.L. 28.3% (Tab.2 p.7). Μάζα GPT-4: μέση υπερεκτίμηση ×2.52· FT+CoT(3.5) ×1.35, FT μόνο (3.5): ×1.80→×2.30 (Fig.5 p.8, Tab.7 p.15)· k σφάλμα ×6.5 (§4.2 p.9).
- sources: §1–3 p.1–6· Eq.1, Alg.1 p.5· Tab.1 p.3· Tab.2 p.7· Fig.5 p.8· Tab.3–4 p.9· Tab.5–7 p.14–15.

## Process
- global_input: RGB-D εικόνα (RealSense D405 στην παλάμη)· κείμενο "object description" + "grasp verb" ("pick"/"check")· F_c από ρεύμα κινητήρων (0.15–16 N) (§3 p.3–4, App. A p.14).
- global_output: Εκτελέσιμη Python grasp policy· τελικό άνοιγμα x, δύναμη F_out· μετρημένο k (N/m)· PCA grasp pose.
- diagram_nodes:
  - Perception + PCA
  - LLM Descriptor
  - LLM Coder
  - Alg.1 controller
  - UR5 + MAGPIE
  - Ripeness LLM
- diagram_edges:
  - Object description (εξωτερικό) -> Perception + PCA : κείμενο ερωτήματος
  - RGB-D D405 (εξωτερικό) -> Perception + PCA : RGB-D εικόνα
  - Perception + PCA -> UR5 + MAGPIE : PCA grasp pose
  - Perception + PCA -> LLM Descriptor : πλάτος w (mm)
  - Object description + grasp verb (εξωτερικό) -> LLM Descriptor : κείμενο
  - LLM Descriptor -> LLM Coder : m*, μ*, k*, Δx
  - LLM Coder -> Alg.1 controller : policy: F_min, ΔF_out
  - Alg.1 controller -> UR5 + MAGPIE : άνοιγμα x, F_out
  - UR5 + MAGPIE -> Alg.1 controller : F_c (ρεύμα) — feedback
  - Alg.1 controller -> Ripeness LLM : μετρημένο k (κλάδος)
  - Χρήστης -> LLM Descriptor : re-query "larger, try again" (§4.1)
- steps:

| step/module | input signals | operation / equation | output signals |
|---|---|---|---|
| 1. Perception (OWL-ViT + SAM) | RGB-D, object description | Open-vocab detection → mask → crop depth → point cloud | Point cloud αντικειμένου (§3 p.3–4) |
| 2. PCA grasp pose | Point cloud | Άξονες = 3 principal axes· θέση = mean σημείων (κώδικας, όχι paper) | Grasp pose, ελάχιστο πλάτος w (mm) |
| 3. LLM Descriptor "Thinker" (GPT-4) | description, verb, w | Template App. A.3: m* (g), μ*, k* (N/m), Δx, απόκλιση F | Structured description |
| 4. LLM Coder (GPT-4) | Structured description | F_min = m*·9.81/(μ*·1000)· ΔF_out = max(0.01, Δx·k*·10⁻⁴) (App. A.4 p.19) | Python policy (MAGPIE API) |
| 5. Adaptive controller (Alg.1 p.5) | F_min, ΔF_out, Δx, w, F_c | while F_c ≤ F_min: F_out += c·k·Δx, x −= Δx, c=0.1 | x_final, F_out, k = F_c/Δx |
| 6. Κλάδος ripeness (GPT-3.5) | μετρημένο k, όνομα, verb "check" | Στόχος F_c 0.5 N (avocado) / 0.2 N (tomato)· LLM reasoning | Κατάταξη ωρίμανσης, ημέρες (Fig.6) |

  Εξίσωση (Eq.1, §3.1 p.5): F_{a,slip} < mg/μ = F_min ≤ F_{min,LLM} = m*g/μ*, με F_a = F_left + F_right, F_f = μF_a (p.4)· δηλ. ανά δάχτυλο mg/(2μ). Πλήρης μορφή F_min = m(g + a_lift)/μ, αλλά a_lift αγνοείται σκόπιμα ("err closer to slip", §3.2 p.5). Clamps: F_min ≥ 0.15 N, ΔF_out ≥ 0.01 N (App. A.1 p.14).
- training: Base DG: GPT-4 zero-shot, καμία εκπαίδευση. DG-FT: GPT-3.5-Turbo finetuned σε 6000 PhysObjects captions ως pairwise Q&A (μάζα, ευθραυστότητα, παραμορφωσιμότητα)· loss/hyperparams: Δεν αναφέρεται. Setup: c=0.1· baselines χειροκίνητα tuned (§3.3–3.4 p.5–6).
- inference: description+verb → OWL-ViT/SAM → PCA pose, w → Thinker → Coder (GPT-4, 9.98 s) → Alg.1 κλείνει έως F_c > F_min → lift (λεπτομέρειες: Δεν αναφέρεται). Σύνολο 14.11 s vs ~0.5 s force-limited (§3.2 p.5).
- sources: §3 p.3–4· §3.1–3.3 p.4–6· Eq.1, Alg.1 p.5· App. A p.14· App. A.3–A.5 p.16–21· repo magpie/perception/pcd.py.

## Limitations
- rows:

| tag | limitation (+locator) | why it exists | when / what it affects |
|---|---|---|---|
| [Σ] | Slip σε toy (από ουρά), spray bottle, σακούλες: "lever forces" > F_min (p.8) | Συγγραφείς: μη-γραμμικά/πολύ compliant, ογκώδη· [Ε] F_min χωρίς όρο ροπής· μόνο in-place (FAQ) | Αποδεδειγμένη: toy DG 7/10, In-Place/In-Motion/F.L. 10/10 (Tab.2 p.7) |
| [Σ] | Εξάρτηση από σταθερές, ακριβείς εκτιμήσεις· διακύμανση και robustness πέρα από μάζα ανεξέλεγκτες (§5 p.10) | μ*, k* ίδια σε όλα τα μοντέλα (Tab.3)· GT με σταθερό μ=0.33 (p.5) | Ακρίβεια μ: Δεν αξιολογήθηκε· k* λάθος ×6.5 (§4.2 p.9) |
| [Ε] | Η επιτυχία στηρίζεται σε υπερεκτίμηση μάζας ×2.5 ως περιθώριο ασφαλείας | Ακριβέστερη m (FT/CoT) → περισσότερα slips σε noodles/taco (p.8)· a_lift αγνοείται | Σε φρούτα με όριο μώλωπα, το περιθώριο γίνεται υπερσυμπίεση· μη ελεγμένο |
| [Ε] | PCA pose στο ορατό point cloud· θέση = centroid (κώδικας)· χωρίς CoM (§3 p.4) | Pose μόνο γεωμετρικό· LLM δεν επηρεάζει θέση λαβής | Καμπύλη μπανάνα: offset d από CoM· μπανάνα Δεν αξιολογήθηκε (Tab.1) |

- future_work_authors [Σ]: Επαναληπτικές παρατηρήσεις από mobile robots/humanoids για βελτίωση εκτιμήσεων· perception + φυσική αλληλεπίδραση για πληροφορία υψηλότερης πιστότητας· finetuning σε τέτοια δεδομένα για OOD αντικείμενα (§5 p.10).
- our_test [Ε]: Μπανάνες + printed replicas ίδιου σχήματος, έρμα σε μετατοπισμένο CoM (d=0…L/3), ίδια περιγραφή → ίδια F/pose από DeliGrasp. Rotational slip ↑ με d, ενώ torque-aware F ≥ 3mgd/(4μa) κρατά → επιβεβαίωση· slip σταθερό → απόρριψη.
- takeaway: Συμπέρασμα υπό προϋποθέσεις: LLM-priors (m, μ) αρκούν για ελάχιστη δύναμη σε συμπαγή, κεντρικά πιασμένα αντικείμενα· για μπανάνα λείπουν CoM, ροπή, επαλήθευση μ.
- sources: Tab.2 p.7· §4 p.7–8· Tab.3 p.9· §4.2 p.9· §5 p.10· deligrasp.github.io FAQ· repo pcd.py.

## Synthesis line
- adds: LLM-εκτιμώμενα m, μ, k → first-principles F_min και gains ελεγκτή · assumes: σημειακή μάζα στο κέντρο λαβής· in-place λαβή· a_lift = 0 · leaves_open: CoM, ροπή, ακρίβεια μ, όρια μώλωπα σε φρούτα
- banana_relevance: mass: ναι, LLM m* από κείμενο (§3.2 p.5, Tab.3/5/7)· CoM: όχι (Δεν αναφέρεται)· grasp pose: ναι αλλά γεωμετρικό PCA, ανεξάρτητο από μάζα/CoM (§3 p.4)· grip force: ναι, F_min = m*g/μ* + Alg.1 (Eq.1, p.5)· torque term: όχι — "lever forces" μόνο ως ερμηνεία αποτυχίας (p.8). Φρούτα: raspberry, mandarin, avocado (+tomatoes ripeness)· μπανάνα: Δεν αξιολογήθηκε.
