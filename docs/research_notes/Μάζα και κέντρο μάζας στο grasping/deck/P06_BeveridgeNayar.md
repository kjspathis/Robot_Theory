# P06 — How Firm Should a Grasp Be?

## Reference
- full: Matthew Beveridge, Shree K. Nayar (Columbia University) · 2026 · CoRL 2026: επιβεβαίωση μέσω arXiv Comments «CoRL 2026» και της λίστας δημοσιεύσεων του CAVE lab («Conference on Robot Learning (CoRL), Nov. 2026»). Τα PMLR proceedings δεν ελέγχθηκαν · arXiv:2610.11221v1 (8 Oct 2026, μοναδική έκδοση) · https://arxiv.org/abs/2610.11221 · code: Δεν αναφέρεται (κανένα link ούτε στο paper ούτε στο project page)· διαθέσιμο μόνο το dataset Squash (footnote 1, p.2): https://cave.cs.columbia.edu/repository/Squash
- short_title: How Firm Should a Grasp Be?
- read: full text v1 (arXiv HTML + PDF, 24 σελ.): §1–8, Figs 1–8, Tab. 1, ολόκληρο το Supplementary S1–S5 (Figs S1–S4, Tab. S1). Οι τιμές του Fig. 6d και η εικόνα του Fig. 8 διαβάστηκαν από το PDF (p.8–9).

## Overview
- what: Visuotactile online εκτίμηση θ=(E, m, μ, τ) κατά grip/lift → ελάχιστη grip force από Hertz contact + adhesion τA· έξοδος: target force ανά jaw @250 Hz.
- problem: Fragile produce: πολλή δύναμη → bruise, λίγη → πτώση. Ιδιότητες (m, E, μ) άγνωστες a priori, διαφέρουν ανά instance· probing πριν το grasp αργό, heuristic gentle grasping δεν εκτιμά υλικό (§1–2).
- prior_work: Probing πριν το grasp [Li RA-L'25· Nakahara & Calandra IROS'25]: χρονοβόρο (§1 p.1). End-to-end/tactile diffusion [60]: όχι real-time, ευρετική force (§2 p.3). Slip-reactive [85, 86]: MAE 0.71–1.12 vs 0.51 N (Tab. 1).
- insight_design: Μαλακά σώματα: A(F) μεγαλώνει με F, adhesion τA προσθέτει φέρουσα ικανότητα (Bowden & Tabor, Fig. 2) → closed-form Hertz αντί FEA ανά update (§3 p.4) → learned likelihood επαναζυγίζει δείγματα class prior· force = E[f(θ)] (§5).
- C1: Squash: 270 instances / 52 κλάσεις produce (περιλαμβάνει banana)· 3D scans + μετρημένα m, όγκος, E, μ, τ ανά instance (§4 p.4, Fig. 3).
- C2: Visuotactile likelihood model ψ (CNN + CfC + likelihood head) με importance sampling πάνω σε class prior· εκπαίδευση σε 200k UIPC sims με adhesion (§5 p.5–6, §S3).
- C3: Closed-loop force control 250 Hz σε UR5 + WSG50 + GelSight Mini + load cells· ripeness sorting ως παράπλευρη εφαρμογή (§6, Fig. 6, §S5).
- evidence: Sim (5k held-out, 15% Squash): per-jaw MAE 0.51 N vs class prior 0.70, Naïve 2.18· success 0.95/0.89/1.00 (Ours/prior/Naïve· CIs επικαλύπτονται, Tab. 1). Real (29 produce ×3 poses): MAE 0.21±0.14 vs 0.46±0.40/1.99±0.33· success 0.97/0.72/1.00 (Fig. 6e). Mass sim: r=0.88, MAPE 0.49 (§6, Tab. S1).
- sources: arXiv 2610.11221v1: §1–3 (p.1–4), §4–5 (p.4–6), Tab. 1 (p.7), Figs 6–8 (p.8–9), §7 (p.9), Tab. S1 (p.24).

## Process
- global_input: Class c (observe· μέθοδος Δεν αναφέρεται)· ανά jaw: GelSight Mini image I(t) (25 Hz→interp. 250 Hz), load cell F_load(t) [N] (50 kHz)· 28-D control vector.
- global_output: Target grip force F_min(t) ανά jaw [N] @250 Hz → PID gripper· posterior θ(t)=(E, m, μ, τ)· όχι grasp pose.
- diagram_nodes:
  - Class prior (Squash)
  - Tactile + load sensors
  - Encoder + CfC
  - Likelihood + IS
  - Force law f(θ)
  - PID gripper
- diagram_edges:
  - Observe (εξωτερικό) -> Class prior (Squash) : class label c
  - Squash offline (εξωτερικό) -> Class prior (Squash) : μετρημένα (E, m, μ, τ)
  - Class prior (Squash) -> Likelihood + IS : 512 samples θ_j
  - Class prior (Squash) -> Force law f(θ) : θ_j, μία φορά
  - Tactile + load sensors -> Encoder + CfC : I(t), F_load(t), ctrl
  - Encoder + CfC -> Likelihood + IS : hidden h(t)
  - Likelihood + IS -> Force law f(θ) : weights α_j(t)
  - Force law f(θ) -> PID gripper : F_min(t)=Σα_jF_min,j
  - PID gripper -> Tactile + load sensors : squeeze/lift (feedback loop)
- steps:

| step/module | input signals | operation / equation | output signals |
|---|---|---|---|
| 1. Class prior (Squash) | class c· μετρήσεις Squash | truncated Gaussian p_c(θ)· N=512 θ_j, σταθερά ανά grasp (§S3.1) | {θ_j}· αρχική F_min,c (Eq. 1) |
| 2. Encoder + CfC (ψ) | I(t) ανά jaw (H×W), F_load(t), 28-D ctrl | CNN 1→16→32→64 + MLP· h(t)=CfC(x(t), h(t−1)) (Eq. S3) | h(t) ∈ R^256 |
| 3. Likelihood head + IS | h(t), z_j = ln θ_j | S_j=S_ψ(h(t), z_j)· α_j=softmax(S_j) (Eq. 3–4) | α_j(t)· θ(t)=Σα_jθ_j (Eq. S9) |
| 4. Force law (Hertz + adhesion) | θ_j· R* (online πηγή Δεν αναφέρεται) | f(θ)=min{F: μF+τA(F;E)≥mg}, A=π(3FR*/4E*)^{2/3} (Eq. 5, 2) | F_min,j [N]· χωρίς όρο torque/CoM· «total F» vs per-jaw ασαφές [Ε] |
| 5. Expectation + PID | α_j(t), F_min,j | F_min(t)=Σα_jF_min,j (Eq. S8)· PID @250 Hz (§S5) | jaw command → νέα I(t), F_load(t) |

- training: Setup Squash: m με ζυγαριά, E*=3F/(4L)√(π/A) από compression, (μ,τ) με least squares σε drop tests (§4). Training: 200k UIPC sims· InfoNCE (K=127 prior negatives) + 0.1·MSE(z_gt)· εκπαιδεύονται encoder, CfC, head (§S3.2)· GT θ μόνο στο training.
- inference: Observe → class c → 512 θ_j, F_min,j μία φορά. Ανά βήμα (250 Hz): encode I, F_load → h(t) → α_j → F_min(t) → PID. Το grip ενημερώνει E, το lift ενημερώνει m, μ, τ (§5 p.5). Καμία ρύθμιση grasp pose.
- sources: §3 Eq. 1–2 (p.3–4)· §5 Eq. 3–5, Figs 4–5 (p.5–6)· §S2.2–S2.4 (p.18–19)· §S3 Eq. S2–S11 (p.20–22)· §S5 (p.24).

## Limitations
- rows:

| tag | limitation (+locator) | why it exists | when / what it affects |
|---|---|---|---|
| [Σ] | Grasp pose εκτός scope· «a banana picked up by one end»: μεγάλες F (§7) | Το pose θεωρείται δεδομένο από υπάρχοντα planner [10, 11] (§1 p.2)· μόνο parallel-jaw | Bananas από το άκρο / off-CoM: μη ελεγμένο (untested) |
| [Ε] | Κανένας όρος torque/CoM: f(θ) περιέχει μόνο μF+τA≥mg (Eq. 5)· το θ δεν έχει CoM | Sim: object centered, pads συμμετρικά (§S2.2 p.18) → μάλλον μηδενική ροπή στα training data | Off-CoM banana: rotational slip δεν προβλέπεται· F_min ανεξάρτητο του lever arm d (untested) |
| [Ε] | Αδύναμη τεκμηρίωση damage: sim Excess 0.21 vs class prior 0.22 N (Tab. 1) | Το Excess είναι proxy (§6 p.9)· bruise μόνο ποιοτικά, Fig. 8: n=1/μέθοδο, χωρίς δυνάμεις | Fig. 6d banana: class prior ≈0.6 < optimal ≈1.0 N· αντιφάσκει με «overexerts» (Fig. 8) |
| [Σ] | Απόδοση πέφτει μακριά από class prior (Fig. S4, §S4 p.22)· ομοιόμορφες ιδιότητες επιφάνειας (§7) | [Ε] 512 δείγματα prior, σταθερά ανά grasp (§S3.1)· ένα θ ανά αντικείμενο | Άγουρη/υπερώριμη ή ανομοιογενής banana: demonstrated degradation (Fig. S4) |

- future_work_authors [Σ]: Επιλογή grasp poses χωρίς μεγάλες δυνάμεις (banana από άκρο)· dexterous hands που «cradle»· sensors υψηλού rate+resolution· αντικείμενα χωρίς priors· χωρικά μεταβαλλόμενες ιδιότητες (§7 p.9)· grasp-pose optimization (§8 p.9).
- our_test [Ε]: Bananas + 3D-printed replicas ίδιας m με CoM μετατοπισμένο κατά d. Grasp σε d=0, L/4, άκρο· σύγκριση F_min(t) με drop-test GT και 3mgd/(4μa). F_min σταθερό ενώ GT/rotational slip αυξάνουν με d: επιβεβαίωση· αλλιώς διάψευση.
- takeaway: Συμπέρασμα υπό προϋποθέσεις: αν το grasp pose είναι κοντά στο CoM και το υλικό ομοιογενές, δίνει σχεδόν ελάχιστη translational δύναμη· για off-CoM bananas δεν τεκμηριώνεται.
- sources: §7 p.9· §1 p.2· Eq. 5 p.6· §S2.2 p.18· Tab. 1 p.7· Fig. 6d p.8· Fig. 8 p.9· Fig. S4 p.23· §S4 p.22.

## Synthesis line
- adds: Online Bayesian (E,m,μ,τ) από tactile → ελάχιστη force με Hertz+adhesion · assumes: Δοσμένο grasp pose, ομοιογενές υλικό, quasi-static lift, class prior, σφαιρική επαφή Hertz · leaves_open: Torque/CoM, επιλογή grasp pose, bruise threshold, επιταχύνσεις μεταφοράς
- banana_relevance: estimates mass: yes (m από shear/slip στο lift, §5 p.5· r_m=0.88 sim, §6 p.7) · CoM: no (θ=(E,m,μ,τ), §5, §S3.1) · sets grasp pose: no ([Σ] §1 p.2, §7 p.9) · sets grip force: yes (Eq. 5, Eq. S8) · torque term: no (Eq. 1/5 μόνο μF+τA≥mg· δεν βρέθηκε όρος ροπής στο κείμενο)
