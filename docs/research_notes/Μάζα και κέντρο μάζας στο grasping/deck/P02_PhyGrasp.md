# P02 — PhyGrasp: physics-informed LMM για grasping

## Reference
- full: Guo D., Xiang Y., Zhao S. et al. (7 συγγραφείς· + X. Zhu, M. Tomizuka, M. Ding, W. Zhan· UC Berkeley) · 2024 · arXiv preprint — venue μη επιβεβαιωμένο (έλεγχος 2026-11-18: arXiv abs μόνο v1, χωρίς Comments/Journal-ref· DBLP μόνο CoRR· project page και README του repo παραπέμπουν μόνο στο arXiv) · arXiv:2402.16836v1 (26 Feb 2024, μοναδική έκδοση) · https://arxiv.org/abs/2402.16836 · project: https://sites.google.com/view/phygrasp · code: https://github.com/dkguo/PhyGrasp
- short_title: PhyGrasp: physics-informed LMM grasping
- read: full text v1 (arXiv HTML + PDF, 12 σελ.: 8 κείμενο, 4 references): Abstract, §I–VI, Listings 1–3, Eq. 1–6, Fig. 1–7 (εικόνες ελέγχθηκαν οπτικά, π.χ. διαστάσεις Fig. 4), Tab. I–IV. Δεν υπάρχει appendix/supplement. Επίσης: project page (τα βίντεο δεν προβλήθηκαν) και ο κώδικας του repo dkguo/PhyGrasp (μόνο κείμενο, δεν εκτελέστηκε· ένα push 2024-02-27, χωρίς license· `data`/`checkpoints` είναι symlinks σε τοπικά paths, άρα δεδομένα και weights ΔΕΝ διατίθενται· ανοιχτά issues #1–2 ζητούν δεδομένα/README). Ασυνέπειες paper: «16 materials» (§III-A, p.3) ενώ το Fig. 2 και το repo `dataset/materials.json` έχουν 36· Llama [68] (§IV-A2, p.5) vs Llama 2 [69] (§I, Fig. 3)· 193,856 (§III-A) vs «195K» (Abstract)· δ_q στο κείμενο vs δ_n στο Eq. 5· Tab. IV: GraspNet challenging Overall 0.2, ενώ ο μέσος των 0.0/0.2/0.0 είναι 0.07· Tab. I: στο top-5 η πτώση στο hard set είναι μεγαλύτερη για PhyGrasp (−6.8) απ' ό,τι για GraspNet (−5.6), άρα ο ισχυρισμός «maintains its effectiveness» (§V-A3) ισχύει μόνο στο top-1. Ο κώδικας διαφέρει από το paper: objective = min s (slack του friction cone) αντί για min‖f_c‖· F_ext = m·g στο CoM, σε σταθερή διεύθυνση +z του αντικειμένου· ε = 10^fragility N (fragility 1–5)· torsional ροπή soft-contact χωρίς όριο και λάθος indexing του cone στη 2η επαφή· στο sim τα δάχτυλα σπρώχνουν με σταθερή δύναμη ≈9.8×10⁴ N, χωρίς έλεγχο fragility (`grasp/force_optimization.py`, `dataset/generate_data.py`, `evaluation/main.py`).

## Overview
- what: Multimodal μοντέλο: point cloud + γλωσσική περιγραφή υλικών/ιδιοτήτων ανά part → per-point grasp affordance και ζεύγη σημείων επαφής (parallel grasp). Δεν βγάζει force ούτε CoM.
- problem: Οι grasp detectors διαλέγουν pose από 3D σχήμα, αγνοώντας part-level physics (υλικό, fragility, mass, friction) → ζημιά σε long-tailed αντικείμενα. Τα LLMs δεν έχουν 3D αντίληψη (§I, Fig. 1).
- prior_work: GraspNet-1B [19] και AnyGrasp [21]: μόνο σχήμα, σταθερές φυσικές παράμετροι (§I, §II-4). PG-VLM [23]: physics υψηλού επιπέδου, χωρίς low-level grasp (§II-1). Ένδειξη: GraspNet −5.9 μον. top-1 στο hard set (Tab. I).
- insight_design: Παρατήρηση: το LLM έχει physics commonsense χωρίς 3D· ο 3D encoder έχει σχήμα/parts χωρίς physics (§I) → γεφύρωση: frozen Llama 2 + PointNeXt, εκπαιδεύσιμο bridge, εποπτεία από analytic force closure, τυχαία υλικά/part (§III–IV).
- C1: PhyPartNet: 193,856 instances από PartNet, με υλικό ανά part (ρ, μ, fragility) → mass, CoM, max force· analytic labels + περιγραφές GPT-3.5 (§III-A–C, Fig. 2–3).
- C2: PhyGrasp: frozen PointNeXt (global 1024, local n×64) + Llama 2 layer-20 (4096) → bridge MLP → affordance (n×1) + pair embeddings (n×32) (§IV, Fig. 4).
- C3: Αξιολόγηση: PyBullet (general/hard set, ablations) + FANUC LR Mate 200iD/7L, 3 αντικείμενα × normal/challenging (§V, Tab. I–IV).
- evidence: PhyPartNet sim (PyBullet), success top-1/top-5: PhyGrasp 61.5/86.0 (general), 59.7/79.2 (hard) vs GraspNet 56.4/83.2, 50.5/77.6· analytic 78.0/92.1 (Tab. I). Real top-5, n=5, normal/challenging: banana 0.4/0.6 vs GraspNet 0.2/0.0· hammer 0.6/0.6 vs 0.2/0.2 (Tab. IV).
- sources: arXiv 2402.16836v1: Abstract, §I–II (pp.1–3), §III–IV (pp.3–6), §V (pp.6–8), Fig. 1–6, Tab. I–IV· project page.

## Process
- global_input: Point cloud 2,048 σημείων (n×3) από mesh (sim: PartNet· real: iPhone 13 Pro Reality Composer) + κείμενο (GPT-3.5 summary ή ανθρώπινο prompt)· γνωστό object pose.
- global_output: Per-point affordance (n×1) + pair embeddings (n×32) → top-k ζεύγη σημείων επαφής για parallel gripper. Ούτε force ούτε CoM.
- diagram_nodes:
  - PointNeXt (frozen)
  - Llama 2 (frozen)
  - Bridge MLP
  - Output heads
  - Pair selection
  - Analytic labeler
- diagram_edges:
  - Point cloud (εξωτ.) -> PointNeXt (frozen) : xyz n×3
  - Point cloud (εξωτ.) -> Bridge MLP : xyz skip n×3
  - Κείμενο (εξωτ.) -> Llama 2 (frozen) : object name / prompt
  - GPT-3.5 (εξωτ.) -> Llama 2 (frozen) : summary (training)
  - PointNeXt (frozen) -> Bridge MLP : global 1024, local n×64
  - Llama 2 (frozen) -> Bridge MLP : layer-20 vector 4096
  - Bridge MLP -> Output heads : fused n×131
  - Output heads -> Pair selection : affordance n×1, emb n×32
  - Pair selection -> Robot (εξωτ.: PyBullet + FANUC) : contact pair, top-5
  - Mesh + υλικά (εξωτ.) -> Analytic labeler : CoM, μ, ε, m·g
  - Analytic labeler -> Output heads : GT map, pos/neg (training)
- steps:

| step/module | input signals | operation / equation | output signals |
|---|---|---|---|
| Analytic labeler (μόνο training) | part meshes· ρ, μ, fragility ανά part· CoM | ray-shooting ζεύγη· Eq.1 min‖f_c‖, Gf_c=F_ext, f_c∈K_g, \|f_c\|≤ε | pos/neg ζεύγη· Gaussian affordance (2,048 σημεία) |
| PointNeXt (frozen) | point cloud n×3 | encoder ModelNet40· encoder + part-seg decoder ShapeNet | global (1024,)· local (n,64) |
| Llama 2 (frozen) | κείμενο: GPT-3.5 summary ή ανθρώπινο prompt | representation 20ού layer· token pooling: Δεν αναφέρεται | (4096,) |
| Bridge MLP | (4096,), (1024,), (n,64), xyz (n,3) | MLP→128 ανά global· concat 256→MLP 64· repeat· concat | (n,131) ανά σημείο |
| Output heads | (n,131) | MLP→affordance· MLP→embeddings· pair-MLP classifier σε ζεύγη | affordance (n,1)· embeddings (n,32)· match prob. |
| Pair selection + robot | affordance, embeddings, γνωστό pose | anchor→top-1 match (Fig. 5)· PyBullet planning· εκτέλεση FANUC | ζεύγος επαφών (top-5)· grip force: Δεν αναφέρεται |

- training: Εκπαιδεύεται μόνο το bridge (encoders frozen), 173,856 instances. Targets: analytic affordance + pos/neg ζεύγη. Loss: L_g (Eq.2) + hinge L_emb (Eq.3–5) + CE L_match (Eq.6), βάρη AWL. Hyperparams: Δεν αναφέρεται.
- inference: Είσοδοι: point cloud από σαρωμένο mesh + κείμενο (normal: όνομα αντικειμένου· challenging: λεπτομερείς απαιτήσεις). Forward → affordance + embeddings → anchor/top-1 ζεύγος, top-5. Γνωστό pose, PyBullet motion planning, FANUC. Δύναμη: Δεν αναφέρεται.
- sources: §III-B (Eq.1, p.4), §IV-A–C (Eq.2–6, pp.5–6), Fig. 3–5, §V-A1, §V-B1 (p.7)· anchor selection: repo `demo/main.py`.

## Limitations
- rows:

| tag | limitation (+locator) | why it exists | when / what it affects |
|---|---|---|---|
| [Σ] | Ασυνήθη σχήματα, χοντρή PartNet κατάτμηση, pair mismatch ίδιας επιφάνειας (§V-C, Fig. 7) | Ο classifier αγνοεί θέσεις σημείων· physics ορίζεται ανά PartNet part | Αποδεδειγμένη αποτυχία (sim): λάμπα, ψαλίδι, πληκτρολόγιο |
| [Σ] | Υπόθεση γνωστού, ακριβούς object pose (§V-B1, p.7) | Το pose estimation είναι εκτός σκοπού κατά τους συγγραφείς | Μη δοκιμασμένο: θορυβώδη/μερικά point clouds, clutter, άλλα φρούτα |
| [Ε] | Χωρίς grip force· labels: ε=10^fragility N ≥10 N, torsion χωρίς όριο (repo) | Η δύναμη υπάρχει μόνο στα labels· η soft-contact ροπή δεν έχει friction bound | Μπανάνα: μώλωπας 3.3–5.5 N, off-CoM rotational slip — μη δοκιμασμένα |
| [Ε] | «Εκτιμά CoG» (Fig. 6) χωρίς CoM έξοδο/μετρική· n=5 ανά σενάριο (Tab. IV) | Τα challenging prompts δηλώνουν απαιτήσεις λαβής (§V-B1)· repo: «grasp the head/cap» | Physics και instruction-following αδιαχώριστα· GraspNet χωρίς γλώσσα (άνιση σύγκριση) |

- future_work_authors [Σ]: Πιο συγκεκριμένες γλωσσικές περιγραφές, καλύτερο part segmentation, περισσότεροι τύποι αντικειμένων· loss που λαμβάνει υπόψη τις θέσεις των σημείων + post-processing που αφαιρεί ζεύγη ίδιας επιφάνειας (§V-C, p.8).
- our_test [Ε]: Αντίγραφα μπανάνας, CoM μετατοπισμένο ±3 cm· prompt ουδέτερο vs «βαρύ άκρο» vs λαβή στο μετρημένο CoM. Μετρούμε d (άξονας–CoM), rotational slip σε σταθερή F. Ίδιο ζεύγος/slip → επιβεβαιώνει ανησυχία· d↓, slip↓ → διαψεύδει.
- takeaway: Συμπέρασμα υπό προϋποθέσεις: CoM-aware μόνο όσο το δηλώνει η γλώσσα (ίδιο σχήμα+κείμενο ⇒ ίδια πρόβλεψη)· χωρίς mass/CoM/force έξοδο· για μπανάνα: prior θέσης, όχι δύναμης.
- sources: §V-B1–V-C, Fig. 6–7, Tab. I, IV (pp.7–8)· repo: `grasp/force_optimization.py`, `dataset/generate_data.py`, `demo/demo_extract_language_feature.py`.

## Synthesis line
- adds: Part-level physics (ρ, μ, fragility → CoM, max force) στα grasp labels · assumes: Γνωστό pose, πλήρες mesh, uniform υλικό ανά part, ιδιότητες σε κείμενο · leaves_open: Ρητή εκτίμηση mass/CoM, grip force, torsional slip, φρούτα/μώλωπες
- banana_relevance: mass: όχι (μόνο για τη δημιουργία labels, §III-A· έξοδοι Fig. 4) · CoM: όχι ρητά (implicit μέσω G∝CoM στα labels, §III-B· μόνο ποιοτικός ισχυρισμός, Fig. 6) · grasp pose: ναι, μερικώς (ζεύγος σημείων επαφής, §IV-B, Fig. 5· approach/orientation: Δεν αναφέρεται) · grip force: όχι (§IV-B, Fig. 4· το Eq. 1 χρησιμοποιείται μόνο για labels) · torque term: ναι, μόνο στα labels (Eq. 1, G ως προς CoM, §III-B)· [Ε] στο repo η torsion γύρω από τον άξονα λαβής δεν έχει όριο
