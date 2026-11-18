# P04 — U-GRAPH: Learning to Double Guess (CoM με δύο περιστροφές καρπού)

## Reference
- full: Shengmiao Jin, Yuchen Mo, Wenzhen Yuan (UIUC) · 2025 · "Learning to Double Guess: An Active Perception Approach for Estimating the Center of Mass of Arbitrary Objects", IEEE ICRA 2025, pp. 5843–5849, DOI 10.1109/ICRA55743.2025.11127607 (venue επιβεβαιωμένο: εγγραφή proceedings στο Crossref + arXiv comment "Accepted to ICRA 25" + project page) · arXiv:2502.02663v2 (27 Feb 2025· v1 4 Feb 2025) · https://arxiv.org/abs/2502.02663 · project: https://leumasnij.github.io/double_guessing · code: https://github.com/leumasnij/double_guessing (δημόσιο, χωρίς license, README μίας γραμμής, χωρίς dataset/weights στο README· δεν ελέγχθηκε αν ταυτίζεται με το paper)
- short_title: U-GRAPH: CoM με δύο περιστροφές
- read: full text v2 (arXiv HTML + PDF, 7 σελ.): §I–VI, Fig. 1–5, Tab. I–II, references. Δεν υπάρχει appendix. Τιμές Fig. 5 μόνο από ανάγνωση γραφήματος. Το "U-GRAPH" είναι το όνομα της μεθόδου, όχι ο τίτλος.

## Overview
- what: 3-D CoM ήδη πιασμένου αντικειμένου από wrist F/T. Το BNN δίνει μ,σ, το ActiveNet διαλέγει 2η περιστροφή καρπού, οι δύο εκτιμήσεις συγχωνεύονται (Gaussian).
- problem: Το ρομπότ πιάνει άγνωστο rigid αντικείμενο και χρειάζεται CoM για σταθερό grasp. Η αναλυτική λύση μίας F/T μέτρησης αποτυγχάνει (θόρυβος, in-hand slip), χωρίς dz ή uncertainty (§I, σ.1).
- prior_work: Analytical r=τ×F/|F|²: θόρυβος, slip, z αόρατο σε κάθετο grasp (§I· §V-A, σ.4–5). Hyland'23 (pushing, 2-D CoM), McGovern'19 (RL σε sim), McGovern & Xiao'22: «όχι γενικεύσιμα για 3-D CoM» (§II-B, σ.2).
- insight_design: Μία κάθετη μέτρηση δεν βλέπει το dz → μια ενημερωμένη 2η orientation προσθέτει πληροφορία. Υπάρχουν πολλές «καλές» δράσεις, όχι μία. Άρα BNN (μ,σ) + ActiveNet που βαθμολογεί grid δράσεων, όχι regression (§I· §III-C, σ.3).
- C1: BNN (MLP 256-128-64, Pyro MCMC/NUTS): από 6-D F/T + 2-D orientation σε 3-D CoM, μαζί με σ (§III-B· Fig. 3a· §IV-C, σ.4).
- C2: ActiveNet (MLP 1024-1024-512-64) + grid search: δίνει score σε κάθε 2-DoF περιστροφή, κρατά το min και κάνει inverse-variance fusion (§III-C/D· Fig. 3b-c, σ.3–4).
- C3: Δεδομένα μόνο από πραγματικό ρομπότ: 2 printed αντικείμενα + βαρίδια, 204 grasps, 18.893 readings, ~150 h. Zero-shot σε 12 οικιακά αντικείμενα (§IV-B, σ.4· Tab. I).
- evidence: 12 αντικείμενα (43–613 g) × 5 grasps, μέσο σφάλμα ανά άξονα (mm). Baselines: Analytical, One Grasp, Random Rotate. Δηλώνεται 1.47 cm / 7.6 % (ορισμός δεν δίνεται, §I), «καλύτερο σε 10/12» (§V-E). Από Tab. I [Ε]: νόρμα 13.5 vs 18.3/26.4/25.8 mm, Z 7.9 vs 13.7.
- sources: arXiv:2502.02663v2 §I, §III, §IV-B/C, §V-A–E· Fig. 3, 5· Tab. I–II· Crossref DOI.

## Process
- global_input: Wrist 6-D F/T (Fx..Tz, Nordbo 1 kHz, tare με άδεια λαβή) σε 2 orientations + 2-D orientation (R1,R2). Αντικείμενο ήδη πιασμένο. Χωρίς vision.
- global_output: 3-D CoM offset (dx,dy,dz) από το grasp point, σε world frame, με posterior μ (σ ανά μέτρηση). Μάζα: δεν δίνεται.
- diagram_nodes:
  1. Grasp [0,0]
  2. BNN (NUTS)
  3. ActiveNet grid
  4. Wrist rotation
  5. Gaussian fusion
- diagram_edges:
  - (εξωτερικό) προκαθορισμένο grasp point -> Grasp [0,0] : δεδομένο grasp
  - Grasp [0,0] -> BNN (NUTS) : F/T₁ + (0,0)
  - BNN (NUTS) -> ActiveNet grid : μ₁, σ₁
  - ActiveNet grid -> Wrist rotation : a* = argmin score
  - Wrist rotation -> BNN (NUTS) : F/T₂ + a* (2η κλήση)
  - BNN (NUTS) -> Gaussian fusion : μ₁,σ₁ · μ₂,σ₂
  - Gaussian fusion -> έξοδος : CoM (dx,dy,dz)
- steps:

| step/module | input signals | operation / equation | output signals |
|---|---|---|---|
| F/T reading + tare | F/T με αντικείμενο, F/T με άδεια λαβή | διαφορά των δύο readings (§IV-B) | 6-D F/T₁ στο [0,0] |
| BNN (Bayesian MLP 256-128-64) | 6-D F/T + 2-D orientation (8-D, Fig. 3c) | δείγματα posterior MCMC/NUTS → μέσος όρος, std (§III-B) | μ₁, σ₁ (3-D CoM) |
| ActiveNet (MLP 1024-1024-512-64) + grid | μ₁, σ₁, υποψήφια δράση a (2-D) | score(a) = προβλεπόμενο σφάλμα BNN, a* = argmin (§III-C) | a* (τελευταίες 2 αρθρώσεις) |
| Περιστροφή + 2η μέτρηση | a*, ίδιο grasp | εκτέλεση της a*, μετά BNN(F/T₂, a*) (§III-D) | μ₂, σ₂ |
| Gaussian fusion | μ₁, σ₁, μ₂, σ₂ | μ=(μ₁/σ₁²+μ₂/σ₂²)/(1/σ₁²+1/σ₂²) (§III-D, Eq. χωρίς αριθμό) | CoM (dx,dy,dz) |

- training: BNN: deterministic MLP pretrain (RAdam 1e-3, 500 ep) ως means, std 0.5, Pyro NUTS 1000 samples/200 warmup, target dx,dy,dz από AprilTags. ActiveNet: BNN frozen (Fig. 3b), label = σφάλμα μετά από a. Loss: Δεν αναφέρεται.
- inference: Grasp σε προκαθορισμένο σημείο με orientation [0,0], μετά F/T₁ → BNN → grid search του ActiveNet → περιστροφή → F/T₂ → BNN → fusion. Ένα grasp, χωρίς regrasp. Grid resolution και εύρος γωνιών: Δεν αναφέρεται.
- sources: §III-A–D (σ.2–4)· Fig. 3a-c (σ.3)· §IV-B/C (σ.4)· §V-C (σ.5).

## Limitations
- rows:

| tag | limitation (+locator) | why it exists | when / what it affects |
|---|---|---|---|
| [Σ] | Δυσκολία με μεγάλα slips, βαριά αντικείμενα ή CoM μακριά από το grasp (§V-E, σ.6) | Δεν μετριέται slip, υποτίθεται σταθερό rigid grasp | Δηλώνεται, δεν ποσοτικοποιείται. Αφορά off-CoM μπανάνα με χαμηλή grip force |
| [Σ] | Ελαφριά: ασθενές F/T σήμα (§V-E). 43.4 g: 7–12 mm vs 4.4–6.4 (Tab. II) | Το F/T σήμα δεν ξεπερνά τον θόρυβο, training μόνο 127–585 g (§V-E) | Αποδεδειγμένη πτώση εκτός εύρους. Μπανάνα 120–200 g: κάτω όριο του εύρους |
| [Ε] | Το Analytical τρέχει μόνο στο [0,0], χωρίς baseline least-squares με δύο orientations (§V-A) | Η κλασική identification (Atkeson) ούτε αναφέρεται ούτε συγκρίνεται (refs [1]–[30]) | Κέρδος κυρίως σε Z, ίσως φυσική, όχι BNN. Y: Analytical 5.2 vs 6.2 mm |
| [Ε] | Πιθανώς μη βαθμονομημένο σ: Random Rotate ≈ One Grasp, χειρότερο σε 5/12 (Tab. I) | Η inverse-variance fusion θα έπρεπε να υποβαθμίζει μια κακή 2η μέτρηση | Calibration δεν αξιολογήθηκε. Αφορά την επιλογή δράσης και την ασφάλεια |

- future_work_authors [Σ]: Περισσότερες δράσεις και συνεχής ενημέρωση του CoM. Μελέτη βέλτιστου αριθμού περιστροφών και σύγκλισης (§V-E, σ.5). Fingertip GelSight για μέτρηση slip (§V-E, σ.6).
- our_test [Ε]: Μπανάνες + printed replicas με βαρίδι σε 3 θέσεις (γνωστό CoM), grip ≤3.3 N, AprilTag στο φρούτο. U-GRAPH vs least-squares στις ίδιες 2 orientations. Slip ή σφάλμα >10 mm επιβεβαιώνει την ανησυχία.
- takeaway: Συμπέρασμα υπό προϋποθέσεις: σε rigid αντικείμενα 127–585 g χωρίς slip, δύο F/T readings δίνουν CoM ~1–1.5 cm. Για μπανάνα με ήπια grip force: αναπόδεικτο.
- sources: §V-A (σ.4–5)· §V-D/E (σ.5–6)· Tab. I–II (σ.6)· δικός μας επανυπολογισμός από Tab. I.

## Synthesis line
- adds: 2η περιστροφή καρπού με οδηγό το uncertainty· 3-D CoM από 2 readings · assumes: rigid, ήδη πιασμένο, χωρίς slip, 127–585 g, κάθετο grasp · leaves_open: grasp pose, grip force, ανίχνευση slip, ελαφριά/εύθραυστα, calibration του σ
- banana_relevance: mass: όχι (έξοδος μόνο το 3-D CoM, Fig. 3a· το |F| μένει έμμεσο) · CoM: ναι (dx,dy,dz, §III-A· Tab. I) · grasp pose: όχι (grasp point προκαθορισμένο, §V-C· αντί για regrasp κάνει περιστροφή, §VI) · grip force: όχι (Δεν αναφέρεται, §IV-A) · torque term: μόνο ως είσοδος τ και στο analytical baseline τ×F/|F|² (§V-A, Fig. 3c), χωρίς μοντέλο torsional slip
