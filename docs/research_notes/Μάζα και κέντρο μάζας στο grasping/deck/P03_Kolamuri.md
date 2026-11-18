# P03 — GelSight rotation measurement για regrasp προς CoG

## Reference
- full: Raj Kolamuri*, Zilin Si*, Yufan Zhang, Arpit Agarwal, Wenzhen Yuan (*equal contribution· CMU) · 2021 · IEEE/RSJ IROS 2021, pp. 6809–6816, DOI 10.1109/IROS51168.2021.9636488 (επιβεβαίωση: Crossref DOI record + CMU RI publication page· το arXiv δεν έχει comment/journal-ref) · arXiv:2108.00301v1 (μοναδική έκδοση, 31 Jul 2021) · https://arxiv.org/abs/2108.00301
- short_title: Tactile rotation → regrasp προς CoG
- read: full text v1 (arXiv HTML + PDF 8 σελ. για page locators)· διαβάστηκαν §I–V, Eq. 1–4, Fig. 1–13 (Fig. 7, 10, 11, 13 από εικόνα), references· appendix δεν υπάρχει. Κώδικας: Δεν αναφέρεται στο paper· δεν βρέθηκε public repo (έλεγχος GitHub authors/lab, 2026-11-18). Αντικείμενα: 24 οικιακά (Fig. 7, p.6): εργαλεία (spatula, wrench, vernier calliper, mallet, knife), συσκευασίες/μπουκάλια, pill box με marbles, LEGO, soft (sponge bar, toothpaste)· μάζες Δεν αναφέρεται· κανένα φρούτο. Σημειώσεις επαλήθευσης [Ε]: (α) το paper λέει «center of gravity» (= CoM σε ομογενές πεδίο βαρύτητας)· (β) κείμενο «spatula … (13, 22 in Fig. 7)» αλλά στο Fig. 7 η spatula είναι #12, #13 = ξύλινη κουτάλα (§IV-B p.7)· (γ) κείμενο «18 objects», Fig. 13 δείχνει 13 αντικείμενα / 17 διαμορφώσεις μάζας· (δ) «1.5 regrasps» για spatula/vernier δεν συμφωνεί με Fig. 13 (#12 ≈2.5, #22 ≈1.0 grasps)· (ε) το caption του Fig. 3 αντιστρέφει τα M_c/M_t σε σχέση με το κείμενο §III-C.

## Overview
- what: Model-based μέτρηση γωνίας και φοράς περιστροφής επαφής από GelSight markers → stable/rotation → closed-loop regrasp κατά principal axis προς CoG.
- problem: Grasp μακριά από CoG → gravity torque → περιστροφή γύρω από τη λαβή. Vision grasping αγνοεί κατανομή μάζας· tactile έργα εστιάζουν σε slip· «αύξηση δύναμης βοηθά ελάχιστα» (§I p.1).
- prior_work: Kanoulas+ 2018 [22], Feng+ 2020 [21]: wrist F/T (+LSTM) οδηγεί προς CoM, απαιτεί F/T sensor· Hogan+ 2018 [20]: simulated tactile regrasp· GelSight slip [5],[33]: «μόνο αριθμητική ανίχνευση slip», όχι περιστροφή (§II p.2).
- insight_design: Torque στην επαφή → στρέψη elastomer → περιστροφικό μοτίβο markers (§I p.1). Άρα: COR με least squares, γωνία, φορά με majority vote· αλλαγή φοράς μεταξύ grasps εγκλωβίζει το CoG → coarse-to-fine βήμα (§III-F2 p.5).
- C1: Αλγόριθμος contact rotation: contact detection, onset, COR με least squares (Eq. 1–3), γωνία (Eq. 4), φορά με majority vote (§III-B–D p.2–4).
- C2: Ειδικές περιπτώσεις: SVD της κίνησης markers διακρίνει μεταφορική ολίσθηση· contour principal-axis tracking για μικρή/ακανόνιστη επαφή (§III-E p.4, Fig. 5).
- C3: Closed-loop regrasp: μήκος L από RGB-D, βήμα 0.4L → L/6, αλλαγή φοράς → επιστροφή + βήμα ×0.5 (§III-F p.4–5, §IV-B p.6–7).
- evidence: Offline 142 grasps / 14 αντικ., GT ArUco+PnP: σφάλμα γωνίας 3.96° (2.69° για <10°), onset ≈0.14 s, stable/rotation 94.37% (134/142) (§IV-A, Fig. 10–11). Closed-loop 109 πειράματα / 18 αντικ.: 96.3% (105/109) τελικά <5°, ~1 regrasp μ.ό., max 3 (§IV-B, Fig. 13). Χωρίς baseline.
- sources: §I–II p.1–2· §III-B–F p.2–5, Eq. 1–4, Fig. 3–6· §IV-A–B p.5–7, Fig. 7–13· §V p.7.

## Process
- global_input: GelSight RGB tactile frames με markers (30 fps, ένα δάχτυλο, απέναντι PLA)· Azure Kinect RGB-D point cloud (top view). Ανάλυση εικόνας: Δεν αναφέρεται.
- global_output: Ανά frame: stable/rotation, γωνία θ (°), φορά CW/CCW· τελικά: θέση grasp κατά principal axis με περιστροφή <5°.
- diagram_nodes:
  - RGB-D μήκος L
  - Contact detection
  - Rotation onset
  - COR + γωνία
  - Απόφαση θ>5°
  - Regrasp bisection
- diagram_edges:
  - Azure Kinect -> RGB-D μήκος L : point cloud
  - GelSight -> Contact detection : tactile frames 30 fps
  - Contact detection -> Rotation onset : contact markers, mask
  - Rotation onset -> COR + γωνία : marker vectors μετά onset
  - Rotation onset -> Απόφαση θ>5° : SVD: translation, όχι rotation
  - COR + γωνία -> Απόφαση θ>5° : θ, φορά (vote)
  - Απόφαση θ>5° -> Regrasp bisection : rotation + φορά
  - RGB-D μήκος L -> Regrasp bisection : L, principal axis
  - Regrasp bisection -> Contact detection : νέο grasp (feedback)
  - Απόφαση θ>5° -> Έξοδος : stable: lift +3 cm
- steps:

| step/module | input signals | operation / equation | output signals |
|---|---|---|---|
| 1. Object size (§III-F1 p.4, Fig. 6) | Kinect point cloud (real scale) | RANSAC τραπέζι+αντικείμενο· 2D προβολή· SVD → principal axis· 95% απόσταση ×2 | L, διεύθυνση principal axis |
| 2. Contact detection (§III-B p.2–3, Fig. 2) | GelSight frames, markers | Soft stable: Δκίνησης<thr μετά 10 fr· hard: 30 fr· max ΔRGB→mask | contact mask, contact markers |
| 3. Onset + translation (§III-C p.3, §III-E1 p.4) | marker vectors M0→stable, M0→current | Γωνία d1–d2 ή μέτρο > thr (Δεν αναφέρεται)· SVD 1 μεγάλη σ→translation | onset flag / translation flag |
| 4. COR + γωνία (§III-D p.3–4, Eq. 1–4) | contact marker motions | Motion ⊥ (COR−μέσο)· LS Ax=b· θ=arccos(cos)· majority vote πρόσημου moment | COR (px), θ (°), φορά CW/CCW |
| 4b. Small contact (§III-E2 p.4, Fig. 5) | RGB → HSV Value channel | Φίλτρο/smoothing → contour· σχετική γωνία principal axis contour | θ (°) |
| 5. Regrasp (§III-F2 p.5, §IV-B p.6–7) | θ, φορά, L | θ>5° → release· βήμα 0.4L, μετά L/6· αλλαγή φοράς: πίσω, ×0.5 | νέα θέση grasp ή stable |

- training: Καμία μάθηση. Setup: thresholds onset/soft contact/SVD/vote (τιμές Δεν αναφέρεται)· 5° κατώφλι· βήματα 0.4L, L/6, ×0.5 «heuristic», επιβεβαιωμένα πειραματικά (§III-F2 p.5). ArUco+PnP GT μόνο για αξιολόγηση (§IV-A p.5).
- inference: Grasp στο γεωμετρικό κέντρο → lift ≤5 cm, ανάλυση ανά frame (~0.045 s) → θ>5°: ROS preempt, απόθεση, νέο βήμα· αλλιώς αναμονή 3 s → stable: +3 cm, hold 5 s (§IV-B p.6–7).
- sources: §III-A–F p.2–5, Eq. 1–4, Fig. 2–6· §IV-A p.5· §IV-B p.6–7, Fig. 12.

## Limitations
- rows:

| tag | limitation (+locator) | why it exists | when / what it affects |
|---|---|---|---|
| [Σ] | Υποεκτίμηση μεγάλων γωνιών: 3.96° συνολικά vs 2.69° (<10°)· §IV-A p.5 | Rotational slip gel–αντικειμένου + adhesion· «unavoidable» λόγω σχεδίασης αισθητήρα | Μεγάλες περιστροφές· αποδεδειγμένο στα offline δεδομένα (Fig. 9–10) |
| [Σ] | Μικρή/περιθωριακή επαφή στο FOV → λίγα markers· §IV-A p.6, §IV-B p.7 | GelSight βλέπει μόνο τοπικό patch· επαφή φεύγει από κάδρο μετά lift | 8/142 offline, 4/109 closed-loop λάθη· αποδεδειγμένη αποτυχία |
| [Ε] | 1-D αναζήτηση σε ευθύ principal axis (SVD σε 2D προβολή)· §III-F1–F2 p.4–5 | Βήμα κατά χορδή· καμπυλότητα αγνοείται· §V ζητά «varied shapes» | Καμπύλα (μπανάνα): βήμα εκτός σώματος φρούτου· Δεν αξιολογήθηκε |
| [Ε] | Σταθερή grip force ~30–60 N, χωρίς force control ή baseline· §IV p.5–7 | Στόχος μόνο θέση· «force does little» (§I p.1) δεν ελέγχθηκε | ≤5 N (bruise): slip αντί στρέψης gel → υποεκτίμηση· Δεν αξιολογήθηκε |

- future_work_authors [Σ]: Learning-based μέτρηση περιστροφής· object detection + size estimation για ποικίλες διαστάσεις/σχήματα· multi-fingered χέρια με tactile· υψηλότερα fps, χαμηλότερο latency για βιομηχανία (§V p.7).
- our_test [Ε]: Μπανάνες + 3D-printed replicas με CoM μετατοπισμένο ±1–3 cm· grip 3 / 5 / 30 N· βήμα κατά χορδή vs κατά arc. Μέτρα: ανίχνευση vs ArUco, τελικό |d_CoM|, bruising. Χαμένες περιστροφές ≤5 N επιβεβαιώνουν ανησυχία.
- takeaway: Συμπέρασμα υπό προϋποθέσεις: άκαμπτο, σχεδόν ευθύ αντικείμενο, ορατή επαφή, grip ~30–60 N → ~1 regrasp ως σταθερό grasp κοντά στο CoG· μπανάνα: Δεν αξιολογήθηκε.
- sources: §I p.1· §III-F1–F2 p.4–5· §IV-A p.5–6, Fig. 10· §IV-B p.7, Fig. 13· §V p.7.

## Synthesis line
- adds: Tactile γωνία + φορά περιστροφής → regrasp bisection προς CoG, χωρίς F/T · assumes: Άκαμπτο, ευθύ αντικείμενο· ορατή επαφή· υψηλή σταθερή grip force · leaves_open: Τιμή μάζας/CoM, ρύθμιση grip force, καμπύλα/εύθραυστα αντικείμενα
- banana_relevance: mass: όχι (καμία εκτίμηση μάζας, §III–IV) · CoM: έμμεσα μόνο — εγκλωβισμός CoG σε 1-D principal axis μέσω αλλαγής φοράς, χωρίς αριθμητική εκτίμηση (§III-F2 p.5) · grasp pose: ναι — θέση κατά principal axis (1-D), όχι προσανατολισμός (§III-F2, §IV-B p.6–7) · grip force: όχι — σταθερή ~30 N offline, max ~30–60 N closed-loop (§IV-A p.5, §IV-B p.7) · torque term: όχι ρητό — γωνία ως proxy του torque («directly correlates», §V p.7), χωρίς εξίσωση
