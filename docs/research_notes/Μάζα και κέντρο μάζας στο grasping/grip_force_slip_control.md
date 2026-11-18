# Grip-force selection and slip control (incl. torsional slip from off-CoM grasps): mechanics, classic and SOTA methods

Notes compiled 18 Nov 2026 for the banana-grasping problem: when the model gets the CoM wrong, the grasp ends up off-CoM, the banana pivots about the grasp axis, and squeezing harder bruises it.
Tags: **[V-full]** = checked against full text; **[V-abs]** = checked against an abstract, project page or official doc; **[V-snip]** = only a search-engine summary or a secondary citation; **[Derived]** = my own derivation or numerical check (method stated); **[Inference]** = my reasoning, not stated by any source.

---

## Q1. Mechanics: soft-finger contact, torsional friction, minimum grip force, limit-surface coupling

### Takeaway
A circular contact patch of radius *a* under normal force *N* can resist a torsional moment of at most τ_max = c·μ·a·N. The constant c is 2/3 for uniform pressure, 3π/16 ≈ 0.589 for Hertzian pressure and 1/2 for linear ("conical") pressure. For a two-finger parallel grasp at lever arm *d* from the CoM, the torsional requirement F ≥ m g d /(2 c μ a), which is **3 m g d /(4 μ a)** for uniform pressure, exceeds the translational one F ≥ m(g+a_z)/(2μ) by a factor of about 1.5·d/a. With centimetre offsets and millimetre patches this means **5–10× more grip force**. Under combined load, the ellipsoidal limit surface gives F ≥ (m g /2μ)·√(1 + (d / c a)²). Its practical consequence is that once d is more than about 2a, the CoM error rather than the weight sets the grip force.

### Cited Findings
**Torsional-friction formulas**
- **Uniform pressure.** Integrate the shear stress over rings: τ = ∫ μ p 2π r² dr and W = ∫ p 2π r dr. For uniform pressure on an annulus this gives τ = (2/3) μ W (R³ − r³)/(R² − r²). This is the textbook "uniform-pressure theory" for collars and clutches. **[V-snip]** — [Transtutors derivation](https://www.transtutors.com/questions/derive-an-expression-for-frictional-torque-of-a-collar-thrust-bearing-assuming-unif-1553792.htm); [FIRGELLI clutch calculator](https://www.firgelliauto.com/blogs/mechanisms/frictional-clutch-box). Setting the inner radius to 0 gives a solid disc with τ_max = (2/3) μ N a. **[Derived]** by direct integration; my numerical integration (200k-point midpoint rule) gives 0.6666.
- **Hertzian pressure.** With p(r) = (3N/2πa²)√(1 − r²/a²), integrating μ·p·r over the circle gives τ_max = (3π/16) μ a N. The integral contributes π/16. **[V-snip]** — [arXiv 2607.29430 (jewel-bearing friction, 2026)](https://arxiv.org/pdf/2607.29430); I could not fetch the full PDF because it is over 10 MB.
- **Hertzian formula in a simulator.** Gazebo-classic implements the same Hertzian result: "T = 3*PI/16 * a * coefficient * N". It computes the patch radius as a = √(R·d), where R is the surface radius and d the penetration depth. It exposes the SDF parameters `patch_radius`, `surface_radius`, `use_patch_radius` and `coefficient` (default 1.0, "usually the same as mu"). **[V-abs]** — [Gazebo torsional friction tutorial](https://classic.gazebosim.org/tutorials?tut=torsional_friction).
- **Numerical check of the family.** I checked the pressure family p ∝ (1 − (r/a)^k)^{1/k}, normalised to total force N, numerically. The ratio τ_max/(μ N a) is 0.500 (k = 1, linear/conical), 0.589 (k = 2, Hertz, = 3π/16), 0.635 (k = 4), 0.659 (k = 10) and 0.667 (k → ∞, uniform, = 2/3). **[Derived]**
- **A different threshold.** A Hertzian spin stick–slip threshold model gives 0.5·a·μ·F_n. That is a different assumption set (the onset of slip, not full sliding), so it is not a contradiction. It shows that the *onset* of rotational slip can occur below the full-sliding moment. **[V-snip]** — [arXiv 2007.12713](https://arxiv.org/pdf/2007.12713).
- **Popov-based derivation.** An OSRF notebook gives the same (3π/16)aμ ratio. **[V-snip]** — [OSRF "Torsional Friction" notebook](https://nbviewer.org/github/osrf/collaboration/blob/master/Torsional%20Friction.ipynb); the fetch was rate-limited (HTTP 429).

**Soft-finger contact (patch radius grows with grip force)**
- **Power law.** Xydas & Kao, "Modeling of contact mechanics and friction limit surfaces for soft fingers in robotics, with experimental results", *IJRR* 18(9):941–950, 1999. The contact radius follows a power law a ∝ N^γ with 0 ≤ γ ≤ 1/3. The case γ = 1/3 is Hertz (linear elastic), so the theory subsumes the Hertzian model. **[V-abs]** — [OSTI record](https://www.osti.gov/biblio/20001201); [Stony Brook record](https://researchconnect.stonybrook.edu/en/publications/modeling-of-contact-mechanics-and-friction-limit-surfaces-for-sof/).
- **Ellipse approximation.** Xydas & Kao's numerical friction limit surface is approximated by an ellipse. Its two axes are the maximum friction force and the maximum moment about the contact normal. **[V-snip]** — [Robotica follow-up abstract](https://resolve-he.cambridge.org/core/journals/robotica/article/abs/modeling-of-contact-pressure-distribution-and-friction-limit-surfaces-for-soft-fingers-in-robotic-grasping/C55B32FC9BA7B1EF362B6D99FD836160).
- **Hemicylindrical fingertips.** The theory has been extended to hemicylindrical fingertips, where contact area ∝ N^γ with γ ∈ [0, 1/2]. The friction limit surface is 13–17% larger than for hemispherical tips at the same load. **[V-snip]** — same [Robotica pages](https://www.cambridge.org/core/product/C55B32FC9BA7B1EF362B6D99FD836160).
- **Related work.** Kao & Yang (IEEE T-RA 2004) derive the nonlinear stiffness of soft-finger contact from the power law. Kao, Lynch & Burdick, "Contact modeling and manipulation", *Springer Handbook of Robotics* (2008), pp. 647–669, is the standard textbook reference. **[V-snip]** — [citation list](https://www.cambridge.org/core/product/C55B32FC9BA7B1EF362B6D99FD836160).
- **Hertzian patch size.** The Hertzian apparent contact area is A_app(F) = π(3FR*/4E*)^{2/3}, so a = (3FR*/4E*)^{1/3}. A 2026 produce-grasping paper uses exactly this. **[V-full]** — [Beveridge & Nayar, arXiv 2610.11221, Eq. 2](https://arxiv.org/html/2610.11221v1).

**Limit surface: why combined loading makes things worse**
- **Howe & Cutkosky.** "Practical force-motion models for sliding manipulation", *IJRR* 15(6):557–572, 1996. They propose approximating the limit surface by an ellipsoid in wrench space, because the exact limit surface has no tractable closed form. They also note that it only approximates measured force–motion behaviour. **[V-snip]** — [Bohrium record](https://www.bohrium.com/paper-details/practical-force-motion-models-for-sliding-manipulation/812010272293126144-2563); [arXiv 2305.14289](https://arxiv.org/pdf/2305.14289).
- **Conflict on the uniform-pressure constant.** Some later papers quote c ≈ 0.6 for uniform pressure "with the equivalent radius". My derivation gives 2/3 for a true circle. The 0.6 likely refers to a different patch geometry or equivalent radius, but this is **unresolved** (see Gaps). **[V-snip]** — [arXiv 2305.14289](https://arxiv.org/pdf/2305.14289).
- **Waltersson & Karayiannidis.** "Planar Friction Modelling with LuGre Dynamics and Limit Surfaces" (*IEEE T-RO* 2024, DOI 10.1109/TRO.2024.3410455, arXiv 2308.01123). The abstract states that "contact surfaces exhibit a coupling between tangential and rotational friction forces". Their reduced model with a pre-computed limit surface, approximated by an ellipsoid, matches the distributed model at about 80× lower cost. **[V-abs]** — [arXiv 2308.01123](https://arxiv.org/abs/2308.01123).
- **Human data on combined loads.** Kinoshita, Bäckström, Flanagan & Johansson, *J Neurophysiol* 78:1619–1630 (1997), DOI 10.1152/jn.1997.78.3.1619.
  - With no tangential force, both grip force and slip force rose in proportion to tangential torque.
  - Combined torque and force effects on slip force were "primarily additive" but with a significant interaction: the extra slip force per unit torque *decreases* as tangential force increases. That is sub-additive, as an ellipse predicts.
  - A model using torque, tangential force and μ predicted the slip force.

  **[V-snip]** — [Scilit record](https://scilit.com/publications/b495ddbb83c80d57c02aadd81342a2e3).

**Simulators the user already runs (Robot_Theory: MuJoCo, Genesis, Isaac)**
- **MuJoCo.** `condim = 4` (elliptic cones; 6 for pyramidal) adds friction "torque opposing rotation around the contact normal". Torsional coefficients "have units of length which can be interpreted as the diameter of the surface contact patch." **[V-abs]** — [MuJoCo computation docs](https://mujoco.readthedocs.io/en/stable/computation/index.html).
- **MuJoCo defaults.** The default geom friction is `1 0.005 0.0001` (slide, spin, roll) and the default condim is 3, so torsional friction is off by default. **[V-snip]** — [mirror of user_init.c](https://huggingface.co/datasets/introvoyz041/mujoco/blob/main/data/src/user/user_init.c); [MuJoCo friction notes](https://publish.obsidian.md/life-universe-everything/Knowledge/The+Computing+Guide/Simulation/MuJoCo%2C+MJX+and+WARP/MuJoCo+Friction+Model).
- **Genesis.** A Genesis feature request notes that torsional and rolling friction are gated by condim 4/6. **[V-snip]** — [Genesis issue #2718](https://worker-github.zxx930427.workers.dev/Genesis-Embodied-AI/genesis-world/issues/2718).

### Inferences
- **Derivation of the minimum grip force [Derived].**
  - *Setup.* A parallel jaw grips with force F (equal on both jaws). The grasp axis is horizontal. The CoM sits at horizontal lever arm d from the grasp axis. Each contact is a circular patch of radius a with friction μ and torsional capacity c μ a F.
  - *Translational (vertical) condition:* 2 μ F ≥ m (g + a_z), so **F ≥ m(g + a_z)/(2μ)**.
  - *Pure torsion about the grasp axis:* 2 c μ a F ≥ m g d, so F ≥ m g d/(2 c μ a). That is **F ≥ 3 m g d/(4 μ a)** for uniform pressure, ≈ 0.849 m g d/(μ a) for Hertz, and m g d/(μ a) for conical pressure. **This confirms the coordinator's formula F ≥ 3mgd/(4μa)** under these assumptions:
    - uniform pressure;
    - full sliding over the whole patch;
    - the same μ for translation and rotation;
    - two identical contacts sharing the torque equally;
    - a quasi-static, horizontal lever arm.
  - *Ratio of the two conditions* (a_z = 0, uniform pressure): F_tors/F_trans = (3/2)(d/a). Torsion dominates whenever **d > 2a/3**.
  - *Combined load, ellipsoidal limit surface per contact:* (f_t/μF)² + (τ/cμaF)² ≤ 1 with f_t = m g/2 and τ = m g d/2, so **F ≥ (m g/2μ)·√(1 + (d/(c a))²)**. For uniform pressure this is (mg/μ)√(1/4 + 9d²/16a²). Because the ellipse is sub-additive, the combined requirement is *less* than the sum of the two separate requirements but *more* than either alone. Under a linear (polyhedral) limit-surface model the two requirements would simply add, which is the conservative bound.
  - *Dynamic terms.* With vertical acceleration, both terms scale with (g + a_z). Wrist rotations add an inertial torque I·α about the grasp axis.
- **Soft-finger correction [Derived].** Because a = κ N^γ, τ_max ∝ N^{1+γ}. For Hertz (γ = 1/3), the pure-torsion minimum becomes F = [m g d/(2cμ)]^{3/4}·(4E*/3R*)^{1/4}.
  - A more compliant contact (lower E*, larger R*: soft fruit, flat compliant pads) enlarges a and *lowers* the force needed to stop pivoting.
  - Wider or flatter pads are therefore the cheapest lever against torsional slip on fragile produce, and they also lower peak pressure.
- **Illustrative banana numbers [Derived; the inputs are assumptions, not measurements].** Take m = 0.15 kg, μ = 0.5, a = 6 mm.

  | Offset d | Requirement | Grip force per jaw |
  |---|---|---|
  | — | Translational | 1.47 N |
  | 3 cm | Torsional, uniform pressure | 11.0 N |
  | 3 cm | Torsional, Hertz | 12.5 N |
  | 3 cm | Combined (ellipse) | 11.1 N |
  | 0 cm | Combined (ellipse) | 1.5 N |
  | 1 cm | Combined (ellipse) | 4.0 N |
  | 2 cm | Combined (ellipse) | 7.5 N |
  | 5 cm | Combined (ellipse) | 18.5 N |

  So a 2 cm CoM-estimation error roughly doubles to triples the required squeeze. This is the quantitative core of the user's failure mode.
- **Onset of slip is earlier [Inference].** The full-sliding torque is an *upper* bound. Rotational micro-slip starts at the patch rim at lower torque (compare the 0.5·aμN stick–slip threshold above), so a margin is needed. Human data suggest a margin of about 30–40% of grip force (Q2).
- **Simulator settings [Inference].**
  - In MuJoCo with the default condim 3, a single point contact per jaw offers **no** torsional resistance. Only multi-point contacts (for example box–box) produce a torque, via lever arms between points. A simulated off-CoM banana may therefore pivot too easily or too unrealistically.
  - To match a uniform-pressure patch, set condim = 4 and torsional coefficient ≈ (2/3)·μ·a. MuJoCo's elliptic cone with condim 4 is effectively an ellipsoidal (f_t, τ_n) limit surface. That is my reading of its cone definition, not a doc quote.

### Gaps
- **Xydas & Kao, Howe & Cutkosky.** I could not read their full text, so the exact pressure-distribution equation (I used the (1 − (r/a)^k)^{1/k} family from memory) and their tabulated torque constants are unverified against the papers.
- **The "c ≈ 0.6" constant.** The c ≈ 0.6 quoted for uniform pressure in later limit-surface papers is unreconciled with 2/3.
- **Exact limit surface.** I found no source that quantifies how far the exact uniform-pressure circular limit surface deviates from the ellipsoid.
- **Banana contact data.** I found no measured μ, contact-patch size or Hertz parameters for banana peel against gripper materials.

---

## Q2. Classic tactile grip control and human grip-force studies (pre-2020)

### Takeaway
Classic controllers set grip force from a nominal force plus slip feedback. Examples:
- Romano 2011: a state machine with slip-triggered force increases.
- GelSight and GelSlim incipient-slip monitoring: Yuan 2015; **Dong, Ma, Donlon & Rodriguez 2019, not "Dong, Yuan & Adelson"**.
- Veiga's learned slip prediction.
- Costanzo/Natale's limit-surface + LuGre controllers, which compute the minimum force for **combined tangential and torsional loads**.

Human studies show that grip force scales with torque as well as weight, with a safety margin of about 30–40%.

### Cited Findings
- **Romano, Hsiao, Niemeyer, Chitta & Kuchenbecker**, "Human-Inspired Robotic Grasp Control With Tactile Sensing", *IEEE T-RO* 27(6):1067–1079, 2011, DOI 10.1109/TRO.2011.2162271. **[V-abs/snip]** — [MPI record](https://is.tuebingen.mpg.de/publications/romano11-tro-grasp); [ISC record](https://search.isc.ac/Inventory/49/1870777.htm).
  - Fingertip pressure arrays and a hand accelerometer are turned into signals mimicking the human SA-I, FA-I and FA-II channels.
  - These drive six states: Close, Load, Lift-and-Hold, Replace, Unload, Open.
  - The controller "selects an appropriate initial grasping force, detects when an object is slipping…, increases the grasp force as needed". It ran on the PR2 with many objects.
- **Yuan, Li, Srinivasan & Adelson**, "Measurement of Shear and Slip with a GelSight Tactile Sensor", ICRA 2015, pp. 304–311, DOI 10.1109/ICRA.2015.7139016. They estimate normal, shear **and torsional** load from elastomer image sequences and demonstrate incipient-slip detection. **[V-abs]** — [CMU RI](https://ri.cmu.edu/?p=119931); [PDF](https://people.csail.mit.edu/yuan_wz/GelSight1/ICRA15_2740_FI.pdf).
- **Dong, Ma, Donlon & Rodriguez**, "Maintaining Grasps within Slipping Bound by Monitoring Incipient Slip", arXiv 1810.13381. The venue is usually cited as ICRA 2019, but this is not confirmed on the arXiv page. **Correction:** the authors are Siyuan Dong, Daolin Ma, Elliott Donlon and Alberto Rodriguez, not Dong, Yuan & Adelson; Dong, Yuan & Adelson wrote the 2017 "Improved GelSight" paper. **[V-abs]** — [arXiv](https://arxiv.org/abs/1810.13381); [ar5iv](https://ar5iv.labs.arxiv.org/html/1810.13381).
  - GelSlim sensor. They model the imprint motion as a 2D rigid-body transform and use the deviation from it as the slip measure.
  - The method detects **both translational and rotational** incipient slip without object priors, at 24 Hz, with 86.25% accuracy over 240 trials on 10 objects.
  - It was used in closed loop to regulate gripping force during bottle-cap screwing.
- **Veiga, van Hoof, Peters & Hermans**, "Stabilizing novel objects by learning to predict tactile slip", IROS 2015, using random-forest slip prediction. **[V-snip]** — [IROS 2015 PDF](https://www.ias.tu-darmstadt.de/uploads/Site/EditPublication/IROS2015veiga.pdf).
- **Veiga, Peters & Hermans**, "Grip Stabilization of Novel Objects Using Slip Prediction", *IEEE Trans. Haptics* 11(4):531–542, 2018, DOI 10.1109/TOH.2018.2837744. **[V-snip]** — [TU Darmstadt PDF](https://www.ias.informatik.tu-darmstadt.de/uploads/Publications/veigaToH2018.pdf); [Tübingen record](https://publikationen.uni-tuebingen.de/xmlui/handle/10900/91420).
  - BioTac pressure and deformation are used to *forecast* slip in a supervised way.
  - A controller adjusts contact forces pre-emptively.
  - It generalises to unseen objects (PA-10 arm).
- **Costanzo, De Maria & Natale**, "Two-Fingered In-Hand Object Handling Based on Force/Tactile Feedback", *IEEE T-RO* 36(1):157–173, 2020, DOI 10.1109/TRO.2019.2944130. **[V-abs]** — [Unpaywall/IEEE](https://unpaywall.org/10.1109%2FTRO.2019.2944130); [dblp](https://dblp.org/rec/journals/trob/CostanzoMN20).
  - Model-based control built on the **limit surface** and the LuGre friction model, using only force/tactile feedback.
  - Covers both safe grasping of objects with **uncertain weight and inertia** and in-hand manipulation in shelf-logistics pick-and-place.
- **Costanzo, De Maria, Lettera & Natale**, "Grasp Control for Enhancing Dexterity of Parallel Grippers", ICRA 2020, pp. 524–530. **[V-abs]** — [IRIS Unicampania](https://iris.unicampania.it/handle/11591/445996); [dblp](https://dblp.org/rec/conf/icra/CostanzoMLN20.html).
  - A computationally efficient real-time computation of the **minimum grasping force needed to balance tangential and torsional loads** via the limit surface.
  - A modified LuGre model accounts for rotational sliding.
  - Costanzo's PhD thesis (2020) merges limit surface and LuGre with a slip-velocity observer and covers gravity-driven pivoting. **[V-snip]** — [thesis PDF](https://www.ingegneria.unicampania.it/images/RoboticsLab/thesis/Costanzo_PhD_Thesis_2020.pdf); over 10 MB, not read.
- **Human grip force.** Goodwin, Jenmalm & Johansson, *J Neurosci* 18(24):10724–10734, 1998. **[V-full]** — [PMC6793331](https://pmc.ncbi.nlm.nih.gov/articles/PMC6793331).
  - Grip force and tangential torque "increasing in parallel throughout the tilt".
  - The safety margin is grip force minus the slip force of the critical digit, "generally ∼30–40% of the grip force".
  - Torque loads "dramatically affected the grip forces required to prevent slip" (citing Kinoshita 1997), and subjects regulate grip to tangential torque.
  - Citing Johansson & Westling (1984), humans "adjust the ratio between the grip and load forces to the prevailing friction".
- **Johansson & Westling 1984**, *Exp Brain Res* 56:550–564, DOI 10.1007/BF00237997. This is the origin of the grip/load-ratio and friction-adaptation findings. **[V-snip]** — [Springer DOI](https://link.springer.com/doi/10.1007/BF00236210) (companion paper Westling & Johansson 1984, *Exp Brain Res* 53).

### Inferences
- **What a controller should copy from humans [Inference].** Humans scale grip to torque, not just load. A robot controller that sets F from weight alone (F ∝ m g/μ) reproduces exactly the banana failure. The biological analogue of the fix is a feed-forward torque estimate (that is, a CoM estimate) plus tactile correction of rotational micro-slip.
- **Which classic methods suit fragile produce [Inference].** Among classic robotics methods, only the Costanzo/Natale line explicitly computes a minimum grip force for combined tangential + torsional load. Dong 2019 and Yuan 2015 can *sense* rotational slip but do not model the torque budget. For fragile produce, the incipient (pre-gross-slip) rotational signal is the useful one, because it lets force rise only when the torque budget is nearly exhausted.

### Gaps
- **Romano 2011 control law.** I could not access the full text (the MPI page was bot-protected), so the exact force rules are unverified: the initial-force selection (I recall it was hardness-based) and the per-slip force increment.
- **Johansson & Westling 1984.** The exact safety-margin and slip-ratio numbers were not verified from the primary paper; only Goodwin 1998's 30–40% is verified.
- **Costanzo equations.** Their minimum-force equations (limit-surface form, power-law exponent) were not read; the T-RO, ICRA and thesis full texts were inaccessible.

---

## Q3. Learned grip-force and slip prediction (2020–2026), rotational-slip sensing, and gentle grasping of fragile produce

### Takeaway
There are now accurate rotation and rotational-slip estimators on vision-based tactile sensors, with sub-degree to about 3° error (Tac3D, DIGIT, GelSight). There are also tactile controllers that deliberately *allow* gravity pivoting while preventing translational slip. Separately, produce-handling work (FORTE, DexFruit, V2F, Beveridge & Nayar CoRL 2026) finds minimum *translational* grip forces. **None of the produce-handling methods models the torque from an off-CoM grasp.** Beveridge & Nayar explicitly list grasp-pose selection as out of scope and cite a banana held by one end as a case needing large forces.

### Cited Findings
**Rotational-slip sensing and off-CoM grasps**
- **Kolamuri, Si, Zhang, Agarwal & Yuan**, "Improving Grasp Stability with Rotation Measurement from Tactile Sensing", IROS 2021, arXiv 2108.00301. **[V-abs]** — [arXiv](https://arxiv.org/abs/2108.00301); [CMU RI](https://ri.cmu.edu/publications/improving-grasp-stability-with-rotation-measurement-from-tactile-sensing).
  - "Rotation about the grasping point is a common failure when an object is grasped away from its center of gravity".
  - A model-based GelSight algorithm detects and measures rotational displacement.
  - The measurement feeds a closed-loop **regrasp** to a more stable pose rather than a force increase.
- **Si, Zhu, Agarwal, Anderson & Yuan**, "Grasp Stability Prediction with Sim-to-Real Transfer from Tactile Sensing", IROS 2022, arXiv 2208.02885. **[V-snip]** — [arXiv](https://arxiv.org/abs/2208.02885v1).
  - The simulator combines robot dynamics, a contact model and an optical tactile simulator (Taxim).
  - A stability predictor trained only in simulation reached 90.7% zero-shot on real objects.
- **Toskov, Newbury, Mukadam, Kulić & Cosgun**, "In-Hand Gravitational Pivoting Using Tactile Sensing", CoRL 2022 (PMLR 205). **[V-full]** — [PMLR PDF](https://proceedings.mlr.press/v205/toskov23a/toskov23a.pdf); code at rhys-newbury.github.io/projects/pivoting.
  - Targets "a long object grasped away from its center of mass".
  - Hardware: Robotiq 2F-85 with Contactile PapillArray (3×3 pillars).
  - An LSTM predicts angle and angular velocity from tactile data. The controller opens and closes the gripper to reach target angles, which is 16.6% better after in-loop fine-tuning.
  - The paper states that earlier gravity-pivoting approaches are model-based and need shape, **mass** and friction.
- **Xu, Liu, Wong, Kulić & Cosgun**, "Rotating Objects via In-Hand Pivoting using Vision, Force and Touch", arXiv 2303.10865 (2023). **[V-abs]** — [arXiv](https://arxiv.org/abs/2303.10865).
  - The gripper is kept "loose enough to induce rotational slip" while tactile sensing prevents translational slip.
  - The wrist force profile is derived from object dimensions and weight.
- **Li, Zhou, Li & Jiang**, "Incipient Slip-Based Rotation Measurement via Visuotactile Sensing During In-Hand Object Pivoting", ICRA 2024, pp. 17132–17138, DOI 10.1109/ICRA57147.2024.10610988. **[V-snip]** — [arXiv 2309.05366](https://arxiv.org/abs/2309.05366v3).
  - Tac3D sensor with continuous marker patterns and a 2D pivoting contact model.
  - Error is 0.17° ± 0.15° static and 1.34° ± 0.48° dynamic, with no training data.
- **Castaño-Amorós & Gil**, "Rotational Slippage Prediction from Segmentation of Tactile Images", ICRA 2023 ViTac workshop. **[V-abs]** — [arXiv 2305.04660](https://arxiv.org/abs/2305.04660).
  - DIGIT sensor.
  - Contact-region segmentation (95% Dice) plus thinning gives the rotation angle, with a maximum mean error of 3° on unseen objects.
  - Follow-up: arXiv 2401.09831.
- **Waltersson & Karayiannidis**, "Perception, Control and Hardware for In-Hand Slip-Aware Object Manipulation with Parallel Grippers", arXiv 2410.19660 (v2 Nov 2025). **[V-abs]** — [arXiv](https://arxiv.org/abs/2410.19660).
  - A sensorised parallel gripper with "rapid closed-loop, low-level force control".
  - Object properties are estimated at pick-up from in-hand sensing only.
  - Four slip controllers, including gravity-assisted trajectory following for **rotational and linear** slip.
- **Waltersson & Karayiannidis**, "Deformable In-Hand Slip-Aware Tactile Sensor…" (arXiv 2606.11952, Jun–Oct 2026). It integrates sliding-velocity sensing, F/T and pressure maps. **[V-abs]** — [arXiv](https://arxiv.org/abs/2606.11952). A Chalmers PhD thesis on slip-aware in-hand manipulation with parallel grippers (2026) is also listed. **[V-snip]** — [Chalmers](https://research.chalmers.se/publication/554248).

**Gentle and minimal-force grasping of fragile produce**
- **Beveridge & Nayar**, "How Firm Should a Grasp Be?", **CoRL 2026**, arXiv 2610.11221 (8 Oct 2026). **[V-full]** for the main text; the supplement hardware section was truncated. — [arXiv HTML](https://arxiv.org/html/2610.11221v1).
  - *Model.* Equilibrium μF + τ_s·A_real = m g (Eq. 1), with Hertzian A(F) (Eq. 2). The minimum force is F_min = min{F : μF + τA(F;E) ≥ mg}. **No torque, rotation or CoM term.**
  - *Estimation.* Vision gives a class prior. GelSight Mini plus load cells provide a compression test (elasticity), a "drop test" with optical-flow slip (friction) and an online CfC sequence model with importance sampling (N = 512). The loop runs at 250 Hz.
  - *Experiments.* 29 real fruits and vegetables.
  - *Simulation baselines.* A constant 3 N per jaw gives success 1.00 but 2.07 N excess. A class prior gives 0.89 success and 0.22 N excess. Theirs gives 0.95 success, 0.21 N excess and 0.51 N MAE. A safety-margin variant uses γ = 1.25.
  - *Caveat.* A slip-reactive contact-area heuristic had *lower* excess, 0.10 N.
  - *Banana.* Figure 8 shows a banana bruised by the class-prior force but undamaged with their method one day later.
  - *Limitations.* Grasp-pose selection is not addressed; the authors' example is "a banana picked up by one end, which needs large forces". Material properties are assumed uniform.
- **FORTE** — Shang, Seo, Zhu & Chin, arXiv 2506.18960 (2025, RA-L DOI listed). **[V-abs]** — [arXiv](https://arxiv.org/abs/2506.18960); [project](https://merge-lab.github.io/FORTE/).
  - Fin-ray fingers with internal air channels.
  - Grasp force over 0–8 N with 0.2 N average error; slip detected within 100 ms at 93% accuracy.
  - 92% success on raspberries and potato chips.
  - Rotational slip is not mentioned.
- **DexFruit** — Swann, …, Kennedy III, arXiv 2508.07118 (2025). **[V-abs]** — [arXiv](https://arxiv.org/abs/2508.07118); [project](https://dex-fruit.github.io).
  - Optical-tactile diffusion policies on strawberries, tomatoes and blackberries.
  - Up to 20% less visual bruising (FruitSplat 3DGS bruise metric) and 92% grasp success over 630+ trials.
- **V2F** — Shami, Wali, Feron & Park, **IROS 2026**, arXiv 2607.19804. **[V-abs]** — [arXiv](https://arxiv.org/abs/2607.19804).
  - Vision features feed a Hertz contact equation plus a physics-informed residual network, which predicts a safe grasp force for date fruits.
  - Validation R² ≈ 0.7 on unseen cultivars.
- **DeliGrasp** — Xie, Valentini, Lavering & Correll, CoRL 2024, arXiv 2403.07832. **[V-abs]** — [arXiv](https://arxiv.org/abs/2403.07832); [project](https://deligrasp.github.io).
  - An LLM infers m, μ and spring constant k, which parameterise a physics grasp policy.
  - F_min is set from m and μ plus a 2.5 m/s² lift acceleration (UR5); the exact formula is only in a figure.
  - Force is ramped with ΔF_out = c·k·Δx (c = 0.1) until contact force exceeds F_min.
  - MAGPIE gripper, current-limited torque.
  - 12 delicate items including raspberry, mandarin and avocado.
  - No in-motion slip detection, and no CoM. This overlaps with another researcher's scope.

### Inferences
- **Two disconnected bodies of work [Inference].** The rotational-slip work (Kolamuri, Toskov, Li, Castaño-Amorós, Waltersson) and the minimal-force produce work (Beveridge & Nayar, FORTE, DexFruit, V2F) do not meet. The former handles off-CoM torque on rigid objects with regrasp or controlled pivoting. The latter minimises translational force on soft produce. A banana method needs both:
  - a feed-forward torque budget, F from the combined-load formula in Q1 using an estimated d;
  - rotational incipient-slip feedback to correct the d error;
  - a damage-limited upper bound.
  - Where the upper bound falls below the torsional requirement, the right action is **regrasp nearer the CoM** (Kolamuri), not squeezing harder.
- **Where to look for the banana's bruise limit [Inference].** The Hertz-based damage or force envelopes in V2F and Beveridge & Nayar suggest a natural upper bound: peak pressure p0 = 3F/(2πa²) must stay below a bruise (bioyield) stress. Because a grows with F^{1/3}, p0 grows like F^{1/3}. Enlarging the pad (flatter, softer, larger R*) lowers peak pressure *and* raises torsional capacity, so pad design is a two-for-one lever.

### Gaps
- **Banana mechanics.** No banana-specific bruise threshold (force or pressure), peel friction or torsional-slip data was found. Beveridge & Nayar give banana results only qualitatively, in a figure.
- **Kolamuri details.** Quantitative accuracy was not available from the abstract, and I did not verify whether they couple rotation to grip-force increase or only to regrasp.
- **Learned slip prediction 2020–2026.** Coverage here is partial. Notably missing are TacTip and Lepora-group slip control (James & Lepora T-RO 2021) and the gentle-grasping-with-sound work (Nakahara & Calandra 2025), which I did not verify.

---

## Q4. Force- and touch-aware foundation policies: do any output grip force, and do any reason about CoM or torque?

### Takeaway
A few explicitly output a force target that sets grip:
- Tactile-VLA: F_target, with **gripper width controlling the internal grasping force**.
- Feel the Force: predicted contact force tracked by PD on gripper closure.
- DeliGrasp: F_min from LLM-estimated m and μ.
- ForceSight: a "force goal".

ForceVLA, FuSe, TaF-VLA and FD-VLA use force or touch as *input* or latent features. **None of the policies reviewed reasons about CoM, lever arm or torsional friction.** Mass enters only through DeliGrasp's LLM estimate and Tactile-VLA's "heavy/light/fragile" adverb categories.

### Cited Findings
- **ForceVLA** — Yu et al., **NeurIPS 2025**, arXiv 2505.22159. **[V-abs]** — [arXiv](https://arxiv.org/abs/2505.22159); [project](https://sites.google.com/view/forcevla2025).
  - FVLMoE fuses real-time **6-axis F/T as input** during action decoding on a π0 backbone.
  - +23.2% average success over π0 baselines and up to 80% on plug insertion.
  - The abstract states no grip-force output and mentions no CoM.
- **Tactile-VLA** — Huang, Wang, Lin, Hu, Wen & Gao, arXiv 2507.09160 (2025). **[V-full]** — [arXiv HTML](https://arxiv.org/html/2507.09160).
  - The action expert (π0, flow matching) outputs **P_target and F_target**. A hybrid controller applies P_hybrid = P_target + K·ΔF when |ΔF| > τ.
  - Gripper Cartesian position controls the net external force and **gripper width controls the internal grasping force**.
  - Hardware: a UMI gripper with dual tactile pads at 100 Hz.
  - Adverb grounding, USB task: "softly" 0.51 N vs "hard" 2.57 N. Zero-shot charger task: 4.68 N vs 9.13 N. π0 baselines show no adverb correlation.
  - Tactile chain-of-thought raises wiping force from 3.5 N to 6.7 N after detecting failure.
  - Weight enters only as heavy/light/fragile categories. **No torque or CoM.**
- **Feel the Force (FTF)** — Adeniji et al., arXiv 2506.01944, RSS 2025 RoboReps workshop. **[V-abs]** — [arXiv](https://arxiv.org/abs/2506.01944); [project](https://feel-the-force-ftf.github.io).
  - Learned from tactile-glove human demonstrations.
  - The policy predicts the desired contact force, and **a PD controller modulates gripper closure** to track it via gripper tactile sensors (Franka).
  - 5 tasks, including placing an egg and chips; about 77% success. Binary-gripper baselines "often result in crushed objects".
  - No slip, torque or CoM.
- **ForceSight** — Collins, Houff, Tan & Kemp, arXiv 2309.12312 (2023). **[V-abs]** — [arXiv](https://arxiv.org/abs/2309.12312); [project](https://force-sight.github.io).
  - From one RGBD image plus text it predicts a kinematic goal plus a **force goal**, on a mobile manipulator.
  - Ignoring force goals drops success from 90% to 45%.
  - The abstract does not say whether the force goal includes grip force.
- **FuSe** — Jones, Mees, Sferrazza, Stachowicz, Abbeel & Levine, "Beyond Sight: Finetuning Generalist Robot Policies with Heterogeneous Sensors via Language Grounding", arXiv 2501.04693 (2025). **[V-abs]** — [arXiv](https://arxiv.org/abs/2501.04693).
  - Touch and audio are added to generalist (diffusion or VLA) policies via a contrastive loss plus a language-generation loss; >20% success gain.
  - **No force output, slip, torque or CoM** in the abstract.
- **TaF-VLA** — Huang et al., arXiv 2601.20321 (Jan 2026). **[V-abs]** — [arXiv](https://arxiv.org/abs/2601.20321).
  - The tactile encoder is aligned to 6-axis F/T and force maps (dataset of >10M samples).
  - Grip-force output not stated.
- **FD-VLA** — Zhao et al., **ICRA 2026**, arXiv 2602.02142. **[V-abs]** — [arXiv](https://arxiv.org/abs/2602.02142).
  - A force token is distilled from vision and state, so no force sensor is needed at inference.
  - Force output not stated.
- **Other entries in the Awesome-Force-Tactile-VLA list:**
  - TA-VLA (arXiv 2509.07962): torque-aware, with an auxiliary torque prediction from joint torques.
  - TacDiffusion (2409.11047): diffusion over the 6D wrench.
  - FoAR (2411.15753), 3D-ViTac (2410.24091), VLA-Touch, OmniVTLA, VTLA and others.

  The list summaries mention **no centre-of-mass reasoning in any of its 48 entries**. **[V-abs]** (list-level only) — [Awesome-Force-Tactile-VLA](https://github.com/OpenHelix-Team/Awesome-Force-Tactile-VLA).
- **Survey.** A 2026 survey, "A Survey of Tactile- and Force-aware Robot Learning" (MIT), exists. It was not read. — [PDF](https://cdfg.mit.edu/pdf/preprints/2026-shan-learning-physical-interaction-a-survey-of-tactile-and.pdf).

### Inferences
- **Why foundation policies miss the banana problem [Inference].**
  - Foundation policies treat grip force as a learned scalar (adverb-conditioned or demo-imitated), not as the solution of a friction-limit inequality. They therefore cannot generalise the *d/a* scaling: grasping the same banana 3 cm further from its CoM needs about 7× more force (Q1), but no adverb or demo signal encodes that.
  - Of the policies reviewed, the user's failure (wrong CoM leading to pivoting) can only be fixed reactively, through tactile shear or rotation fed back as input.
  - A hybrid looks like an open niche, consistent with the literature found here:
    - the VLA proposes the grasp pose and a force *prior*;
    - an analytical torque-aware minimum-force layer computes F from the estimated (m, d, μ, a);
    - rotational incipient-slip feedback corrects it.
- **DeliGrasp [Inference].** DeliGrasp is the closest "physics-parameterised" precedent, but its force law is translational only (m, μ, lift acceleration).

### Gaps
- **ForceSight.** I did not verify whether its force goal includes grip force (the full text was not read).
- **FuSe venue and action space.** Not verified.
- **Full texts not read.** For TaF-VLA, FD-VLA and TA-VLA I cannot rule out torque or CoM content in the full texts; "none" above is based on abstracts and list summaries.

---

## Q5. Which methods reason explicitly about mass and CoM? (cross-cutting answer to objective d)

### Takeaway
Explicit **mass** reasoning appears in:
- DeliGrasp (LLM-estimated m);
- Beveridge & Nayar (m inside the μF + τA ≥ mg equilibrium);
- Costanzo/Natale ("uncertain weight and inertia", with a limit-surface minimum force for tangential **and torsional** load);
- Xu et al. 2023 (force profile from weight and dimensions).

Explicit **CoM/off-CoM** reasoning appears only in the tactile rotation and pivoting line: Kolamuri 2021 (regrasp), Toskov 2022 (exploiting pivoting) and the Costanzo/Natale torsional load. No learned grip-force or VLA method found here couples the CoM offset to the grip-force magnitude.

### Cited Findings
- **Kolamuri 2021.** Rotation failure arises when grasping away from the centre of gravity; the remedy is a tactile-triggered regrasp. **[V-abs]** — [arXiv 2108.00301](https://arxiv.org/abs/2108.00301).
- **Toskov 2022.** The task is defined by an off-CoM grasp of long objects. Prior gravitational-pivoting methods "rely on prior knowledge of … shape, mass and friction"; theirs uses none. **[V-full]** — [PMLR](https://proceedings.mlr.press/v205/toskov23a/toskov23a.pdf).
- **Costanzo ICRA 2020.** Minimum grasp force balancing **tangential and torsional loads** via the limit surface. **[V-abs]** — [IRIS](https://iris.unicampania.it/handle/11591/445996).
- **Beveridge & Nayar 2026.** Mass is used in the force equilibrium, with no CoM term. They name the banana-by-one-end case as a grasp-pose problem left open. **[V-full]** — [arXiv HTML](https://arxiv.org/html/2610.11221v1).
- **DeliGrasp 2024.** m and μ come from the LLM; no CoM. **[V-abs]** — [project page](https://deligrasp.github.io).

### Inferences
- **What the user's model needs [Inference].** For the banana, the physically correct minimum force needs **both** m and d (CoM lever arm), plus μ and patch radius a, through F ≥ (m g/2μ)·√(1 + (d/ca)²). An error δd in the CoM estimate maps to a force error ≈ (m g/2μ)·δd/(c a) once d ≫ a. With c a ≈ 4 mm, each 1 cm of CoM error costs about 2.5·(m g/2μ). That error amplification is larger than the effect of a typical mass-estimate error, because the translational term is ∝ m only. CoM accuracy is therefore the dominant lever for grip force on elongated produce.

### Gaps
- **Coverage of the search.** I found no 2023–2026 paper that jointly estimates CoM and sets a torque-aware *minimum* grip force for fragile objects. This is a negative result from about 25 searches and fetches, not an exhaustive review.

---

## Q6. Commercial grippers with force control and their typical range or resolution (quick check only)

### Takeaway
Common research grippers expose a commanded grip force with lower limits of 3–20 N. That is coarse relative to the roughly 1–10 N band relevant for a banana. Fine force regulation in research usually comes from add-on force-sensing fingers or tactile sensors, not the gripper's own motor-current estimate.

### Cited Findings
- **Robotiq 2F-85.** Programmable grip force of about **20–235 N**; 2F-140: 10–125 N; Hand-E: 60–130 N. **[V-snip]** (distributor and third-party pages, not the Robotiq datasheet) — [Clearpath store](https://store.clearpathrobotics.com/products/adaptive-grippers); [roboticscenter.ai](https://www.roboticscenter.ai/blog/robotiq-gripper-guide).
- **OnRobot RG2.** "3–40 N adjustable gripping force". **[V-abs]** — [OnRobot RG2 page](https://onrobot.com/en/products/rg2-gripper); detailed specs are in [datasheet v1.8](https://onrobot.com/storage/datasheets/rg2/datasheet_rg2_v1.8_en.pdf), not read.
- **Weiss WSG 50.** **5–80 N** gripping force, 110 mm stroke. Precise force regulation needs the optional WSG-FMF force-measuring finger. Costanzo et al. used a WSG 50 at a 50 Hz external control rate for slip control. **[V-snip]** — [Weiss product page](https://weiss-robotics.com/servo-electric/wsg-series-test/product/wsg/); [Weiss 2025 catalog](https://weiss-robotics.com/files/downloads/catalog_2025_web_de_en.pdf); [Schunk WSG 050-110-B](https://schunk.com/ro/en/gripping-systems/parallel-gripper/wsg/wsg-050-110-b/p/000000000000306120); [arXiv 2410.19660](https://arxiv.org/pdf/2410.19660).
- **Franka Hand.** 70 N continuous and 140 N maximum grasping force (third-party listings). The libfranka grasp call takes a force in N. **[V-snip]** — [GlobalSpec](https://datasheets.globalspec.com/ds/franka-emika/hand/2e833b4e-2350-41e8-ac1c-60e095452aac); [pylibfranka gripper API](https://frankarobotics.github.io/libfranka/pylibfranka/latest/api/gripper.html).
- **Research grippers.** Tactile and compliant research grippers reach sub-newton accuracy: FORTE has 0.2 N error over 0–8 N. **[V-abs]** — [arXiv 2506.18960](https://arxiv.org/abs/2506.18960).

### Inferences
- **Fit for a banana [Inference].** The Robotiq 2F-85's 20 N floor is already above the illustrative torsional requirement for a well-centred banana grasp (about 1.5–4 N, Q1). That makes it unsuitable for minimum-force banana handling without compliant pads or an external force loop. The RG2 (3 N floor) and WSG 50 with FMF fingers are better matched.

### Gaps
- **Resolution and repeatability.** Force *resolution* and repeatability were not verified for any gripper. A ±15% grip-force tolerance for the Robotiq 2F-85 appeared only in a search snippet with an unclear source. The Franka figures come only from third-party listings, and the Robotiq figures were not checked against the Robotiq manual.
