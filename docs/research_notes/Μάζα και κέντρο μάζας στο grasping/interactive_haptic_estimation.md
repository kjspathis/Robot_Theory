# Estimating mass and CoM by interaction: wrist F/T, joint torques, tactile sensing, active exploration, and CoM-aware regrasping

Scope: classic and 2023–Nov 2026 interactive, haptic and visuotactile methods for estimating mass, centre of mass (CoM) and inertia during grasping, and how those estimates feed back into grasp pose or force. The running test case is a robot grasping bananas (about 120–200 g, elongated, curved, compliant, fragile, with mass not uniform along the length).

Labelling conventions:
- **Cited Findings** were checked against the source. Where the check reached only the abstract page or a search-engine snippet rather than the full text, the finding says so ("[abstract-level]" or "[snippet-level]").
- **Inferences** are my own reasoning, including all banana-specific failure analysis and every back-of-envelope number.

Research log: about 36 tool calls (searches plus full-text reads of ASID, Nadeau 2022, Kolamuri 2021, Feng 2020, Liu 2022, Yuan 2023, U-GRAPH 2025, SwingBot 2020 and Dutta 2024).

---

## Q1. Classic inertial-parameter identification with a wrist F/T sensor, online/recursive variants, physical-consistency constraints, and the minimum excitation needed to observe CoM

### Takeaway
Payload identification from a wrist F/T sensor is linear least squares over 10 parameters (Atkeson/An/Hollerbach). The mass and the two CoM components perpendicular to gravity come from a single static reading. The full 3-D CoM needs at least two distinct gravity directions in the sensor frame, meaning static wrist re-orientation, and the inertia tensor needs real accelerations. For light objects on cobots, the documented failure is low signal-to-noise ratio (SNR) plus drifting sensor bias. Physically-consistent formulations (LMI/SDP, manifold, or point-mass) and shape priors are the modern fix. Mass and CoM remain much easier to get than inertia.

### Cited Findings
- **Atkeson, An & Hollerbach, "Estimation of Inertial Parameters of Manipulator Loads and Links", IJRR 5(3):101–119, 1986.**
  - The Newton–Euler equations are rewritten so that measured wrist forces and torques are linear in the 10 inertial parameters (mass, mass × CoM, 6 inertia entries), which are then solved by least squares.
  - Loads were estimated on a PUMA 600 with an RTI FS-B wrist F/T sensor and on the MIT Serial Link Direct Drive Arm with an Astek wrist F/T sensor.
  - Torques predicted from the estimated parameters matched torques measured from motor currents better than predictions from CAD-derived parameters. — [MIT DSpace / DTIC record](https://dspace.mit.edu/handle/1721.1/5604); [DTIC PDF](https://apps.dtic.mil/sti/pdfs/ADA167930.pdf) [abstract-level]
  - Secondary: the related MIT report AIM-887 says the earlier load-estimation work showed mass "can be accurately identified to within 1%". I did not verify this in the IJRR text. — [DTIC PDF](https://apps.dtic.mil/sti/pdfs/ADA167930.pdf) [snippet-level]
  - The conference precursor is Atkeson, An & Hollerbach, "Rigid body load identification for manipulators", 24th IEEE CDC 1985, pp. 996–1002. It is cited this way in Kolamuri et al. 2021. — [Kolamuri et al. arXiv:2108.00301 reference list](https://arxiv.org/abs/2108.00301)
- **Kubus, Kröger & Wahl, "On-line estimation of inertial parameters using a recursive total least-squares approach", IROS 2008, Nice, pp. 3845–3852.**
  - Estimates the 10 inertial parameters of a rigid load online, in about 1.5 s.
  - Uses recursive total least squares because batch ordinary least squares ignores noise in the data (regressor) matrix, which contains measured accelerations.
  - A later survey describes the setup as an EKF for accelerations plus RTLS on wrist F/T measurements. — [researchr record](https://researchr.org/publication/KubusKW08); [Cambridge/Robotica 2024 survey](https://resolve.cambridge.org/core/services/aop-cambridge-core/content/view/23B4C016AAF275A1C4BED7322CDB23FF/S026357472400105Xa.pdf/an-online-payload-identification-method-based-on-parameter-difference-for-industrial-robots.pdf) [abstract/snippet-level]
- **Traversaro, Brossette, Escande & Nori, "Identification of Fully Physical Consistent Inertial Parameters using Optimization on Manifolds", IROS 2016, pp. 5446–5451 (arXiv:1610.08703).**
  - Introduces "full physical consistency", a necessary and sufficient condition for a parameter set to come from a real rigid body. It covers positive-definite inertia and also the triangle inequality, which earlier methods ignored.
  - Builds a parametrisation that satisfies the condition by construction and optimises on manifolds.
  - Validated on the iCub right arm. — [arXiv:1610.08703](https://arxiv.org/pdf/1610.08703); [DBLP](https://dblp.dagstuhl.de/rec/conf/iros/TraversaroBEN16.html) [abstract-level]
- **Wensing, Kim & Slotine, "Linear Matrix Inequalities for Physically Consistent Inertial Parameter Identification: A Statistical Perspective on the Mass Distribution", IEEE RA-L 3(1):60–67 (Jan 2018 issue; 2017 online; arXiv:1701.04395; DOI 10.1109/LRA.2017.2729659).**
  - Writes physical consistency as LMIs on the second moment (covariance) of the mass distribution, which allows globally optimal least squares through an SDP.
  - The link to the moment problem yields bounding-volume constraints on where mass can lie.
  - Demonstrated on an MIT Cheetah 3 leg. — [arXiv / alphaXiv](https://alphaxiv.org/abs/1701.04395); [MIT DSpace](https://dspace.mit.edu/handle/1721.1/119687); [IEEE Xplore](https://ieeexplore.ieee.org/document/7987066) [abstract-level]
- **Nadeau, Giamou & Kelly, "Fast Object Inertial Parameter Identification for Collaborative Robots", ICRA 2022, pp. 3560–3566 (arXiv:2203.00830; DOI 10.1109/ICRA46639.2022.9916213). Read in full.** This is the most relevant classic-style paper for small objects.
  - **Problem.** On cobots, "force-torque sensors located at the end-effector are very noisy, with an unknown bias that drifts over time", and "the amplitudes of the acceleration and velocity signals are small, resulting in low SNRs". The paper says this makes standard algorithms "prohibitively slow and inaccurate".
  - **Method (PMD).**
    - Treats gravity as dominant: it says gravity dominates other forces "by a factor of about five" during activities of daily living (ADL).
    - Discretises the object's shape into point masses.
    - Uses a single hyperparameter that weights the reduced (gravity-only) model against the full dynamics model.
  - **Real hardware.** uFactory xArm 7 with a Robotiq FT-300, 1.5 s trajectories. The paper motivates the 1.5 s budget by the median ADL manipulation time of 2.3 s.
    - PMD-25K: mass error 4.45 %, CoM error 4.50 %, inertia error 29.11 %.
    - OLS had the best mass error (3.18 %) but a CoM error of 24.9 %.
  - **Simulation (~150 observations, moderate noise).**
    - PMD: mass error 1.34–2.15 %, CoM error 9.83–16.4 %, inertia error about 44 %.
    - OLS and RTLS: inertia errors above 500 %.
    - GEO (Lee et al.): 109–252 % at 1.5–2.0 rad/s.
  - **Test objects.** Included 101 g steel and 17 g ABS weights. The YCB objects average 0.257 kg (median 0.110 kg).
  - **Stop-and-go identification** (zero velocity and acceleration) gave mass and CoM errors below 0.1 %. The setting appears to be simulation, but I did not confirm it.
  - **Observability.** In Appendix A, the reduced (gravity-only) model identifies only m and c. Inertia needs the full dynamic model.
  - **Limitations.** PMD "requires knowledge of the shape and pose of the object".
  - **Code.** https://papers.starslab.ca/fast-inertial-identification/ — [arXiv:2203.00830 HTML](https://arxiv.org/html/2203.00830v3)
- **Nadeau, Giamou & Kelly, "The Sum of Its Parts: Visual Part Segmentation for Inertial Parameter Identification of Manipulated Objects", ICRA 2023 (arXiv:2302.06685).**
  - Combines vision with F/T and needs only slow, stop-and-go motions.
  - Assumes man-made objects consist of homogeneous parts.
  - Comes with a dataset of 20 workshop tools, and code and data are stated to be open source.
  - Demonstrates online "hammer balancing" on a low-cost cobot. — [arXiv:2302.06685](https://arxiv.org/abs/2302.06685) [abstract-level; no accuracy numbers on the abstract page]
- **Minimum excitation needed to observe CoM. Three sources say this explicitly:**
  - With a single static grasp, the CoM component along the gripper/gravity axis is indeterminate. Liu et al. 2022 must assume a thin rod with z_CoM = 0 and say the CoM otherwise lies "on a line segment" inside the object. — [arXiv:2205.01048](https://arxiv.org/html/2205.01048)
  - U-GRAPH (ICRA 2025): "a vertical grasping pose prevents obtaining the location of CoM on the z-axis". Its analytical single-reading baseline r = (τ × F)/|F|² is accurate "only in ideal conditions", meaning without noise or in-hand slip. — [arXiv:2502.02663v2](https://arxiv.org/html/2502.02663v2)
  - Nadeau 2022 (above): the gravity-only model identifies m and c but not the inertia tensor. — [arXiv:2203.00830](https://arxiv.org/html/2203.00830v3)
- **Survey context.** Mavrakis & Stolkin, "Estimation and Exploitation of Objects' Inertial Parameters in Robotic Grasping and Manipulation: A Survey", Robotics and Autonomous Systems 2020 (arXiv:1911.04397).
  - Covers rigid objects only.
  - Groups estimation methods into purely visual, exploratory, and fixed-object. — [arXiv:1911.04397](https://arxiv.org/pdf/1911.04397) [abstract/snippet-level]

### Inferences
- **The physics behind the excitation rule.** Static wrist F/T readings satisfy f = m·g_s and τ = m·(c × g_s), where g_s is gravity expressed in the sensor frame.
  - One orientation gives m and two CoM components. The component of c along g_s drops out of the cross product.
  - Two or more sufficiently different orientations (non-parallel g_s) make the full c observable.
  - The unknown sensor bias (6 extra unknowns) needs more orientations still, or a tare taken right before the grasp.
  - Inertia needs angular acceleration and velocity, so it needs the full dynamics model.
  - This is standard rigid-body algebra, and it agrees with the three sources above.
- **CoM resolution is roughly torque noise divided by weight:** σ_c ≈ σ_τ / (m·g).
  - A 120–200 g banana weighs 1.18–1.96 N.
  - The torque noise values below are purely illustrative, not datasheet values. If effective torque noise after filtering and bias removal were 0.005 N·m, σ_c would be about 2.5–4.2 mm. At 0.02 N·m it would be about 10–17 mm.
  - So the achievable banana CoM accuracy is set mainly by the sensor's torque noise and bias drift, which are themselves temperature- and time-dependent.
  - This is consistent with U-GRAPH reporting about 1.5 cm errors and a "weak F/T signal" for light objects (see Q2).
- **Inertia is likely unobservable for a banana, and is not needed.** Nadeau's real-robot inertia error is about 29 % even with shape priors. For a ~150 g banana held gently, I expect the inertia tensor to be practically unobservable within a safe, non-bruising motion budget.
  - Grasp selection does not need inertia. It needs m (for grip force) and the CoM projection relative to the candidate grasp axis.
  - A gravity-only, stop-and-go protocol (two to four static wrist orientations) is therefore the right classic baseline for bananas.
- **Physical-consistency constraints are cheap regularisers for a banana.** Wensing's bounding-volume LMIs and Traversaro's manifold method can force the CoM into the convex hull of the banana's segmented point cloud.
  - This matters because a curved banana's CoM sits near the concave surface (see Q2 inferences), where an unconstrained least-squares solution can land outside the fruit.
- **Assumptions that bananas break.** Classic F/T identification assumes a rigid body and a fixed grasp (no in-hand motion between readings).
  - A banana held at low, non-bruising grip force can rotate in the fingers during wrist re-orientation.
  - That rotation changes c in the sensor frame between readings and corrupts the least-squares fit. U-GRAPH reports exactly this failure (large slips).

### Gaps
- I did not obtain the full IJRR 1986 text, so its load-accuracy numbers are unverified. The "within 1 %" figure is second-hand.
- Kubus 2008 accuracy numbers, and the exact excitation trajectory used to reach about 1.5 s, were not verified. The researchr abstract field is empty and the details come from secondary sources.
- Wensing 2017 and Traversaro 2016 were verified only at abstract level. Neither paper evaluates hand-held light objects.
- Lee, Wensing & Park's "GEO" geometric/convex identification appears here only as benchmarked inside Nadeau 2022. I did not verify its venue (I believe it is T-RO 2020).
- I found no paper that reports wrist-F/T CoM accuracy specifically on produce or fruit.

---

## Q2. Tactile and visuotactile CoM estimation and CoM-aware regrasping (classics and 2022–2026)

### Takeaway
Two families close the loop to a better grasp pose:
- **Explicit search for the torque-free grasp point.** Measure rotational slip or torque at the current grasp, then step along the object toward the CoM. Kolamuri 2021 (GelSight, bisection along the principal axis, about 1 regrasp on average) and Liu 2022 (joint torques, simulation only) do this.
- **Learned regrasp planners in which the CoM is implicit.** Feng 2020 (low-resolution tactile plus joint torques, LSTM) and Hogan 2018 (GelSight grasp-quality CNN) do this.

Explicit CoM estimators have improved a lot (U-GRAPH 2025: about 1.5 cm in 2 interactions; Hyland 2026 tipping: under 5 %), but neither closes the loop to regrasping.

All verified methods assume rigid, mostly straight or rod-like objects, and none was tested on fruit.

### Cited Findings
- **Kolamuri, Si, Zhang, Agarwal & Yuan, "Improving Grasp Stability with Rotation Measurement from Tactile Sensing", IROS 2021 (arXiv:2108.00301; DOI 10.1109/IROS51168.2021.9636488). Read in full.**
  - **Sensing.**
    - A GelSight with markers on one finger and a PLA finger on the other, on a UR5e with a WSG-50 gripper.
    - An Azure Kinect (top view) estimates object length from a RANSAC-segmented point cloud: the principal axis via SVD, half-length = the 95th-percentile distance.
  - **Rotation measurement.**
    - Marker motion gives a centre of rotation (COR). The rotation angle comes from the marker vectors about the COR, and its direction comes from a majority vote on moment sign.
    - Translation and rotation are separated by SVD of the marker motion.
    - Small or irregular contacts are handled by tracking the principal axis of the contact contour.
  - **Closed-loop regrasp.**
    - Start near the geometric centre.
    - If rotation exceeds 5°, release and step along the principal axis. The initial step is 0.4 L; later steps are smaller (the PDF text extraction renders it as "16 L", most likely L/6).
    - If the rotation direction flips between two grasps, the CoG is bracketed, so step back and halve the step (a coarse-to-fine search).
    - A lift is 5 cm. If no rotation shows by then, the robot waits 3 s; it then lifts another 3 cm and holds for 5 s.
  - **Offline results (142 grasps on 14 objects, about 30 N grip, 30–50 mm/s).**
    - Mean rotation-angle error 3.96° (2.69° for angles under 10°). Contour tracking: 3.33° and 2.33°.
    - Onset delay 4.22 frames (about 0.14 s at 30 fps).
    - Stable-versus-rotation classification 134/142 = 94.37 %.
  - **Closed-loop results (109 experiments, 18 objects, 30–60 N max grip, 0.045 s per frame).**
    - 105/109 = 96.3 % reached a grasp with rotation under 5°.
    - About 1 regrasp on average, at most 3.
    - About 2 regrasps for a pill box with uneven marbles; 1.5 for a spatula or vernier calliper.
  - **Failure modes.**
    - A small contact area in the field of view leaves few markers.
    - For large rotations, the measured angle underestimates the truth because of slip between gel and object and because of gel adhesion. The paper calls these "unavoidable" with the sensor design.
  - **Scope.** The object set included soft items (sponge bar, toothpaste). The search is one-dimensional along the principal axis. No code is mentioned. — [arXiv:2108.00301](https://arxiv.org/abs/2108.00301); [CMU RI](https://ri.cmu.edu/publications/improving-grasp-stability-with-rotation-measurement-from-tactile-sensing)
- **Feng, Chen, Deng, Gao, Zhang & Knoll, "Center-of-Mass-based Robust Grasp Planning for Unknown Objects Using Tactile-Visual Sensors", ICRA 2020, pp. 610–617 (arXiv:2006.00906; DOI 10.1109/ICRA40945.2020.9196815). Read in full.**
  - **Sensing.**
    - Kinfinity UG11 4×4-taxel pressure sensors on each Franka fingertip (32 features in total).
    - Franka joint torques mapped to end-effector F/T through the Jacobian.
    - A RealSense D415 for antipodal grasp sampling.
  - **CoM is never estimated explicitly.**
    - An LSTM regrasp planner predicts the robustness of candidate regrasps parameterised by a 1-D ratio μ: pose_b = pose_a + (pose_c − pose_a)·μ.
    - It "attempts to predict a stable grasp pose which is as close as possible to the center of mass".
    - Regrasping is restricted to one dimension.
  - **Results (Table I, mean success).**
    | Planner | Success |
    |---|---|
    | Random | 48.0 % |
    | Dex-Net 4.0 | 49.0 % |
    | Slip detector + fixed μ = 0.5 | 66.0 % |
    | Learned planner | 80.0 % |
    - The abstract's "+31 %" is a gain in percentage points over Dex-Net.
    - Planner prediction accuracy: tactile only 66.8 %, torque only 63.3 %, both 75.2 %.
    - The abstract's "76.88 % slip detection accuracy" is actually an online F-score.
  - **Objects.** Relatively heavy tools (axes, hammers, screwdriver), boxes, and a LEGO object with 0–300 g added weights.
  - **Stated limits.**
    - Corrects only in one direction.
    - Torque sensors have "inevitable noise and drift".
    - The paper is internally inconsistent: 1,025 vs 1,039 slip trials, 19 vs 12 objects.
  - **Code.** None found. — [arXiv:2006.00906](https://arxiv.org/html/2006.00906)
- **Liu, Wei, Wang, Zhang, Li & Yue, "Center-of-Mass-based Robust Grasp Pose Adaptation Using RGBD Camera and Force/Torque Sensing", arXiv:2205.01048 (2022; no venue stated). Read in full.**
  - **Estimator.**
    - Joint-torque moment balance, with the arm's own weight removed by subtracting the pre-grasp torques.
    - Gradient descent solves for weight and the CoM (Δr_x, Δr_y) in the end-effector frame.
    - z is indeterminate, so a thin-rod assumption (z_CoM = 0) is imposed.
  - **Loop.** A side camera detects slip, then a new grasp is planned at the estimated CoM. A single regrasp iteration is described.
  - **Evaluation.**
    - Simulation only: MuJoCo, UR5, 6 rod-like objects, 50 random grasps each.
    - No numeric CoM errors in the text. Accuracy "decreases rapidly after a threshold" tilt angle and is worse for thicker objects. — [arXiv:2205.01048](https://arxiv.org/html/2205.01048)
- **Hogan, Bauza, Canal, Donlon & Rodriguez, "Tactile Regrasp: Grasp Adjustments via Simulated Tactile Transformations", IROS 2018, pp. 2963–2970 (arXiv:1803.01940; DOI 10.1109/IROS.2018.8593528).**
  - A CNN predicts grasp quality from GelSight imprints: 85 % accuracy on known objects, 75 % on novel or cross-validation objects (sources differ on which).
  - Local regrasps are planned by applying rigid transformations to the recorded imprint.
  - Reports a 70 % average relative increase in grasp success on 8 test objects.
  - No explicit CoM. — [arXiv:1803.01940](https://arxiv.org/abs/1803.01940); [DBLP](https://dblp1.uni-trier.de/rec/bibtex/conf/iros/HoganBCDR18) [abstract-level]
- **SwingBot: Wang, Wang, Romero, Veiga & Adelson, "SwingBot: Learning Physical Features from In-hand Tactile Exploration for Dynamic Swing-up Manipulation", IROS 2020, Best Paper Award per the project page (arXiv:2101.11812; DOI 10.1109/IROS45743.2020.9341006). Read in full.**
  - **Exploration.**
    - Tilting: 0° → 20° → 45° with a firm grip. The paper says this informs mass, CoM and moment of inertia (MoI).
    - Shaking: loosened grip, ±5° wrist oscillation, 60–70 frames. The paper says this informs friction.
  - **Learned embedding.**
    - Trained self-supervised from the swing angle.
    - A probe MLP on the frozen embedding regresses normalised (0–1) properties. On unseen objects:
      - tilting-only CoM error 0.086
      - combined 0.099
      - end-to-end 0.110
      - random baseline 0.333
  - **Swing-up error, unseen objects.** None 26.8°, ground-truth physical properties 18.5°, combined tactile 12.9° (offline). On the robot, 17.2° mean on 6 unseen objects, with better results on lighter objects.
  - **Objects.** 33 configurable objects: 15.6 g pole plus disks of 3.7/7.3/14.5 g, CoM 77–134 mm. The robot is a 5-DoF ReactorX-150.
  - **Code.** No repository is mentioned in the paper; the project page is gelsight.csail.mit.edu/swingbot. — [arXiv/ar5iv 2101.11812](https://ar5iv.labs.arxiv.org/html/2101.11812); [project page](https://gelsight.csail.mit.edu/swingbot/)
- **U-GRAPH: Jin, Mo & Yuan, "Learning to Double Guess: An Active Perception Approach for Estimating the Center of Mass of Arbitrary Objects", ICRA 2025 (arXiv:2502.02663). Read in full.**
  - **Hardware.** UR5e, WSG-50 with PLA fingers, Nordbo NRS-6050-D80 wrist F/T at 1 kHz.
  - **Protocol (2 interactions).**
    - Grasp at a neutral orientation; a Bayesian NN outputs a CoM mean and standard deviation.
    - "ActiveNet" scores candidate 2-DoF wrist rotations from a grid search and picks the one with the lowest predicted post-rotation error.
    - The second estimate is fused with the first as independent Gaussians.
  - **Training data.** Real, not simulation: 204 grasps × 100 rotations, 18,893 F/T readings, about 150 h. Training objects were a 127 g plate and a 185 g box with 0–2 added 100/200 g weights.
  - **Results.**
    - About 1.47 cm average error (7.6 %), zero-shot, on 12 unseen household objects from 43.4 g to 613.2 g.
    - Better than one-grasp, random-rotation and analytical baselines on 10 of 12 objects.
    - A per-axis reading of Table I suggests smaller per-axis errors. The 1.47 cm headline is probably a 3-D norm, which I did not confirm.
  - **Stated limitations.**
    - "Difficulties with large slips, especially with heavier objects" or when the CoM is far from the grasp.
    - Light objects give weak F/T signals.
    - Only two rotations were tested.
    - The authors plan to add GelSight to measure slip.
  - **Scope.** No regrasp; no code link. — [arXiv:2502.02663v2](https://arxiv.org/html/2502.02663v2)
- **Hyland, Xiao & Onal, "Before the Tipping Point: Force-Guided Active Perception for Shape-Agnostic Estimation of 3D Centers of Mass", arXiv:2609.12894 (11 Sep 2026; the video filename suggests IROS 2026).**
  - One quasistatic, sub-critical push-and-retract tipping experiment with a 6-axis F/T sensor. It is non-prehensile, and the push–retract cycle reduces frictional bias.
  - Estimates mass, CoM height and toppling angle, each with under 5 % relative error, without shape priors.
  - Includes a safety margin against toppling.
  - No code; a video is available. — [arXiv:2609.12894](https://arxiv.org/abs/2609.12894) [abstract-level]
- **Yuan, Choi, Tadmor & Isler, "Active Mass Distribution Estimation from Tactile Feedback", arXiv:2303.01010 (Mar 2023; no venue stated). Read in full.**
  - **Sensing.** Despite the title, the sensing is a wrist Robotiq FT-300S at 100 Hz on a Kinova Gen3 with a parallel-jaw gripper.
  - **Model.** A planar particle-grid mass distribution sliding on a table, with Coulomb friction, in a Taichi differentiable physics model.
  - **Actions.**
    - "Grasp-and-slide": 5 cm/s for 4 s.
    - "Grasp-and-rotate": 10°/s for 18 s.
    - At least 3 rotate actions for inertia, plus about n_s/3 more for friction, added until a regressor matrix reaches full rank.
  - **Results.**
    - Mass normalised absolute difference: 7.3–14.2 %, versus 18.2–35.0 % for the best baseline. The abstract summarises this as "~10 % vs 18–68 %".
    - Mean particle distance: 0.8–2.2 cm.
    - Objects: 6 block configurations plus a hammer and a wrench.
  - **Scope.** CoM (c_x, c_y) and MoI are estimated. No code is mentioned. — [arXiv:2303.01010](https://arxiv.org/html/2303.01010)
- **Sundaralingam & Hermans, "In-Hand Object-Dynamics Inference using Tactile Fingertips", accepted to IEEE T-RO (arXiv:2003.13165, v2 Jan 2021).**
  - Estimates friction and inertial parameters of a grasped object in motion with multi-fingertip tactile force sensing.
  - Interacts until slip occurs to get friction, and fuses measurements in a factor graph "on physically consistent manifolds".
  - Claims tactile fingertips enable dynamics estimation of low-mass objects.
  - Project page: https://sites.google.com/view/tactile-obj-dynamics — [arXiv:2003.13165](https://arxiv.org/abs/2003.13165) [abstract-level]
- **Dutta, Burdet & Kaboli, "Visuo-Tactile based Predictive Cross Modal Perception for Object Exploration in Robotics", arXiv:2405.12634 (2024). Read in full.**
  - Estimates **mass only** (plus pose) by quasi-static non-prehensile pushing: about 5 s per push, 15–30 pushes.
  - Uses Contactile tactile pads, a ZED2i camera and a cross-modal GP shape→mass prior, on a UR5 and a Panda.
  - Reports mass "MSE < 0.5" after 15 interactions.
  - Friction is assumed known. CoM is **not** estimated, which contradicts a search-engine summary claiming it was. — [arXiv:2405.12634v2](https://arxiv.org/html/2405.12634v2)
- **Snippet-level leads (not opened; treat as pointers only):**
  - A 2024 Advanced Robotics article: a finger pushes the object to estimate the direction of its CoM, then the fingers grasp so as to sandwich it. — [Taylor & Francis](https://www.tandfonline.com/doi/full/10.1080/01691864.2024.2420094)
  - "Tactile-based Object Center of Mass Exploration and Discrimination" (TUM mediaTUM). Authors and venue unverified. — [PDF](https://mediatum.ub.tum.de/doc/1399469/646890664871.pdf)
  - "Estimation of Lightweight Object's Mass by a Humanoid Robot During a Precision Grip with Soft Tactile Sensors": fingertip F/T, aimed at light objects. — [ResearchGate](https://www.researchgate.net/publication/332075649_Estimation_of_Lightweight_Object's_Mass_by_a_Humanoid_Robot_During_a_Precision_Grip_with_Soft_Tactile_Sensors)
  - Rotational-slip prediction from Digit tactile images, with "maximum mean rotational error of 3°" (arXiv:2305.04660, 2023). — [arXiv:2305.04660](https://arxiv.org/pdf/2305.04660)
  - A 2026 deformable tactile sensor estimating 6-DoF F/T, pressure map and sliding velocity, which notes that the centre of pressure governs the centre of rotation during rotational slip. — [arXiv:2606.11952](https://arxiv.org/html/2606.11952v1)
  - TacDexGrasp (2026), which resists gravitational torque through SOCP force control without explicit torque or CoM modelling. — [arXiv:2603.07040](https://arxiv.org/html/2603.07040)

### Inferences
- **Kolamuri-style tactile bisection is the closest off-the-shelf fit for the user's problem.**
  - It needs no F/T sensor and directly optimises what matters: rotation about the grasp axis.
  - It converges in about 1–3 regrasps.
  - The sign flip that brackets the CoG works even where the torque signal is small, i.e. near the optimum.
- **The curvature problem.** For a banana, Kolamuri's step direction (the principal axis of the projected point cloud) is the chord, which leaves the fruit body for strongly curved bananas. The step must follow the centreline arc instead (skeletonise the mask).
- **Where a curved banana's CoM lies.** This is my calculation, treating the banana as a uniform-density circular arc of centreline length about 18 cm.
  - Half-angle 50°: R ≈ 10.3 cm, and the centroid lies R(1 − sinα/α) ≈ 1.3 cm from the arc midpoint toward the concave side.
  - Half-angle 70°: about 1.7 cm, roughly the fruit's radius.
  - So the CoM sits near the concave peel surface, or just outside it for very curved fruit.
- **Which CoM component matters for slip.** For a midpoint grasp with the fingers closing across the fruit, the curvature offset lies along the grasp axis. It produces torque about the fruit's long axis, which contact shear resists, not rotation about the grasp axis.
  - Rotational slip about the grasp axis is driven by the **along-length** CoM offset: stem-end versus tip mass and taper.
  - The estimator therefore needs the along-length coordinate first.
- **Kolamuri's 5° threshold may misfire on bananas.** Peel compliance plus GelSight adhesion and slip mean marker rotation partly reflects peel shear deformation rather than rigid rotation.
  - The threshold will need recalibration for a 120–200 g object at low grip force.
  - The torque is roughly 10× smaller than for tools at 30–60 N grip.
  - The "small contact area" failure is likely on a narrow, rounded fruit.
- **U-GRAPH is the best published wrist-F/T CoM estimator for small objects**, with about 1.5 cm in 2 interactions on 43–613 g objects. For bananas, three of its traits are concerns:
  - It reports weak signals for light objects.
  - Its BNN was trained only on rigid 127–185 g plastic objects.
  - Its main failure mode, in-hand slip during reorientation, is exactly what a gentle banana grasp invites.
  - About 1.5 cm is on the order of 10 % of banana length. That is probably adequate for choosing a grasp position but not much better than a vision-only geometric centroid prior. This is an inference; I found no head-to-head comparison on produce.
- **Tipping and pushing methods do not transfer to bananas.** Hyland 2026 and Dutta 2024 assume tall or upright rigid bodies and table contact. A banana lies flat and rolls, so sub-critical tipping is ill-posed for it.
- **No 2023–2026 paper found combines explicit CoM estimation with automatic regrasp toward the CoM** using tactile or F/T sensing on real hardware. This is a "not found", not a proof of absence. Kolamuri 2021 and Feng 2020 remain the reference closed-loop systems, and U-GRAPH explicitly leaves regrasping to future work.

### Gaps
- None of the verified works test fruit, compliant produce, or curved objects. Kolamuri includes "soft objects like sponge bar, toothpaste", but no per-object results were extracted for them.
- Feng 2020 does not report object masses beyond the LEGO weights.
- Code: I found no public repository for Kolamuri, Feng, Liu, U-GRAPH, Yuan 2023, Hyland 2026 or SwingBot. Nadeau 2022 has a code page.
- I could not verify the Advanced Robotics 2024 CoM-direction paper, the TUM tactile CoM exploration paper, or the humanoid lightweight-mass paper beyond search snippets.
- Si et al. (IROS 2022, grasp-stability prediction with sim-to-real tactile transfer, Yuan lab) is likely relevant, since it varies CoM/grasp offset, but I did not verify it.

---

## Q3. Active exploration for system identification in grasping/manipulation (ASID and 2024–2026 probing works)

### Takeaway
Two kinds of work exist, and neither yet produces a pre-grasp CoM probe for small fragile objects:
- **Information-optimal probing:** maximise the Fisher information about the physical parameters. ASID does this through a simulator in one real episode.
- **Active haptic perception:** pick the next wrist or object motion to reduce CoM uncertainty. U-GRAPH (BNN uncertainty), Yuan 2023 (rank-based action rules) and Hyland 2026 (force-guided tipping) do this.

ASID's own finding that a rod's CoM near the middle is ambiguous matters for bananas, whose CoM is near the middle.

### Cited Findings
- **ASID: Memmel, Wagenmaker, Zhu, Yin, Fox & Gupta, "ASID: Active Exploration for System Identification in Robotic Manipulation", ICLR 2024 (arXiv:2404.12308). Read in full.**
  - **Exploration objective.**
    - An RL (PPO) exploration policy minimises the trace of the inverse Fisher information (A-optimal design), averaged over a domain-randomised prior on the parameters.
    - Gradients come by finite differences, so a differentiable simulator is not required.
    - Identification uses REPS in simulation and CEM on the real robot.
  - **Rod balancing.**
    - Real-world parameters are inertia/mass distribution plus friction. The probing policy "pushes both sides to gain maximum information about the center of mass".
    - The paper states: "a center of mass close to the middle of the rod causes ambiguities that hurt our system identification process", leaving the simulator too inaccurate for zero-shot transfer.
  - **Results.**
    - Simulated rod tilt (left / middle / right inertia): ASID + SysID 0.00° / 0.72° / 0.00°, versus domain randomisation 26.69° / 13.05° / 1.13°.
    - Real rod balancing: 2/3, 1/3, 3/3 (6/9) versus DR 0/9. The middle-CoM case was the worst.
    - Real shuffleboard: 7/10 versus DR 3/10.
  - **Data and parameters.** "Typically a single episode" of real data suffices. No numeric CoM error is reported.
  - **Setup.** Franka Panda with two RealSense D455 for object pose.
  - **Code.** No repository is linked in the paper; the project page is weirdlabuw.github.io/asid. — [arXiv:2404.12308v2](https://arxiv.org/html/2404.12308v2); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/ae8afec5dabb07091d8f85128250f2ff-Abstract-Conference.html)
- **U-GRAPH (ICRA 2025)** chooses the second wrist orientation by minimising a learned predicted error given the BNN's mean and standard deviation from the first reading. Two interactions in total. — [arXiv:2502.02663v2](https://arxiv.org/html/2502.02663v2)
- **Yuan et al. 2023** prioritise grasp-and-rotate actions because rotation about different particles produces linearly independent regressor rows. Grasp-and-slide actions give a rank bound of only k+1. Actions are added until the regressor reaches full column rank. — [arXiv:2303.01010](https://arxiv.org/html/2303.01010)
- **Hyland, Xiao & Onal 2026** use force-guided, sub-critical tipping, a single push–retract, as an active perception action with a safety margin to avoid toppling. — [arXiv:2609.12894](https://arxiv.org/abs/2609.12894) [abstract-level]
- **Mavrakis, Ghalamzan E. & Stolkin, IROS 2020**, "Estimating An Object's Inertial Parameters By Robotic Pushing: A Data-Driven Approach", reportedly predicts 2-D inertial parameters from a single push. — [search result listing via survey/thesis records](https://etheses.bham.ac.uk/id/eprint/10920) [snippet-level]

### Inferences
- **Why a middle CoM is ambiguous.** I read ASID's ambiguity as a Fisher-information effect: near the symmetric configuration, the observed dynamics are locally insensitive to a small CoM offset (a first-order cancellation), so the information is low.
  - The same physics hits bananas in both sensing modes. A near-centre grasp produces almost no gravitational torque, which is the signal both F/T and tactile methods rely on.
  - Practical consequence: deliberately probe **off-centre**, for example two grasps or lifts at ±25–30 % of length, or a tilt about the grasp axis. Then infer the CoM by interpolating torque sign and magnitude, rather than trying to identify it from a near-centred grasp.
  - Kolamuri's sign-flip bracketing already exploits this.
- **ASID's simulator-in-the-loop RL is heavy for a fragile, variable produce item.** It needs a parametric simulator of the object, which a banana (compliant, variable curvature) lacks.
  - U-GRAPH-style two-shot active haptics, or a fixed two-to-four orientation static protocol, is the realistic option.
- **The cost of probing is not tracked.** None of the active methods measures how much damage, bruising or time the probing itself costs. For food handling, that cost term is missing from the objective.

### Gaps
- I found no 2024–2026 paper that chooses informative probing actions specifically to identify mass or CoM **before** grasping deformable or food items.
- ASID reports no CoM error numbers, only task success, so the size of the "middle ambiguity" cannot be quantified from the paper.

---

## Q4. Learned estimators (proprioception or tactile time series to mass/CoM) versus physics-based identification

### Takeaway
Learned estimators help mainly where physics-based least squares is fragile: weak signals, in-hand slip, sensor nonlinearity, and few interactions. The one direct real-robot comparison found (U-GRAPH) shows a learned BNN beating the analytical single-reading CoM solution, and needing only 2 interactions.

Their costs are large real-data collection (about 150 h for U-GRAPH), narrow training distributions (rigid plastic, 100–600 g), and no physical-consistency guarantees. Hybrid approaches either keep the physics model and learn the residuals or priors (Baek 2023/24; Nadeau with shape priors) or invert a differentiable simulator (Chen 2024/25). They are the current middle ground.

### Cited Findings
- **U-GRAPH (ICRA 2025).** A BNN plus a learned action scorer is trained on real F/T data. It beats the analytical r = (τ × F)/|F|² solution, single-grasp estimation and random rotation on 10 of 12 unseen objects, with about 1.47 cm (7.6 %) average error. The analytical solution "is accurate only in ideal conditions" (no noise, no slip). — [arXiv:2502.02663v2](https://arxiv.org/html/2502.02663v2)
- **SwingBot (IROS 2020).** A self-supervised tactile embedding from tilting and shaking encodes mass, CoM and MoI well enough that it outperforms swing-up predictions conditioned on ground-truth properties from an idealised physics model: 12.9° versus 18.5° on unseen objects. The paper attributes the gap to unmodelled gel elasticity and in-hand pose. — [ar5iv 2101.11812](https://ar5iv.labs.arxiv.org/html/2101.11812)
- **Feng et al. (ICRA 2020).** An LSTM on tactile plus joint-torque sequences learns an implicit CoM-aware regrasp ratio. Tactile plus torque fusion (75.2 %) beats either modality alone (66.8 %, 63.3 %). — [arXiv:2006.00906](https://arxiv.org/html/2006.00906)
- **Baek, Peng, Gupta & Ramos, "Online Learning-Based Inertial Parameter Identification of Unknown Object for Model-Based Control of Wheeled Humanoids" (arXiv:2309.09810; v3 Aug 2024).**
  - A learning-based estimator using "only the robot's proprioception", trained in simulation built with real-to-sim adaptation.
  - Combines robot system identification and Gaussian processes for modelling errors.
  - Reports identifying physically feasible parameters in about 0.1 s, with accuracy "comparable to other methods".
  - Validated on a wheeled-humanoid trajectory.
  - The venue (RA-L 2024) comes from a search summary; the arXiv page shows no journal reference. — [arXiv:2309.09810](https://arxiv.org/abs/2309.09810) [abstract-level]
- **Chen, Liu, Ma, Eastman, Rus, Randle, Ivanov & Matusik, "Learning Object Properties Using Robot Proprioception via Differentiable Robot-Object Interaction" (arXiv:2410.03920; v2 Mar 2025).**
  - Uses joint-encoder positions only, inverted through a differentiable robot–object simulation.
  - Estimates mass and elastic modulus "in a few seconds on a laptop" on a low-cost robot.
  - Does not mention CoM. This overlaps with differentiable simulation and is mentioned only briefly here. — [arXiv:2410.03920](https://arxiv.org/abs/2410.03920) [abstract-level]
- **ViTacPhys: Liu, Zhu, Jia, Liao, You & Wang, "ViTacPhys: Physical Property-Aware Grasping from Human Visual-Tactile Demonstrations" (arXiv:2608.21355, 21 Aug 2026).**
  - Learns mass and friction classes plus continuous stiffness from human visual-tactile demonstrations of 60 objects.
  - Mass accuracy: 97.2 % on seen objects, 87.5 % on held-out objects from known categories.
  - Conditions a robot grasping policy on these properties; real-robot grasp success is 95.0 % in-distribution and 83.4 % out-of-distribution.
  - No CoM estimation. Project page: https://vitacphys.github.io/ViTacPhys/ — [arXiv:2608.21355](https://arxiv.org/abs/2608.21355) [abstract-level]
- **Nadeau 2022 (physics plus shape prior)** versus pure ordinary least squares:
  - On the real robot, PMD's CoM error is 4.50 % versus OLS 24.9 %.
  - OLS is best at high-speed, high-SNR motion; RTLS has the lowest asymptotic error at high SNR but converges slowly; GEO needs a good initial guess and tuning. — [arXiv:2203.00830](https://arxiv.org/html/2203.00830v3)
- **Kuo, Shin & Matsubara, "Tracing Energy Flow: Learning Tactile-based Grasping Force Control to Reduce Slippage in Dynamic Object Interaction", accepted to RA-L (arXiv:2512.21043, v2 Sep 2026).**
  - Learns tactile energy dynamics to set grip force with unknown mass, learning "from scratch within minutes".
  - The abstract does not describe an explicit mass estimator.
  - This overlaps with grip-force control (out of scope) and is noted only. — [arXiv:2512.21043](https://arxiv.org/abs/2512.21043) [abstract-level]

### Inferences
- **For bananas, learned estimators have a distribution-shift problem.** Every verified learned CoM estimator was trained on rigid, mostly straight objects. A banana's compliance and its peel/gel interaction change the tactile and F/T signatures. Expect a need for banana-specific fine-tuning data, perhaps tens of fruit × a few grasps each. This is unquantified in the literature.
- **The most defensible design for the user is hybrid.**
  - A physics-based gravity-only estimate (2–4 static orientations, bias tared before the grasp).
  - Physical-consistency or bounding-volume constraints from the segmented banana.
  - A vision prior for the CoM from the mask: arc centroid weighted by local thickness.
  - Optionally a small learned residual model.
  - This mirrors the Nadeau and Baek pattern.
- **Mass and CoM are separable problems.** Total mass can come cheaply from a learned or physics model, or simply from the vertical F/T force during a 1–2 s static hold. The CoM along the length is the hard part. The two should be treated separately in any evaluation.

### Gaps
- I found no head-to-head benchmark of learned versus physics-based CoM estimation on light (<200 g) or compliant objects.
- Numeric accuracy for Baek et al. and Chen et al. could not be extracted from the abstract pages.

---

## Q5. How many interactions and how much time are needed, and do real systems (industrial pick-and-place, food handling) use these methods?

### Takeaway
Published interactive estimators need roughly 0.1–2 s of motion for wrist-F/T payload identification, or 1–3 extra grasp/lift cycles (about 5–15 s each) for tactile regrasp search. Learned two-shot schemes (U-GRAPH) need 2 interactions.

Industrial practice is limited to payload/CoG "wizards" that use a built-in F/T sensor and 3–4 wrist poses, aimed at tool/payload configuration for controller performance and safety, not per-object grasp correction. I found no evidence of deployed food-handling systems estimating per-item CoM to correct grasps.

### Cited Findings
- **Per-method interaction and time budget (all from the sources above):**

| Method | Sensing | Estimates | Procedure | Interactions / time | Accuracy (as reported) | Closes loop to grasp? | Real robot | Code |
|---|---|---|---|---|---|---|---|---|
| Atkeson/An/Hollerbach 1986 [IJRR](https://dspace.mit.edu/handle/1721.1/5604) | wrist F/T | m, CoM, inertia | excitation trajectory, batch LS | not verified | mass "within 1 %" (secondary) | no | PUMA 600, MIT DD arm | n/a |
| Kubus/Kröger/Wahl 2008 [IROS](https://researchr.org/publication/KubusKW08) | wrist F/T + accel | 10 params | online RTLS | ~1.5 s | not verified | no | yes (details unverified) | n/a |
| Nadeau 2022 PMD [ICRA](https://arxiv.org/html/2203.00830v3) | wrist F/T + shape | m, CoM, inertia | slow motion, gravity-dominant | 1.5 s on robot | mass 4.45 %, CoM 4.50 %, inertia 29 % (real) | no | xArm7 + FT-300 | yes |
| Kolamuri 2021 [IROS](https://arxiv.org/abs/2108.00301) | GelSight + RGB-D size | rotation, CoG location (1-D) | lift 5 cm, bisection | avg ~1 regrasp, max 3 | 96.3 % stable within 5° | **yes (pose)** | UR5e + WSG-50 | not found |
| Feng 2020 [ICRA](https://arxiv.org/html/2006.00906) | 4×4 tactile + joint torques + RGB-D | implicit CoM (regrasp ratio) | lift 10 cm, slip detect, 1-D regrasp | 2 grasp trials | 80 % vs Dex-Net 49 % | **yes (pose)** | Franka | not found |
| Liu 2022 [arXiv](https://arxiv.org/html/2205.01048) | joint torques + RGB-D | m, CoM (2-D, rod) | single lift | 1 trial + 1 regrasp | no numbers | yes (pose) | **sim only** | not found |
| SwingBot 2020 [IROS](https://ar5iv.labs.arxiv.org/html/2101.11812) | GelSight | latent m/CoM/MoI/friction | tilt + shake | 2 exploratory motions | CoM norm. error ~0.09–0.11 | no (swing control) | ReactorX-150 | not found |
| Yuan 2023 [arXiv](https://arxiv.org/html/2303.01010) | wrist F/T | planar mass distribution, CoM, MoI | grasp-and-rotate/slide on table | ≥3 × 18 s rotations + more | mass NAD 7–14 % | no | Kinova Gen3 | not found |
| ASID 2024 [ICLR](https://arxiv.org/html/2404.12308v2) | RGB-D object pose | inertia/friction params | Fisher-optimal exploration | 1 episode | task success only | task policy | Franka | project page only |
| Dutta 2024 [arXiv](https://arxiv.org/html/2405.12634v2) | tactile pads + RGB-D | mass only | planar pushes | 15–30 × 5 s | "MSE < 0.5" | no | UR5, Panda | not found |
| U-GRAPH 2025 [ICRA](https://arxiv.org/html/2502.02663v2) | wrist F/T | 3-D CoM | grasp + 1 chosen rotation | 2 | ~1.47 cm (7.6 %) | no | UR5e + WSG-50 | not found |
| Hyland 2026 [arXiv](https://arxiv.org/abs/2609.12894) | 6-axis F/T | m, CoM height | sub-critical tipping push | 1 | <5 % rel. | no | yes (model unnamed) | video only |
| Baek 2023/24 [arXiv](https://arxiv.org/abs/2309.09810) | proprioception | inertial params | learned, online | ~0.1 s | "comparable" | (control) | wheeled humanoid | not found |

- **Industrial practice (Universal Robots).**
  - UR states that the mass and CoG of the payload, including the end effector, must be configured accurately "at all times" and "must be updated each time the robot picks up or puts down a workpiece".
  - It directs e-Series users to the "Payload and Center of Gravity Wizard".
  - Incorrect payload is listed as a common cause of protective stops. — [UR deployment article](https://www.universal-robots.com/articles/ur/robot-care-maintenance/important-deployment-points/)
  - A search summary says the wizard uses the built-in F/T sensor and 3–4 recorded positions. A practitioner note says more varied wrist angles improve accuracy. — [UR manual: Set Payload](https://www.universal-robots.com/manuals/EN/HTML/SW10_15/Content/prod-usr-man/complianceUR5e/PolyX_SW/psx_payload_set.htm); [robotexchange note](https://robotexchange.io/t/how-to-calculate-the-tools-center-of-gravity-and-payload-for-ure-robot/3300) [snippet-level]
  - A UR forum user (not official) cites about 4 N accuracy for the e-Series built-in F/T sensor and doubts that payloads under 1 kg can be measured reliably. — [UR forum](https://forum.universal-robots.com/t/how-calculate-the-max-cog-center-of-gravity-offset/16158) [snippet-level, unofficial]
- **Patents** describe computing the weight and CoG of an object lifted by a robot, and using an F/T sensor during lift to monitor weight and bending moment. This indicates industrial interest, but I did not verify the assignees or deployment. — [US 9399293](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9399293); [US 11312581](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11312581) [snippet-level]

### Inferences
- **Why industrial payload identification misses bananas.** If the about 4 N figure for UR's built-in F/T is even roughly right, a 1.2–2.0 N banana is below the sensor's stated accuracy. Robot-integrated payload wizards are then unsuitable for per-banana CoM. They are designed for tools and workpieces of kilograms.
  - A dedicated wrist F/T with better resolution (e.g. the Nordbo or Robotiq FT-300 class used in U-GRAPH, Nadeau and Yuan), or fingertip tactile sensing, is needed.
  - Sensor datasheet resolutions were not verified here.
- **A realistic per-banana time budget**, based on the sources above:
  - A 1–2 s static hold for mass.
  - 2–4 s for 2–3 wrist orientations for the CoM (gravity-only F/T).
  - Or 1–3 tactile lift-and-check regrasps of about 5–10 s each (Kolamuri-style).
  - In total this adds several seconds to tens of seconds per item. That is acceptable for research and slow for food-line throughput, which would explain the lack of industrial uptake. This is an inference; I found no throughput data.
- **Banana-specific failure modes across methods:**
  1. **Low SNR.** About 1.5 N weight, and a CoM-induced torque of only about 0.015–0.10 N·m for 1–5 cm offsets (my calculation, τ = W·d).
  2. **The no-slip / known-grasp assumption breaks.** Low, non-bruising grip force lets the fruit rotate during reorientation, which is U-GRAPH's stated failure mode.
  3. **The rigid-body assumption breaks.** Peel compliance confounds GelSight rotation (the Kolamuri adhesion/shear caveat).
  4. **The 1-D straight-axis search assumption breaks.** Curvature means the chord is not the centreline.
  5. **The middle-CoM ambiguity** (ASID). Near-centre grasps give vanishing torque.
  6. **Large banana-to-banana variability** in mass, curvature and ripeness-dependent stiffness. Priors learned on one bunch may not transfer.
  7. **Fragility limits excitation.** Shaking, swinging or tipping are risky, so only quasi-static protocols are realistic, and inertia is effectively unobservable. It is also unnecessary for choosing the grasp.

### Gaps
- I found no published evidence of food-handling or produce-picking systems (industrial or research) that estimate per-item CoM by interaction and correct the grasp. This does not prove such systems don't exist; it is a search result.
- I did not verify official UR/KUKA/FANUC/ABB payload-identification accuracy specifications, or whether those routines run per pick. The FANUC automatic payload calculation appeared only in a third-party search result and was not opened.
- I found no study measuring the bruising or damage cost of haptic probing on fruit.
- Banana-specific physical data (mass distribution along length, CoM offset statistics, peel friction) were not found within this scope. Another researcher may cover them.
