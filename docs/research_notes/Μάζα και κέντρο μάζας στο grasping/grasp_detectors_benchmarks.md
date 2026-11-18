# Mass and center-of-mass (CoM) assumptions in learned grasp planners, and the benchmarks that can expose them

Scope: 6-DoF and planar grasp detectors and generators from 2017 to Nov 2026, the datasets and benchmarks that carry ground-truth mass or CoM, and published failures when the CoM is off the centroid or grip force matters. Out of scope: property estimation from vision or language, tactile identification, grip-force control.

Evidence labels used below:
- **[V]** = verified in this session from the primary source: PDF text, or code read from the official GitHub repo.
- **[NS]** = the source does not state it. I grepped the full paper text for mass, density, gravity, friction, centre of mass and banana.
- Anything under "Inferences" is my reasoning, not a source claim.

Method note: I downloaded full PDFs from arXiv and CVF and ran `pdftotext` + grep on them. For Dex-Net and GraspGen I also read the released data-generation code. I did not read supplementary materials.

---

## Q1. How do the main detectors make their training labels, and what do they assume about mass, density, CoM, friction, gravity and grip force? Is the banana in their data?

### Takeaway
Every mainstream detector I checked labels grasps either with no gravity at all or with gravity evaluated at a CoM that is assumed rather than measured:
- **No gravity:** ACRONYM / Contact-GraspNet / 6-DOF GraspNet / GraspGen (gravity-free shaking or tugging); GraspNet-1Billion (pure force closure).
- **Assumed CoM:** Dex-Net 2.0 (1 kg placed at the bounding-box center); ACRONYM and AnyGrasp (uniform density, so CoM = geometric center).

No detector outputs grip force. They output pose and jaw width, plus a score. The only detectors that explicitly reason about CoM are AnyGrasp (a uniform-density "stable score") and PhyGrasp (part-wise densities).

### Cited Findings

**Dex-Net 2.0** (Mahler et al., RSS 2017, arXiv 1703.09312). Code: [gqcnn](https://github.com/BerkeleyAutomation/gqcnn), [dex-net](https://github.com/BerkeleyAutomation/dex-net).
- [V] Each mesh is rescaled to fit a 5.0 cm gripper (ABB YuMi). It is "assigned a mass of 1.0kg centered in the object bounding box since some meshes are nonclosed." So the CoM is the bounding-box center, not the volumetric centroid. — [Dex-Net 2.0](https://arxiv.org/abs/1703.09312)
- [V] The label is the robust (expected) epsilon quality "EQ" under **object pose, gripper pose, and friction coefficient uncertainty**, estimated by Monte-Carlo sampling. — [Dex-Net 2.0](https://arxiv.org/abs/1703.09312)
  - The paper calls it "a variant of the pose error robust metric that includes uncertainty in friction and gripper pose".
  - Friction ~ truncated Gaussian.
  - Success label: S = 1 if EQ > δ and the grasp is collision-free.
  - **CoM is not among the sampled uncertainties.**
- [V] The state x = (O, To, Tc, γ) nominally includes "the geometry and mass properties of an object". — [Dex-Net 2.0](https://arxiv.org/abs/1703.09312)
- [V] Released code defaults (`cfg/api_defaults.yaml`): `use_default_mass: True`, `default_mass: 1.0`, `obj_density: 4000.0`, `use_uniform_com: True`. `GraspableObject3D` defaults to `mass=1.0`. — [dex-net api_defaults.yaml](https://github.com/BerkeleyAutomation/dex-net/blob/master/cfg/api_defaults.yaml), [graspable_object.py](https://github.com/BerkeleyAutomation/dex-net/blob/master/src/dexnet/grasping/graspable_object.py)
- [V] The object-pose random variable supports a CoM perturbation: `sigma_obj_com`, which overwrites `mesh.center_of_mass` per sample. Its default is `1e-6`, so it is effectively off unless a config sets it. The released metric configs are `notset`. — [random_variables.py](https://github.com/BerkeleyAutomation/dex-net/blob/master/src/dexnet/grasping/random_variables.py), [api_defaults.yaml](https://github.com/BerkeleyAutomation/dex-net/blob/master/cfg/api_defaults.yaml)
- [V] The code's wrench-resistance metric checks a `target_wrench` (e.g. gravity) against a `force_limit`. — [quality.py](https://github.com/BerkeleyAutomation/dex-net/blob/master/src/dexnet/grasping/quality.py)

**Dex-Net 3.0** (Mahler et al., ICRA 2018, arXiv 1709.06670; suction).
- [V] Defines "robust wrench resistance", the probability of resisting the **gravity** wrench "under perturbations in object pose, gripper pose, friction, and disturbing wrenches". CoM is not listed as a perturbed variable. — [Dex-Net 3.0](https://arxiv.org/abs/1709.06670)
- [V] The dataset labels were generated from "a stochastic model of wrench resistance for the gravity wrench that is sampled by perturbing the gripper pose according to a Gaussian distribution". — [Dex-Net 3.0](https://arxiv.org/abs/1709.06670)
- [V] The paper notes that "robust grasps are often above the object center-of-mass". — [Dex-Net 3.0](https://arxiv.org/abs/1709.06670)
- [NS] The mass value and how the CoM is computed are not in the main text.

**Dex-Net 4.0** (Mahler et al., *Science Robotics* 4(26), 2019, "Learning ambidextrous robot grasping policies"; not on arXiv).
- [V] Each object state includes "geometry Mi, pose To,i, friction coefficient gi, and **center of mass zi**". — [Dex-Net 4.0 PDF](https://goldberg.berkeley.edu/pubs/Ambidextrous-Grasping-Science-Robotics-Jan-2019.pdf)
- [V] Reward = 1 if the grasp resists "wt = wg + ew … with more than 50% probability". Here wg is the fixed gravity wrench and ew is a zero-mean Gaussian random wrench. Quasi-static point-contact model. — [Dex-Net 4.0 PDF](https://goldberg.berkeley.edu/pubs/Ambidextrous-Grasping-Science-Robotics-Jan-2019.pdf)
- [V] The state distributions listed in the main text are only: object count (Poisson), object heap/pose (uniform, pybullet drop), camera (uniform) and Coulomb friction (truncated Gaussian on [0, 1]). Parameter values are deferred to the Supplementary Materials. The **CoM distribution is not stated in the main text**. — [Dex-Net 4.0 PDF](https://goldberg.berkeley.edu/pubs/Ambidextrous-Grasping-Science-Robotics-Jan-2019.pdf)
- [V] Physical test objects had "masses up to 500 g (the payload of the ABB YuMi)". — [Dex-Net 4.0 PDF](https://goldberg.berkeley.edu/pubs/Ambidextrous-Grasping-Science-Robotics-Jan-2019.pdf)

**GraspNet-1Billion** (Fang, Wang, Gou, Lu, CVPR 2020). Code: [graspnet-baseline](https://github.com/graspnet/graspnet-baseline), [graspnetAPI](https://github.com/graspnet/graspnetAPI).
- [V] Labels are analytic. The force-closure metric checks "whether the grasp is antipodal under that coefficient" µ. µ is decreased from 1.0 to 0.1 in steps of 0.1 until the grasp stops being antipodal, and the score is s = 1.1 − µ (10 levels). The same AP_µ force-closure check is used for evaluation. — [GraspNet-1B](https://openaccess.thecvf.com/content_CVPR_2020/papers/Fang_GraspNet-1Billion_A_Large-Scale_Benchmark_for_General_Object_Grasping_CVPR_2020_paper.pdf)
- [NS] The paper never mentions mass, density, gravity or centre of mass (zero grep hits). Force closure as used here is gravity- and mass-independent.
- [V] The network predicts approach vector, in-plane rotation, approach distance, **gripper width** and confidence. There is no force output. — [GraspNet-1B](https://openaccess.thecvf.com/content_CVPR_2020/papers/Fang_GraspNet-1Billion_A_Large-Scale_Benchmark_for_General_Object_Grasping_CVPR_2020_paper.pdf)
- [V] Its "grasp affinity fields" predict tolerance to geometric **pose** perturbation. They do not model physical loads. — [GraspNet-1B](https://openaccess.thecvf.com/content_CVPR_2020/papers/Fang_GraspNet-1Billion_A_Large-Scale_Benchmark_for_General_Object_Grasping_CVPR_2020_paper.pdf)
- [V] The object set is 88 objects: 32 from YCB, 13 Dex-Net 2.0 adversarial objects and 43 of the authors' own. — [GraspNet-1B](https://openaccess.thecvf.com/content_CVPR_2020/papers/Fang_GraspNet-1Billion_A_Large-Scale_Benchmark_for_General_Object_Grasping_CVPR_2020_paper.pdf)
- [V] **Banana is in GraspNet-1B.** In the paper's real-robot label validation (Table 2; Flexiv Rizon, 100 grasps per setting, 10 objects), banana grasps scored s = 1 / 0.5 / 0.1 succeeded **98% / 67% / 21%**. The average for high-score grasps was about 0.96. These numbers validate the labels; they are not a detector's score. — [GraspNet-1B](https://openaccess.thecvf.com/content_CVPR_2020/papers/Fang_GraspNet-1Billion_A_Large-Scale_Benchmark_for_General_Object_Grasping_CVPR_2020_paper.pdf)
- [V] Motion planning and collisions with the real arm are deliberately left out of the labels. — [GraspNet-1B](https://openaccess.thecvf.com/content_CVPR_2020/papers/Fang_GraspNet-1Billion_A_Large-Scale_Benchmark_for_General_Object_Grasping_CVPR_2020_paper.pdf)

**AnyGrasp** (Fang et al., IEEE T-RO 2023, arXiv 2212.08333). Code: [anygrasp_sdk](https://github.com/graspnet/anygrasp_sdk), which needs a license.
- [V] It adds a **"stable score"**: the normalized perpendicular distance between the gripper plane and the object's centre of gravity (COG). It assumes the gripper will be vertical, parallel to gravity, during transport. — [AnyGrasp](https://arxiv.org/abs/2212.08333)
  - The COG is computed assuming the object "is a solid rigid body with **uniform density**, which is similar to human intuition."
- [V] An ablation used one "long, heavy object", 25 attempts per condition. — [AnyGrasp](https://arxiv.org/abs/2212.08333)

  | Condition | In-hand slippages | Of which failed grasps |
  |---|---|---|
  | Without stable score | 16 | 3 |
  | With stable score | 11 | 2 |

- [NS] Banana results are not reported (zero grep hits for "banana"). Grip force is not output.
- [V] The SDK README (2026) says a license must be requested via a license-registration tool. Applications with old feature IDs were accepted until 4 July 2026. — [anygrasp_sdk README](https://github.com/graspnet/anygrasp_sdk)

**ACRONYM** (Eppner, Mousavian, Fox, ICRA 2021, arXiv 2011.09584). Code/data: [NVlabs/acronym](https://github.com/NVlabs/acronym).
- [V] Explicit physics assumptions — [ACRONYM](https://arxiv.org/abs/2011.09584):
  - "We assume **uniform density**, i.e., center of mass and geometric center of the objects coincide."
  - "All objects exhibit the same friction (1.0) and density (150 kg/m3)."
  - Object scale is sampled so that the longest bounding-box side is 6–35 cm.
  - 8,872 ShapeNetSem objects; 17.744 M grasps, 59.21% successful.
- [V] Simulation details — [ACRONYM](https://arxiv.org/abs/2011.09584):
  - Labels come from the FleX simulator with "gravity is not present".
  - The fingers close until a **force threshold** is reached. This is a fixed simulator setting, not an output.
  - Then a shaking motion runs. Success means the object is still in contact with both fingers.
  - Compared with labels simulated under gravity, shaking had 91% precision and 93% recall.

**Contact-GraspNet** (Sundermeyer, Mousavian, Triebel, Fox, ICRA 2021, arXiv 2103.14127). Code: [NVlabs/contact_graspnet](https://github.com/NVlabs/contact_graspnet).
- [V] Trained on ACRONYM, which it describes as "8872 meshes … and 17.7 million simulated grasps **under varying friction**". **This conflicts with ACRONYM's own text**, which states a single friction value of 1.0 for all objects. — [Contact-GraspNet](https://arxiv.org/abs/2103.14127) vs [ACRONYM](https://arxiv.org/abs/2011.09584)
- [V] The introduction acknowledges that grasping "involves reasoning about … physics properties … such as mass and friction". The network itself predicts contact-based 6-DoF pose and width only. — [Contact-GraspNet](https://arxiv.org/abs/2103.14127)
- [V] Real-robot evaluation: Franka Panda, 9 cluttered scenes with 51 unseen objects, replicated from prior work. — [Contact-GraspNet](https://arxiv.org/abs/2103.14127)
- [NS] Whether a banana is among those 51 objects is not stated.

**6-DOF GraspNet** (Mousavian, Eppner, Fox, ICCV 2019, arXiv 1905.10520). Code: [NVlabs/6dof-graspnet](https://github.com/NVlabs/6dof-graspnet).
- [V] The introduction says stability "depends on … object **mass distribution**". Yet labels come from FleX with a free-floating gripper and object "**without gravity**", and "surface friction and object density are kept constant". — [6-DOF GraspNet](https://arxiv.org/abs/1905.10520)
- [V] Training objects: 206 objects from 6 categories (boxes, cylinders, bowls, bottles, mugs). There is no banana. — [6-DOF GraspNet](https://arxiv.org/abs/1905.10520)

**"A Billion Ways to Grasp"** (Eppner, Mousavian, Fox, ISRR 2019, arXiv 1912.05604). This is the precursor of ACRONYM's pipeline.
- [V] Constant friction 1.0, "all objects are assumed to have a constant density", and grasps simulated "without any gravity applied". — [Billion Ways](https://arxiv.org/abs/1912.05604)
- [V] Its stated limitations: objects in the simulator have uniform density, and "we do not simulate gravity". — [Billion Ways](https://arxiv.org/abs/1912.05604)

**GraspGen** (Murali, Carlson, Sundaralingam, Ramos et al., NVIDIA, arXiv 2507.13097, July 2025). Code: [NVlabs/GraspGen](https://github.com/NVlabs/GraspGen); models and data on Hugging Face (dataset CC-BY-4.0).
- [V] Architecture and data — [GraspGen](https://arxiv.org/abs/2507.13097):
  - Diffusion generator plus a discriminator trained on an "On-Generator" dataset.
  - 53 M grasps on Objaverse meshes, matched in size to ACRONYM (8,515 objects × 2 K grasps).
  - "The label generation process follows the pipeline used in ACRONYM": shaking in the Isaac simulator, success if a stable contact remains.
  - The suction labels use the analytic Dex-Net 3.0 model.
- [NS] The paper never mentions mass, density, gravity or friction values.
- [V] NVIDIA's later-released Isaac-Lab generator **GraspDataGen** (released 30 Sep 2025, per the GraspGen README) — [GraspDataGen grasp_sim.py](https://github.com/NVlabs/GraspDataGen/blob/main/scripts/graspgen/grasp_sim.py), [object.py](https://github.com/NVlabs/GraspDataGen/blob/main/scripts/graspgen/object.py), [GraspGen README](https://github.com/NVlabs/GraspGen):
  - Converts every mesh with `mass=1.0` and default friction `obj2usd_friction = 1.0`.
  - Sets `disable_gravity=True` / `gravity_enabled=False`.
  - Applies "tug" forces of `force_magnitude (1.0) × g × mass` in 5 default directions (+z and four tilted directions).
- [V] FetchBench evaluation is where GraspGen reports SOTA. — [GraspGen](https://arxiv.org/abs/2507.13097)

**Other generators, 2022–2025** (all inherit gravity-free or uniform-density labels):
- [V] **SE(3)-DiffusionFields** (Urain et al., ICRA 2023, arXiv 2209.03855) trains on ACRONYM and evaluates in Isaac Gym. — [SE(3)-DiF](https://arxiv.org/abs/2209.03855)
- [V] **M2T2** (Yuan et al., CoRL 2023, arXiv 2311.00926) samples ACRONYM objects and evaluates in Isaac Gym, "identical to the evaluation in ACRONYM". — [M2T2](https://arxiv.org/abs/2311.00926)
- [V] **GraspLDM** (Barad et al., IEEE Access 2024, arXiv 2312.11243) evaluates in simulation with a free Franka hand and "ignore[s] gravity". — [GraspLDM](https://arxiv.org/abs/2312.11243)
  - Yet it reports that a major portion of failures are "large objects whose graspable regions are far from the center of mass … the reaction torque snaps the object out of the gripper fingers".
  - The text does not reconcile this with "ignore gravity"; it is unclear whether these failures are sim or real.
- [V] **DexGraspNet** (Wang et al., ICRA 2023; dexterous hand) labels a grasp successful only if the object stays in hand for 100 steps under **all 6 axis-aligned gravity directions** (9.8 m/s²). [NS] Its mass and density are not stated. — [DexGraspNet](https://arxiv.org/abs/2210.02697)
- [V] **Jacquard** (Depierre et al., IROS 2018; planar) gives each ShapeNet object "a mass depending on its size (80 g for a 8 cm object and 900 g for a 90 cm one)", so mass follows size. — [Jacquard](https://arxiv.org/abs/1803.11469)

**The physics-aware exception: PhyGrasp** (Guo, Xiang, Zhao, Zhu, Tomizuka, Ding, Zhan; UC Berkeley; arXiv 2402.16836, 2024).
- [V] PhyPartNet dataset — [PhyGrasp](https://arxiv.org/abs/2402.16836):
  - Built from PartNet: 193,856 instances. Each object gets per-part materials from 16 materials with density, friction and fragility.
  - These "enable us to compute the mass, **center of mass**, and maximum normal force applicable to each surface".
- [V] The analytic label is force closure with three extra constraints — [PhyGrasp](https://arxiv.org/abs/2402.16836):
  - a maximum contact force |fc| ≤ ε (fragility);
  - per-part friction (Kg ∝ µ);
  - "adjustments to the object's center of mass (G ∝ CoM)".
- [V] Real-world top-5 success (Table IV) — [PhyGrasp](https://arxiv.org/abs/2402.16836):

  | Method | Scenario | Banana | Hammer | Bottle | Overall |
  |---|---|---|---|---|---|
  | GraspNet | normal | 0.2 | 0.2 | 1.0 | 0.5 |
  | GraspNet | challenging | 0.0 | 0.2 | 0.0 | 0.2 |
  | PhyGrasp | normal | 0.4 | 0.6 | 1.0 | 0.7 |
  | PhyGrasp | challenging | 0.6 | 0.6 | 1.0 | 0.7 |

  - The banana challenge is "to grasp the stem of an overripe banana without damage".
  - The hammers "present varying CoM challenges": a uniformly distributed hammer versus a steel-head hammer.

### Inferences
- **Two physics regimes dominate the labels.**
  - (a) *Gravity-free shaking or tugging* (ACRONYM → Contact-GraspNet, SE(3)-DiF, M2T2, GraspGen). Here the disturbance is applied isotropically, at the simulator's CoM (uniform density), and scaled to a fixed or density-derived mass. A grasp far from the CoM is penalized only to the extent that shaking produces torque about the uniform-density CoM.
  - (b) *Pure force closure* (GraspNet-1B → GSNet/graspness and the AnyGrasp backbone). This is blind to mass and gravity: a force-closure grasp at a banana tip scores as high as one at the middle.
- **Dex-Net 2.0's CoM is an artifact.** It sits at the mesh bounding-box center. For a curved banana that point lies on the concave side, near or outside the peel, not at the mass centroid. The robust epsilon metric uses the CoM as its torque reference, so its ranking is computed about a fictitious point.
  - This is reasoning from the quoted assumption plus the standard Ferrari–Canny definition. I did not re-verify that definition this session.
- **ACRONYM's density is unusually low.** 150 kg/m³ is roughly 1/6–1/7 of water; a fresh fruit is near water density (my estimate, unsourced). So ACRONYM-style labels under-weight fruit-sized objects by a large factor.
  - GraspDataGen instead fixes mass at 1 kg regardless of size. That overstates the load for a ~100–200 g banana. Real banana mass is not sourced here; the YCB plastic banana is 66 g (Q3).
  - In both cases the label-time load has no relation to the real object's weight.
- **No detector outputs grip force.** Width is the only actuation-related output. Grip force is set by the gripper controller or a fixed simulator threshold (ACRONYM's "force threshold"). A fragile, heavy-at-one-end banana therefore depends entirely on downstream force control. That is consistent with the user's observation.
- **AnyGrasp is the only mainstream detector that ranks grasps by distance to CoM,** and it uses uniform density. For a banana this is close to the geometric centroid, which is arguably adequate unless the fruit is unevenly ripe or bruised, or the stem side is heavier.
  - The bigger risk is curvature: the uniform-density CoG of a curved banana may not lie on the material. The perpendicular-distance score is still defined in that case, though.
- **The user's failure is plausibly not perception alone.** The labels these detectors learned from encode neither the true mass distribution nor force limits. A benchmark that varies CoM while keeping geometry fixed (Q3/Q4) is the cleanest way to separate "physics missing" from "perception error".

### Gaps
- **Dex-Net 2.0 / 4.0 supplementary parameters** were not read: σ values, the EQ threshold δ, whether 4.0 samples the CoM and with what σ. The 4.0 main text includes CoM zi in the state but does not give its distribution.
- **GraspGen dataset physics:** the paper does not state its exact parameters. GraspDataGen was released after the paper, so it may not be byte-identical to the pipeline that produced the published 53 M-grasp dataset.
- **Banana coverage:** I did not verify which GraspNet-1B split (train / seen / similar / novel) contains the banana. AnyGrasp, Contact-GraspNet and GraspGen report no banana-specific results.
- **Contact-GraspNet vs ACRONYM friction:** they conflict ("varying friction" vs a constant 1.0). I did not resolve it from the code.
- **Graspness / GSNet** (Wang et al., ICCV 2021) was not opened. It is trained on GraspNet-1B labels, so I infer the same force-closure-only physics. Community code: [rhett-chen/graspness_implementation](https://github.com/rhett-chen/graspness_implementation).
- **2025–2026 "foundation" grasp models** were not checked individually (e.g. VLM-driven grasp selectors on top of GraspNet or AnyGrasp). Those I saw reuse GraspNet poses (e.g. Xiangli et al. 2025, Q4).

---

## Q2. Which grasp-quality metrics include gravity or CoM uncertainty, and which would penalize off-CoM grasps?

### Takeaway
Of the metrics used to train mainstream detectors, only Dex-Net 3.0/4.0's (robust) wrench resistance against a gravity wrench explicitly involves weight. Only Dex-Net 4.0 lists CoM as a state variable. The Dex-Net code supports CoM perturbation (`sigma_obj_com`), but it is off by default.

Force closure (GraspNet-1B) and the epsilon quality (Dex-Net 2.0) are independent of the gravity load. Gravity-free shake tests (ACRONYM, GraspGen) penalize off-CoM grasps only weakly and isotropically.

### Cited Findings
- [V] **Robust wrench resistance (Dex-Net 3.0):** P(resist the gravity wrench | perturbations in object pose, gripper pose, friction, disturbing wrenches), estimated as a sample mean over J samples. — [Dex-Net 3.0](https://arxiv.org/abs/1709.06670)
  - Real-world comparison: the robust-wrench-resistance ranking reached about 100% success on a large fraction of cases.
  - "A heuristic based on planarity and the distance to the object center of mass had success rates as low as 67%, indicating that the real-valued distance to the center of mass is not well correlated with grasp success". That is for suction on the Adversarial set.
- [V] **Dex-Net 4.0 wrench resistance:** resist wg + ew with > 50% probability, using a quasi-static point-contact wrench space with contact-force limits F(u) "based on the capabilities of the gripper". The CoM is in the object state. — [Dex-Net 4.0](https://goldberg.berkeley.edu/pubs/Ambidextrous-Grasping-Science-Robotics-Jan-2019.pdf)
- [V] **Robust epsilon quality (Dex-Net 2.0):** expected epsilon quality under object pose, gripper pose and friction uncertainty. Gravity and CoM uncertainty are not included. — [Dex-Net 2.0](https://arxiv.org/abs/1703.09312)
- [V] **Force closure with friction sweep (GraspNet-1B):** a binary antipodal check per µ, with score 1.1 − µ. It has no mass, CoM or gravity term. — [GraspNet-1B](https://openaccess.thecvf.com/content_CVPR_2020/papers/Fang_GraspNet-1Billion_A_Large-Scale_Benchmark_for_General_Object_Grasping_CVPR_2020_paper.pdf)
- [V] **AnyGrasp stable score:** the perpendicular distance from the uniform-density COG to the gripper plane. It penalizes off-COG grasps directly, without simulating physics. — [AnyGrasp](https://arxiv.org/abs/2212.08333)
- [V] **PhyGrasp's constrained force closure:** contact-force bound ε, per-part µ and true CoM from part densities. This metric does penalize off-CoM and over-force grasps. — [PhyGrasp](https://arxiv.org/abs/2402.16836)
- [V] **Gravity-rejection score** (Ko, Ikeda, Stewart, Lee, Nishiwaki, arXiv 2312.11804 v3, 2024). In a gravity-free simulation, an increasing external force is applied **at the object's CoM** until the object leaves the hand, and that force is the label. — [Ko et al.](https://arxiv.org/abs/2312.11804)
  - The authors say this "encourage[s] the network to prioritize grasping near the center of mass".
  - They note prior work used "a score based on the distance from the object's center of mass".
- [V] **Physics metric vs epsilon** (Kappler, Bohg, Schaal, ICRA 2015) — [MPI page](https://is.mpg.de/publications/2015_icra_kbs):
  - A physics-simulation metric was "a more consistent predictor for grasp success than the ε-metric", and gave less noisy labels.
  - Database: >700 objects, >80 categories, ~500 k grasps.
- [V] **6-DoF gravity-direction test (DexGraspNet):** a grasp must hold under all 6 axis-aligned gravity directions. — [DexGraspNet](https://arxiv.org/abs/2210.02697)
- [V] **ACRONYM's gravity-free shaking vs gravity:** 91% precision and 93% recall. In other words, roughly 7–9% of labels flip when gravity is turned on. — [ACRONYM](https://arxiv.org/abs/2011.09584)

### Inferences
- **Metrics that would penalize off-CoM banana grasps,** in decreasing directness:
  1. PhyGrasp-style constrained force closure, if given the true CoM and a force bound;
  2. Dex-Net-style wrench resistance against gravity, with the true CoM and realistic contact-force limits (`sigma_obj_com` > 0 for robustness);
  3. Ko et al.'s gravity-rejection force applied at the CoM;
  4. the AnyGrasp stable score (geometric proxy);
  5. multi-direction gravity hold tests (DexGraspNet).
- **Metrics that do not penalize off-CoM grasps:** force closure / antipodality (GraspNet-1B AP_µ), and Ferrari–Canny epsilon without a load term. ε is computed about a reference point but has no gravity term (background knowledge, not re-verified this session).
- **For benchmarking, use an evaluation metric that uses the measured CoM and mass,** for example wrench resistance against m·g with a gripper-force cap. Its disagreement with each detector's own score is a direct measure of "missing physics".
- **Dex-Net 3.0's result cuts the other way.** For suction, distance-to-CoM alone was a poor predictor (as low as 67%). Off-CoM penalties should be physics-based (torque vs friction/force limits), not a raw distance heuristic.

### Gaps
- I did not retrieve Rubert et al. (IROS 2017, "On the relevance of grasp metrics for predicting grasp success"), so its numbers are not cited.
- I did not re-read the original Ferrari & Canny (1992) paper or the Dex-Net 1.0 metric definitions.
- I found no metric paper that perturbs the CoM *and* reports how rankings change for elongated or curved objects.

---

## Q3. Benchmarks and datasets with ground-truth mass, CoM or non-uniform mass distribution

### Takeaway
Ground-truth mass is common (YCB, ABO). Ground-truth CoM for real objects is rare. Non-uniform mass appears only in:
- PhyPartNet (simulated, per-part densities);
- Xiangli et al.'s 790-image CoG set (real objects, suspension-measured CoG);
- Veres et al.'s constrained RA-L setup (weight configurations);
- tactile and regrasp studies that bolt weights onto objects (Q4);
- RoboTwin-Phys (Sept 2026), which varies mass and other physical attributes for policy, not grasp-detector, evaluation.

I found **no standard 6-DoF grasp-detector benchmark with weighted or CoM-shifted objects**.

### Cited Findings
- [V] **YCB** (Calli et al., arXiv 1502.03143) — [YCB](https://arxiv.org/abs/1502.03143):
  - Table II lists mass and dimensions per object. Item 12, **Banana: 66 g, 36 × 190 mm**.
  - The YCB fruit, banana included, are **plastic fruit**.
  - The authors provide URDF/KinBody files to specify mass properties.
  - [NS] There is no per-object CoM or inertia column (grep of the paper).
- [V] **PhyPartNet / PhyGrasp:** 193,856 simulated instances with per-part density, friction and fragility, from which mass and CoM are computed. 173,856 train / 10,000 val / 10,000 test, plus a 370-instance "hard set" of counter-intuitive cases. Project page: https://sites.google.com/view/phygrasp — [PhyGrasp](https://arxiv.org/abs/2402.16836)
- [V] **Xiangli et al. 2025** ("Foundation Model-Driven Grasping of Unknown Objects via Center of Gravity Estimation", arXiv 2507.19242) — [Xiangli et al.](https://arxiv.org/abs/2507.19242):
  - 790 images of "unevenly distributed objects" with keypoint annotations of the CoG, "determined by suspending them with a string".
  - Grasp poses come from GraspNet and are then filtered by distance to the predicted CoG.
  - Reports +49% success vs keypoint-based and +11% vs affordance-driven methods, and 76% CoG localization accuracy on unseen objects.
- [V] **Veres, Cabral, Moussa** ("Incorporating Object Intrinsic Features Within Deep Grasp Affordance Prediction", IEEE RA-L, Oct 2020) — [Semantic Scholar record](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/LRA.2020.3010444), [DOI](https://doi.org/10.1109/LRA.2020.3010444):
  - The abstract says that without CoM context a robot "may make assumptions such as uniform density that do not hold".
  - It studies dense grasp affordance prediction when intrinsic properties are known, generalizing "across unseen weight configurations and unseen object shapes".
- [V] **ABO** (Collins et al., CVPR 2022, arXiv 2110.06199) — [ABO](https://arxiv.org/abs/2110.06199):
  - 147,702 Amazon listings with metadata including **weight** and dimensions.
  - 7,953 products with artist-made 3D meshes.
  - The authors note weight "can benefit robotics research and support simulations of manipulation".
  - [NS] No CoM.
- [V] **PhysObjects** (Gao et al., ICRA 2024, arXiv 2309.02561) — [PhysObjects](https://arxiv.org/abs/2309.02561):
  - 39.6 K crowdsourced and 417 K automated annotations on EgoObjects images.
  - Mass, fragility and deformability are continuous concepts, but they are annotated as **preference pairs (relative)**, not absolute grams. Density is held out (test only).
  - No CoM.
- [V] **RoboTwin-Phys** (Zhang, Ye, Yang, Chen, Xiang, Yao et al., arXiv 2609.26292, 22 Sept 2026) — [RoboTwin-Phys](https://arxiv.org/abs/2609.26292):
  - "Continuously varies 13 physical attributes", the abstract naming "mass, friction, and joint dynamics".
  - Releases more than 5,000 demonstrations with ground-truth physical parameters.
  - Reports that WAMs and VLAs "degrade markedly under changes in physical conditions".
  - The search summary says the 13 attributes include centre of mass. I did **not** see CoM named in the abstract itself.
- [V] **FetchBench** (Han et al., CoRL 2024, arXiv 2406.11793) — [FetchBench](https://arxiv.org/abs/2406.11793), [code](https://github.com/princeton-vl/FetchBench-CORL2024):
  - A simulated fetching benchmark, used by GraspGen.
  - Randomizes "friction, coefficient of restitution, and object densities".
  - 5,544 objects, mostly from ACRONYM. Its object lists include banana.
- [V] **PhysGym** (NeurIPS 2025 Datasets & Benchmarks) is about LLMs doing interactive physics discovery. It is not a grasping or mass benchmark. — [PhysGym](https://proceedings.nips.cc/paper_files/paper/2025/hash/42abcf9dffa48ca44fea1c497539a914-Abstract-Datasets_and_Benchmarks_Track.html)
- [V] **ObjectFolder Real** (CVPR 2023, arXiv 2306.00956) gives meshes, videos, impact sounds and tactile readings for 100 real objects. I found no statement that mass or CoM were measured. — [ObjectFolder Benchmark](https://arxiv.org/abs/2306.00956)
- [V] **Feng et al.'s weighted object set:** 13 real objects (hammers, axes, a LEGO model, etc.) with extra weights giving CoM configurations (0,0), (120,0), (120,120), (240,0), (240,120) g for training and (60,300) g for testing. In total 19 object configurations, 14 train / 5 test. — [Feng et al.](https://arxiv.org/abs/2006.00906)
- [V] **Ko et al. 2024** evaluate grasp detectors in simulation against object weight swept **0.1–1.5 kg**. Their rationale: the light regime tests positional accuracy, the heavy regime tests force robustness. — [Ko et al.](https://arxiv.org/abs/2312.11804)

### Inferences
- **For bananas, use YCB 011_banana only as a geometry and perception control.** It is plastic (66 g, presumably roughly uniform) and does not represent a real banana's mass, softness or fragility.
- **A minimal "exposing" benchmark for this problem:**
  - Pair real bananas with 3D-printed or YCB banana replicas that carry an embedded or attached mass at one end.
  - Measure the CoM by suspension (Xiangli et al.'s protocol) and the mass by scale.
  - Sweep weight in the style of Ko et al. (0.1–1.5 kg) and the CoM offset in the style of Feng et al.
  - Geometry stays constant, so any change in a detector's success is attributable to physics, not perception.
- **Datasets to re-label:** ABO's weights could be combined with ACRONYM/Objaverse meshes to re-label grasps with realistic mass. PhyPartNet gives non-uniform CoM. Neither covers bananas specifically; I saw no evidence of fruit in PartNet categories.

### Gaps
- **No established real-world grasp benchmark with ground-truth CoM** for many objects was found, beyond Xiangli et al.'s 790-image set and per-paper weighted objects. I did not check whether that dataset is released.
- I did not verify YCB's online URDF mass and inertia values (the website, as opposed to the paper).
- I did not verify RoboTwin-Phys's exact 13-attribute list, including CoM, beyond the abstract.
- "PhysGym" and "RoboTwin-Phys" were named in the brief. Only RoboTwin-Phys is manipulation-relevant.

---

## Q4. Published evidence that grasp methods fail when the CoM is off the centroid, or when weight or grip force matters; reproducibility

### Takeaway
There is direct, quantitative evidence:
- Dex-Net 4.0 scored **0/20 on a weighted hammer** and was no better than random (49% vs 48%) on uneven-mass objects (Feng et al.).
- GraspNet scored 0.2 on normal banana grasps and 0.0 on the fragile-banana challenge (PhyGrasp's real-robot test).
- VGN degrades with object weight above about 1 kg (Ko et al.).
- Without a CoG-aware score, AnyGrasp slips more often on a long, heavy object.

The authors attribute these failures to uniform-density / no-gravity training labels, not to perception.

### Cited Findings
- [V] **Feng, Chen, Deng, Gao, Zhang, Knoll** (arXiv 2006.00906, 2020; "Center-of-Mass-based Robust Grasp Planning for Unknown Objects Using Tactile-Visual Sensors") — [Feng et al.](https://arxiv.org/abs/2006.00906):
  - Setup: open-loop Dex-Net 4.0 on 5 weighted test objects, 20 grasps each.

    | Object | Dex-Net 4.0 | Random planner |
    |---|---|---|
    | Hammer | 0% | 10% |
    | Wooden hammer | 85% | 80% |
    | iPhone box | 30% | 25% |
    | LEGO model | 60% | 55% |
    | Screwdriver | 70% | 70% |
    | **Mean** | **49%** | **48%** |

  - The authors' explanation: "Dex-Net is trained on a dataset where all objects are assumed with even mass distribution". Also, "all experimental objects are relative heavier", and "Dex-Net 4.0 predicts most of the poses close to the pixelwise center in the depth image instead" of near the CoM.
  - Their slip-detection + regrasp planner reached 80% (+31 points).
  - Venue: the search result lists it as ICRA 2020. I did not verify that.
- [V] **PhyGrasp real robot:** GraspNet got 0.2 on normal banana grasps and 0.0 on the "overripe banana, grasp the stem without damage" challenge. On hammers with "varying CoM", GraspNet got 0.2 / 0.2 vs PhyGrasp 0.6 / 0.6 (top-5 success). — [PhyGrasp](https://arxiv.org/abs/2402.16836)
- [V] **AnyGrasp ablation:** on a long, heavy object, 16/25 in-hand slippages without the COG-aware stable score vs 11/25 with it. — [AnyGrasp](https://arxiv.org/abs/2212.08333)
- [V] **Ko et al. 2024** (sim, weight 0.1–1.5 kg) — [Ko et al.](https://arxiv.org/abs/2312.11804):
  - Below 0.5 kg, VN-EdgeGraspNet beat VGN and their precision-only variant.
  - Above 1 kg, their gravity-rejection-trained variant "outperformed VGN and performed on par with VN-EdgeGraspNet".
  - The full method with power grasps "significantly outperformed" both. They frame the heavy regime as exposing force robustness.
- [V] **GraspLDM** attributes a major share of failures to large objects whose graspable regions are far from the CoM, where "the reaction torque snaps the object out of the gripper fingers". — [GraspLDM](https://arxiv.org/abs/2312.11243)
- [V] **Xiangli et al. 2025** state that "CoG deviation often leads to postural instability" for keypoint- and affordance-based methods. Their CoG-filtered GraspNet poses gave +49% / +11% success. — [Xiangli et al.](https://arxiv.org/abs/2507.19242)
- [V] **Dex-Net 3.0 counter-evidence:** a distance-to-CoM heuristic alone could be as low as 67% success for suction. Proximity to the CoM is not sufficient by itself. — [Dex-Net 3.0](https://arxiv.org/abs/1709.06670)
- [V] **RoboTwin-Phys:** policies robust to visual and layout randomization "degrade markedly" under physical-parameter changes, including mass. This concerns policies, not grasp detectors. — [RoboTwin-Phys](https://arxiv.org/abs/2609.26292)
- [V] **Reproducibility of labels:**
  - GraspNet-1B validated its analytic labels on a real robot: about 0.96 success at s = 1, falling to 5–23% at s = 0.1 for the 7 table rows I could extract cleanly (banana 21%, camel 23%, apple 16%, mug 12%, peeler 9%, dragon 9%, scissors 5%). — [GraspNet-1B](https://openaccess.thecvf.com/content_CVPR_2020/papers/Fang_GraspNet-1Billion_A_Large-Scale_Benchmark_for_General_Object_Grasping_CVPR_2020_paper.pdf)
  - ACRONYM reported 91% / 93% agreement between gravity-free and gravity simulations. — [ACRONYM](https://arxiv.org/abs/2011.09584)
  - Neither test varies mass or CoM.

### Inferences
- **Feng et al. are the closest analogue to the user's banana problem** and show the exact failure signature: the grasp sits near the visual or pixel center, not the CoM, and fails or rotates with heavy, uneven objects. A banana with a heavier stem end, or bunches, should reproduce this.
- **The GraspNet banana numbers in PhyGrasp are tiny** (top-5, probably 5 trials; the 0.2 granularity suggests n = 5). Treat them as anecdotal, not a benchmark score.
- **Telling "missing physics" from "perception" in the user's study:**
  1. Run the detector on identical geometry with different CoM. If the predictions do not change while success does, the detector is physics-blind.
  2. Give the detector ground-truth geometry (mesh / perfect point cloud) and check whether failures persist.
  3. Re-rank its candidates with a CoM- and force-aware metric (Q2) and measure the gain.

  The Feng et al. and Xiangli et al. results suggest step 3 alone recovers much of the gap.

### Gaps
- I found **no independent multi-detector reproducibility study** (e.g. Contact-GraspNet vs AnyGrasp vs GraspGen on the same real robot) that varies mass or CoM.
- I did not retrieve Kolamuri et al. (IROS 2021, rotation measurement with tactile sensing), which likely documents rotational slip from off-CoM grasps. It is also tactile, so in another researcher's scope.
- No banana-specific results were found for Contact-GraspNet, AnyGrasp or GraspGen.

---

## Q5. Code and model availability for benchmarking

### Takeaway
All major detectors have public code. AnyGrasp needs a license and ships as an SDK. GraspGen (2025) is the most actively maintained, with code, checkpoints, a dataset and an Isaac-Lab label generator, which makes it the easiest to re-label with realistic mass and CoM.

### Cited Findings
The table below was taken from the GitHub API on 2026-11-18. **[V]** for all rows.

| Method | Repo | Notes |
|---|---|---|
| Dex-Net 2.0–4.0 / GQ-CNN | https://github.com/BerkeleyAutomation/gqcnn ; https://github.com/BerkeleyAutomation/dex-net | gqcnn last pushed 2024-04; dex-net 2022-11; custom license |
| GraspNet-1B baseline / API | https://github.com/graspnet/graspnet-baseline ; https://github.com/graspnet/graspnetAPI (MIT) | API pushed 2026-06 |
| Graspness (GSNet), community implementation | https://github.com/rhett-chen/graspness_implementation | |
| AnyGrasp | https://github.com/graspnet/anygrasp_sdk | License registration required; README notes Python ≤ 3.14 and CUDA 13 support (2026) |
| Contact-GraspNet | https://github.com/NVlabs/contact_graspnet | |
| ACRONYM | https://github.com/NVlabs/acronym (MIT) | |
| 6-DOF GraspNet | https://github.com/NVlabs/6dof-graspnet (MIT) | |
| GraspGen | https://github.com/NVlabs/GraspGen | Pushed 2026-07; checkpoints at https://huggingface.co/adithyamurali/GraspGenModels ; dataset at https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GraspGen (CC-BY-4.0) |
| GraspDataGen (Isaac Lab labels for GraspGen) | https://github.com/NVlabs/GraspDataGen | |
| M2T2 | https://github.com/NVlabs/M2T2 | |
| GraspLDM | https://github.com/kuldeepbrd1/graspLDM | Pushed 2026-04 |
| DexGraspNet | https://github.com/PKU-EPIC/DexGraspNet | |
| FetchBench | https://github.com/princeton-vl/FetchBench-CORL2024 (BSD-3) | |
| EGAD | https://github.com/dougsm/egad | |
| PhyGrasp | project page https://sites.google.com/view/phygrasp | Code repo not verified |

### Inferences
- **The cheapest "physics ablation"** is to re-run GraspDataGen with a realistic per-object `mass`, gravity enabled and a non-centroidal CoM. In Isaac Lab the CoM can be set via mass properties. That gives GraspGen labels that differ only in physics, and the discriminator can then be re-trained or used as-is to test sensitivity.
- **Dex-Net's `sigma_obj_com` and `use_uniform_com` switches** allow the same ablation on the analytic side.

### Gaps
- I did not verify a PhyGrasp code release, a Graspness official repo, or the SE(3)-DiffusionFields repo; the latter's GitHub path returned "Moved Permanently".
- I did not check license terms for commercial or academic benchmarking beyond the SPDX field.
