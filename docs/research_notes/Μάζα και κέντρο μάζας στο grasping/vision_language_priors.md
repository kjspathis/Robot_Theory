# Vision and language priors for mass, centre of mass, friction and stiffness in robotic grasping (2017 classics, then 2023 to Nov 2026)

Verification legend used throughout:
- **[V]**: I read it in the primary source (arXiv abstract/HTML full text, PMLR PDF, CVF page).
- **[S]**: it comes only from a search-engine result summary or snippet. I did not open the page, so check it before quoting.
- Everything under "Inferences" is my own reasoning, not a claim made by any paper.

Researched 2026-11-18. The motivating case is a banana grasp that failed because the mass and CoM estimates were poor: the banana is elongated, curved and fragile, and its mass is not uniform.

---

## 1. Classics: image2mass and later mass-from-image work (what they predict, what they assume)

### Takeaway
image2mass was published at **CoRL 2017, not ICCV 2017**. It predicts a single scalar **mass** from one RGB image plus the object's bounding-box dimensions. It does this by multiplying a learned volume by a learned density. It has no notion of centre of mass and gives no mass distribution. On household objects it roughly matches individual humans and is typically off by a factor of about 1.5. The best 2026 single-image successor keeps the same m = V·ρ factorisation and adds a VLM material cue. It improves the error metrics but still outputs only total mass.

### Cited Findings
- **Venue correction [V]**: "image2mass: Estimating the Mass of an Object from Its Image" by Trevor Standley, Ozan Sener, Dawn Chen and Silvio Savarese appeared at the 1st Conference on Robot Learning (CoRL 2017), PMLR vol. 78, pp. 324–333. The PDF footer reads "1st Conference on Robot Learning (CoRL 2017), Mountain View". — [PMLR](https://proceedings.mlr.press/v78/standley17a.html); [PDF](https://svl.stanford.edu/assets/publications/pdfs/standley17a.pdf)
- **Inputs and assumptions [V]**: the model takes one RGB image **plus the length, width and height of the object's bounding box**. The authors say images alone are insufficient ("an image of a toy car could be indistinguishable from an image of a real car"), and that the dimensions "can be easily obtained either using an RGB-D camera or through metric calibration". They call the problem ill-posed: "empty milk cartons look the same as full ones". — [PDF](https://svl.stanford.edu/assets/publications/pdfs/standley17a.pdf)
- **Data [V]**: about 3 M Amazon products were filtered to about 150 k (about 141 k train, about 6 k validation). The Amazon test set has 924 items. A separate household test set has 423 images of 56 objects, photographed on a white sheet, weighed and measured. Amazon images show the product on a white background. — [PDF](https://svl.stanford.edu/assets/publications/pdfs/standley17a.pdf)
- **Model [V]**: a "shape-aware" network computes mass = density tower × volume tower.
  - A geometry module (Xception, trained on ShapeNet) predicts a 19×19 "thickness mask" and 14 geometric features.
  - The paper explicitly assumes that "the depth dimension of the bounding box is the maximum value in the thickness mask".
  - The density tower outputs a percentile of "scale-invariant mass" (mass/(L×W×H)), which is mapped to a density.
  - The loss is ALDE = |ln t − ln p|.
  - It outputs **one scalar mass. There is no CoM and no spatial density field.** — [PDF](https://svl.stanford.edu/assets/publications/pdfs/standley17a.pdf)
- **Accuracy [V]**:

  | Test set | Model | mALDE | mAPE | r²(log) | mMnRE | q (within ×2) |
  |---|---|---|---|---|---|---|
  | Household (56 items) | Shape-aware | 0.465 | 0.685 | 0.691 | 0.675 | 0.766 |
  | Household | Shape-aware, multi-view | 0.437 | 0.637 | 0.701 | 0.693 | 0.786 |
  | Household | Human median | 0.459 | 0.583 | 0.628 | 0.675 | 0.798 |
  | Household | Human ensemble | 0.323 | 0.398 | 0.804 | 0.754 | 0.877 |
  | Amazon (924 items) | Shape-aware | 0.470 | 0.651 | 0.767 | 0.672 | 0.767 |

  — [PDF, Tables 1–2](https://svl.stanford.edu/assets/publications/pdfs/standley17a.pdf)
- **Failure modes [V]**: the paper groups its failures into three kinds:
  - Wrong material: a light axe that must be plastic; a white dish that looks plastic but is ceramic.
  - Wrong thickness: a thin dust pan, a thin metal cup.
  - Missing world knowledge: a lead-filled car battery came out too light.

  — [PDF, Fig. 4](https://svl.stanford.edu/assets/publications/pdfs/standley17a.pdf)
- **Banana-relevant prior work cited by image2mass [V]**: earlier food systems estimated the mass of "a small number of food classes such as bananas or bread". They estimated volume from two viewpoints, classified the object, and "look[ed] up a pre-measured density for that object class". This is a per-class, uniform-density assumption. — [PDF, Related Work](https://svl.stanford.edu/assets/publications/pdfs/standley17a.pdf)
- **2026 successor, "Physically Guided Visual Mass Estimation from a Single RGB Image" [V]**: by Sungjae Lee, Junhan Jeong, Yeonjoo Hong and Kwang In Kim (POSTECH), arXiv 2601.20303, Jan 2026.
  - It models m = V·ρ. Volume comes from fine-tuned monocular depth (GLPDepth) lifted to a point cloud. Density comes from **Qwen2.5-VL answering "What is this object primarily made of?"** (CLIP-embedded) plus DenseNet appearance features, combined by gated fusion.
  - Training supervises mass only, so V and ρ "are identifiable only up to a multiplicative constant".
  - It predicts a single density factor and so "cannot represent material mixtures". It gives no CoM and has no robot experiment.
  - On the image2mass test set: ALDE 0.519, APE 0.665, MnRE 0.647, Q 0.722. For comparison: image2mass 0.655/1.066/0.579/0.614; Qwen-VL (reasoning) 1.074/39.55/0.496/0.478; LLaVA (reasoning) 1.833/54.0/0.361/0.325.
  - On ABO-500 (single view): ADE 8.321 kg, ALDE 0.998, APE 0.980, MnRE 0.472. NeRF2Physics (30 views) scored ADE 8.730, ALDE 0.771, APE 1.061, MnRE 0.552.

  — [arXiv HTML](https://arxiv.org/html/2601.20303v1)
- **Venue of the 2026 successor [S]**: it is listed in the IJCAI 2026 proceedings as paper 145. The arXiv page itself does not state a venue. — [IJCAI 2026](https://www.ijcai.org/proceedings/2026/145)
- **Another successor [S]**: a "RGB+Depth (Cardoso & Moreno)" baseline appears in the 2026 paper's table (ALDE 0.567, APE 4.886, MnRE 0.615). It appears to be arXiv 2507.05029, "Estimating Object Physical Properties from RGB-D Vision and Depth Robot Sensors Using Deep Learning". I did not open it. — [2601.20303 Table 1](https://arxiv.org/html/2601.20303v1); [2507.05029](https://arxiv.org/html/2507.05029v2)

### Inferences
- Every model in this line outputs **one scalar mass**. None produces a density field, so none gives a CoM. A banana grasp planner fed by these models has to assume CoM = geometric centroid, either explicitly or implicitly.
- For one banana, image2mass-style accuracy (MnRE ≈ 0.67, i.e. "typically off by about 1.5×") means a ~120 g fruit could be estimated anywhere from roughly 80 to 180 g. If grip force is set as m·g/μ, the force error scales directly with that mass error.
- image2mass needs metric bounding-box dimensions. A curved banana's axis-aligned box over-states its volume (the box encloses the empty concave region), so the volume tower has to learn that correction from data. Amazon product photos contain few loose bananas.

### Gaps
- I did not find a public code repository for image2mass. I did not check image2mass.stanford.edu.
- I did not find any study of image2mass, or of the 2026 successor, on produce specifically.

---

## 2. Physically grounded VLMs: PhysObjects / PG-InstructBLIP (Gao et al., ICRA 2024)

### Takeaway
PhysObjects teaches a VLM **relative** physical judgements: which of two objects is heavier, more fragile or more deformable. It does not teach absolute quantities. The paper says the outputs are not grounded in physical units, so they **cannot give kg, a CoM or a grip force**. On a real robot they were used only to choose *which* objects to pick (task planning), never to set grasp pose or force.

### Cited Findings
- **Paper and venue [V]**: "Physically Grounded Vision-Language Models for Robotic Manipulation" by Jensen Gao, Bidipta Sarkar, Fei Xia, Ted Xiao, Jiajun Wu, Brian Ichter, Anirudha Majumdar and Dorsa Sadigh. arXiv 2309.02561; the arXiv comment reads "Updated version for ICRA 2024". The project page is iliad.stanford.edu/pg-vlm. The dataset has 39.6 K crowd-sourced and 417 K automated annotations of household objects (built on EgoObjects images). — [arXiv](https://arxiv.org/abs/2309.02561); [project](https://iliad.stanford.edu/pg-vlm/)
- **Concepts [V]**:
  - Continuous, for all objects: **mass, fragility, deformability**; density is held out.
  - Continuous, containers only: liquid capacity (held out).
  - Categorical: material and transparency; for containers, contents, can-contain-liquid and is-sealed.
  - Continuous concepts are annotated as **pairwise preferences** (object 1 higher / object 2 higher / roughly equal / unclear).

  — [arXiv HTML v4](https://arxiv.org/html/2309.02561v4)
- **Method [V]**: the base model is InstructBLIP (FlanT5-XXL), and only the Q-Former is fine-tuned. A continuous concept is scored as p(yes)/p(no) and trained with a Bradley–Terry preference loss. — [arXiv HTML v4](https://arxiv.org/html/2309.02561v4)
- **Accuracy [V]**:
  - Crowd-sourced test set: mass 62.2% → 80.0%; fragility 78.4% → 94.6% (InstructBLIP → PG-InstructBLIP).
  - Held-out concepts: density 54.2% → 70.3%; liquid capacity 65.4% → 73.0%.

  — [arXiv HTML v4](https://arxiv.org/html/2309.02561v4)
- **Robot use [V]**: on a Franka Panda, 10 pick-and-place tasks in two scenes (for example "move the three heaviest objects aside") were planned by an LLM that queried the VLM. Success went from 4/10 with InstructBLIP to 9/10 with PG-InstructBLIP. **The VLM selects objects; it does not set grasp pose or force.** — [arXiv HTML v4](https://arxiv.org/html/2309.02561v4)
- **No absolute units [V]**: the model gives only relative comparisons. The paper states its outputs are not grounded in real physical quantities, and lists adding real physical measurements as future work. — [arXiv HTML v4](https://arxiv.org/html/2309.02561v4)
- **Fruit [V]**: banana, apple, orange and pear appear in the dataset. They are labelled as food and opaque, and placed in the lowest mass tier together with cookie and bread. — [arXiv HTML v4](https://arxiv.org/html/2309.02561v4)
- **Downstream reuse [V]**: DeliGrasp fine-tuned GPT-3.5-Turbo on PhysObjects-style property comparisons as one of its variants (see §4). — [DeliGrasp HTML v3](https://arxiv.org/html/2403.07832v3)

### Inferences
- PhysObjects-style models could rank "banana vs. apple" by mass or fragility. They cannot say where the banana's mass sits, or how hard to squeeze it.
- A coarse "low mass tier" label per category, which the paper appears to use for automatic labels, removes within-category variation by construction. That variation (ripeness, size) is exactly what matters for a banana.

### Gaps
- I could not confirm exactly which annotations came from category-level rules and which from crowd-sourcing for the fruit examples.
- I could not confirm whether the PhysObjects dataset and weights are released, beyond the project page.

---

## 3. Language-embedded 3-D property fields (NeRF2Physics, PUGS, GaussianProperty, PhysGS, GaussTwin)

### Takeaway
This family builds a 3-D reconstruction (NeRF or Gaussian splats), attaches CLIP/VLM features to points, and asks an LLM or VLM for candidate materials and their properties. It then interpolates **per-point density, friction and hardness** and integrates density over a volume to get mass.
- In principle this gives a spatial density field, from which a CoM could be computed.
- **None of the property-estimation papers I checked actually reports a CoM.**
- Mass integration relies on surface-thickness or "pure-volume" heuristics, and density is constant within a material or part.
- Only GaussianProperty used the estimates to set a **grasp force** on a real robot. PUGS used them only to set **gripper opening**, in one qualitative demo.

### Cited Findings
**NeRF2Physics (CVPR 2024) [V]**
- Paper: "Physical Property Understanding from Language-Embedded Feature Fields" by Albert J. Zhai, Yuan Shen, Emily Y. Chen, Gloria X. Wang, Xinlei Wang, Sheng Wang, Kaiyu Guan and Shenlong Wang. arXiv 2404.04242; the arXiv comment gives CVPR 2024. The project page (with code) is ajzhai.github.io/NeRF2Physics. — [arXiv](https://arxiv.org/abs/2404.04242); [project](https://ajzhai.github.io/NeRF2Physics/)
- Pipeline:
  - Nerfacto reconstruction; BLIP-2 captioning.
  - An LLM proposes candidate materials with densities (GPT-3.5 Turbo for mass; GPT-4 for friction and hardness).
  - OpenCLIP patch features are fused into points, and properties are estimated per point by **zero-shot kernel regression**.
- Mass computation:
  - Mass is a sum over surface-anchored cuboids: per-point **density** (a CLIP-softmax-weighted mix of LLM material densities) × an **LLM-proposed thickness** per material × voxel footprint d².
  - Volume is clamped by depth carving, and the result is multiplied by a fixed **scale factor c = 0.6**.
  - Density is per point (non-uniform across materials). **No CoM is computed.**

  — [arXiv HTML](https://arxiv.org/html/2404.04242)
- Accuracy on ABO-500 (500 Amazon Berkeley Objects with mass labels; 300/100/100 split, 30 views per object), test set:

  | Method | ADE (kg) | ALDE | APE | MnRE |
  |---|---|---|---|---|
  | NeRF2Physics | 8.730 | 0.771 | 1.061 | 0.552 |
  | image2mass | 12.496 | 1.792 | 0.976 | 0.341 |
  | LLaVA | 17.328 | 1.893 | 1.837 | 0.306 |

  — [arXiv HTML](https://arxiv.org/html/2404.04242)
- Friction (6 points on 6 objects): ADE 0.155, MnRE 0.736. GPT-4V scored ADE 0.209, MnRE 0.692.
- Shore hardness (31 points on 11 objects): MnRE 0.765, slightly worse than CLIP's 0.774 on error metrics but best on PRA. — [arXiv HTML](https://arxiv.org/html/2404.04242)
- Stated failure modes:
  - Part boundaries are poorly localised.
  - Similar materials get confused: stainless steel vs. aluminium; black-painted steel vs. plastic.
  - Caption errors propagate: a wooden box captioned "brick".
  - **The interior material is not visible**, which the authors leave to future work.
- **No robot experiment**: only digital-twin simulation. — [arXiv HTML](https://arxiv.org/html/2404.04242)

**PUGS (ICRA 2025) [V]**
- Paper: "PUGS: Zero-shot Physical Understanding with Gaussian Splatting" by Yinghao Shuai, Ran Yu, Yuantao Chen, Zijian Jiang, Xiaowei Song, Nan Wang, Jv Zheng, Jianzhu Ma, Meng Yang, Zhicheng Wang, Wenbo Ding and Hao Zhao. arXiv 2502.12231, accepted to ICRA 2025. Code: github.com/EverNorif/PUGS. — [arXiv](https://arxiv.org/abs/2502.12231)
- Method:
  - Gaussian splatting with a geometry-aware regularisation and a region-aware feature contrastive loss.
  - A VLM (GPT-4 per the paper) describes one view and predicts materials and properties; CLIP propagates them to the Gaussians.
  - Mass is an opacity-weighted sum over Gaussians, rescaled by a **VLM-predicted "pure volume"**: m = (v/c)·m̂. The paper notes that the surface-layer volume "differs from the actual volume".
  - **No CoM.** — [arXiv HTML v2](https://arxiv.org/html/2502.12231v2)
- ABO-500 mass, as reported by PUGS:

  | Method | ADE | ALDE | APE | MnRE |
  |---|---|---|---|---|
  | PUGS | 9.461 | 0.661 | 0.767 | 0.576 |
  | NeRF2Physics (PUGS's numbers) | 12.725 | 0.736 | 1.040 | 0.564 |

  — [arXiv HTML v2](https://arxiv.org/html/2502.12231v2)
- **Conflict on ABO-500 numbers**: NeRF2Physics's own paper (and PhysGS, and 2601.20303) give NeRF2Physics an ADE of 8.730 and MnRE of 0.552. PUGS reports 12.725 and 0.564 for the same method, apparently from a re-run. Its claimed "SOTA" ADE of 9.461 is therefore worse than NeRF2Physics's *self-reported* 8.730. — [NeRF2Physics](https://arxiv.org/html/2404.04242) vs. [PUGS](https://arxiv.org/html/2502.12231v2)
- Robot use: a single qualitative grasp of a cotton package.
  - The predicted Young's modulus set the **gripper opening**, not force or pose.
  - PUGS predicted about 0.5 GPa and the grasp succeeded; NeRF2Physics predicted 30+ GPa and the grasp failed.
  - No success rate is reported. — [arXiv HTML v2](https://arxiv.org/html/2502.12231v2)

**GaussianProperty (ICCV 2025) [V]**
- Paper: "GaussianProperty: Integrating Physical Properties to 3D Gaussians with LMMs" by Xinli Xu, Wenhang Ge, Dicong Qiu, ZhiFei Chen, Dongyu Yan, Zhuoyun Liu, Haoyu Zhao, Hanfeng Zhao, Shunsi Zhang, Junwei Liang and Ying-Cong Chen (HKUST(GZ)/HKUST). arXiv 2412.11258. It is listed in the ICCV 2025 open-access proceedings. The project page (demo, code, data) is gaussian-property.github.io. — [arXiv HTML](https://arxiv.org/html/2412.11258); [ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Xu_GaussianProperty_Integrating_Physical_Properties_to_3D_Gaussians_with_LMMs_ICCV_2025_paper.html)
- Method: training-free. SAM segments parts, GPT-4V recognises the material and properties, and multi-view voting assigns them to the 3-D Gaussians.
- For grasping, it estimates per part: density, volume, friction coefficient, thickness, maximum tolerable curvature and Young's modulus. — [arXiv HTML](https://arxiv.org/html/2412.11258)
- **Grasp-force rule**:
  - Lower bound: F_min = Σ_parts ½·ρ_i·V_i·g·(cosθ/μ − sinθ), where θ is the lift angle.
  - Upper bound: F_max = min[A·σ_y, ½·A·E·d·κ_max], with yield stress σ_y, Young's modulus E, thickness d, maximum curvature κ_max and fingertip contact area A.
  - The commanded force is a clipped midpoint of [F_min, F_max].
  - **The derivation assumes properties are uniform within each part. There is no CoM or torque term.** — [arXiv HTML](https://arxiv.org/html/2412.11258)
- Real robot: a Jacobi.ai JSR-1 with a TEK CTAG2F90-C gripper (40 N maximum), on 16 everyday objects (plastic, ceramic, paper, steel, wood, glass; **no fruit mentioned**).

  | Method | Picked up | No damage | Success |
  |---|---|---|---|
  | GaussianProperty | 100% | 100% | 100% (16/16) |
  | Fixed minimum force | — | — | 50% |
  | Fixed mid force | — | — | 68.75% |
  | Fixed maximum force | — | — | 75% |

  Stated limitation: ambiguous textures cause wrong materials. — [arXiv HTML](https://arxiv.org/html/2412.11258)

**PhysGS (arXiv Nov 2025) [V]**
- Paper: "PhysGS: Bayesian-Inferred Gaussian Splatting for Physical Property Estimation" by Samarth Chopra, Jing Liang, Gershom Seneviratne and Dinesh Manocha. arXiv 2511.18570. Project page: samchopra2003.github.io/physgs. — [arXiv HTML](https://arxiv.org/html/2511.18570v1)
- It estimates friction, Shore hardness, Young's modulus and density **per point**, with GPT-5 supplying material labels and properties from SAM part masks.
- A Dirichlet–Categorical update fuses material labels across views, and a Normal–Inverse-Gamma update gives **aleatoric and epistemic uncertainty**.
- Mass comes from integrating density. **No CoM. No robot experiment. No fruit.**
- ABO-500: ADE 8.254, ALDE 0.999, APE 0.819, MnRE 0.474, against NeRF2Physics's 8.730/0.771/1.061/0.552. It is better on ADE and APE and worse on ALDE and MnRE. — [arXiv HTML](https://arxiv.org/html/2511.18570v1)
- Venue [S]: a CVPR 2026 poster page exists. The arXiv v1 page does not state a venue. — [CVPR 2026 virtual](https://cvpr.thecvf.com/virtual/2026/poster/36542)

**GaussTwin (arXiv 2603.05108) [S]**
- Fills the object's bounding box with evenly spaced 5 mm spheres, and from them derives **mass, CoM, pose and inertia** for a digital twin.
- "The object's density can be obtained either by querying the VLM or by using an online system identification. In this work, we assume the density is known."
- This is the clearest Gaussian-splat pipeline I found that **computes a CoM**, but it does so under a known, uniform density. — [arXiv HTML](https://arxiv.org/html/2603.05108)

### Inferences
- These methods do produce a per-point density field, so a CoM = ∫ρx dV / ∫ρ dV is a trivial extra output. None of the papers evaluates it, so there is **no published accuracy for CoM from language-embedded fields**.
- For solid produce like a banana, the surface-thickness model (NeRF2Physics) or the VLM "pure volume" correction (PUGS) is a poor fit: the fruit is filled, not a shell. The density, about 1 g/cm³ for fruit flesh, would be assigned almost uniformly over the fruit.
- In practice, then, the CoM from these pipelines would collapse to the geometric centroid of the reconstructed volume. That centroid is only as good as the reconstruction of the unseen underside. A single-view or partial reconstruction biases the centroid toward the visible side.
- Peel and flesh would probably map to one material ("banana"), so the true small non-uniformity is not modelled: the pulp is denser toward the middle, and the stem end and tip are lighter.
- Only GaussianProperty closes the loop to grasp force. Its F_min has no moment arm, so it **under-estimates the force needed when the grasp is away from the CoM**, which is exactly the banana failure the user describes.

### Gaps
- I found no paper in this family that evaluates CoM accuracy, or that tests on fruit or produce.
- I did not verify the 2025 "physics-asset" generators: PhysX/PhysXNet, Pixie, SOPHY, Vid2Sim and similar. They predict density or material fields for simulation, and may or may not report CoM.
- I did not open the GaussTwin full text, so its CoM accuracy (if reported) is unknown.

---

## 4. LLM/VLM-driven grasp-force and grasp-pose methods (DeliGrasp, PhyGrasp, 2025–2026 successors)

### Takeaway
Two families exist.
- **Force-setting methods** use an LLM or VLM to guess mass and friction (DeliGrasp), a direct force value (Exp-Force), or mass (PhysQuantAgent). They then set grip force from F ≈ m·g/μ or a learned map. They take the grasp pose from a geometric pipeline and **ignore CoM and torque entirely**.
- **Pose-setting methods** use language and physics in grasp-pose selection: PhyGrasp, and a 2025 tool-CoG method.
- Only PhyGrasp has physics labels that include CoM and wrench feasibility. Only PhyGrasp has reported banana trials on a real robot (n = 5 per condition).

### Cited Findings
**DeliGrasp (CoRL 2024)**
- Paper [V]: "DeliGrasp: Inferring Object Properties with LLMs for Adaptive Grasp Policies" by William Xie, Maria Valentini, Jensen Lavering and Nikolaus Correll (CU Boulder). arXiv 2403.07832. The v1 title was "…Inferring Object Mass, Friction, and Compliance with LLMs for Adaptive and Minimally Deforming Grasp Policies". Project page: deligrasp.github.io. — [arXiv](https://arxiv.org/abs/2403.07832); [v1](https://arxiv.org/html/2403.07832v1)
- Venue [S]: CoRL 2024 (8th CoRL), per the CU Boulder listing and an OpenReview PDF. The arXiv page states no venue. — [CU experts](https://experts.colorado.edu/display/pubid_382028); [OpenReview PDF](https://openreview.net/pdf/3c8ca379a439489dc5764559c52e8e5999bc9533.pdf)
- Hardware [S]: UR5 with a MAGPIE gripper. — [deligrasp.github.io](https://deligrasp.github.io)
- **What the LLM predicts [V]**: mass m, friction coefficient μ and spring constant k, from a *text* object description. The LLM (GPT-4) also writes the policy code. — [arXiv HTML v3](https://arxiv.org/html/2403.07832v3)
- **Estimate → force [V]**:
  - F_min = m·g/μ; the full form is m(g + a_lift)/μ, with lift acceleration ignored by default. The code uses (mass_g × 9.81)/(μ × 1000) N.
  - The LLM estimates are meant to **over-estimate** F_min, erring toward slip-avoidance over deformation.
  - Algorithm 1 closes to the object width, then ramps force by c·k·Δx (with c = 0.1) while closing by Δx until the contact force exceeds F_min.
  - k is measured online as F_c/Δx, and slip triggers extra closure. — [arXiv HTML v3](https://arxiv.org/html/2403.07832v3)
- **Grasp pose [V]**: **not from the LLM.** PCA on the segmented point cloud gives a pose aligned with the principal axes, plus a minimum width. **No CoM estimate.** — [arXiv HTML v3](https://arxiv.org/html/2403.07832v3)
- Objects [V]: 12 objects from 0.8 g to 900 g: paper airplane, empty paper cup, dried yuba, **raspberry**, hard-shell taco, **mandarin**, stuffed toy (grasped by the tail), water-filled cup, bag of noodles, **avocado**, spray bottle, bag of rice. **No banana.** — [arXiv HTML v3](https://arxiv.org/html/2403.07832v3)
- Results [V], 10 trials per object:

  | Method | Success |
  |---|---|
  | DeliGrasp (GPT-4) | 80.0% |
  | DeliGrasp fine-tuned | 76.7% |
  | DeliGrasp fine-tuned + CoT | 75.0% |
  | DG-Direct (LLM code, no physics model) | 70.0% |
  | Force ramp in motion | 50.8–55.0% |
  | Fixed force in place | about 32% |
  | Visual width only | 29.2% |
  | Force-limited | 28.3% |

  — [arXiv HTML v3](https://arxiv.org/html/2403.07832v3)
- Failure modes [V]:
  - DeliGrasp slips on compliant, high-volume or non-linear objects (stuffed toy, spray bottle, noodle and rice bags), "where lever forces exceed F_min". This is a torque/CoM failure even though the paper does not use that term.
  - Fine-tuned variants gave lower mass estimates, which caused slip.
  - Without CoT, the LLM ignored size modifiers such as "large" or "wet". — [arXiv HTML v3](https://arxiv.org/html/2403.07832v3)
- Produce use [V]: compliance probing for ripeness. Measured k for 3 avocados was 65–335 N/m; for 4 tomatoes, 272–1559 N/m. GPT-3.5 turned k into spoilage windows. GPT-4V ranked tomatoes by redness, refused to rank avocados, and ignored the image once spring data was added. — [arXiv HTML v3](https://arxiv.org/html/2403.07832v3)

**PhyGrasp (arXiv Feb 2024; no venue found)**
- Paper [V]: "PhyGrasp: Generalizing Robotic Grasping with Physics-informed Large Multimodal Models" by Dingkun Guo, Yuqi Xiang, Shuqi Zhao, Xinghao Zhu, Masayoshi Tomizuka, Mingyu Ding and Wei Zhan. arXiv 2402.16836 (v1 only). Project page: sites.google.com/view/phygrasp. No code repository is linked. — [arXiv](https://arxiv.org/abs/2402.16836)
- Venue [S]: none; searches returned only arXiv and mirrors. — [search mirror](https://www.emergentmind.com/papers/2402.16836)
- **Dataset PhyPartNet [V]**: 193,856 instances ("195K" in the abstract) built on PartNet.
  - Each part gets one of **16 materials**, each with density, friction and fragility. These give per-part mass, **object CoM** and maximum normal force.
  - Each part also gets a common-sense grasp probability (for example, don't grasp a knife blade).
  - Language summaries were generated with GPT-3.5. — [arXiv HTML](https://arxiv.org/html/2402.16836v1)
- **Labels include CoM and torque [V]**: candidate antipodal pairs come from ray-shooting. Feasibility is min‖f_c‖ s.t. G·f_c = F_ext, with f_c in the friction cone, where G depends on the CoM and the wrench includes torques. Limits on maximum contact force (from fragility) and on friction and CoM are applied. — [arXiv HTML](https://arxiv.org/html/2402.16836v1)
- **Model [V]**: frozen Llama/Llama-2 (layer-20 features), frozen PointNeXt (global plus part-segmentation features), and a bridge module. It outputs a per-point affordance map and a pair-matching MLP. **There is no explicit CoM regression.** The paper says it "effectively estimates the center of gravity" of a hammer: it grasps a uniform hammer at the centre but a steel-head hammer by its head, because of gripper wrench limits. — [arXiv HTML](https://arxiv.org/html/2402.16836v1)
- Simulation (PyBullet), top-1 / top-5 success:

  | Method | General | Hard |
  |---|---|---|
  | PhyGrasp | 61.5 / 86.0 | 59.7 / 79.2 |
  | GraspNet | 56.4 / 83.2 | 50.5 / 77.6 |
  | Analytic upper bound | 78.0 / 92.1 | 70.0 / 87.6 |

  — [arXiv HTML](https://arxiv.org/html/2402.16836v1)
- **Real robot with bananas [V]**:
  - Setup: FANUC LR Mate 200iD/7L, object poses assumed known, only 3 objects (banana, hammer, bottle), 5 trials per scenario.
  - Banana "challenging" scenario: **grasp the stem of an over-ripe (Fig. 6: "ripe") banana without damaging the body**, described as having "high fragility".
  - Banana results:

    | Method | Normal | Challenging |
    |---|---|---|
    | PhyGrasp | 0.4 | 0.6 |
    | GraspNet | 0.2 | 0.0 |

  - Overall reported: PhyGrasp 70%/70%, GraspNet 50%/20%. The table and text are not fully consistent.
  - **CoM and torque are not discussed for the banana.** — [arXiv HTML](https://arxiv.org/html/2402.16836v1)
- Stated limitations [V]: uncommon shapes (a thin lamp), coarse PartNet segmentation, pair-matching errors, and known object poses. — [arXiv HTML](https://arxiv.org/html/2402.16836v1)

**Foundation Model-Driven Grasping of Unknown Objects via Center of Gravity Estimation (arXiv 2507.19242, Jul 2025) [V]**
- By Kang Xiangli, Yage He, Xianwu Gong, Zehan Liu and Yuru Bai (Chang'an Univ.). No venue, no code. — [arXiv HTML](https://arxiv.org/html/2507.19242)
- **Explicit CoG (CoM) localisation in the image**:
  - CLIP retrieves the 3 most similar annotated source images.
  - DIFT diffusion features transfer their CoG points by semantic correspondence.
  - GPT-4o picks the candidate closest to the true CoG.
  - GraspNet 6-DoF candidates are filtered to the one nearest the CoG.
- It targets "uneven mass distribution" (hammer head vs. handle) **without any density or material model**. CoG labels come from string-suspension, so they are 2-D approximations. — [arXiv HTML](https://arxiv.org/html/2507.19242)
- Data: 790 images of 10 **hand-tool** categories. No fruit. — [arXiv HTML](https://arxiv.org/html/2507.19242)
- Real-robot success:

  | Method | Success |
  |---|---|
  | Full method | 76% |
  | Affordance-based | 65% |
  | Without the CoG module | 58% |
  | KGNv2 | 27% |
  | Without the VLM | 12% |

  The body text claims 80%, which conflicts with the table. No geometric-centroid baseline and no CoG error in mm are reported. — [arXiv HTML](https://arxiv.org/html/2507.19242)
- Failure modes: DIFT mapping keys on colour and shape (hammer head and handle ambiguity), and it cannot generalise beyond the annotated categories. — [arXiv HTML](https://arxiv.org/html/2507.19242)

**Phys2Real (arXiv 2510.11689, Oct 2025, rev. Mar 2026) [V]**
- By Maggie Wang, Stephen Tian, Aiden Swann, Ola Shorinwa, Jiajun Wu and Mac Schwager (Stanford). Project page: phys2real.github.io. — [arXiv HTML v2](https://arxiv.org/html/2510.11689v2)
- **A VLM estimates the CoM**: GPT-5 sees 5 views and is queried 5 times per view. It returns a CoM on a [−1, 1] axis plus a self-reported σ.
- This prior is fused with an RL adaptation-ensemble estimate by **inverse-variance weighting**, and the fused CoM conditions an RL policy.
- **Planar pushing only, not grasping.** CoM is estimated along one axis only. — [arXiv HTML v2](https://arxiv.org/html/2510.11689v2)
- VLM CoM prior accuracy, T-block with a 143 g weight:

  | Weight position | VLM CoM | Ground truth | VLM-only policy success |
  |---|---|---|---|
  | Top | +4.0 cm | ≈ +6.0 cm | 4.76% |
  | Bottom | +0.76 cm | −0.71 cm | 91.67% |

  — [arXiv HTML v2](https://arxiv.org/html/2510.11689v2)
- Fused results: 57.14% (top weight) and 100% (bottom weight), against domain randomisation at 23.81% and 79.17%. The authors call the VLM prior "not physically grounded" on its own. — [arXiv HTML v2](https://arxiv.org/html/2510.11689v2)

**Exp-Force (arXiv 2603.08668, Mar 2026) [V]**
- "Experience-Conditioned Pre-Grasp Force Selection with Vision-Language Models" by Siqi Shang, Minchao Huang, Bill Fan and Lillian Chin (UT Austin). — [arXiv HTML](https://arxiv.org/html/2603.08668)
- A VLM predicts the **minimum lift force F\*** directly from one wrist RGB image. It does not output mass or μ.
- It uses k = 7 retrieved examples from a pool of 129 grasp experiences (Qwen3-VL-Embedding retrieval). Hardware: Franka Panda with compliant fin-ray tactile fingers. — [arXiv HTML](https://arxiv.org/html/2603.08668)
- Offline MAE, zero-shot → experience-conditioned:

  | VLM | Zero-shot | Exp-Force |
  |---|---|---|
  | GPT-5.2 | 1.86 N | 0.56 N |
  | Gemini-3-Flash | 1.14 N | 0.46 N |
  | Gemini-3.1-Pro | 1.52 N | 0.43 N |

  — [arXiv HTML](https://arxiv.org/html/2603.08668)
- Real robot (30 objects, 150 grasps): appropriate force rose from 63% to 87.3%, and MAE fell from 4.0 N to 0.59 N. — [arXiv HTML](https://arxiv.org/html/2603.08668)
- **Grasp pose and CoM are not modelled**: vertical lifts, with the object manually centred.
- **A banana is reported as an under-estimation failure** (insufficient force). — [arXiv HTML](https://arxiv.org/html/2603.08668)

**PhysQuantAgent (arXiv 2603.16958, Mar 2026) [V]**
- By Hisayuki Yokomizo, Taiki Miyanishi, Yan Gang, Shuhei Kurita, Nakamasa Inoue and Yusuke Iwasawa (U. Tokyo / Science Tokyo / NII). — [arXiv HTML](https://arxiv.org/html/2603.16958)
- A VLM infers mass directly from RGB-D, with visual prompts: object detection, scale estimation, and **generated cross-sectional images** (Gemini 3 Pro Image) to reveal the interior.
- Benchmark VisPhysQuant: about 300 RGB-D 360° videos, 87 categories, 0.001–5 kg (median 0.08 kg).
- MnRE:

  | VLM | Plain prompting | With detection prompt |
  |---|---|---|
  | Gemini 3.1 Pro | 0.778 | 0.806 |
  | Gemini 2.5 Pro | 0.721 | 0.754 |

- The paper says recent VLMs beat NeRF2Physics without explicit volume estimation.
- On an xArm7, the mass estimate set grip force via gripper current. Only a qualitative comparison with NeRF2Physics is given (NeRF2Physics under-estimated mass and the lift failed).
- **No CoM.** Failure modes: transparent objects distort depth; cross-section hallucinations cause over-estimation. — [arXiv HTML](https://arxiv.org/html/2603.16958)

**PhysCaP (arXiv 2608.21031, v2 Oct 2026) [V]**
- "Grounding Code-as-Policy Agent with Physics-Informed Exploration" (NTU / NVIDIA / NYCU). — [arXiv HTML](https://arxiv.org/html/2608.21031)
- Instead of trusting a VLM, a code-as-policy agent calls **get_mass**, which lifts the object 15 cm and computes mass from the differential joint torque through the Jacobian. It also calls **get_stiffness** (closing-force vs. displacement fit).
- Avocado ripeness is one task. **No CoM.** — [arXiv HTML](https://arxiv.org/html/2608.21031)

**ViTacPhys (arXiv 2608.21355, Aug 2026) [V, abstract only]**
- Predicts mass class, friction class and stiffness from human visual-tactile demonstrations plus a VLM semantic prior, and conditions an adaptive grasping policy on them.
- Held-out objects: 87.5% mass-class accuracy, 97.5% friction-class accuracy, 9.08% stiffness MAPE.
- Grasp success 95.0% in-distribution and 83.4% out-of-distribution.
- No CoM, no fruit mentioned. Tactile-dependent, so outside this note's core scope. — [arXiv](https://arxiv.org/abs/2608.21355)

### Inferences
- The dominant recipe, F = m·g/μ (DeliGrasp; GaussianProperty's F_min; PhysQuantAgent's current scaling), treats the object as a point mass at the grasp centre. For a parallel-jaw grasp offset by distance r from the CoM, the gripper must also resist a gravity torque m·g·r through torsional friction over a finite contact patch. For an elongated object like a banana, that torque term can dominate, so these methods **systematically under-provision force (rotational slip), or, if padded, over-squeeze (bruising)**.
- DeliGrasp's own "lever forces exceed F_min" failures and Exp-Force's banana under-estimate are consistent with this. They are not proof that torque was the cause.
- The PCA grasp pose (DeliGrasp) on a curved banana centres the jaws on the centroid of the visible point cloud. The visible-surface centroid is not the volumetric CoM. For a curved fruit the volumetric CoM can sit toward the concave side, slightly off the fruit's own axis.
- PhyGrasp is the only method whose training labels encode CoM, torque and part fragility together. Its banana evaluation, though, is tiny (5 trials) and concerns avoiding the fragile body, not CoM.

### Gaps
- I found no venue for PhyGrasp, and no code. The full list of 16 materials and their property values is not given in the paper.
- None of the force methods reports a separate accuracy for the friction coefficient against measured μ on real objects. DeliGrasp used a fixed μ = 0.33 for ground truth.
- I did not verify "Language-Guided Robot Grasping Based on Basic Geometric Shape Fitting" (Adv. Intell. Syst. 2026), which fits primitives with VLMs. I do not know whether it handles CoM. — [Wiley, S](https://advanced.onlinelibrary.wiley.com/doi/10.1002/aisy.202501276)

---

## 5. Centre of mass, non-uniform mass, and bananas/produce: who handles them?

### Takeaway
**Almost no vision/language method explicitly estimates CoM for grasping.**
- Explicit CoM estimators exist only in narrow settings: hand tools (2507.19242), single-axis pushing (Phys2Real), and known-density digital twins (GaussTwin [S]).
- PhyGrasp encodes CoM only implicitly, through its training labels.
- Non-uniform density is supported only part-wise (material per part) in PhyGrasp, GaussianProperty and NeRF2Physics/PUGS/PhysGS, and none of them reports a CoM error.
- Bananas appear in exactly three places I could verify: PhyGrasp's robot trials (fragility/stem, n = 5), Exp-Force (a force under-estimate failure), and the PhysObjects dataset (relative mass only).

### Cited Findings
- **Comparison table [V unless marked]**:

  | Method (venue, year) | Mass | CoM / distribution | Friction | Stiffness / fragility | How | Key assumption | Real robot: pose / force | Code | Banana / produce |
  |---|---|---|---|---|---|---|---|---|---|
  | [image2mass](https://svl.stanford.edu/assets/publications/pdfs/standley17a.pdf) (CoRL 2017) | scalar | no | no | no | CNN density × volume towers | known bbox dims; single density | none | not found | none |
  | [Physically Guided Visual Mass](https://arxiv.org/html/2601.20303v1) (IJCAI 2026 [S]) | scalar | no | no | no | depth + Qwen2.5-VL material + gated fusion | single density factor; no mixtures | none | none | none |
  | [PhysObjects / PG-InstructBLIP](https://arxiv.org/html/2309.02561v4) (ICRA 2024) | relative only | no | no | relative fragility, deformability | VLM fine-tune, Bradley–Terry | no physical units | object choice only (9/10 tasks) | project page | banana in data (low-mass tier) |
  | [NeRF2Physics](https://arxiv.org/html/2404.04242) (CVPR 2024) | yes (ABO MnRE 0.552) | per-point density, CoM not computed | per point | hardness per point | NeRF + CLIP + LLM materials, kernel regression | LLM thickness; c = 0.6 scale | none | project page | none |
  | [PUGS](https://arxiv.org/html/2502.12231v2) (ICRA 2025) | yes (MnRE 0.576) | per-region, no CoM | yes | hardness, Young's modulus | 3DGS + VLM + CLIP propagation | VLM "pure volume" correction | gripper opening, 1 demo | [GitHub](https://github.com/EverNorif/PUGS) | none |
  | [GaussianProperty](https://arxiv.org/html/2412.11258) (ICCV 2025) | yes (per part) | no CoM; uniform within part | yes | E, yield, curvature | SAM + GPT-4V + multi-view voting on 3DGS | uniform per part; no torque | force [F_min, F_max], 16/16 | project page | none |
  | [PhysGS](https://arxiv.org/html/2511.18570v1) (arXiv 2025; CVPR 2026 [S]) | yes (MnRE 0.474) | per-point density + uncertainty, no CoM | yes | hardness, E | 3DGS + GPT-5 + Bayesian (NIG) | material-wise properties | none | project page | none |
  | [GaussTwin](https://arxiv.org/html/2603.05108) [S] | yes | **CoM + inertia** computed | — | — | sphere-filled 3DGS twin | **density known**, uniform | twin / sim | ? | ? |
  | [DeliGrasp](https://arxiv.org/html/2403.07832v3) (CoRL 2024 [S]) | LLM scalar | **no** | LLM μ | LLM k, then measured | GPT-4 text → m, μ, k → code policy | F = m·g/μ; PCA pose | **force** (80% on 12 objects) | project page | raspberry, mandarin, avocado; ripeness |
  | [PhyGrasp](https://arxiv.org/html/2402.16836v1) (arXiv 2024) | implicit | **CoM in labels**, part-wise density | in labels | fragility in labels | Llama + PointNeXt + bridge → affordance and pairs | 16 materials, part-wise | **pose**, banana 0.4/0.6 vs GraspNet 0.2/0.0 | none found | **banana** (stem, ripe body) |
  | [CoG estimation](https://arxiv.org/html/2507.19242) (arXiv 2025) | no | **explicit 2-D CoG** | no | no | CLIP retrieval + DIFT + GPT-4o + GraspNet | annotated tool categories | **pose** (76%) | none | none (tools only) |
  | [Phys2Real](https://arxiv.org/html/2510.11689v2) (arXiv 2025/26) | no | **VLM CoM (1-axis) + σ** | no | no | GPT-5 multi-view + inverse-variance fusion | single axis | pushing, not grasping | project page | none |
  | [Exp-Force](https://arxiv.org/html/2603.08668) (arXiv 2026) | no (force directly) | no | implicit | implicit | retrieval-augmented VLM → F\* | object centred under gripper | **force** (87.3% appropriate) | project page | **banana under-estimated** |
  | [PhysQuantAgent](https://arxiv.org/html/2603.16958) (arXiv 2026) | VLM scalar (MnRE 0.81) | no | no | no | Gemini + visual prompts / cross-sections | — | force via current (qualitative) | none | none |

- **Rotational slip and CoM offset (physics context, not vision) [S]**:
  - TacDexGrasp (arXiv 2603.07040) states that "parallel grippers are particularly prone to rotational slip caused by gravitational torque when the grasp is offset from the object's center of mass", and that elongated objects are especially prone to it. — [arXiv](https://arxiv.org/html/2603.07040)
  - An older visuo-tactile regrasp planner (arXiv 2006.00906) "attempts to predict a stable grasp pose which is as close as possible to the center of mass". — [arXiv PDF](https://arxiv.org/pdf/2006.00906)
- **Force vs. CoM distance with a banana model [V]**: arXiv 2503.11057 (Huang et al., 2025; tactile Tac3D, out of scope) states that "the magnitude of the grasping force is closely related to the distance between the grasping position and the center of mass", and that force rises with that distance. It sampled 5,122 grasp points on a **3DNet banana model in simulation**. A search snippet claimed it also found internal juice shifting the CoM; **I could not verify that claim in the text.** — [arXiv HTML](https://arxiv.org/html/2503.11057)

### Inferences
- For the user's banana problem, the literature offers no off-the-shelf vision/language model that has been validated on banana CoM.
- A plausible engineering path follows from the papers above:
  1. Compute CoM from a **full-volume reconstruction** (multi-view splat or shape completion, not a single-view surface) under near-uniform density. A banana is mostly one material, so this assumption is reasonable, and it is the GaussTwin assumption.
  2. Get mass from a calibrated source rather than raw VLM prompting: a learned regressor, or a measured weight via a lift (PhysCaP).
  3. If a VLM prior is used, fuse it with uncertainty, as Phys2Real does with inverse variance and PhysGS with Bayesian NIG.
  4. Choose the grasp point as the body point nearest the CoM projection.
  5. Set force with a torque term (m·g·r), not m·g/μ alone, capped by a fragility bound like GaussianProperty's F_max.
- Ripeness changes stiffness and fragility far more than it changes mass or CoM: DeliGrasp's measured k varies about 5× across avocados. A banana's "fragility" input therefore needs ripeness cues (colour or probing), not just the category.

### Gaps
- I found no paper reporting CoM error (in mm) from vision or language for fruit, nor any banana-specific failure analysis of a VLM grasp pipeline beyond the Exp-Force under-estimate mention.
- I found no work on peel vs. pulp density or stem mass as a source of CoM bias.

---

## 6. How accurate are VLM/LLM mass (and CoM, force) estimates, and what biases do they have?

### Takeaway
Raw VLM or LLM numeric mass estimates are poor and biased. The bias runs in different directions in different studies, and the variance is high.
- Typical errors: about 2.5× over-estimation for GPT-4 from text (DeliGrasp v3); APE of about 40–54 for open VLMs (2601.20303); MAE of about 150 g on small objects (PhysCaP).
- Frontier VLMs with visual prompting reach an MnRE of about 0.8 (PhysQuantAgent). That is roughly image2mass-level and still only "within about 1.25×".
- Every study that compared VLM priors with grounding (retrieval, measurement, interaction) found that the grounding helped substantially.

### Cited Findings
- **LLM from text, DeliGrasp [V]**:
  - The GPT-4 base model **over-estimates mass by about 2.5× on average**, under-estimating only one object. Fine-tuning plus CoT reduces this to about 1.35×.
  - F_min is over-estimated by about 1.95×. Spring constants are off by about 6.5× overall (about 2.5× for compliant objects).
  - The text and Table 3a disagree on the intermediate factors (1.82, 2.30, 1.51). — [arXiv HTML v3](https://arxiv.org/html/2403.07832v3)
  - **Version conflict [S]**: a search snippet of v1 says the method "on average overestimates object mass by a factor of 1.5". v3 says about 2.5× for the base model. — [v1](https://arxiv.org/html/2403.07832v1) vs. [v3](https://arxiv.org/html/2403.07832v3)
- **Open VLMs, single image [V]**:
  - On the image2mass test set: Qwen-VL (reasoning) ALDE 1.074, APE 39.55, MnRE 0.496; LLaVA (reasoning) ALDE 1.833, APE 54.0, MnRE 0.361.
  - The authors: "current VLMs are unreliable numerical estimators of physical quantities". VLMs "often produce degenerate outputs, such as near-zero or unrealistically large masses". Step-wise reasoning helps stability but stays far below learned regressors. — [arXiv HTML](https://arxiv.org/html/2601.20303v1)
- **LLaVA and GPT-4V on ABO-500 [V]**: LLaVA scored MnRE 0.306, worse than image2mass's 0.341. LLaVA gives imprecise, round-number answers. GPT-4V sometimes refused for lack of information. — [arXiv HTML](https://arxiv.org/html/2404.04242)
- **Frontier VLMs with visual prompting [V]**: Gemini 3.1 Pro MnRE 0.778 → 0.806 with a detection prompt; Gemini 2.5 Pro 0.721 → 0.754 with scale estimation. Reported failure modes are over-estimation from transparent-object depth errors and from hallucinated cross-sections. — [arXiv HTML](https://arxiv.org/html/2603.16958)
- **VLM mass vs. physical measurement [V]**:
  - VLM mass MAE on 5 reference objects: image alone 151.5 ± 182.5 g (n = 755). Adding the measured torque *as input* did not help significantly (193.0 g). Image plus torque plus name gave 134.5 g.
  - A physics get_mass call gave 38.1 ± 26.0 g.
  - The authors conclude the limitation is "the VLM's difficulty in converting physical measurements into accurate quantitative estimates". — [arXiv HTML](https://arxiv.org/html/2608.21031)
- **VLM force estimates [V]**:
  - Zero-shot VLMs **over-estimate** grip force (34% of real grasps). They default to Coulomb reasoning with a guessed μ ≈ 0.6, which misses the gripper's much higher effective friction.
  - A Cheez-It box got about 5.5 N (2.75× the needed force) and was crushed. A champagne glass needing 1.0 N got 3.6–7.0 N.
  - A **banana was under-estimated**.
  - Removing embodiment information from the prompt changed MAE by at most 0.034 N. — [arXiv HTML](https://arxiv.org/html/2603.08668)
- **VLM CoM estimates [V]**:
  - GPT-5 under-estimated the CoM shift caused by a dense metal insert: +4.0 cm vs. ≈ +6.0 cm, and in another case +0.34 vs. +0.6 on the normalised axis.
  - The spread of repeated samples gave poor uncertainty, because "the VLM can be confidently wrong"; self-reported σ was used instead.
  - VLM-only policy success was 4.76% for the top-weighted block. — [arXiv HTML v2](https://arxiv.org/html/2510.11689v2)
- **Relative judgements [V]**: InstructBLIP pairwise mass accuracy was 62.2% zero-shot and 80.0% after PhysObjects fine-tuning. — [arXiv HTML v4](https://arxiv.org/html/2309.02561v4)
- **LLM physical-attribute consistency [S]**: NEWTON (UW/NVIDIA, EMNLP 2023 Findings) has 160 K questions, 700+ objects and 8 attributes (elasticity, stiffness, smoothness, hardness, softness, brittleness, malleability, sharpness; **not weight**). GPT-4 shows "less consistency in object-attribute reasoning compared to humans (50% vs. 84%)". — [arXiv](https://arxiv.org/abs/2310.07018v1)
- **Food-weight estimation by VLMs [S]**: a 2026 bioRxiv benchmark of 10 VLMs on Nutrition5k reports weight MAE of 53.7–97.6 g and MAPE of 39.8–120.4%. All models increasingly **under-estimate** weight as portions get larger. — [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.07.26.740845v1.full)
- **Quantitative physics generally [S]**: QuantiPhy (Stanford) reports a consistent gap between VLMs' qualitative plausibility and their numerical correctness for size, velocity and acceleration. It does not cover mass. — [QuantiPhy](https://quantiphy.stanford.edu/)

### Inferences
- The direction of bias depends on the setup. Text-only LLMs and zero-shot force prompts over-estimate (DeliGrasp, Exp-Force). Food VLMs and Exp-Force's banana case under-estimate. NeRF2Physics under-estimated relative to PhysQuantAgent in one robot case.
- So a fixed safety factor cannot fix VLM mass priors. Calibration on the target category, or retrieval of measured examples as in Exp-Force, is needed.
- For a ~100–200 g banana, an absolute error of about 150 g (PhysCaP's VLM MAE on small objects) is about 100% relative error. That is enough on its own to explain both slip and bruising.
- No study I found evaluates VLM CoM estimates on elongated produce. The only quantitative evidence, Phys2Real, shows systematic under-estimation of a hidden or dense mass offset. That bias is less relevant to a homogeneous banana, but it would matter for a bunch of bananas or a banana with an attached stem section.

### Gaps
- I found no benchmark dedicated to VLM **centre-of-mass** estimation on real objects.
- I did not open PhysBench (ICLR 2025) or a 2025 physical-AI survey (arXiv 2510.04978, which has a "mass and rigidity estimation" category [S]) to extract mass-specific numbers. — [survey, S](https://arxiv.org/html/2510.04978v1)
- I could not confirm whether any of the 2026 arXiv works (Exp-Force, PhysQuantAgent, PhysCaP, ViTacPhys) has been accepted at a venue.
