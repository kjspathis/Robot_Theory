# Differentiable simulation, real2sim and learned world models for estimating mass and CoM: relevance to grasp planning (banana case)

Research notes compiled 18 Nov 2026. Scope: 2019 to Nov 2026. Tactile and F/T identification, VLM/language priors and grip-force control are out of scope and are only mentioned as boundary pointers.

Evidence labels used on every claim:
- **[V]**: verified from the primary source (arXiv abstract or HTML, project page, GitHub, or PDF) opened in this session.
- **[V-s]**: verified only from search-result excerpts of the primary page. The full paper was not opened.
- **[K]**: background knowledge that was not re-fetched in this session. Treat as unverified.
- **[I]**: my inference.

All 2026 arXiv ids the user cited were checked against arXiv: 2609.26292, 2607.13451 and 2602.19516 exist and match the cited titles and authors. A newly found 2026 paper, 2603.01151 (D-REX), was also checked.

---

## Q1. Per-paper assessment: does each method estimate mass and/or CoM, has it been or could it be used for grasp pose or force, and what would the banana case need?

### Takeaway
Of the 8 core papers and roughly 15 landscape items, only **ASID** identifies a mass distribution (the CoM along a rod) and uses it to choose **where to pick** an object on a real robot. **PIN-WM** identifies mass and inertia together, with no separate CoM, and only for pushing and flipping. **gradSim** identifies mass from video only when a known impulse is applied. **Denil** infers relative mass only in simulation. The rest either learn implicit dynamics (GNS, NeRD, V-JEPA 2, Dreamer 4, Cosmos), identify stiffness or damping of deformables (PhysTwin, PGRD, AdaptiGraph, SGA), discover equations (SINDy, Pixel2Phys, PhysGym, Science-Gym), or are benchmarks (RoboTwin-Phys, Physics-IQ). None of the 8 core papers does mass/CoM → grasp pose + grip force on a real robot.

### Cited Findings

**Core papers (P01–P08)**

- **P01 Denil et al., "Learning to Perform Physics Experiments via Deep RL"** (arXiv:1611.01843). The abstract says agents must "estimate properties such as mass and cohesion of objects" by interacting in a **simulated** environment. The arXiv page names no CoM, grasping or real robot, and lists no venue. ICLR 2017 is the user's citation, not confirmed on arXiv. — [V] [arXiv](https://arxiv.org/abs/1611.01843)
  - Relevance [I]: L4 active experimentation that infers mass (which block is heavier), not CoM. It is conceptually the ancestor of ASID's "probe to identify" loop and has no grasp use.

- **P02 ASID, "Active Exploration for System Identification in Robotic Manipulation"** (Memmel, Wagenmaker, Zhu, Yin, Fox, Gupta; arXiv:2404.12308, v1 Apr 2024). The arXiv page lists no venue; ICLR 2024 is the user's citation and was not confirmed there. Project page: weirdlabuw.github.io/asid. The arXiv comments list no code repository. — [V] [arXiv](https://arxiv.org/abs/2404.12308)
  - Method: the exploration policy maximizes Fisher information (A-optimal design: minimize the trace of the inverse FIM). It uses finite differences instead of simulator gradients, is trained with PPO in MuJoCo, and does system identification with REPS in simulation and CEM on the real robot. — [V] [arXiv HTML](https://arxiv.org/html/2404.12308)
  - **Rod balancing (sim + real):** the identified quantity is the rod's **mass distribution along its axis**, which sets its inertia. A Franka with a peg pushes the rod to excite it. The downstream task is to **pick the rod at a specific point along its axis and balance it on a perch**, using a pick-and-place primitive parameterized by the pick point. Real-robot result: ASID **6/9** (left 2/3, middle 1/3, right 3/3) against domain randomization **0/9**. The paper notes that "a center of mass near the middle of the rod causes ambiguities." Other tasks: sphere striking (rolling and tangential friction), articulation detection, and shuffleboard (sliding and torsional friction). — [V] [arXiv HTML](https://arxiv.org/html/2404.12308)
  - Relevance [I]: this is the **closest existing analogue to "estimate CoM → choose grasp location"** for an elongated object. A banana is a curved, elongated "rod" with a non-uniform 1-D mass distribution. Adapting ASID would need (a) a curved 3-D mass-distribution parameterization, (b) grip-force selection, which ASID does not do (it only picks the pick point), and (c) a fragility constraint on the pushing excitation.

- **P03 PIN-WM: Physics-INformed World Models for Non-Prehensile Manipulation** (Li, Zhao, Yu, Du, Zou, Hu, Xu; RSS 2025 per the arXiv comments; arXiv:2504.16693). End-to-end identification of a 3D rigid-body system from visual observations, using a Gaussian-splatting observation loss and differentiable physics. It needs only few-shot, task-agnostic interaction trajectories. Project: pinwm.github.io. — [V] [arXiv](https://arxiv.org/abs/2504.16693)
  - Parameters: θ = {**mass and inertia** (optimized together), restitution, friction}. **CoM is not mentioned.** Geometry is assumed known (mesh posed with FoundationPose), and robot dynamics are ignored. The paper calls system identification "inherently ill-posed" and, for fair comparison, estimates one parameter at a time with the others held at ground truth. Reported mass estimates are about 0.76 kg (push) and 1.19 kg (flip) against a 1.00 kg ground truth; the table column order was ambiguous to the fetch tool, so re-check before quoting. — [V] [arXiv HTML](https://arxiv.org/html/2504.16693)
  - Tasks: pushing a T-shape and poking a mug to flip it, so **non-prehensile only**. Grasping appears only as motivation. Real robot over 20 trials: push 75% (65% without the "digital cousins" component PADC), flip 65% (60%). On slippery glass: T-push 45%, cube push 40%, cube flip 60%, against ASID 5%, 0% and 5%. — [V] [arXiv HTML](https://arxiv.org/html/2504.16693)
  - Banana needs [I]: an explicit CoM offset parameter (a uniform-density inertia from the mesh would hide the banana's asymmetric mass), prehensile contact modelling (finger–peel friction, grasp torque), and a deformable or compliant contact model.

- **P04 PGRD, "Learning Physics-Guided Residual Dynamics for Deformable Object Simulation"** (Patel, K. Zhang, Pokkali, Lazebnik, Y. Li; arXiv:2607.13451, 15 Jul 2026; **CoRL 2026 Spotlight** per the project page). An optimizable spring-mass backbone plus a learned residual network (sliding-window transformer). Used for MPPI planning and 3DGS action-conditioned video prediction. — [V] [arXiv](https://arxiv.org/abs/2607.13451), [project](https://pgrd-robot.github.io/)
  - Parameters: the project page says the simulator's "stiffness, damping, and friction" are tuned by black-box optimization. **Mass and CoM are not mentioned.** Objects are deformables (ropes or cables, a plush "sloth" toy). Code: github.com/shivanshpatel35/pgrd. — [V] [project](https://pgrd-robot.github.io/)
  - Relevance [I]: it covers a banana's slight deformability (peel compliance) but not its mass or CoM. The residual-learning idea could absorb unmodelled mass asymmetry implicitly, but not in an interpretable form usable for choosing a grasp.

- **P05 GNS, "Learning to Simulate Complex Physics with Graph Networks"** (Sanchez-Gonzalez et al., ICML 2020, arXiv:2002.09405). A learned particle simulator with implicit dynamics and no explicit physical parameters. — [K] [arXiv](https://arxiv.org/abs/2002.09405)
  - Relevance [I]: none for explicit mass/CoM. It could only represent mass asymmetry implicitly if trained on such data.

- **P06 NeRD, "Neural Robot Dynamics"** (Xu, Heiden, Akinola, Fox, Macklin, Narang; arXiv:2508.15755, Aug 2025). The arXiv page lists no venue; CoRL 2025 is the user's citation, and only a figure filename in the HTML contains "corl". Project: neural-robot-dynamics.github.io; no code repository is linked. — [V] [arXiv](https://arxiv.org/abs/2508.15755), [HTML](https://arxiv.org/html/2508.15755)
  - It is **robot-centric**: the inputs are robot state, contact events and joint torques in the robot base frame, and there is **no explicit object mass or CoM input**. Systems: Cartpole, Double Pendulum, Ant, Franka (reach), ANYmal, Cube Toss. Real-world fine-tuning on 400 ContactNets cube-toss trajectories gives position/orientation error 0.018 m / 0.266 rad, against 0.036 m / 0.383 rad for the Warp simulator. The authors list partial observability of real data as future work. — [V] [HTML](https://arxiv.org/html/2508.15755)
  - Relevance [I]: not a mass/CoM estimator. A held object's mass and CoM would at best be folded into the "robot + payload" dynamics.

- **P07 SINDy** (Brunton, Proctor, Kutz, PNAS 2016). Sparse regression over a function library to discover the form of dynamics equations. — [K] [PNAS](https://www.pnas.org/doi/10.1073/pnas.1517384113)
  - Relevance [I]: in principle it could recover a rigid body's equations, but it has no notion of object geometry, contact or grasp. It does not apply to banana grasping.

- **P08 SGA, "LLM and Simulation as Bilevel Optimizers"** (Ma, Wang, Guo, Sun, Tenenbaum, Rus, Gan, Matusik; ICML 2024; arXiv:2405.09783). The LLM proposes the discrete or symbolic structure (constitutive laws, molecules), and the differentiable simulator optimizes continuous physical parameters. **No robotics, mass or CoM content.** No code is listed on arXiv. — [V] [arXiv](https://arxiv.org/abs/2405.09783)

**Landscape items**

- **PhysTwin** (Jiang et al., ICCV 2025, arXiv:2503.17973). Optimizes **spring stiffness (homogeneous first, then dense per-spring), collision parameters and damping**, plus topology. The equations use a per-node mass m_i, but the text does not say mass is estimated. Objects: ropes, stuffed animals, cloth and delivery packages (22 scenarios) with human-hand interactions. Applications include robot teleoperation and model-based planning (rope, cloth); no grasp planning. Code: github.com/Jianghanxiao/PhysTwin. — [V] [arXiv HTML](https://arxiv.org/html/2503.17973), [project](https://jianghanxiao.github.io/phystwin-web/)
  - Banana [I]: useful for peel or flesh compliance, but mass and CoM are not identified. A spring-mass model with per-node masses could, in principle, encode non-uniform density if node masses were made learnable together with a known applied force.

- **AdaptiGraph** (K. Zhang, B. Li, Hauser, Y. Li; **RSS 2024** per the project page; arXiv:2407.07889). A property-conditioned GNN with **online inverse optimization** of physical property variables from interaction. Properties: stiffness (rope, cloth), granular size, and **center of pressure** (rigid boxes). Tasks: box pushing, rope straightening, granular gathering, cloth relocating. No grasping. Code: github.com/Boey-li/AdaptiGraph. — [V] [arXiv](https://arxiv.org/abs/2407.07889), [project](https://robopil.github.io/adaptigraph/)
  - Relevance [I]: center of pressure is the planar-pushing analogue of CoM, since it depends on how weight is distributed over the support. It is the nearest learned-dynamics method that adapts a mass-distribution-like latent online, but only for pushing.

- **gradSim** (Jatavallabhula et al., ICLR 2021, arXiv:2104.02646). Differentiable simulation plus rendering estimates mass, friction and elasticity from video. **For rigid-body mass the authors "apply a known impulse to the object."** Mass MAE is 2.36e-5 kg (sim). Other experiments cover friction/elasticity, cloth, and visuomotor control (walker, FEM, cloth). Project: gradsim.github.io. — [V] [arXiv](https://arxiv.org/abs/2104.02646), [ar5iv](https://ar5iv.labs.arxiv.org/html/2104.02646)
  - Relevance [I]: synthetic only and no CoM, but it states the key precondition for identifying mass from video: a known force input.

- **BayesSim** (Ramos, Possas, Fox; RSS 2019; arXiv:1906.01728). Likelihood-free inference that gives a **posterior** over simulation parameters from real trajectories. The arXiv page does not list which parameters or tasks. Code: github.com/rafaelpossas/bayes_sim. — [V] [arXiv](https://arxiv.org/abs/1906.01728)
  - Relevance [I]: a posterior over mass and CoM is exactly what robust grasp selection would need, for example choosing the grasp that is feasible over the whole CoM posterior. I found no BayesSim-family paper applied to grasping in this session.

- **PhysGym** (Chen, Piękos, Ostaszewski, Laakom, Schmidhuber; arXiv:2507.15550). Benchmarks LLM agents doing interactive physics-law discovery under controlled priors. No robotics, mass or CoM. The arXiv page does not confirm a venue (the user cites NeurIPS 2025 D&B). — [V] [arXiv](https://arxiv.org/abs/2507.15550)

- **Science-Gym** (Cerrato et al., Springer *Machine Learning* vol. 115, DOI 10.1007/s10994-025-06914-X). An equation-discovery testbed with Gym bindings where the agent designs experiments. No robotics component was confirmed. Do not confuse it with **SciGym** (Duan et al., NeurIPS 2025 D&B, systems biology). — [V-s] [Crossref](https://api.crossref.org/works/10.1007%2FS10994-025-06914-X), [SciGym](https://h4duan.github.io/scigym-benchmark)

- **RoboTwin-Phys** (J. Zhang, F. Ye, M. Yang et al.; arXiv:2609.26292, 22 Sep 2026). A technical report with no venue and no code URL. It varies 13 physical attributes, **including object mass and center of mass**, on the 50-task bimanual RoboTwin-2.0 platform. See Q4 for the numbers. — [V] [arXiv](https://arxiv.org/abs/2609.26292), [HTML](https://arxiv.org/html/2609.26292v1)

- **Physics-IQ** (Motamed, Culp, Swersky, Jaini, Geirhos; arXiv:2501.09038). Physical understanding of video generative models is "severely limited, and unrelated to visual realism." The README does not mention mass or CoM scenarios. See Q4. — [V] [arXiv](https://arxiv.org/abs/2501.09038), [GitHub](https://github.com/google-deepmind/physics-IQ-benchmark)

- **Pixel2Phys** (R. Li et al.; **CVPR 2026** per the arXiv comments; arXiv:2602.19516, 23 Feb 2026). A multi-agent MLLM framework that distils governing equations from raw video. No parameters (mass, CoM) are named in the abstract, there are no robot experiments, and no code is listed. — [V] [arXiv](https://arxiv.org/abs/2602.19516)

- **LLMPhy** (Cherian, Corcodel, Jain, Romeres, MERL; arXiv:2411.08027). The title is now "Parameter-Identifiable Physical Reasoning Combining LLMs and Physics Engines"; **AISTATS 2026** per arXiv (v3 Apr 2026). The LLM plus a physics engine builds digital twins and estimates physical parameters ("mass and friction" are named as examples) from reconstruction error. No robot or grasping experiments are reported. Project: merl.com/research/highlights/LLMPhy. — [V] [arXiv](https://arxiv.org/abs/2411.08027)

- **V-JEPA 2** (Assran, Bardes et al.; arXiv:2506.09985). V-JEPA 2-AC is post-trained on fewer than 62 h of unlabeled DROID robot video and deployed zero-shot on Franka arms in two labs for pick-and-place with image-goal planning. The abstract says nothing about estimating or conditioning on object mass or physical properties. — [V] [arXiv](https://arxiv.org/abs/2506.09985)

- **Dreamer 4** (Hafner, Yan, Lillicrap; arXiv:2509.24527). "Training Agents Inside of Scalable World Models." Evaluated in **Minecraft** (diamonds from offline data). No robot experiments and no physical parameters. — [V] [arXiv](https://arxiv.org/abs/2509.24527)

- **Cosmos-Predict2.5** (NVIDIA; arXiv:2511.00062). "World Simulation with Video Foundation Models for Physical AI." Flow-based Text/Image/Video2World, 2B and 14B sizes, about 200M curated clips, open weights under the NVIDIA Open Model License. No explicit physical-parameter estimation was reported in the excerpts. — [V-s] [arXiv](https://arxiv.org/abs/2511.00062v1)

- **NVIDIA Newton**. A GPU physics engine built on NVIDIA Warp with MuJoCo Warp as its primary backend. It was initiated by Disney Research, Google DeepMind and NVIDIA and is now a Linux Foundation project. **Differentiability is a core emphasis**: DiffSim examples include ball, cloth, drone, spring cage, soft body and quadruped. It supports rigid, cloth, MPM and VBD content and is licensed Apache-2.0. The README lists **no system-identification example**. — [V] [GitHub](https://github.com/newton-physics/newton)

### Inferences
- [I] Mapped onto the user's four levels, only L1 (parameters of a known law) and L4 (active experimentation) methods give an interpretable mass or CoM that a grasp planner can use. L2 implicit models (GNS, NeRD, V-JEPA 2, Dreamer 4, Cosmos) can at best absorb mass effects in latent form, and L3 discovery methods (SINDy, Pixel2Phys, SGA, PhysGym) target equation form and are irrelevant to the banana grasp.
- [I] For the banana, the minimal parameterization a grasp planner needs is {total mass m, 3-D CoM offset c relative to the mesh frame, friction μ between finger pads and peel, and a compliance or maximum-pressure limit}. Inertia matters only for fast transport. Identifying c requires non-uniform density, but every rigid-body method here except ASID (rod mass distribution), Song & Boularias (per-cell mass grid, Q3) and Pfaff et al. (CoM from joint torques, Q3) computes CoM from geometry under uniform density.
- [I] A banana's curvature means its CoM can lie on the concave side, close to or even outside the fruit body for a strongly curved fruit. "Grasp at the CoM" is then not geometrically available, and the planner must pick the grasp axis that passes closest to c and set grip force for the resulting gravity torque. This makes accurate CoM more important than accurate mass.

### Gaps
- I could not confirm the venue of Denil (ICLR 2017), ASID (ICLR 2024), NeRD (CoRL 2025) or PhysGym (NeurIPS 2025 D&B) from the arXiv pages. The arXiv pages list none, so these remain the user's citations.
- GNS and SINDy were not re-fetched [K].
- I did not verify which parameters BayesSim's original experiments infer (masses, lengths?); the arXiv abstract does not list them.
- Cosmos-Predict2.5 details come from search excerpts only.

---

## Q2. Which methods recover CoM (not just total mass), and under what excitation and observations is CoM identifiable?

### Takeaway
Only a handful of methods treat CoM or mass distribution as a free parameter: ASID (rod mass distribution), Song & Boularias (per-cell mass grid), Zhu et al. RA-L 2025 (CoM, but no reported CoM accuracy), Pfaff et al. (CoM error 2.15% sim / 6.33% real), Phys2Real (CoM for pushing), and AdaptiGraph's center of pressure. Identifiability theory is clear: **from motion alone, with no known external force, only ratios (I/m, F/m) are identifiable, so absolute mass is not. Known applied forces decouple them.** CoM needs excitation that makes the gravity or contact torque depend on it, such as rotation, pushing at off-centre points, or several orientations. ASID reports that a near-centre CoM is ambiguous.

### Cited Findings
- **Identifiability theory, kinematics only.** Fazeli, Tedrake and Rodriguez, "Identifiability Analysis of Planar Rigid-Body Frictional Contact": "without the application of known external forces, the identifiable set of parameters remains coupled, i.e., the ratio of mass moment of inertia to mass and the ratio of contact forces to the mass," while "known external forces can lead to decoupling and identifiability of mass, mass moment of inertia, and normal and tangential contact forces." With external forces (excluding gravity) set to zero, "the only identifiable parameter is m/I." The venue was not confirmed from the fetched PDF text. — [V] [PDF](https://groups.csail.mit.edu/robotics-center/public_papers/Fazeli17.pdf)
- **Structural identifiability of inertial parameters.** Wensing, Niemeyer and Slotine, "A Geometric Characterization of Observability in Inertial Parameter Identification" (arXiv:1711.03896). It gives an O(N) algorithm that finds the structurally unidentifiable parameter combinations ("inertial transfers across joints"). Its analysis assumes infinite data over the full state space and gives no practical excitation conditions for finite data. In its two-link example the first moments (the CoM terms) are identifiable because they affect joint torque in configuration-dependent ways. — [V] [ar5iv](https://ar5iv.labs.arxiv.org/html/1711.03896)
- **Video-based methods sidestep the m/F ambiguity with known forces.** gradSim applies a "known impulse" for its mass experiments. D-REX identifies mass from a push-down interaction where "the known robot contact force" drives the object. Zhu et al. (RA-L 2025) use an F/T sensor on the pusher. — [V] [gradSim ar5iv](https://ar5iv.labs.arxiv.org/html/2104.02646), [D-REX HTML](https://arxiv.org/html/2603.01151v1), [Zhu et al. HTML](https://arxiv.org/html/2412.00259v4)
- **ASID: CoM ambiguity near the centre.** The rod-balancing paper notes that a CoM near the middle of the rod causes ambiguities that hurt identification. Its real-robot "middle" case succeeded 1/3, against 2/3 (left) and 3/3 (right). Excitation was pushing the rod in x and y with a peg, chosen by Fisher-information maximization. — [V] [arXiv HTML](https://arxiv.org/html/2404.12308)
- **Song & Boularias, "Learning to Slide Unknown Objects with Differentiable Physics Simulations"** (RSS 2020; also arXiv:2005.05410, "Identifying Mechanical Models through Differentiable Simulations"). The object is split into a **regular grid of cells, each with its own mass and friction coefficient**, identified by analytical gradients through a differentiable planar-pushing engine (extending de Avila Belbute-Peres & Kolter 2017). Real-robot experiments identify heterogeneous objects from a small number of pushes, and the identified model then optimizes a pushing policy. The authors contrast this with prior friction-ID work that "assume[s] that the mass distribution is known or irrelevant in a quasi-static regime." An RSS reviewer questioned how fine the grid can be. — [V-s] [RSS16 p099](https://www.roboticsproceedings.org/rss16/p099.html), [arXiv](https://arxiv.org/abs/2005.05410v1)
- **Zhu, Xiang, Dollar, Pan, "One-Shot Real-to-Sim via End-to-End Differentiable Simulation and Rendering"** (IEEE RA-L 2025; arXiv:2412.00259). From a **single robot pushing episode** it jointly optimizes point-based shape, appearance, **mass, friction, CoM and diagonal rotational inertia**. **CoM is initialized at the geometric centre, and no CoM error is reported.** Sensing: overhead RGB-D plus masks, end-effector pose, and an F/T sensor on the pusher. Real setup: UR5e + ATI Gamma + RealSense, YCB drill, sugar and mustard. Real mass error 0.186 kg; sim mass error 0.0728 kg. Limitations: needs GT masks, about 15 min per optimization (not online), and rotation of cylindrical objects is poorly identified. — [V] [arXiv](https://arxiv.org/abs/2412.00259), [HTML](https://arxiv.org/html/2412.00259v4)
- **Pfaff, Fu, Binagia, Isola, Tedrake, "Scalable Real2Sim: Physics-Aware Asset Generation via Robotic Pick-and-Place Setups"** (arXiv:2503.00370, Mar 2025). The robot is identified first, then re-identified with the object grasped; the object's 10 inertial parameters are the difference, under a pseudo-inertia (physical-consistency) SDP constraint. The excitation trajectory is a Fourier series optimized for condition number plus E-optimality (augmented-Lagrangian solver in Drake). Hardware: KUKA iiwa 7 with **joint-torque sensing** and a Schunk WSG-50 gripper. Accuracy in sim (24 trials): **mass 1.34%, CoM 2.15%, inertia 42.35%** error. Real 3D-printed mustard bottle (427.1 g): **mass 1.23%, CoM 6.33%, inertia 358.6%**. It assumes a rigid object and a rigid grasp, with slip left as future work. Code: github.com/nepfaff/scalable-real2sim. — [V] [arXiv HTML](https://arxiv.org/html/2503.00370v2)
- **Phys2Real** (Wang, Tian, Swann, Shorinwa, Wu, Schwager; arXiv:2510.11689; **ICRA 2026**). The policy is conditioned on an interpretable **CoM**. A VLM prior is fused, with uncertainty, with online interactive adaptation; 3DGS is used for geometry. Tasks: T-block pushing with a shifted CoM (movable metal weight) and pushing a hammer with off-centre mass, on an xArm with motion capture for poses. Results against domain randomization: bottom-weighted T-block **100% vs 79%**, top-weighted **57% vs 23%**, hammer 15% faster. The authors' ablation says both VLM and interaction information are needed. — [V-s] [arXiv](https://arxiv.org/abs/2510.11689), [Stanford MSL](https://msl.stanford.edu/bibliography/wang2026phys2real.html)
- **Chen et al., "Learning Object Properties Using Robot Proprioception via Differentiable Robot-Object Interaction"** (arXiv:2410.03920). Estimates **mass and elastic modulus** using **joint position (encoder) data only**, through differentiable simulation of robot–object interaction. No CoM is mentioned. — [V] [arXiv](https://arxiv.org/abs/2410.03920)
- **D-REX** computes CoM and inertia from geometry by formula, assigning mass uniformly to the particles. **Mass is "the sole learnable physical parameter."** — [V] [arXiv HTML](https://arxiv.org/html/2603.01151v1)
- **PIN-WM** optimizes mass and inertia jointly with no CoM parameter. — [V] [arXiv HTML](https://arxiv.org/html/2504.16693)

### Inferences
- [I] **From purely kinematic video of a banana that is not pushed by a known force, absolute mass is not identifiable.** By Fazeli et al., only ratios are. Gravity alone does not help: free fall is mass-independent, and the contact-force/mass ratio stays coupled. Video gives mass only when a known or measured force enters: robot joint torques (Pfaff), commanded or measured contact force (D-REX, Zhu), a known impulse (gradSim), or a strong prior (VLM or image2mass-style, out of scope here).
- [I] **The CoM is more identifiable from kinematics than mass**, because the CoM location shapes the *motion* (how a pushed or tilted object rotates), not just its scale. ASID and Song & Boularias identify mass distribution essentially from rotational response to off-centre pushes, but only as relative mass per cell or per segment, with total mass fixed or known. For a banana this points to an L4 excitation strategy: push or tilt near each end, or lift slightly and watch which way it rotates in a loose grasp. The direction and rate of rotation reveal CoM placement without needing total mass.
- [I] When the object is held statically (gravity only), the CoM is observable only through the gravity torque about the grasp. The component of the CoM along the gravity direction cannot be seen from a single orientation, so at least two non-parallel orientations are needed for all three components. This follows from standard rigid-body statics (torque = r × mg). A related sensor-calibration source reports the regressor reaching full rank only with three or more poses. I did not find a peer-reviewed statement of this for free objects in this session. — related: [USPTO patent excerpt via search](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12544921)
- [I] ASID's "middle CoM is ambiguous" finding applies directly to bananas. A ripe banana's CoM is near the middle and roughly on the inner arc. Small asymmetries (stem end, ripeness, a bruised side) are the hardest to identify, and they are exactly what shifts the optimal grasp and the torque the fingers must resist.
- [I] Methods that compute CoM from geometry (D-REX, PIN-WM, PhysTwin by default) will systematically miss banana non-uniformity: the dense stem and pedicel end, peel against flesh, and flesh density changing with ripeness. This is plausibly the failure mode the user saw.

### Gaps
- I found no paper that reports CoM accuracy from **video only** (no torque or F/T) for a real object. Zhu et al. optimize CoM but report no CoM error.
- I found no identifiability analysis specific to **3-D CoM from vision with a parallel-jaw grasp** (for example, the observability of a CoM offset from in-grasp rotation). This looks unaddressed.
- The Phys2Real numbers come from search excerpts of arXiv and project pages; the full paper was not opened.

---

## Q3. Additional grasp-relevant work (2022–Nov 2026), and has anyone closed the loop: identify mass/CoM → plan grasp pose and grip force → real-robot result?

### Takeaway
**Partially.** **D-REX (ICLR 2026)** closes mass → grip force → real dexterous grasping: grip force f̂ = m·g/n_active, with clear gains on lighter objects. It does **not** estimate CoM, since density is uniform. **ASID (2024)** closes CoM or mass distribution → pick location → real robot (6/9 vs 0/9), but sets no grip force. Pfaff et al. identify mass, CoM and inertia by grasping but do not evaluate downstream grasping. Every other diffsim or real2sim method that identifies mass or CoM does so for **pushing**. **I found no paper that identifies CoM from video or interaction and then selects both grasp pose and grip force on a real robot.** That is the open gap the banana problem sits in.

### Cited Findings
- **D-REX: Differentiable Real-to-Sim-to-Real Engine for Learning Dexterous Grasping** (Lou, M. Zhang, … Y. Wang, D. Seita; **ICLR 2026**; arXiv:2603.01151). A Gaussian-splat reconstruction feeds a differentiable physics engine for **end-to-end mass identification** from real visual observations and robot control signals. Grasp policies are learned from human demonstrations, conditioned on the identified mass, with position plus force control. Project and code link: louhz.github.io/drex.github.io (stated in the abstract). — [V] [arXiv](https://arxiv.org/abs/2603.01151), [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ca09b375e8e2b2c789698c079a9fc51c-Abstract-Conference.html)
  - Mass-ID accuracy (identified / GT): U 110/125 g (12.0%), A 145/134 g (9.0%), Lego 53/59 g (8.6%), Domino 117/106 g (9.3%), Cookie 200/210 g (4.8%), Ketchup 667/726 g (8.1%). Density replicas: 95/82, 129/125, 207/218 g. — [V] [HTML](https://arxiv.org/html/2603.01151v1)
  - Use of mass: the policy outputs 16 hand joint positions, 2 contact values and the force term **f̂ = m·g / n_active**. The grasp pose comes from transferred human demos, **not from a mass or CoM analysis**. Sim train/eval density cross-table: diagonal 75%, 80%, 95%; off-diagonal 15–40%. — [V] [HTML](https://arxiv.org/html/2603.01151v1)
  - Hardware: Allegro hand for identification, **LEAP hand for grasping, with force regulated through actuator current limits**, a Franka Panda, a RealSense D435i and FoundationPose tracking. Real "Symbol Y" mass variants, 10 trials each: **D-REX 9/10 (117 g), 10/10 (206 g), 9/10 (324 g) vs CrossDex 4/10, 7/10, 9/10**. The baselines (DexGraspNet 2.0, Human2Sim2Robot) were trained around 0.1 kg and fail on heavy items (Spam, Ketchup, Nutella); no exact rates appear in the text. — [V] [HTML appendix](https://arxiv.org/html/2603.01151v1)
  - Stated limitation: "currently only supports rigid-body dynamics and relies solely on mass as the primary learnable parameter." CoM and inertia are computed from geometry under a uniform mass assignment. — [V] [HTML](https://arxiv.org/html/2603.01151v1)
  - A related earlier OpenReview submission, **"DREAM: Differentiable Real-to-Sim-to-Real Engine for Learning Robotic Manipulation"**, appears in search results; I did not open it. — [V-s] [OpenReview](https://openreview.net/forum?id=S0FmCZ6by5)
- **ASID** (above): identified rod mass distribution → pick point → balance on perch, **real 6/9 vs DR 0/9**. — [V] [arXiv HTML](https://arxiv.org/html/2404.12308)
- **Pfaff et al., Scalable Real2Sim** (above): grasps chosen by antipodal quality for scanning. The identified model is **not evaluated for grasp planning or manipulation control**; sim rollouts are shown only qualitatively. — [V] [arXiv HTML](https://arxiv.org/html/2503.00370v2)
- **Pushing-only closed loops** (identify → plan → real robot): Song & Boularias RSS 2020 (mass/friction grid → push policy) [V-s] [RSS](https://www.roboticsproceedings.org/rss16/p099.html); PIN-WM RSS 2025 (mass, inertia, friction → push/flip) [V] [HTML](https://arxiv.org/html/2504.16693); Zhu et al. RA-L 2025 (one-shot real2sim → pushing) [V] [HTML](https://arxiv.org/html/2412.00259v4); Phys2Real ICRA 2026 (CoM → pushing) [V-s] [arXiv](https://arxiv.org/abs/2510.11689); AdaptiGraph RSS 2024 (center of pressure → box pushing) [V] [project](https://robopil.github.io/adaptigraph/).
- **Gaussian-splatting real2sim without parameter ID** (geometry or rendering only): SplatSim, RL-GSBridge, and Robo-GS. Robo-GS argues that mass and friction matter for manipulation. — [V-s] [Robo-GS](https://arxiv.org/html/2408.14873v1), [RL-GSBridge](https://arxiv.org/pdf/2409.20291)
- **Boundary pointers** (out of scope: F/T or tactile; covered by other researchers):
  - "Center-of-Mass-based Robust Grasp Pose Adaptation Using RGBD Camera and Force/Torque Sensing" (arXiv:2205.01048) estimates CoM from wrist F/T plus RGB-D and adapts the grasp pose. It is limited to **rod-like objects**, which is relevant to the elongated banana. — [V-s] [arXiv](https://arxiv.org/pdf/2205.01048)
  - U-GRAPH, "Learning to Double Guess: An Active Perception Approach for Estimating the CoM of Arbitrary Objects" (Jin, Mo, Yuan; ICRA 2025; arXiv:2502.02663). A Bayesian NN guides multiple haptic interactions for CoM. — [V] [arXiv](https://arxiv.org/abs/2502.02663)
  - "Enhancing Regrasping Efficiency Using Prior Grasping Perceptions with Soft Fingertips" (arXiv:2503.11057) includes **banana** trials. Per search excerpts, the required grip force rises with distance of the grasp from the CoM, and a banana's internal juice can shift its CoM, which degrades force prediction. Not opened in full. — [V-s] [arXiv](https://arxiv.org/pdf/2503.11057)

### Inferences
- [I] The two halves of the user's problem have been solved separately, never together. Mass → grip force is shown by D-REX (uniform density, dexterous hand, real). CoM → grasp location is shown by ASID (simulation-identified rod, real, no force) and by F/T-based work (2205.01048). A banana-grasping contribution could combine them: an ASID-style Fisher-information probe (push or tilt the banana at both ends) feeding a D-REX-style differentiable GS engine with a **per-segment density field** (Song & Boularias grid generalized to 3-D along the banana's medial curve), then choosing the grasp axis nearest the CoM and setting f̂ = m·g·(1 + lever-arm torque term)/(μ·n_contacts) under a peel-pressure cap.
- [I] D-REX's force law f̂ = m·g/n_active ignores the gravity **torque** from a CoM offset. For an elongated, off-centre-grasped banana, the torque term usually dominates the required grip force (it is the main cause of in-grasp rotation and slip). This is likely why a mass-only estimate is insufficient for bananas even when mass is right.
- [I] The identification excitation must respect fragility. ASID and PIN-WM use pushes or pokes that could bruise a banana. Gentle tilting or a loose "pinch-and-watch-rotation" grasp is the safer L4 probe.

### Gaps
- I found no 2022–2026 paper in this family that identifies mass/CoM **for a deformable, non-uniform fruit** and grasps it. I also found no work that identifies a **CoM offset and uses it to set grip force** (torque-aware force) with a vision-only or diffsim pipeline.
- The D-REX per-object real-world success rates against DexGraspNet 2.0 and Human2Sim2Robot are in a figure (Fig. 7) whose values I could not read.
- The search was not exhaustive for late-2026 (Sep–Nov) arXiv preprints. A targeted arXiv listing search for "inertial parameters" + "grasp" in 2026 would be a worthwhile follow-up.

---

## Q4. What do world-model and video-model benchmarks say about sensitivity to physical properties, and where do these methods fail? (verified numbers)

### Takeaway
RoboTwin-Phys (Sep 2026) is the most direct evidence. Five strong WAMs/VLAs lose **45–55 percentage points (about 52–59% relative)** of success when 13 physical attributes, including mass (0.125–4x) and CoM (±1.5 cm), are randomized jointly. **The paper has no per-attribute ablation, so the drop cannot be attributed to mass or CoM specifically.** Physics-IQ (Jan 2025) found physical understanding "severely limited, and unrelated to visual realism" (scores 10–29.5% for the original model set). Its live leaderboard now shows 42–66% for 2026 models. IntPhys 2 finds most models at chance (50%).

### Cited Findings
- **RoboTwin-Phys Table 1** (success %, columns = Clean / Official Random (visual and layout) / Physical Random). The drop columns are my arithmetic from the paper's values. — [V] [arXiv HTML](https://arxiv.org/html/2609.26292v1)

  | Model | Clean | Official Random | Physical Random | Abs. drop (Official→Physical) | Rel. drop |
  |---|---|---|---|---|---|
  | Fast-WAM | 91.88 | 91.78 | 44.24 | 47.54 | 51.8% |
  | Motus | 88.66 | 87.02 | 39.60 | 47.42 | 54.5% |
  | FACT | 88.40 | 86.60 | 39.14 | 47.46 | 54.8% |
  | π0.5 | 82.74 | 76.76 | 31.60 | 45.16 | 58.8% |
  | Galaxea-VLA | 93.70 | 92.80 | 37.82 | 54.98 | 59.2% |

  - Randomized attributes (Appendix A): object **mass** (scale 0.125x–4x, inertia scaled accordingly), **center of mass** (offset −1.5 to +1.5 cm per axis), friction (0.01–1.25), joint damping (objects and arm/gripper), restitution, geometry scale, table tilt, table height, **external force**, and camera distance/angle. The paper says 13, but the appendix table has 11 rows. CoM ranges were narrowed to ±2 mm for some tasks (beat_block_hammer, grab_roller). — [V] [arXiv HTML](https://arxiv.org/html/2609.26292v1)
  - **No per-attribute ablation**: only Clean, Official Random, and Physical Random with all attributes together are evaluated. It is built on the 50-task bimanual RoboTwin-2.0. The worst tasks include beat_block_hammer, move_stapler_pad, pick_diverse_bottles, place_can_basket and put_bottles_dustbin. The authors *suggest* that tasks depending on contact dynamics, stability, mass distribution or articulation are most stressed, but they do not verify this per attribute. The paper says models are "highly sensitive to changes in the physical conditions governing interaction." It does **not** literally say models "ignore" physical properties. It releases more than 5,000 demos with ground-truth physical parameters; there is no code URL and no venue. — [V] [arXiv](https://arxiv.org/abs/2609.26292), [HTML](https://arxiv.org/html/2609.26292v1)
- **Physics-IQ** (Motamed et al., arXiv:2501.09038, v3 Feb 2025). Across Sora, Runway, Pika, Lumiere, SVD and VideoPoet, physical understanding is "severely limited, and unrelated to visual realism"; "visual realism does not imply physical understanding." — [V] [arXiv](https://arxiv.org/abs/2501.09038)
  - Leaderboard as of this session (Physics-IQ Original; upper bound "100.0%" equals physical variance): Sora 10.0, Pika 13.0, SVD 14.8, Lumiere i2v 19.0 / v2v 23.0, VideoPoet i2v 20.3 / **v2v 29.5** (the best of the original paper's models), Runway Gen 3 22.8. Newer entries: Sora2 42.3, Cosmos3-Super i2v 43.8, Cosmos3-Super + WMReward (best-of-N) 63.4, Magi-1 + GeoPhys (BoN) 64.5. On the recommended "Physics-IQ Verified" variant: Odyssey-3 Pro 66.10, Cosmos3-Super 55.10, Veo 3.1 Fast 29.96, Veo 3.1 Lite 31.83. Categories include collisions, fluid dynamics, gravity, material properties, light/shadows and magnetism. The README does **not** mention mass or CoM scenarios. — [V] [GitHub](https://github.com/google-deepmind/physics-IQ-benchmark)
- **IntPhys 2** (Bordes, Garrido, Kao, Williams, Rabbat, Dupoux; arXiv:2506.09849, Jun 2025). "Most models performing at chance levels (50%)" on permanence, immutability, spatio-temporal continuity and solidity, while humans reach "near-perfect accuracy." The abstract does not break results down by model. — [V] [arXiv](https://arxiv.org/abs/2506.09849)
- **Physion++** (Tung, Ding et al., NeurIPS 2023; arXiv:2306.15668). Nine scenarios where prediction requires inferring latent mass, friction, elasticity or deformability (for example Mass-Waterpush and Mass-Dominoes). Models trained on standard data "do not spontaneously learn to make inferences about latent properties"; object-centric models do better. A secondary summary puts most models at about 50–55% against much higher human accuracy, which I did not verify. — [V-s] [arXiv](https://arxiv.org/pdf/2306.15668), [NeurIPS](https://neurips.cc/virtual/2023/poster/73698)
- **Failure modes inside the identification methods themselves:**
  - PIN-WM calls system ID "inherently ill-posed" and identifies one parameter at a time with the others at ground truth. — [V] [HTML](https://arxiv.org/html/2504.16693)
  - Pfaff et al.: inertia errors of 42% (sim) and 359% (real) even when mass and CoM are good; a rigid grasp is assumed. — [V] [HTML](https://arxiv.org/html/2503.00370v2)
  - Zhu et al.: 0.186 kg real mass error on YCB objects, about 15 min per optimization, cylindrical rotation poorly identified. — [V] [HTML](https://arxiv.org/html/2412.00259v4)
  - ASID: near-centre CoM is ambiguous. — [V] [HTML](https://arxiv.org/html/2404.12308)
  - NeRD: real-world fine-tuning assumes full state; partial observability is listed as future work. — [V] [HTML](https://arxiv.org/html/2508.15755)
  - D-REX: rigid body and mass only; needs no human interaction in the scene after real-to-sim. — [V] [HTML](https://arxiv.org/html/2603.01151v1)

### Inferences
- [I] The RoboTwin-Phys gap is not evidence that models are blind to mass or CoM in particular. The 13 attributes include external forces, table tilt and camera changes, and the CoM range (±1.5 cm, ±2 mm on hammer and roller tasks) is small relative to a banana (CoM uncertainty along a roughly 18–20 cm fruit is on the centimetre scale). Quote the table as "joint physical randomization," not as a mass/CoM ablation. A per-attribute ablation on RoboTwin-Phys (mass only, CoM only) would be a cheap, publishable diagnostic.
- [I] Taken together (Physics-IQ, IntPhys 2, Physion++, RoboTwin-Phys), implicit L2 world models trained on passive video do not reliably encode latent mass or mass distribution. This matches Fazeli et al.'s identifiability result: passive kinematics underdetermine mass. Expecting a video world model to give a banana's weight is ill-posed unless it sees force or contact signals or interacts.
- [I] Physics-IQ's improvement from about 30% (2025) to about 64–66% (2026, often with best-of-N reward selection) shows fast progress in visual plausibility of physics. Because no mass or CoM scenario is listed, it says nothing direct about inertial-property inference.

### Gaps
- RoboTwin-Phys gives no per-attribute numbers and does not name its simulator beyond RoboTwin-2.0. Whether mass/CoM randomization alone causes a large drop is unknown.
- I could not verify the V-JEPA 2 per-model scores on IntPhys 2 or other physics benchmarks (the abstracts do not give them).
- Physion++ per-model numbers come from a secondary summary only.

---

## Q5. Which methods have public code?

### Takeaway
Public code was verified for: Scalable Real2Sim (Pfaff), PhysTwin, AdaptiGraph, PGRD, BayesSim, Physics-IQ, Newton, Cosmos-Predict2.5, and D-REX (code link stated in the abstract). Several key methods list only a project page (ASID, PIN-WM, NeRD, gradSim, Zhu et al., Phys2Real), and RoboTwin-Phys, Pixel2Phys, SGA and PhysGym list no code on arXiv.

### Cited Findings
| Method | Mass? | CoM? | Grasp use? | Code / project (as verified) |
|---|---|---|---|---|
| Scalable Real2Sim (Pfaff 2025) | yes (1.2–1.3% err) | **yes** (2.2% sim / 6.3% real) | grasps to identify; no downstream grasp eval | [github.com/nepfaff/scalable-real2sim](https://github.com/nepfaff/scalable-real2sim) [V] |
| D-REX (ICLR 2026) | **yes** (4.8–12% err) | no (uniform) | **yes: grip force = m·g/n, real LEAP hand** | [louhz.github.io/drex.github.io](https://arxiv.org/abs/2603.01151), per the abstract [V] |
| ASID (2024) | via mass distribution | **yes (rod)** | **pick point, real 6/9** | [weirdlabuw.github.io/asid](https://weirdlabuw.github.io/asid) project page only [V] |
| PIN-WM (RSS 2025) | yes (with inertia) | no | no (push/flip) | [pinwm.github.io](https://pinwm.github.io) project page only [V] |
| Zhu et al. RA-L 2025 | yes | optimized, unreported | no (push) | [project site](https://tianyi20.github.io/rigid-world-model.github.io/), which the paper says hosts code [V] |
| Phys2Real (ICRA 2026) | n/a | **yes** | no (push) | [phys2real.github.io](https://msl.stanford.edu/bibliography/wang2026phys2real.html) [V-s] |
| Song & Boularias (RSS 2020) | per-cell | implicit via grid | no (push) | not found [gap] |
| Chen et al. (proprioception) | yes | no | no | none listed [V] |
| gradSim (ICLR 2021) | yes (known impulse) | no | no | [gradsim.github.io](https://gradsim.github.io) [V] |
| PhysTwin (ICCV 2025) | no (stiffness etc.) | no | planning, not grasp | [github.com/Jianghanxiao/PhysTwin](https://github.com/Jianghanxiao/PhysTwin) [V] |
| AdaptiGraph (RSS 2024) | no | center of pressure | no (push) | [github.com/Boey-li/AdaptiGraph](https://github.com/Boey-li/AdaptiGraph) [V] |
| PGRD (CoRL 2026) | no | no | no | [github.com/shivanshpatel35/pgrd](https://pgrd-robot.github.io/) [V] |
| NeRD (2025) | implicit | no | no | [neural-robot-dynamics.github.io](https://arxiv.org/html/2508.15755) [V] |
| BayesSim (RSS 2019) | posterior over sim params | not stated | no | [github.com/rafaelpossas/bayes_sim](https://arxiv.org/abs/1906.01728) [V] |
| LLMPhy (AISTATS 2026) | yes (example) | no | no | MERL project page [V] |
| SGA (ICML 2024) | no | no | no | none listed [V] |
| Pixel2Phys (CVPR 2026) | no | no | no | none listed [V] |
| PhysGym | no | no | no | none listed on arXiv [V] |
| RoboTwin-Phys (2026) | benchmark (randomizes) | benchmark (randomizes) | eval only | none listed [V] |
| Physics-IQ | benchmark | no | no | [github.com/google-deepmind/physics-IQ-benchmark](https://github.com/google-deepmind/physics-IQ-benchmark) [V] |
| Newton | engine (diff.) | engine | engine | [github.com/newton-physics/newton](https://github.com/newton-physics/newton) (Apache-2.0) [V] |
| Cosmos-Predict2.5 | no | no | no | GitHub, NVIDIA Open Model License [V-s] |

### Inferences
- [I] For a quick banana prototype, the most reusable open pieces are Pfaff's Scalable Real2Sim (Drake; joint-torque inertial ID with physical-consistency constraints, which gives the CoM directly if the robot has joint torque sensing), D-REX (GS + differentiable mass ID + force-conditioned grasping), and Newton (differentiable Warp/MuJoCo-Warp backend to add a per-segment density field and a CoM parameter). ASID's Fisher-information excitation idea can be re-implemented from the paper if its code is not public.

### Gaps
- I did not confirm public code for ASID, PIN-WM, NeRD, gradSim, V-JEPA 2, Dreamer 4, GNS, SINDy (PySINDy is known [K]) or Song & Boularias. The arXiv pages list none, and the project pages were not all opened.
- The D-REX code-release status (actually released or not) was not checked beyond the abstract's link.
