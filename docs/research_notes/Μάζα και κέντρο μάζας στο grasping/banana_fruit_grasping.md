# Robotic grasping of bananas and similar produce: physical properties, bruising, grippers, benchmarks, and mass/CoM estimation

Research date: 18 Nov 2026. Each claim carries a verification tag:
- **[V]** I read the claim in the source text or abstract myself (via arXiv PDF, Semantic Scholar/OpenAlex abstract, AGRIS record, publisher HTML, or USDA API).
- **[S]** The claim comes only from a search-engine result snippet or summary. I could not open the full text (ScienceDirect, Wiley, MDPI, ResearchGate and academia.edu returned 403 to the fetch tool). Treat it as unverified.
- **[I]** My own inference or computation. The assumptions are stated.

---

## Q1. Well-sourced numbers for banana mass, density, peel friction, firmness and bruising thresholds vs. ripeness

### Takeaway
- **Mass:** a real dessert banana (Cavendish group) weighs about 80–150 g peeled (USDA length classes). Peel is roughly 37–43 % of fresh mass at harvest, so a whole unpeeled medium banana is about 185–210 g [I]. That is about 3x the 66 g of the YCB plastic banana.
- **Density:** about 0.93–1.03 g/cm³.
- **Firmness:** pulp firmness falls about 7x from green to overripe (about 40 N to 5 N in one 2026 Cavendish study).
- **Compression bruising:** Banks & Joseph (1991) measured thresholds of only about 3.3–5.5 N with an 8 mm ball. The threshold falls with water loss and high temperature.
- **Friction:** no peer-reviewed peel-vs-rubber/silicone friction coefficient was found. Static coefficients on steel, plastic and wood are about 0.28–0.40 [S].

### Cited Findings

**Mass and size**
- **USDA reference weights by length [V].** Household-measure gram weights for "Bananas, raw" (SR Legacy, fdcId 173944):

  | Size class | Length | Weight |
  |---|---|---|
  | extra small | < 6" | 81 g |
  | small | 6"–6⅞" | 101 g |
  | medium | 7"–7⅞" | 118 g |
  | large | 8"–8⅞" | 136 g |
  | extra large | ≥ 9" | 152 g |

  This is a useful reference table of mass by length class — [USDA FoodData Central, Bananas, raw (fdcId 173944)](https://fdc.nal.usda.gov/food-details/173944/nutrients) (read via the FDC API). The SR convention is that household weights are for the edible portion. I believe these are peeled weights but did not find that statement on the record, so treat it as [I].
- **Pulp/peel ratio [V].** The ratio rises roughly linearly with storage days (osmotic transfer of moisture from peel to pulp). Regression intercepts at day 0:
  - Williams, Zeling and Grand Nain: 1.33–1.70.
  - Slopes: about 0.02–0.042 per day at 4, 20 and 32 °C.
  - Source: Agrawal, Sarode & Sinha 2015, *Madras Agric. J.* 102(7-9):260–263 — [doi:10.29321/MAJ.10.001114](https://doi.org/10.29321/MAJ.10.001114).
  - **[I]** A ratio of 1.33–1.70 means peel ≈ 37–43 % of fresh mass. Peel therefore makes up a substantial, ripeness-dependent share of the mass distribution.
- **Dwarf Cavendish and Chakkerkeli (Andhra Pradesh) [S].** Mean fruit weight 69.9 g and 71.9 g; volume 70.5 and 73.3 cm³; true density 0.99 and 0.98 g/cm³; bulk density 0.53 and 0.49 g/cm³ — [Physical Properties of Two Banana Cultivars Grown in Andhra Pradesh (academia.edu)](https://www.academia.edu/43293203/Physical_Properties_of_Two_Banana_Cultivars_Grown_in_Andhra_Pradesh).
- **Green banana (*Musa paradisiaca*) [S].** Mean mass 96.99 g; mass varies by cultivar — Kachru, Kotwaliwale & Balasubramanian 1995, *J. Food Eng.* 26(3):369–378 — [doi:10.1016/0260-8774(94)00054-D](https://doi.org/10.1016/0260-8774(94)00054-D). Title, authors and venue [V]; numbers [S]; no abstract was available.
- **Large cooking cultivar, for range only [V].** Nendran fingers weighed 296.3 g (pulp 217.6 g, peel 76.1 g, pulp/peel 2.86) under a foliar-spray treatment — [Priya & Pandian 2019, J. Pharmacogn. Phytochem. 8(5):2146–2149](https://www.phytojournal.com/archives/2019/vol8issue5/PartAN/8-5-417-596.pdf).
- **YCB banana [V].** Table II of the YCB paper lists the banana (paper ID 12; dataset name 011_banana) at **66 g** and **36 × 190 mm**.
  - Fig. 1 caption: "plastic fruit (lemon, apple, pear, orange, banana, …)".
  - Body text: "wooden fruits of complex shapes". The paper is internally inconsistent; the replicas sold are plastic.
  - Calli et al., *IEEE RAM* 22:36–52, 2015, [doi:10.1109/MRA.2015.2448951](https://doi.org/10.1109/MRA.2015.2448951) — [arXiv:1502.03143](https://arxiv.org/abs/1502.03143).
- **[I] My computation on the official YCB scan.** I downloaded `011_banana_google_16k` from the [YCB S3 bucket](http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/011_banana_google_16k.tgz) and found:
  - Closed-mesh volume: **171.5 cm³**.
  - Surface area: 216.6 cm².
  - Principal-axis extents: 197 × 74 × 38 mm.
  - 66 g / 171.5 cm³ gives an effective density of **0.385 g/cm³**, so the replica is hollow.
  - A real banana of the same shape at 0.93–1.03 g/cm³ would weigh about **160–177 g**.
  - **Consequence:** any simulator or model whose mass prior comes from YCB metadata underestimates a real banana of that size by about 2.4–2.7x. This is plausibly relevant to the user's observed mass error.

**Density**
- **True density [S].** About 0.98–0.99 g/cm³ for Dwarf Cavendish and Chakkerkeli — [Andhra Pradesh study](https://www.academia.edu/43293203/Physical_Properties_of_Two_Banana_Cultivars_Grown_in_Andhra_Pradesh).
- **Specific gravity [S].** A search summary reported 0.933 for whole Dwarf Cavendish fruit, with pulp the densest part. I could not identify the primary paper, so treat this as unverified.
- **Bulk vs true density [V].** Bulk and true density were measured for Seeni, Embul and Kolikuttu at harvest maturity; bulk density of fruits and hands exceeded that of whole bunches — Wasala et al. 2012, *Tropical Agricultural Research* 24(1):42–53 — [doi:10.4038/tar.v24i1.7988](https://doi.org/10.4038/tar.v24i1.7988).
- **Unreliable source.** bananatower.com quotes about 0.96 g/cm³ with no sourcing and dubious other figures — [bananatower.com](https://bananatower.com/banana/). Do not use it.

**Friction**
- **Static friction on handling surfaces [S].** Dwarf Cavendish: about 0.28 (galvanized steel), 0.32 (plastic), 0.34 (wood). Chakkerkeli: about 0.32, 0.35, 0.40 on the same surfaces — [Andhra Pradesh study](https://www.academia.edu/43293203/Physical_Properties_of_Two_Banana_Cultivars_Grown_in_Andhra_Pradesh).
- **Surface ranking [V].** Static friction of whole fruit was lowest on Styrofoam and highest on wood — [Wasala et al. 2012](https://doi.org/10.4038/tar.v24i1.7988).
- **The Ig Nobel μ ≈ 0.07 [S] (J-STAGE abstract seen via search).** This is the kinetic coefficient of a shoe sole on banana skin on linoleum. It is caused by crushed polysaccharide follicular gel on the **inner** peel surface, so it is not the outer-peel/gripper-pad interface — Mabuchi, Tanaka, Uchijima & Sakai 2012, *Tribology Online* 7(3):147–151 — [J-STAGE](https://www.jstage.jst.go.jp/article/trol/7/3/7_147/_article).
- **A synthetic value to avoid [V].** A physics-tracking paper lists the YCB banana at 0.066 kg with friction 0.355. That table is its **synthetic** set, where object friction was "sample[d] … uniformly in the range [0.1, 0.5]", so 0.355 is not a measurement — [arXiv:2309.15703](https://arxiv.org/abs/2309.15703).

**Firmness vs. ripeness**
- **Pulp firmness by stage [V].** Cavendish 'Williams' (AAA), pulp Fmax by texturometer compression, n = 3. The paper does not report probe size or whether fruit was peeled. Values fall by about 86 %:

  | Stage | Description | Fmax (N) |
  |---|---|---|
  | T1 | deep green | 39.73 |
  | T2 | | 36.13 |
  | T3 | | 29.95 |
  | T4 | breaker | 24.44 |
  | T5 | | 18.16 |
  | T6 | yellow | 13.53 |
  | T7 | first speckles | 9.44 |
  | T8 | | 7.03 |
  | T9 | overripe | 5.43 |

  Source: Guevara-Viejó et al. 2026, *Frontiers in Food Science and Technology* 6 — [doi:10.3389/frfst.2026.1818547](https://www.frontiersin.org/journals/food-science-and-technology/articles/10.3389/frfst.2026.1818547/full).
- **Correlation with ripeness [V].** Mechanical properties differ significantly between ripeness stages. Ultimate strength and colour a* had the highest correlation with ripeness. Mechanical tests are destructive and so "not suitable" for monitoring ripening — Soltani, Alimardani & Omid 2010, *Modern Applied Science* 4(7):34 — [doi:10.5539/mas.v4n7p34](https://doi.org/10.5539/mas.v4n7p34).
- **Peel firmness [S].** Attached-peel firmness fell from 82 Shore (stage R2) to 42 Shore (R7), attributed mainly to water moving from peel to pulp — [Springer J. Food Meas. Charact. 2021, s11694-021-01009-2](https://link.springer.com/content/pdf/10.1007/s11694-021-01009-2.pdf).
- **Suspect values [S].** A Cavendish 'Pei Chiao' study reports "firmness" of 6059 N (stage 1) → 1343 N (stage 4). These are physically implausible as N and probably a unit or reporting error — [MDPI Horticulturae 10(4):384](https://www.mdpi.com/2311-7524/10/4/384). Do not use the absolute values.
- **No cultivar difference at harvest [V].** Mature-green firmness did not differ significantly among Seeni, Embul and Kolikuttu — [Wasala et al. 2012](https://doi.org/10.4038/tar.v24i1.7988).

**Bruising thresholds**
- **Compression and impact thresholds [V].** Banks & Joseph 1991, *J. Sci. Food Agric.* 56(3):315–323 — [doi:10.1002/jsfa.2740560307](https://doi.org/10.1002/jsfa.2740560307). Fruit came from St Lucia, 11 sites. The minimum compression force and impact energy to bruise were measured with **8 mm diameter balls**.
  - Harvest time: fruit harvested early morning (most turgid) bruised at **5.49 N**, versus 4.55 N for later harvests.
  - Water loss: 1 and 2 days at ambient before testing lowered the threshold from **5.35 to 4.32 and 4.29 N**. High relative humidity slowed the decline.
  - Temperature: fruit at **30 °C bruised at 3.31 N**, versus 4.52 / 4.72 / 4.46 N at 13.5 / 19 / 24.5 °C.
  - Impact thresholds moved the *opposite* way: 93 → 120 μJ after a 2-day delay, and 74 → 104 μJ when temperature rose from 19 to 30 °C.
  - Turgid fruit (much latex at harvest) had high compression thresholds.
  - **Reading note [I]:** the OpenAlex rendering of the abstract shows "5–49 N", "4–52" and so on. These are the old British decimal middle dot (5·49), not ranges. The phrase "reductions … from 5–35 to 4–32 and 4–29 N" only makes sense as decimals, and some search summaries misreport these as "3–52 N ranges".
- **Drop-test bruise susceptibility [V].** Bugaud, Ocrisse, Salmon & Rinaldo 2014, *Postharvest Biol. Technol.* — [doi:10.1016/j.postharvbio.2013.08.009](https://doi.org/10.1016/j.postharvbio.2013.08.009), abstract read on [AGRIS](https://agris.fao.org/search/en/records/65e00d814c5aef494fe7cc0a).
  - Bruise susceptibility is defined as the lowest drop-impact energy giving *visible* bruising on post-climacteric fruit, tested at 20–200 mJ in 20 mJ steps.
  - **Grande Naine (Cavendish) and hybrid Flhorban925 did not bruise even at 200 mJ** during ripening.
  - Ranking of the other cultivars: French Corne > Fougamou > Flhorban916.
  - Susceptibility **increased during ripening** and was higher at 18 °C than 13 °C storage.
  - It correlated with peel electrolyte leakage (R = 0.78) and negatively with peel hardness (R = −0.45).
- **Grand Naine drop tests [S].** Grand Naine fruit were impacted once by a **66.05 g steel ball** from 10, 30 and 50 cm. Bruise area, volume and susceptibility were "highly affected by drop height" — al-Dairi et al. 2022, *Discover Food* — [doi:10.1007/s44187-022-00007-7](https://link.springer.com/10.1007/s44187-022-00007-7).
  - **[I]** Those drops correspond to about 65, 194 and 324 mJ (m·g·h).
  - **Conflict to flag:** Bugaud et al. saw no visible Grande Naine bruise at ≤ 200 mJ, while al-Dairi et al. report bruising across 10–50 cm. The criteria differ (visible bruise vs. bruise measured after storage), as do the impactor geometry and fruit state.
- **Storage effects [S].** Bruise area and susceptibility rise with drop height and storage temperature — [al-Dairi et al. 2024, LWT](https://doi.org/10.1016/j.lwt.2024.115904); title/authors [V], numbers not accessible. Reviews suggest lower cold-chain temperature reduces bruising — [MOJ Food Process. Technol. review](https://medcraveonline.com/MOJFPT/banana-physiological-post-harvest-disorders-a-review.html) [S].

### Inferences
- **[I] A static grip may already be near the bruise threshold.** Holding a 0.18 kg banana in a two-finger pinch needs a normal force per finger of F_n ≥ m·g / (2μ).
  - With μ = 0.3–0.5 (the only peel-on-material values available), F_n ≈ 1.8–2.9 N before any safety factor.
  - With a 1.5–2x safety factor, F_n ≈ 2.7–5.9 N. This overlaps the Banks & Joseph compression thresholds (3.3–5.5 N).
  - Those thresholds were measured through an 8 mm ball, a point-like contact. Spreading the force over a large conformal pad lowers peak pressure a lot.
  - The geometric design of the contact therefore matters more than the nominal force.
- **[I] Thresholds depend strongly on condition.** Compression thresholds fall with water loss (about 20 % in 1–2 days) and with warm fruit (30 °C). Bruise susceptibility rises with ripening. A force setpoint tuned on fresh green fruit is unsafe for ripe, warm, dehydrated fruit. Ripeness/colour is a usable proxy for both firmness (about 40 N → 5 N) and bruise risk.
- **[I] Model mass, not replica mass.** For grasp-force planning, the mass prior should come from real-fruit data (≈ 100–210 g depending on size and peel), not YCB's 66 g.

### Gaps
- No peer-reviewed **friction coefficient between banana peel and rubber, silicone, TPU or other gripper-pad materials** was found, for any ripeness stage. Only peel on steel, plastic, wood and Styrofoam [S], and inner-peel on linoleum (Mabuchi), are available.
- No study gives a bruise **pressure** threshold (kPa) for banana under flat or soft-pad contact. Banks & Joseph give force through an 8 mm ball only, and that is fresh Caribbean fruit from 1991.
- Full texts of Kachru 1995, the Andhra Pradesh study, the 2021 peel-firmness paper and al-Dairi 2022/2024 were inaccessible (403 or login). Their numbers are snippet-level.
- No single source gives **whole-fruit (unpeeled) Cavendish mass distributions** with peel fraction by ripeness stage. The 185–210 g estimate for a "medium" banana is my inference from USDA edible weights and Agrawal et al. pulp/peel ratios.

---

## Q2. Where is the CoM of a typical curved banana, and how variable is it (stem end vs. tip)?

### Takeaway
I found no published measurement of a banana's centre of mass. On the YCB banana scan (uniform-density assumption), the volume centroid lies **inside** the fruit, about 9–10 mm off the mid-length cross-section centre toward the **concave (inner) side**, roughly at mid-length [I]. Simple circular-arc geometry shows that for strongly curved fingers the CoM can lie **outside** the flesh, in the air gap on the concave side [I].

### Cited Findings
- **Geometry model [V].** A 2026 biomass-driven 3D banana-finger model reconstructs the fruit by placing interpolated cross-sections along a curved central axis. It is parameterised by outer and inner arc length, circumference and pedicel length, uses genotype-specific Gompertz or linear functions of fresh weight, and fits curvature, length and shape with R² > 0.95 across 3 genotypes (Hainan, China). It gives the geometry needed for a CoM computation but reports no CoM — Liu et al. 2026, *Agronomy* 16(2):204 — [doi:10.3390/agronomy16020204](https://doi.org/10.3390/agronomy16020204).
- **Two-segment geometry in mass estimation [V]+[S].** A single top-view camera system for Cavendish bananas estimates mass with about 6 % error versus water displacement plus scale [V]. It models the stem-end section as an elliptical cone and converts volume to mass with an average density [S] — Huynh & Dao Son 2019, ECSA-6 — [doi:10.3390/ecsa-6-06588](https://doi.org/10.3390/ecsa-6-06588).
- **Non-peer-reviewed curvature numbers.** "Average curvature 40–60°, radius 8–12 cm" appears only on an unsourced site — [bananatower.com](https://bananatower.com/banana/curvature-math). Not usable.
- **Why bananas curve.** The curve comes from negative gravitropism (auxin redistribution) — [Wikipedia: Gravitropism](https://en.wikipedia.org/wiki/Gravitropism) [S]. No source quantifies CoM.

**[I] My computation on the YCB 011_banana google_16k mesh** ([mesh download](http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/011_banana_google_16k.tgz); uniform density; signed-tetrahedron volume integral; ray-parity inside test)
- **Inside the mesh.** The volume centroid is inside: 1 crossing on each of 4 test rays. The nearest surface vertex is 9.6 mm away.
- **Centreline shape.** In the principal-axis frame, the slice-wise centreline runs from about +26 mm (one end) through about −9 to −10 mm (middle) to about +38 mm (other end).
  - Bow (sagitta) ≈ 40–48 mm over about 187–197 mm length.
  - Mid-section thickness ≈ 37–38 mm.
- **Offset toward the concave side.** The CoM sits about 9–10 mm from the mid-length centreline point toward the concave side, and within about 10 mm of the concave surface.
- **Mid-length along the axis.** The CoM lies at mid-length of the principal axis within a few mm (the centreline bins are near-symmetric, −92.6 to +93.9 mm).

**[I] Analytic check: thin uniform circular-arc rod**
- The centroid lies R(1 − sin α / α) from the arc midpoint, toward the concave side, where R is the radius of curvature and 2α the subtended angle.
- **YCB-like banana** (sagitta 42–48 mm on a 187 mm chord → R ≈ 115–125 mm, α ≈ 48–54°): offset ≈ 14–17 mm. This is less than the ≈ 18–19 mm cross-section radius, so the CoM is inside, near the concave surface.
- **Strongly curved finger** (sagitta 60 mm on a 180 mm chord → R ≈ 97.5 mm, α ≈ 67°): offset ≈ 21 mm, which exceeds the radius. **The CoM is in the air on the concave side.**
- Taper (thin neck and tip) concentrates mass in the thick middle and reduces the offset. That is why the mesh gives about 9–10 mm, not 14–17 mm.

### Inferences
- **[I] Lateral CoM position.** It depends mostly on curvature and on how much mass sits in the thin ends. The CoM moves toward or past the concave surface as curvature grows and as the fruit becomes less tapered. Cultivars with strong curvature and plantain-like thick ends are the most likely to have an "off-flesh" CoM.
- **[I] Axial CoM position.** It is plausibly within ±10–15 mm of mid-length for a symmetric finger. The stem end carries a dense pedicel/neck and the blossom end is thinner, so the CoM should shift slightly toward the stem end, and more so if a piece of crown or stalk remains attached. This is not quantified anywhere I found.
- **[I] Ripening shifts mass inward.** Moisture moves from peel to pulp during ripening (pulp/peel ratio rises about 0.02–0.04 per day; [Agrawal et al. 2015](https://doi.org/10.29321/MAJ.10.001114)). Mass therefore moves from the outer shell toward the core: inertia changes slightly, the centroid position barely.
- **[I] Consequence for grasp pose.** A parallel-jaw grasp across the mid-section, at the thickest part, keeps the CoM within about 10 mm of the contact line. Grasping 50 mm off-centre gives a gravitational torque of m·g·d ≈ 0.07–0.10 N·m for 0.15–0.20 kg. A small-area pinch can only resist this through torsional friction, which scales as μ·F_n·(contact radius). That is consistent with **rotational slip** being the typical failure for elongated produce.
- **[I] Mesh caveat.** A point-cloud or mesh centroid computed on a *partial* view (one side visible) is biased toward the visible convex side. Completing the hidden concave side, or exploiting the circular-arc prior, matters for curved fruit.

### Gaps
- No experimental CoM measurement of bananas (e.g., suspension or balance method) was found in postharvest or robotics literature.
- No published distribution of banana curvature (R, arc angle) across cultivars or within a hand was found. Liu et al. 2026 has the raw arc-length data, but the full text was not accessible to extract it.
- The YCB scan is a single plastic replica; computing on real-banana scans (e.g., from the 2026 3D model or one's own scans) would establish variability.

---

## Q3. What robotic fruit-handling papers (2018–Nov 2026) report about grip-force selection, damage and failures with bananas or similar fruit (incl. tactile/force control and YCB/real-banana benchmarks)

### Takeaway
Banana-specific robotics divides into three strands:
- **Bunch harvesting:** clamp-and-cut at the stalk, around 92 % success, plus passive compliant support fingers that cut contact stress by about half.
- **Dexterous manipulation of single fingers:** banana peeling by imitation learning reaches about 41 % full-task success, and the fruit is described as "deformable, soft, and easily breakable".
- **Soft-gripper demos:** bananas appear in object sets, usually without quantitative damage data.

In YCB benchmarks the (rigid plastic) banana fails mostly through perception and planning, rarely through execution or slip. No paper I found sets banana grip force from measured bruise thresholds.

### Cited Findings

**Banana bunch harvesting**
- **Integrated clamp-and-cut robot [V].** The end-effector clamps and cuts the stalk; YOLOv5s detection reaches 99.23 % AP; localisation error is < 6 mm; **picking success is 91.69 %**; mean identification-to-harvest time is 33.28 s. The bunch's "substantial weight" and height are named as core challenges — Chen et al. 2024, *Agriculture* 14(8):1389 — [doi:10.3390/agriculture14081389](https://doi.org/10.3390/agriculture14081389).
- **Support end-effector from contact mechanics [V].** Manual harvesting is "prone to fruit damage due to insufficient control of contact forces". Flexible support fingers were optimised by RSM + MOGA. Results:
  - Contact area +13–28 %.
  - **Contact stress −45–56 %**.
  - Radial stiffness +193 %.
  - Maximum stalk shear stress −90 %.
  - It achieves "passive adaptation to fruit morphology without complex sensors".
  - Xie et al. 2025, *Agronomy* 15(12):2907 — [doi:10.3390/agronomy15122907](https://doi.org/10.3390/agronomy15122907).
- **Stalk geometry [S].** Stalks hang roughly vertically, so a horizontal end-effector clamps them better. The custom gripper must tolerate large stalk width and depth variation — [Agronomy 12(9):2157, 2022 (DRL inverse kinematics for a banana-harvesting robot)](https://doi.org/10.3390/agronomy12092157).
- **Review tables [S].** A review of harvesting end-effectors lists the hydraulic, hard, two-finger clamp-and-cut banana gripper (33.2 s, 91.69 %) — [Agronomy 15(11):2650, 2025](https://www.mdpi.com/2073-4395/15/11/2650).

**Single-banana dexterous manipulation**
- **Banana peeling by imitation learning [V].** Kim, Ohmura & Kuniyoshi, "Goal-conditioned dual-action imitation learning for dexterous dual-arm robot manipulation", *IEEE T-RO* 2024 — [doi:10.1109/TRO.2024.3372778](https://doi.org/10.1109/TRO.2024.3372778), [arXiv:2203.09749](https://arxiv.org/abs/2203.09749).
  - Setup: dual-arm UR5. Policy inputs include the right hand's force/torque sensor.
  - The authors stress that "every banana's shape, size, and skin pattern are different", which makes model acquisition hard. Because the banana "is deformable, soft, and easily breakable", the robot must position fingers precisely.
  - Subtask success (Table VI, arXiv v3): PeelNeck 95.45 %, PeelRight 59.09 %, PeelLeft 63.63 %; **total 40.91 %**.
  - 2021 press coverage of an earlier version quoted about 57 % success after about 13 h of demonstrations — [NBC News](https://www.nbcnews.com/tech/tech-news/japanese-robots-newest-skill-peeling-banana-rcna23206) [S]. That figure differs from the paper's final table.

**Soft and novel grippers tested on bananas**
- **TPE belt gripper [V].** A stepper-motor-driven gripper with 4 piezoresistive sensors gripped a banana among 14 objects. Banana, plum and similar items "were lighter, so the forces needed were smaller". For the banana, sensor 3 "did not touch the banana sufficiently", giving uneven force distribution because of the irregular shape — Zheng et al. 2020 — [arXiv:2006.13597](https://arxiv.org/abs/2006.13597).
- **Soft-rigid gripper with soft palm [V].** Four passive fingertips plus an extendable soft palm "resembling a soft pocket". It is designed to distribute contact pressure over a large surface, limit peak pressure and transport perishables safely — Troisi, Dragusanu, Pozzi, Prattichizzo & Malvezzi, *Adv. Mater. Technol.* 2024/2025 — [doi:10.1002/admt.202401592](https://doi.org/10.1002/admt.202401592).
  - **[S]** A search summary states the petals "could not wrap around elongated objects" and that a banana slipped out during transport. The open-access PDF ([Siena repository](https://usiena-air.unisi.it/handle/11365/1280776)) was blocked by Cloudflare, so this is unverified.
- **Rapeseed-flower-inspired reconfigurable gripper [S].** It switches between diagonal and parallel finger layouts and achieved conformal grasping of a soft banana in parallel mode — [PMC13334592](https://pmc.ncbi.nlm.nih.gov/articles/PMC13334592/).
- **Food-industry design study, 2026 [S].** A parallel finger arrangement suits elongated items; a centred arrangement suits round fruit. A TPU fin-ray soft gripper was tested on bananas in a power grasp — [Results in Engineering 2026, S2590123026012168](https://www.sciencedirect.com/science/article/pii/S2590123026012168).

**Tactile sensing and force control (fragile fruit, not banana-specific unless noted)**
- **Slip detection for damage-free grasping [V]+[S].** Title and authors [V]; abstract unavailable. Per search snippets, it combines tactile slip detection (time-frequency analysis) with grip-force optimisation for fragile fruits and vegetables [S] — Liu, Zhang, Lou, Zhang, Zhou & Chen 2024, *Comput. Electron. Agric.* 108904 — [doi:10.1016/j.compag.2024.108904](https://doi.org/10.1016/j.compag.2024.108904).
- **Ripeness sensing in the gripper [V].** A review of sensorised soft grippers that unify grasping and firmness inspection cites "Almanzor [72] attached an electrical impedance sensor to a soft gripper, employing machine learning for banana ripeness classification" — Du et al. 2025 — [arXiv:2512.00907](https://arxiv.org/abs/2512.00907). I did not open the Almanzor paper itself.
- **Limits of slip/force signals [S].** Slip and force signals "primarily describe grasp stability and generally provide limited information about fruit firmness or ripeness" — [Agriculture 16(19):2040, 2026 review](https://doi.org/10.3390/agriculture16192040).
- **Systematic review [S].** Covers closed-loop grasp-force control for damage-less fragile-fruit grasping — [ResearchGate: Towards Damage-Less Robotic Fragile Fruit Grasping](https://www.researchgate.net/publication/393853058_Towards_Damage-Less_Robotic_Fragile_Fruit_Grasping_A_Systematic_Review_on_System_Design_End_Effector_and_Visual_and_Tactile_Feedback).

**YCB banana and real bananas in grasping benchmarks**
- **YCB itself [V].** The banana (011_banana) is a 66 g, 36 × 190 mm plastic replica — [Calli et al. 2015](https://arxiv.org/abs/1502.03143).
- **SceneReplica [V].** Real YCB objects, 20 scenes × 5 objects, 100 trials per method; the banana has 7 trials per method and ordering — Khargonkar et al. — [arXiv:2306.15620](https://arxiv.org/abs/2306.15620). Banana results, appendix tables:

  | Method | Near-to-far | Fixed order |
  |---|---|---|
  | M1 PoseRBPF + GraspIt!/top-down | 4/7 success (2 planning, 1 execution failure) | 2/7 (1 perception, 4 planning) |
  | M2 PoseCNN + GraspIt! | 2/7 (4 perception, 1 planning) | 2/7 (4 perception, 1 planning) |
  | M3 GDRNPP + GraspIt! | 6/7 (1 planning) | 3/7 (2 perception, 2 planning) |
  | M4 UCN + 6D GraspNet | 1/7 (6 planning) | 5/7 (2 planning) |
  | M5 UCN + Contact-GraspNet | 2/7 (5 planning) | 1/7 (6 planning) |
  | M6 | 5/7 | 3/7 |
  | M7 | 6/7 | 5/7 |
  | M9 | 6/7 (1 planning) | — |

  - M6, M7 and M9 are other perception/grasp-planning combinations; I did not extract their names.
  - Across all banana rows, **execution failures (drops/slips) are ≤ 1/7 per method**. Failures are overwhelmingly perception (pose) and planning.
- **Self-supervised in-gripper segmentation [V].** The banana scored lowest among baselines: object-agnostic baseline 0.00; the proposed method 77.23 in the per-object table. The banana succeeded in 3/3 initial grasps and 3/3 re-grasps at a 180°-rotated gripper pose — Boerdijk et al. 2020 — [arXiv:2002.04487](https://arxiv.org/abs/2002.04487).
- **DexYCB [S].** The banana is one of 20 objects. Most failed grasps were attributed to inaccurate object pose (general finding, not banana-specific) — Chao et al., CVPR 2021 — [paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Chao_DexYCB_A_Benchmark_for_Capturing_Hand_Grasping_of_Objects_CVPR_2021_paper.pdf).
- **Generic slip criterion [S].** YCB-protocol-style success is "lifted at least 5 cm within 3 s and held for 3 s without slip" — [arXiv:2512.01598](https://arxiv.org/abs/2512.01598). That paper does not mention the banana (0 occurrences in the text).

### Inferences
- **[I] YCB results do not transfer to real bananas.** Benchmarks with the YCB banana mostly test perception and planning on a light (66 g), rigid, hollow replica. Execution and slip failures are rare, which is not representative of a real 150–200 g, compliant, bruisable fruit with a CoM near or beyond the concave surface.
- **[I] Successful systems avoid fine force control.** The successful banana systems (bunch harvesting) avoid force control on the fruit body entirely: they clamp the **stalk** and passively **support** the bunch with large compliant contacts. Single-fruit systems either ignore damage (soft-gripper demos) or rely on learned F/T-conditioned policies (peeling).
- **[I] Visible damage is not the right metric.** None of the robot papers report bruise incidence measured by postharvest methods (bruise area after 24–48 h storage). "No visible damage at release" is the common but weak criterion. Bruises on banana peel develop over time (al-Dairi et al. measure after storage).

### Gaps
- No banana-specific paper was found that (a) sets grip force from fruit mass and ripeness, (b) measures bruising after robotic grasping using postharvest protocols, or (c) reports banana slip or rotation statistics with real fruit.
- Full texts of the 2026 food-gripper study, the Troisi gripper paper, Liu et al. 2024 (tactile slip) and the Liu 2023 review table (which reportedly lists banana-tested octopus-suction and fiber-jamming grippers [S]; [doi:10.1002/aisy.202300233](https://doi.org/10.1002/aisy.202300233)) could not be accessed.
- I did not identify method names for SceneReplica methods 6–9, nor confirm its venue.

---

## Q4. Which soft-gripper designs are recommended for bananas, and why?

### Takeaway
The literature and the bruise physics point the same way:
- **Recommended:** long, conformal, large-area contacts aligned with the fruit's axis, i.e., parallel fin-ray or compliant fingers spanning the length, or palm/cradle support.
- **Fails on bananas:** petal or centred multi-finger designs made for round fruit, and narrow rigid pinches.
- **For bunches:** clamp the stalk and passively support the fruit.

No study compares gripper types head-to-head on bananas with bruise measurements.

### Cited Findings
- **Parallel fingers for elongated items [S].** A parallel finger arrangement suits elongated items such as bananas; a centred one suits round fruit. A TPU fin-ray gripper was evaluated on bananas in power grasp — [Results in Engineering 2026](https://www.sciencedirect.com/science/article/pii/S2590123026012168).
- **Spread the contact pressure [V].** Gentle handling of perishables requires contact "as extended as possible, to avoid stress concentration in small areas, that could lead to local damage". The design response is a soft palm that wraps the object — [Troisi et al.](https://doi.org/10.1002/admt.202401592). The reported banana slip with this design is [S].
- **Larger compliant contact cuts stress [V].** Optimising finger geometry for contact area cut contact stress by 45–56 % and raised radial stiffness by 193 %, with no sensors needed — [Xie et al. 2025](https://doi.org/10.3390/agronomy15122907).
- **Parallel mode works [S].** A reconfigurable gripper succeeded on a soft banana only in its parallel-finger mode — [PMC13334592](https://pmc.ncbi.nlm.nih.gov/articles/PMC13334592/).
- **Other banana-tested designs [S].** An octopus-inspired suction gripper and a three-fingered fiber-jamming gripper are listed in a 2023 review — [Liu, Hou, Li & Wang 2023, Adv. Intell. Syst.](https://doi.org/10.1002/aisy.202300233).
- **Irregular shape gives uneven contact [V].** On a banana, one of four sensorised contacts did not touch — [Zheng et al. 2020](https://arxiv.org/abs/2006.13597).
- **Bruise physics [V].** Point-like (8 mm ball) contacts bruise at only about 3.3–5.5 N, and riper fruit are more susceptible to impact bruising — [Banks & Joseph 1991](https://doi.org/10.1002/jsfa.2740560307); [Bugaud et al. 2014](https://doi.org/10.1016/j.postharvbio.2013.08.009).

### Inferences
- **[I] Gripper ranking for single bananas, by mechanism:**
  1. **Parallel fin-ray or compliant multi-segment fingers** along the axis, grasping at the thick mid-section. They give large area, conform to curvature and resist rotation about the long axis.
  2. **Cradle/palm-assisted grasps** (soft pocket, scoop). Gravity load goes into the palm, so pinch force can stay low.
  3. **Granular jamming.** It conforms well, but tight vacuum-hardened shells may load the peel locally.
  4. **Suction.** Peel curvature, texture and moisture make sealing unreliable. It is plausible on the flat-ish convex face of ripe fruit, but cup-edge pressure can mark the peel.
  5. **Rigid parallel jaws with narrow pads.** They give the highest contact pressure and the least torsional resistance against an off-axis CoM.
- **[I] Orientation choice.** A grasp perpendicular to the plane of curvature, across the mid-section, places the CoM (displaced toward the concave side, in the curvature plane) close to the jaw closing axis. That minimises the moment arm. A grasp within the curvature plane leaves a 10–20 mm moment arm.

### Gaps
- No controlled comparison of gripper types on real bananas measuring bruise incidence, slip and success was found.
- No banana-specific design guideline (e.g., maximum pad pressure in kPa by ripeness stage) exists in what I could access.

---

## Q5. Datasets of fruit physical properties usable as ground truth, and work estimating fruit mass/CoM from images or point clouds

### Takeaway
There is no public dataset pairing images or point clouds of **bananas** with measured mass, CoM, firmness and ripeness. Usable pieces are:
- postharvest property tables (mass, volume, density, friction, firmness by stage);
- USDA mass-by-length classes;
- the YCB banana scan, a replica with replica mass;
- generic mass datasets (Image2mass, ABO, VisPhysQuant, ASOS);
- fruit-specific weight datasets for strawberries.

Image-based banana mass estimation reaches about 6 % error (top-view, volume × density) for single fingers and R² ≈ 0.89 for bunches (RGB-D). No paper estimates banana CoM from images.

### Cited Findings

**Banana mass from images**
- **Single top-view camera [V].** About 6 % error versus water displacement plus scale, for Cavendish bananas — [Huynh & Dao Son 2019](https://doi.org/10.3390/ecsa-6-06588).
- **Image-feature regression [S].** Mass, surface area and projected area were predicted from image features. Major-axis length is the most significant image-based predictor of mass — [ResearchGate: Mathematical modeling of physical properties of banana fruit for machine vision systems](https://www.researchgate.net/publication/330752109_Mathematical_modeling_of_physical_properties_of_banana_fruit_for_machine_vision_systems_using_image_processing_method); see also [Modeling the mass of banana fruit by geometrical attributes](https://www.researchgate.net/publication/279537317_Modeling_the_mass_of_banana_fruit_by_geometrical_attributes) and [A New Mathematical Modeling of Banana Fruit…](https://www.researchgate.net/publication/45363359_A_New_Mathematical_Modeling_of_Banana_Fruit_and_Comparison_with_Actual_Values_of_Dimensional_Properties) [S].
- **Bunch weight from RGB-D [V].** A YOLO-Banana detector plus depth-based bunch size and an "effective pixel ratio" estimates weight with R² = 0.8947 and RMSE = 1.41 kg. Stalk centre-point localisation error is 22.9 mm — Zhou et al. 2024, *Agronomy* 14(6):1123 — [doi:10.3390/agronomy14061123](https://doi.org/10.3390/agronomy14061123).
- **Tilt limit for single-image volume [S].** For slender axisymmetric produce (carrots, cucumbers), single-image volume estimation needs fruit tilt below about 10° — [PMC7570801](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7570801/).

**Ripeness from colour or sensing**
- **Colour [V].** a* is among the properties most correlated with ripeness — [Soltani et al. 2010](https://doi.org/10.5539/mas.v4n7p34). A 9-stage colour scale (T1–T9) is paired with pulp firmness in [Guevara-Viejó et al. 2026](https://www.frontiersin.org/journals/food-science-and-technology/articles/10.3389/frfst.2026.1818547/full).
- **Impedance [V].** A gripper-mounted impedance sensor was used for banana ripeness classification, as cited in [arXiv:2512.00907](https://arxiv.org/abs/2512.00907).

**Datasets**
- **Image2mass [S].** A large set of online product images with sizes and weights, plus mass-from-image baselines — Standley et al., CoRL 2017 — [mlanthology](https://mlanthology.org/corl/2017/standley2017corl-image2mass).
- **ABO [S].** Has size and mass annotations, but is mostly product models and renders.
- **VisPhysQuant [S].** Real RGB-D videos with 360° coverage and ground-truth mass — [arXiv:2603.16958](https://arxiv.org/abs/2603.16958).
- **Australian Supermarket Object Set (ASOS) [S].** 50 grocery objects with mass (g), dimensions and 3D models — [arXiv:2509.09720](https://arxiv.org/abs/2509.09720). I did not verify whether it includes real fruit or bananas.
- **Household-object property databases [S].** Multi-modal property dataset — [arXiv:1906.11114](https://arxiv.org/abs/1906.11114); database of object measurements via robot interaction — [arXiv:2404.07344](https://arxiv.org/abs/2404.07344).
- **Strawberry datasets (ICRA 2022) [S].** Picking points, keypoints, and weight and size annotations — [GitHub imanlab/strawberry-pp-w-r-dataset](https://github.com/imanlab/strawberry-pp-w-r-dataset).
- **ACFR orchard fruit dataset [S].** 3,704 images of apple, almond and mango, with no mass labels — [Dataset Ninja](https://datasetninja.com/acfr-multifruit-2016).
- **YCB [V].** Mass and dimensions for 011_banana (66 g replica) plus a 16k-vertex textured mesh — [Calli et al. 2015](https://arxiv.org/abs/1502.03143).
- **USDA FoodData Central [V].** Banana mass by length class (81–152 g, edible portion) — [fdcId 173944](https://fdc.nal.usda.gov/food-details/173944/nutrients).

### Inferences
- **[I] A minimal ground-truth protocol for a banana benchmark.** Record per fruit:
  - whole mass (scale);
  - volume (water displacement), giving density;
  - CoM, by a two-axis suspension or knife-edge balance;
  - peel colour stage (T1–T9 or the 7-stage scale);
  - non-destructive firmness (e.g., Shore on peel);
  - a full 3D scan.

  Postharvest papers supply the methods (water displacement, penetrometer, drop/ball bruise tests) and the expected ranges above, so measured values can be sanity-checked.
- **[I] Volume × density will likely beat direct regression.** Given density ≈ 0.93–1.03 g/cm³ and the known taper/curvature geometry, volume-from-shape × density should beat direct mass regression for bananas. The main error source is the occluded concave side and tilt (cf. the <10° tilt caveat). The same completed shape also gives the CoM directly.

### Gaps
- No public dataset of **real bananas** with images or point clouds plus measured mass, CoM, firmness and ripeness was found.
- I could not verify whether any of the general mass datasets (VisPhysQuant, ASOS) include real bananas.
- No work estimating **CoM** (as opposed to mass) of fruit from images or point clouds was found in the agriculture or food-engineering results.
