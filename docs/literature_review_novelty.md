# Literature Review and Novelty Analysis: TRIAX (Triage, Relief, and Interpretable Allocation with XAI) - Multi-Hazard Post-Disaster Damage Analysis and XAI-Driven Resource Allocation Using Geotagged UAV Imagery

## 1\. Literature Review by Project Angle

### Angle A: Multi-Hazard UAV Damage Assessment & Regional Domain Shift

* **UAV Disaster Benchmarks & Geographic Bias:** `FloodNet` [1](http://Hurricane%20Harvey) and `RescueNet` [2](http://Hurricane%20Michael) remain the primary high-resolution UAV benchmarks, but both reflect North American suburban morphology. Very recent 2026 work has begun addressing this gap: `AIFloodSense` \[3\] introduces 470 aerial images across 230 flood events in 64 countries, demonstrating that geographic diversity outweighs dataset scale for generalization. Similarly, Hassan et al. \[4\] curated a South Asian aerial flood classification dataset using compact transformers (`CCT`) and `YOLOv12`, while `Bright` \[5\] provides global very-high-resolution (VHR) optical and SAR satellite data targeting developing regions.  
* **Domain Adaptation & Cross-Regional Transfer:** Multiple studies confirm that models trained on one region or sensor fail under domain shift. Mouradi et al. \[6\] showed that removing supervised domain adaptation (SDA) causes cross-disaster building damage detection to fail entirely. Hertel et al. \[7\] benchmarked rapid domain adaptation on the 2021 Germany floods, finding that SDA with minimal per-class labels and hazard-intensity-guided semi-supervised DA recover up to 86% of supervised performance. For label-free transfer, `DAVI` \[8\] combines task-specific models with vision foundation models, and `STCA` \[9\] achieves single-temporal change adaptation using only pre-disaster target imagery. Crucially, **Soyhan et al. \[10\] proved that satellite-to-UAV transfer is not only inaccurate but *confidently wrong* on collapsed buildings**, proposing target-domain temperature scaling and collapse-aware triage.  
* **Hazard-Specific UAV Vision Models:** Recent UAV segmentation models focus on either **earthquakes** (`UEBNet` \[11\], `WETUM` \[12\], MLCA-enhanced instance segmentation \[13\], MobileNetV3 with Focal+Dice loss \[14\]) or **floods** (`PGDNet` \[15\] at 137 FPS for edge deployment, `HydroKAN-Net` \[16\], `SwinSegFormer` \[17\], `FloodLens` \[18\]). Cross-hazard transferability has been explored for wildfire vs. hurricane UAS imagery \[19\] and multi-hazard satellite imagery (`xBD` \[20\], `Damage-TriageFormer` \[21\], `DamageCAT` \[22\]), but unified **UAV** pipelines handling both structural collapse (earthquake) and inundation/occlusion (flood) remain rare.

### Angle B: Geospatial Registration & Vision-Vector Footprint Fusion

* **The Non-Uniform sUAS Alignment Problem:** A landmark finding for this proposal comes from **Manzini et al. \[23\]**, who conducted the first quantitative study of alignment errors between georectified sUAS orthomosaics and a priori building polygons across nine disasters (`CRASAR-U-DROIDs`, 21,608 polygons). They found translational errors averaging 75.36 pixels (IoU 0.65) with **non-uniform angles and distances** (circular variance 0.28, distance variance 0.45 px^2), proving that **simple global linear or homography transforms cannot align sUAS disaster imagery to vector footprints**.  
* **Automated Registration & Real-Time Orthomosaicking:** Li et al. \[24\] automated UAV geometric registration using online map services and POS data. For rapid turnaround, Humayun et al. \[25\] achieved seamless orthomosaicking at 2.3 fps on consumer UAVs, and Nex et al. \[26\] demonstrated near-real-time building damage orthophotos within a single UAV return window.  
* **Vector Footprint Fusion:** Ghaffarian et al. \[27\] fused pre-disaster OpenStreetMap (OSM) footprints with VHR satellite imagery (`ResUnet-CRF`) after Typhoon Haiyan. Zhuo et al. \[28\] refined meter-level OSM offsets to decimeter accuracy using oblique UAV segmentation, and Wouters et al. \[29\] combined UAV object-based image analysis (OBIA) footprints with Sentinel-1 flood extents in Malawi, showing that footprint-level analysis prevents the damage overestimation common in pixel-based approaches.

### Angle C: Perception-to-Logistics & Road-Aware Resource Optimization

* **UAV-Assisted Routing & Operations Research (OR):** Most OR studies on post-disaster UAV/truck routing (such as Escribano Macias et al. \[30\], van Steenbergen et al. \[31\] for the Nepal earthquake and Indonesia tsunami, Faiz et al. \[32\], Dong et al. \[33\] for the 2024 Guangdong flood MILP \+ ALNS, and Kocataş et al. \[34\] for accessibility-aware truck-drone ACO) treat road disruption or accessibility tiers as **pre-specified or stochastically sampled inputs**, rather than extracting them live from UAV imagery. Online UAV road-exploration algorithms \[35, 36\] and unified DRL routing (`UM_PDRA` \[37\]) focus on *sensing* the road network rather than allocating relief assets.  
* **Bridging Vision to Routing:** Only a few recent works bridge raw imagery to logistics. **Dong et al. (`RS-Routing`) \[38\]** convert a single remote sensing image into navigable paths via parallel road extraction, fracture repair, and carrier-aware A\* routing, but do not perform building-level damage triage or multi-asset allocation. **Priya et al. \[39\]** combine satellite damage indicators, social media urgency, GNN risk scoring, WorldPop density, and PPO reinforcement learning for resource allocation, explicitly noting the lack of dynamic OSM road-network integration as a key limitation.

### Angle D: Explainable AI (XAI) in Damage Assessment & Resource Allocation

* **Perception-Level XAI (Crowded):** Applying Grad-CAM, Grad-CAM++, Saliency Maps, LIME, or attention rollouts to disaster imagery is now standard practice, seen in `BDD-Net+` \[40\], Lagap et al. \[41, 42\], Sezgin et al. \[43\], Prasad et al. \[44\], and `HYDRA-XAI` \[45\]. Matin et al. \[46\] used SHAP on tabular spectral/texture features for the 2018 Palu earthquake, while Cheng et al. \[47\] paired Monte Carlo dropout uncertainty with attention maps. Vision-language reasoning frameworks (`ThiFAN-VQA` \[48\], `DisasterReliefGPT` \[49\], `RAPID` \[50\], Zhang et al. \[51\], Ung et al. \[52\]) add textual rationales, though Michailidou et al. \[53\] showed supervised models still outperform open-vocabulary models on fine boundaries and small objects.  
* **Decision-Level XAI (Emerging, Vision-Disconnected):** Hsu \[54\] recently combined XGBoost, **SHAP**, and multi-objective optimization (`MOEA/D`) for *wildfire* resource allocation in Taiwan, and `SIAGA` \[55\] combined tabular ML XAI with `TOPSIS` for flood logistics in Aceh. However, **neither connects computer vision perception to optimization explainability**. Furthermore, Shin et al. \[56\] showed that human operators rely on six specific visual explanation strategies for damage assessment that standard saliency maps often fail to satisfy.

## 2\. Critical Stress-Test of the Current Proposal

1. **Vulnerability in Section 4.1 (Global Homography):** The proposal currently specifies *"lightweight orthorectification and feature-based homography alignment"*. Manzini et al. \[23\] explicitly demonstrated that sUAS disaster orthomosaics suffer from **non-uniform, spatially varying distortion** that defeats global linear/homography transforms. A reviewer familiar with `CRASAR-U-DROIDs` will flag this immediately unless you adopt **local/piecewise non-rigid alignment** (e.g., local thin-plate spline or road-intersection-anchored local warping).  
2. **Vulnerability in Section 5 (Dataset Novelty):** Simply pre-training on `FloodNet`/`RescueNet` and fine-tuning on `AIFloodSense`/`OAM` is no longer novel on its own, given `AIFloodSense` \[3\], Hassan et al. \[4\], and `DAVI` \[8\]. You need a sharper cross-regional mechanism (e.g., confidence calibration \[10\] or footprint-guided self-training).  
3. **Opportunity in Section 4.3 & 4.4 (Strongest Differentiator):** No paper in the reviewed corpus closes the full loop from **raw UAV imagery \-\> non-uniform footprint alignment \-\> multi-hazard damage typing \-\> coupled Perception+Decision XAI \-\> dynamically pruned OSM MILP/VRP allocation**.

## 3\. Battle-Tested Novelty Angles to Sharpen the Proposal

To make this work unmistakably novel and reviewer-proof, consider anchoring on these four specific contributions:

1. **Non-Uniform Road-Anchored Local Alignment \+ Multi-Source Vector Fusion:** Explicitly address Manzini et al.'s \[23\] finding by replacing global homography with **piecewise local registration anchored on fused OSM \+ Google \+ Microsoft building/road vectors**. Use this to perform **vision-vector spatial boolean occlusion** for calm floodwaters (where pixel-only classifiers miss inundated structures) and to recover unmapped rural/informal structures in South/Southeast Asia.  
2. **Hazard-Typed Triage (Not Just Binary `Damaged`/`Undamaged`):** Instead of only binary `Damaged` vs. `Undamaged` labels (which Xiao et al. \[21, 22\] note are insufficient for operational dispatch), output **actionable hazard-specific damage typologies** (e.g., *inundated/isolated*, *roof-damaged*, *structurally collapsed*, *road-blocked*). This directly dictates *which* relief asset is dispatched (boats/medical kits for inundation vs. excavators/USAR teams for collapse).  
3. **Coupled Two-Tier XAI (Perception-to-Decision Audit Trail):** Move beyond standalone Grad-CAM \[41, 44\] or standalone tabular SHAP \[54\]. Build a **linked causal chain** where Tier 1 (Grad-CAM++ \+ epistemic uncertainty/calibration \[10, 47\]) flags *low-confidence detections* (preventing the overconfident collapse errors identified by Soyhan et al. \[10\]), and Tier 2 (SHAP \+ binding-constraint explanations from the MILP/VRP solver) explains *both* why a zone is prioritized and *why* specific routes were pruned or assets withheld.  
4. **Closed-Loop Dynamic OSM Graph Pruning for Multi-Asset Allocation:** Bridge the exact gap identified by Priya et al. \[39\] and left open by `RS-Routing` \[38\]: automatically translate UAV floodwater and earthquake rubble masks into **dynamic edge weights/pruning on real OSM graphs** and feed hazard-typed building counts into a **constrained multi-asset MILP/VRP solver** within a single UAV sortie turnaround window.

## References

\[1\] [FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding](https://consensus.app/papers/details/w:bfc022e0-4706-4f6d-b714-e0db7d80b7a4/?utm_source=unknown) (Maryam Rahnemoonfar et al., 2021, IEEE Access, 656 citations)

\[2\] [RescueNet: A High Resolution UAV Semantic Segmentation Dataset for Natural Disaster Damage Assessment](https://consensus.app/papers/details/w:ecbba78b-57ac-42ef-b7c8-629949dbff09/?utm_source=unknown) (Maryam Rahnemoonfar et al., 2023, Scientific Data, 239 citations)

\[3\] [AIFloodSense: A Global Aerial Imagery Dataset for Semantic Segmentation and Understanding of Flooded Environments](https://consensus.app/papers/details/w:b54a6d61-bdf6-4e4b-8357-80a030ad8592/?utm_source=unknown) (Georgios Simantiris et al., 2026, Remote Sensing, 10 citations)

\[4\] [Aerial Flood Scene Classification Using Fine-Tuned Attention-Based Architecture for Flood-Prone Countries in South Asia](https://consensus.app/papers/details/w:11f5c889-cf8c-4c68-8a09-ddc1a6ee9e37/?utm_source=unknown) (Ibne Hassan et al., 2026, IEEE Access, 4 citations)

\[5\] [Bright: a globally distributed multimodal building damage assessment dataset with very-high-resolution for all-weather disaster response](https://consensus.app/papers/details/w:6591d6bc-e085-4b69-9428-8d500f9ee87e/?utm_source=unknown) (Hongruixuan Chen et al., 2025, Earth system science data, 171 citations)

\[6\] [Robust Building Damage Detection in Cross-Disaster Settings Using Domain Adaptation](https://consensus.app/papers/details/w:73763489-57a5-437d-87f7-39673a0ae46b/?utm_source=unknown) (Asmae Mouradi et al., 2026, IEEE International Conference on Human-Machine Systems (ICHMS), 6 citations)

\[7\] [Rapid domain adaptation for disaster impact assessment: Remote sensing of building damage after the 2021 Germany floods](https://consensus.app/papers/details/w:4ca1346c-8ec1-4a33-b9e7-c301147bfa41/?utm_source=unknown) (Victor Hertel et al., 2025, Science of Remote Sensing, 16 citations)

\[8\] [Generalizable Disaster Damage Assessment via Change Detection with Vision Foundation Model](https://consensus.app/papers/details/w:3eea2509-520a-424c-acd4-4a2357e99bd0/?utm_source=unknown) (Kyeongjin Ahn et al., 2025, Proceedings of the AAAI Conference on Artificial Intelligence, 37 citations)

\[9\] [Towards transferable building damage assessment via unsupervised single-temporal change adaptation](https://consensus.app/papers/details/w:9ed0e28e-5693-4b92-b7e9-18ceb53e1c2f/?utm_source=unknown) (Zhuo Zheng et al., 2024, Remote Sensing of Environment, 54 citations)

\[10\] [From Satellite to UAV Imagery: Calibration and Collapse-Aware Triage for Trustworthy Post-Earthquake Building Damage Assessment](https://consensus.app/papers/details/w:3d5cbf5b-a414-45e5-98c4-c0830aec1f4c/?utm_source=unknown) (Mustafa Eren Soyhan et al., 2026, International Conference on Computer Science and Engineering (UBMK), 1 citations)

\[11\] [UEBNet: A Novel and Compact Instance Segmentation Network for Post-Earthquake Building Assessment Using UAV Imagery](https://consensus.app/papers/details/w:f66832f2-e1b2-4403-85d1-60ad87fd0e0e/?utm_source=unknown) (Ziying Gu et al., 2025, Remote Sensing, 7 citations)

\[12\] [A Novel Weighted Ensemble Transferred U-Net Based Model (WETUM) for Postearthquake Building Damage Assessment From UAV Data: A Comparison of Deep Learning- and Machine Learning-Based Approaches](https://consensus.app/papers/details/w:2bda8297-e136-4c15-98fc-3c6f0a72f364/?utm_source=unknown) (Ehsan Khankeshizadeh et al., 2024, IEEE Transactions on Geoscience and Remote Sensing, 75 citations)

\[13\] [An Improved Instance Segmentation Method for Fast Assessment of Damaged Buildings Based on Post-Earthquake UAV Images](https://consensus.app/papers/details/w:d12eeaea-4c32-47e0-ae23-c24e58ef0d29/?utm_source=unknown) (Ran Zou et al., 2024, Sensors, 35 citations)

\[14\] [Semantic Segmentation-Based Identification of Seismic-Induced Building Damage by Using UAV Orthophoto](https://consensus.app/papers/details/w:da5d6a83-772b-407f-9f8b-d1f815964c8a/?utm_source=unknown) (Haijia Wen et al., 2026, Computer Modeling in Engineering & Sciences, 0 citations)

\[15\] [PGDNet: Prior-Guided Real-Time Semantic Segmentation for Postdisaster UAV Imagery](https://consensus.app/papers/details/w:172637a3-3bae-4c05-b11f-6718587de21e/?utm_source=unknown) (Jianzhang Che et al., 2026, IEEE Transactions on Geoscience and Remote Sensing, 0 citations)

\[16\] [HydroKAN-Net: A Spectral-Gated Kolmogorov-Arnold Network With Boundary-Aware Cross-Scale Aggregation for Flood Segmentation in UAV Images](https://consensus.app/papers/details/w:4b5260bf-b616-48d6-a932-071ddcd0a067/?utm_source=unknown) (Hassan Ali et al., 2026, IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 1 citations)

\[17\] [SwinSegFormer: Advancing Aerial Image Semantic Segmentation for Flood Detection](https://consensus.app/papers/details/w:125055ff-2999-434a-b1b4-d111780eb254/?utm_source=unknown) (Muhammad Tariq Shaheen et al., 2025, IEEE Open Journal of the Computer Society, 10 citations)

\[18\] [FloodLens: A Semi-Supervised Segmentation Framework for Post-Flood Assessment using UAV Imagery](https://consensus.app/papers/details/w:b0eed75c-c209-40c1-a7d3-18829240581c/?utm_source=unknown) (Voore Manaswini et al., 2026, International Conference on Intelligent and Sustainable AI Systems (ICOSAAS), 0 citations)

\[19\] [Deep learning transferability across disaster types for UAS imagery based building damage assessment](https://consensus.app/papers/details/w:603b9d85-3d0f-46cd-8d18-076b070cf859/?utm_source=unknown) (Dae Kun Kang et al., 2025, Discover Civil Engineering, 8 citations)

\[20\] [Multi-Hazard and Spatial Transferability of a CNN for Automated Building Damage Assessment](https://consensus.app/papers/details/w:1d6d997b-8f87-4933-8d4b-94fb4562142f/?utm_source=unknown) (Tinka Valentijn et al., 2020, Remote Sensing, 119 citations)

\[21\] [Damage-TriageFormer: A foundation-model framework for typology-based building damage assessment from mono-temporal imagery](https://consensus.app/papers/details/w:4d51253e-a3cd-4abb-8b63-c9b4f9a397f8/?utm_source=unknown) (Yiming Xiao et al., 2026, Computer-Aided Civil and Infrastructure Engineering, 4 citations)

\[22\] [DamageCAT: A deep learning transformer framework for typology-based post-disaster building damage categorization](https://consensus.app/papers/details/w:4ddf157c-6e25-4811-b404-a8ce2528c547/?utm_source=unknown) (Yiming Xiao et al., 2025, International Journal of Disaster Risk Reduction, 35 citations)

\[23\] [Non-Uniform Spatial Alignment Errors in sUAS Imagery From Wide-Area Disasters](https://consensus.app/papers/details/w:39cfe3a9-9683-4238-8c0e-7f5ef94fcdf3/?utm_source=unknown) (Thomas Manzini et al., 2025, IEEE RO-MAN, 9 citations)

\[24\] [Fully Automatic Geometric Registration Framework of UAV Imagery Based on Online Map Services and POS](https://consensus.app/papers/details/w:6dc6297a-9e1f-48cf-b4bb-a7cd35236ec2/?utm_source=unknown) (Pengfei Li et al., 2024, Drones, 4 citations)

\[25\] [A Robust Integrated Approach for Near Real-Time Seamless Orthomosaic Generation Using Off-the-Shelf UAVs for Ultra-High Resolution Mapping Applications](https://consensus.app/papers/details/w:ab0387e0-64f7-494a-b3c1-b6e336b1ea1a/?utm_source=unknown) (Muhammad Farhan Humayun et al., 2025, ISPRS annals of the photogrammetry, remote sensing and spatial information sciences, 4 citations)

\[26\] [Towards Real-Time Building Damage Mapping with Low-Cost UAV Solutions](https://consensus.app/papers/details/w:198dcbb5-305a-4b34-9e0c-3392e90f4b14/?utm_source=unknown) (Francesco Nex et al., 2019, Remote Sensing, 127 citations)

\[27\] [Post-Disaster Building Database Updating Using Automated Deep Learning: An Integration of Pre-Disaster OpenStreetMap and Multi-Temporal Satellite Data](https://consensus.app/papers/details/w:f58bdfc8-ea96-4a5f-b3da-32a5c7b08f7f/?utm_source=unknown) (Saman Ghaffarian et al., 2019, Remote Sensing, 93 citations)

\[28\] [Optimization of OpenStreetMap Building Footprints Based on Semantic Information of Oblique UAV Images](https://consensus.app/papers/details/w:b0755df0-44f4-4add-8a9b-f1d6873fc5ae/?utm_source=unknown) (Xiangyu Zhuo et al., 2018, Remote Sensing, 50 citations)

\[29\] [Improving flood damage assessments in data-scarce areas by retrieval of building characteristics through UAV image segmentation and machine learning \- a case study of the 2019 floods in southern Malawi](https://consensus.app/papers/details/w:f5a94c3c-5b2f-4d98-b0f5-2f8a5507e509/?utm_source=unknown) (Lucas Wouters et al., 2021, Natural hazards and earth system sciences, 37 citations)

\[30\] [Endogenous stochastic optimisation for relief distribution assisted with unmanned aerial vehicles](https://consensus.app/papers/details/w:3e88bcde-e107-4b3b-a8d4-6cb90d080c0c/?utm_source=unknown) (Jose Javier Escribano Macias et al., 2020, OR Spectrum, 40 citations)

\[31\] [Reinforcement learning for humanitarian relief distribution with trucks and UAVs under travel time uncertainty](https://consensus.app/papers/details/w:72cc5272-b4b3-4860-bf30-7403a8afd88b/?utm_source=unknown) (Robert van Steenbergen et al., 2023, Transportation Research Part C Emerging Technologies, 81 citations)

\[32\] [A robust optimization framework for two-echelon vehicle and UAV routing for post-disaster humanitarian logistics operations](https://consensus.app/papers/details/w:b8aad56a-987d-4932-bdc2-2d49b87e2be5/?utm_source=unknown) (Tasnim Ibn Faiz et al., 2024, Networks, 66 citations)

\[33\] [Path Optimization for Multi-Vehicle and Multi-UAV Collaborative Delivery in Flood Rescue Under Road Disruptions: A Case Study of the 2024 Guangdong Flood Disaster](https://consensus.app/papers/details/w:4b1ecd67-0ae9-4d8a-ac75-4991bddf0821/?utm_source=unknown) (Xiya Dong et al., 2026, Drones, 4 citations)

\[34\] [Accessibility-aware multi-objective truck-drone hybrid routing for post-disaster humanitarian logistics](https://consensus.app/papers/details/w:765ff27d-72c2-40b9-abfd-ad0cca314124/?utm_source=unknown) (Bensu Deniz Kocataş et al., 2026, Scientific Reports, 1 citations)

\[35\] [Exploration of a disrupted road network after a disaster with an online routing algorithm](https://consensus.app/papers/details/w:f502a5c8-c0ca-46d9-b69a-d6ab65027c72/?utm_source=unknown) (Lorena Silvana Reyes-Rubiano et al., 2020, OR Spectrum, 24 citations)

\[36\] [An Online Algorithm for Routing an Unmanned Aerial Vehicle for Road Network Exploration Operations after Disasters under Different Refueling Strategies](https://consensus.app/papers/details/w:0c361ac9-6e33-4cc6-830d-382caa0b5d0f/?utm_source=unknown) (Lorena Silvana Reyes-Rubiano et al., 2022, Algorithms, 8 citations)

\[37\] [A unified model for multi-task drone routing in post-disaster road assessment](https://consensus.app/papers/details/w:b3266b98-940a-495e-8bd3-9558e0e1333c/?utm_source=unknown) (Huatian Gong et al., 2026, Reliability Engineering & System Safety, 3 citations)

\[38\] [From Semantics to Paths: Carrier-Aware Global Emergency Routing via Parallel Road Network and Land-Cover Inference](https://consensus.app/papers/details/w:3c3a770e-0b13-405c-a000-c4e9960b5bab/?utm_source=unknown) (Xiaorui Dong et al., 2026, IEEE Transactions on Geoscience and Remote Sensing, 0 citations)

\[39\] [A Decision-Oriented Multi-Modal Framework for Disaster Risk Assessment and Resource Optimization](https://consensus.app/papers/details/w:573d34f4-6a2f-4200-862b-50fc1f017d87/?utm_source=unknown) (S. Baghavathi Priya et al., 2026, IEEE Access, 0 citations)

\[40\] [BDD-Net+: A Building Damage Detection Framework Based on Modified Coat-Net](https://consensus.app/papers/details/w:e4d1e6e3-ca01-43ec-b63e-91cdb38e1728/?utm_source=unknown) (Seyd Teymoor Seydi et al., 2023, IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 38 citations)

\[41\] [Towards reliable deep learning for post-disaster damage Assessment: An XAI-based evaluation](https://consensus.app/papers/details/w:01c12047-45fc-479f-a385-b64d1a2633fd/?utm_source=unknown) (Umut Lagap et al., 2025, International Journal of Disaster Risk Reduction, 16 citations)

\[42\] [Digital twin-enabled post-disaster damage and recovery monitoring with deep learning: leveraging transfer learning, attention mechanisms, and explainable AI](https://consensus.app/papers/details/w:e6992124-2846-490b-ab56-c73984d6b7ac/?utm_source=unknown) (Umut Lagap et al., 2025, Geomatics Natural Hazards and Risk, 31 citations)

\[43\] [Explainable Ensemble Convolutional Neural Networks for Automated Post-Disaster Structural Damage Assessment](https://consensus.app/papers/details/w:d28b0bec-80c9-4a6b-a5d7-2d95ba50c2f0/?utm_source=unknown) (Anıl Sezgin et al., 2026, Applied Sciences, 1 citations)

\[44\] [Deep Learning-Based Classification for Post-Flood Damage Assessment Using Aerial Imagery](https://consensus.app/papers/details/w:9d178851-1d9b-43ac-a695-2a7287c29fd9/?utm_source=unknown) (Maddula Prasad et al., 2026, International Conference on Computational Robotics, Testing and Engineering Evaluation (ICCRTEE), 0 citations)

\[45\] [HYDRA-XAI dual-backbone disaster scene recognition using ResNet50-Swin transformer feature fusion, explainable evidence, and an operational recommender](https://consensus.app/papers/details/w:77a7eddb-be5b-4c16-be4e-67e0b6d590a8/?utm_source=unknown) (Akella S. Narasimha Raju et al., 2026, Scientific Reports, 2 citations)

\[46\] [Earthquake-Induced Building-Damage Mapping Using Explainable AI (XAI)](https://consensus.app/papers/details/w:02e48960-c3be-4d1b-9de5-663ae0a2c3a7/?utm_source=unknown) (S.S. Matin et al., 2021, Sensors, 99 citations)

\[47\] [Uncertainty-aware convolutional neural network for explainable artificial intelligence-assisted disaster damage assessment](https://consensus.app/papers/details/w:aac6d679-ca4d-4dbd-8de3-5ac27fe25215/?utm_source=unknown) (Chih-Shen Cheng et al., 2022, Structural Control and Health Monitoring, 48 citations)

\[48\] [Think First, Assign Next (ThiFAN-VQA): A Two-stage Chain-of-Thought Framework for Post-Disaster Damage Assessment](https://consensus.app/papers/details/w:fde9937d-543d-4c77-a695-43da1156de37/?utm_source=unknown) (Ehsan Karimi et al., 2025, arXiv, 1 citations)

\[49\] [DisasterReliefGPT: Multimodal AI for Autonomous Disaster Impact Assessment and Crisis Communication](https://consensus.app/papers/details/w:757aed96-cfaf-4ab6-9072-52aa091d32e7/?utm_source=unknown) (Lekshmi Chandrika Reghunath et al., 2026, Technologies, 4 citations)

\[50\] [RAPID: A Reproducible Multi-Agent Pipeline for Interpretable Disaster Damage Assessment from Satellite and Street-View Imagery](https://consensus.app/papers/details/w:3599d254-36ab-419f-8f12-26c85daff127/?utm_source=unknown) (Yifan Yang et al., 2026, arXiv, 3 citations)

\[51\] [Towards reliable multimodal disaster severity assessment through preference optimization and explainable vision-language reasoning](https://consensus.app/papers/details/w:7b15fc82-1ec7-4361-a19f-0e953a7312ea/?utm_source=unknown) (Yuanjun Zhang et al., 2026, Reliability Engineering & System Safety, 20 citations)

\[52\] [Assessing the Benefits of Combining Advanced Deep Learning Techniques for Post-disaster Building Damage Assessment from UAV Imagery](https://consensus.app/papers/details/w:fa23449b-438e-4569-92b6-c054f5dd82c6/?utm_source=unknown) (Huy Quang Ung et al., 2026, Lecture notes in computer science, 2 citations)

\[53\] [Open-Vocabulary vs Supervised Learning Methods for Post-Disaster Visual Scene Understanding](https://consensus.app/papers/details/w:499a3832-e1d7-4530-b2dc-5bc5e71eedef/?utm_source=unknown) (Anna Michailidou et al., 2026, International Conference in Electronic Engineering & Information Technology (EEITE), 0 citations)

\[54\] [Integrating explainable AI and multi-objective optimization for wildfire resource allocation under fixed staffing constraints: a decision-oriented framework](https://consensus.app/papers/details/w:81ef1a32-4ec0-466b-881f-61d455dbca55/?utm_source=unknown) (Bin-Wei Hsu, 2026, Scientific Reports, 1 citations)

\[55\] [A Digital Framework for Flood Management: Integrating Machine Learning into Mobile Applications for Enhanced Emergency Coordination: A Case Study in Aceh, Indonesia](https://consensus.app/papers/details/w:08c14883-39f6-4b78-83e4-0aaab8c14051/?utm_source=unknown) (Andre Agasi et al., 2026, Jurnal Studi Kasus Kegiatan Masyarakat, 0 citations)

\[56\] [Characterizing Human Explanation Strategies to Inform the Design of Explainable AI for Building Damage Assessment](https://consensus.app/papers/details/w:fc18e1db-48d2-48c3-bc40-205030c89921/?utm_source=unknown) (Donghoon Shin et al., 2021, arXiv, 7 citations)

