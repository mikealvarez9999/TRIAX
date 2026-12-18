# **Research Proposal: TRIAX (Triage, Relief, and Interpretable Allocation with XAI): Multi-Hazard Post-Disaster Damage Analysis and Explainable AI-Driven Resource Allocation Using Geotagged UAV Imagery**

## **1\. Abstract**

Rapid and accurate situational awareness is critical in the immediate aftermath of natural disasters such as earthquakes and floods. While Unmanned Aerial Vehicles (UAVs) can quickly survey affected zones, manual review of live video feeds is slow, prone to operator fatigue, and lacks spatial precision or quantitative damage metrics. Meanwhile, existing automated computer vision approaches typically stop at pixel-level segmentation rather than supporting operational rescue logistics, and they rely heavily on North American datasets that generalize poorly to South and Southeast Asian environments. This research proposes an end-to-end, multi-hazard post-disaster decision-support pipeline that processes finely geotagged UAV imagery into actionable relief plans by the time the drone completes its sortie. The system combines homography-based orthorectification and multi-source building footprint fusion with hazard-adaptive vision models: single-temporal structural anomaly detection for earthquakes and vision-vector spatial boolean fusion for floods. A two-tier Explainable AI (XAI) framework pairs visual saliency maps with transparent decision attributions to rank priority zones and quantify unit-area damage. Finally, a road-aware optimization engine dynamically prunes impassable road segments and allocates available relief assets to minimize wastage and maximize coverage.

## **2\. Problem Statement and Motivation**

Emergency response teams face three primary bottlenecks when deploying drones after major disasters:

1. **Operational Delay in Manual Video Analysis:** Monitoring live UAV feeds across wide disaster zones requires substantial human attention, degrades rapidly over multi-hour operations, and produces neither georeferenced damage maps nor area-level severity statistics.  
2. **Disconnect Between Perception and Logistics:** Most academic remote-sensing frameworks focus exclusively on pixel classification accuracy (such as mIoU or F1-score) and leave emergency coordinators to manually translate segmentation masks into rescue routes and supply allocations.  
3. **Regional Domain Shift:** Widely used aerial disaster benchmarks (such as FloodNet and RescueNet) primarily capture North American suburban architecture characterized by pitched shingle roofs and wide lawns. Models trained exclusively on these datasets experience notable accuracy drops when deployed in South and Southeast Asia, where structures feature dense flat concrete rooftops, corrugated tin roofs, narrow alleyways, and dense tropical canopy.

## **3\. Research Objectives and Core Contributions**

The primary objective of this research is to develop and validate an automated, interpretable UAV-to-logistics pipeline tailored for rapid post-disaster deployment. The core contributions include:

* **End-to-End Decision-Support Loop:** Transforming raw geotagged drone captures into classified building bounding boxes (`Damaged` vs. `Undamaged`), unit-area damage percentages, prioritized triage zones, and constrained resource allocation schedules within a single UAV turnaround window.  
* **Unified Multi-Hazard Architecture:** Integrating single-temporal structural collapse detection (for earthquakes) and vision-vector footprint occlusion analysis (for floods) within a unified geospatial interface.  
* **Dynamic Graph-Pruning for Resource Routing:** Translating segmented floodwater and debris masks into real-time constraints on the road network graph so relief routing avoids submerged or blocked pathways.  
* **Two-Tier Explainable AI (XAI):** Combining perception-level visual explanations with decision-level triage attributions so human coordinators can audit both model detections and zone rankings.  
* **Cross-Regional Generalization:** Benchmarking and mitigating domain shift between US-trained disaster models and South/Southeast Asian UAV imagery through multi-dataset transfer learning.

## **4\. Proposed System Architecture and Methodology**

### **4.1 Geospatial Registration and Multi-Source Basemap Alignment**

* **Orthorectification and Keypoint Alignment:** Because consumer and prosumer UAV EXIF geotags typically exhibit 1.5 m to 5 m of horizontal drift alongside camera tilt and lens distortion, incoming drone frames undergo lightweight orthorectification and feature-based homography alignment (leveraging OpenDroneMap and road-network keypoint matching) prior to spatial analysis.  
* **Multi-Source Building and Road Vector Fusion:** To ensure complete structural coverage across both major cities and unmapped rural floodplains or informal settlements in South and Southeast Asia, OpenStreetMap (OSM) building and road polygons are fused with Google Open Buildings and Microsoft Global ML Building Footprints.  
* **Human-in-the-Loop Visual Reference Layer:** High-resolution Esri World Imagery is integrated into the operator dashboard as a visual cross-checking basemap rather than an automated pixel-differencing baseline, preventing false damage alerts caused by multi-year satellite mosaic capture lags in rapidly developing regions.

### **4.2 Hazard-Adaptive Vision Processing**

* **Earthquake Mode (Single-Temporal Structural Anomaly Detection):** Post-event UAV imagery is processed directly via semantic segmentation and object detection models to identify collapsed structures, roof deformation, rubble piles, and road debris without requiring pre-disaster aerial captures.  
* **Flood Mode (Vision-Vector Spatial Fusion):** Deep segmentation models extract floodwater extents, waterlogged zones, and visible structures from the drone imagery. The resulting masks are intersected and subtracted against the fused building and road vector footprints using spatial boolean operations to identify inundated structures and blocked roads, even in calm floodwaters lacking visible surface debris.

### **4.3 Damage Quantification and Two-Tier Explainable AI (XAI)**

* **Quantitative Spatial Output:** The pipeline generates georeferenced bounding boxes classifying every detected building in the surveyed area as `Damaged` or `Undamaged`, alongside the overall percentage of damaged structure and land area per unit grid cell.  
* **Tier 1 (Perception XAI):** Gradient-weighted Class Activation Mapping (Grad-CAM) and attention overlays highlight the specific visual cues (such as collapsed roof geometry, rubble textures, or floodwater boundaries) driving the vision model's classifications.  
* **Tier 2 (Decision XAI):** Feature attribution methods (such as SHAP) and transparent rule summaries explain the operational priority ranking of each spatial zone (for example, indicating that a zone is ranked first due to high residential footprint inundation combined with complete blockage of its sole primary access road).

### **4.4 Road-Aware Resource Optimization Engine**

* **Dynamic Road Network Pruning:** Using the segmented floodwater and debris masks, impassable road segments are dynamically pruned or assigned high traversal penalties within the OSM road graph.  
* **Constrained Asset Allocation:** Given a user-supplied list of available relief resources (such as rescue boats, medical teams, excavators, and supply kits), an optimization solver (formulated via Mixed-Integer Linear Programming or Vehicle Routing heuristics) computes an allocation and routing schedule that prioritizes highest-severity zones while minimizing resource wastage and maximizing population and structural coverage.

## **5\. Datasets and Cross-Regional Training Strategy**

To achieve strong baseline performance while ensuring generalization across South and Southeast Asian disaster environments, the training and evaluation pipeline combines North American benchmarks with regional non-US datasets:

| Dataset | Region and Hazard | Modality | Role in Pipeline |
| :---- | :---- | :---- | :---- |
| **FloodNet** | United States (post-hurricane floods) | High-resolution UAV imagery | Baseline pre-training for floodwater, building, and road semantic segmentation. |
| **RescueNet** | United States (post-hurricane structural damage) | High-resolution UAV imagery | Baseline pre-training for multi-class building damage and debris detection. |
| **OpenAerialMap (OAM)** | Philippines, Indonesia, Myanmar, Nepal (typhoons, floods, earthquakes) | Geotagged UAV orthomosaics | Primary source of Southeast Asian post-disaster drone captures (such as HOTOSM and Red Cross deployments) for fine-tuning and cross-regional testing. |
| **AIFloodSense** | Bangladesh and South Asia (monsoon floods) | High-resolution UAV imagery | Regional fine-tuning to capture local roof materials (corrugated tin, flat concrete), muddy water, water hyacinths, and dense rural or semi-urban layouts. |
| **UAVs-TEBDE** | Turkey (2023 earthquake) | High-resolution UAV imagery | Non-US fine-tuning and evaluation for multi-class earthquake building collapse and rubble segmentation. |
| **xBD** | Global (includes Indonesia, Nepal, and Southeast Asia) | Nadir satellite imagery | Pre-training structural damage severity scales (from no damage to destroyed) prior to fine-tuning on low-altitude UAV viewpoints. |

## **6\. Evaluation Plan and Expected Outcomes**

The proposed system will be evaluated across four dimensions:

1. **Segmentation and Classification Accuracy:** Mean Intersection over Union (mIoU), F1-score, and Precision/Recall for building damage classification and water/debris segmentation, measured both in-domain and cross-regionally to quantify domain-shift recovery after Asian dataset fine-tuning.  
2. **Geospatial Alignment Precision:** Root Mean Square Error (RMSE) of building footprint registration before and after homography and orthorectification alignment.  
3. **Resource Allocation Efficiency:** Simulated response time, percentage of high-priority damaged structures serviced, and asset utilization efficiency compared against static-road routing baselines and manual triage heuristics.  
4. **Processing Latency and Interpretability:** End-to-end runtime benchmarked against typical UAV flight return times, paired with structured operator evaluation of the two-tier XAI interface.

