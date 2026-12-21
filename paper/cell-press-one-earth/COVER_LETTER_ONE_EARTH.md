December 21, 2026

Editor-in-Chief  
*One Earth*  
Cell Press  

Dear Editor,

Please find enclosed our manuscript titled **“Urban heat adaptation through indoor sheltering creates trade-offs between thermal protection and cooling demand”** by Deli Liu, Xiaoping Zhou (Lead Contact and Corresponding Author), and Yu Li, submitted for consideration as an Article in *One Earth*.

**Why this study matters to *One Earth*.** As extreme heat intensifies, urban pedestrians increasingly leave sun-exposed streets to shelter inside air-conditioned malls, concourses, and underground passages. Although this behavioral adaptation reduces personal heat exposure, it shifts internal heat gains, ventilation loads, and door-opening air infiltration into surrounding buildings, while condenser waste heat warms the street canyon below. Conventional urban building energy models rely on fixed hourly schedules and therefore miss this adaptation–mitigation feedback loop.

**What we did and what we found.** To quantify this feedback at district scale, we developed **Swarm-SLM**, a compact (13.38M-parameter, 52 MB) physics-constrained multi-agent model trained on a 58-token behavioral grammar anchored to four public datasets (ASHRAE Global Thermal Comfort Database II, NUS BUDS Lab, Building Data Genome Project 2, and NYC MTA hourly ridership) and distilled from a local teacher model (`gemma3:4b`). Equipped with an *O*(*N*) spatial mean-field layer, Swarm-SLM runs up to 50,000 concurrent agents on a single workstation GPU (2.95 s per step, 2,507× faster than `gemma3:4b` with substantially lower herding collapse). Our simulations yield three core findings:

1. **Energy cost of heat adaptation:** In a simulated 10,000-pedestrian transit-oriented district, heat-responsive mobility increases daily cooling demand by **40.7%** relative to static schedules and **23.6%** relative to routine dynamic occupancy. Sequential counterfactual decomposition (S0–S4) indicates that thermal refuge seeking accounts for **78.2%** of the net cooling gain, partly offset (**−14.4%**) by congestion-driven redistribution.
2. **Capacity allocation and operational settings govern outcomes:** Expanding underground refuge capacity while lowering cooling setpoints (Type D) increases daily cooling demand by **5.3%** with negligible additional thermal protection (**−0.1%**). Conversely, in a capacity-matched allocation experiment (C0–C2) holding total refuge capacity (4,680 scaled to *N* = 4,000), setpoints, shading, and portal buffers constant, shifting fixed capacity toward underground spaces lowers cooling demand by **6.3%**, peak load by **8.1%**, and our cumulative heat-exposure proxy by **1.8%–2.0%** across all three thresholds (26, 28, and 32 °C).
3. **Co-benefit planning strategies:** Distributed small refuges paired with passive design measures (Type E) reduce daily cooling demand and our cumulative heat-exposure proxy by **8.4%** and **3.1%**, respectively, relative to the mixed-use baseline. Increasing street shading by 30% achieves corresponding reductions of **6.3%** and **4.4%**.

**Transparency and validation boundaries.** We are careful to delineate empirical support from model assumptions throughout the manuscript. We explicitly label Midtown Manhattan underground connectors as a hypothetical simulated link topology, present NYC Local Law 84 comparisons as an order-of-magnitude plausibility check, define our heat-exposure metric as a relative proxy pending physiological calibration, and report a building-level 25/12 chilled-water holdout evaluation separately from the aggregate 37-building occupancy statistics used to inform the corpus.

**Declarations and availability.** This manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have read and approved the submission and declare no competing interests. No funding was received for this study. Generative AI tools were used solely for English language polishing and code assistance; the initial draft, figures, and full responsibility for the content rest with the authors. All source code, schema files, provenance checksums, pretraining scripts, and analysis pipelines are publicly available at https://github.com/adu63520-hash/Swarm-SLM.

Thank you for your time and consideration. We would be honored to have this work reviewed by *One Earth*.

Sincerely,

**Xiaoping Zhou, Ph.D.** (Corresponding Author & Lead Contact)  
Deli Liu, Yu Li  
Beijing University of Civil Engineering and Architecture  
Beijing, China  
Email: zhouxiaoping@bucea.edu.cn
