# Mathematical Formulation: Micro-to-Macro Swarm-SLM for Coupled Crowd, Microclimate, and Building Energy Dynamics

## 1. Problem Setup & Multi-Scale State Representation

Consider a 3D high-density Transit-Oriented Development (TOD) district represented as a directed spatial graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, where each node $v \in \mathcal{V}$ denotes an architectural thermal zone or exterior street/corridor segment with physical floor area $A_v$, nominal occupant capacity $C_v$, and HVAC control regime $\mathcal{M}_v \in \{\text{Outdoor}, \text{Semi-Outdoor}, \text{Central-AC}, \text{Zonal-AC}\}$.

A population of $N$ heterogeneous occupants ($i \in \{1, \dots, N\}$, with $N \sim 10^4\text{--}5 \times 10^4$) evolves over discrete timesteps $t \in \{1, \dots, T\}$ ($\Delta t = 15\text{ min}$). At step $t$, agent $i$ observes a structured 5-tuple token context:

$$s_t^{(i)} = \big(c_i,\, v_t^{(i)},\, e_t(v_t^{(i)}),\, m_t(v_t^{(i)}, \mathcal{N}_i),\, h_{<t}^{(i)}\big)$$

where:
1. $c_i \in \mathcal{C}$: static persona, thermal sensitivity, and diurnal anchor embeddings;
2. $v_t^{(i)} \in \mathcal{V}$: current 3D topological node;
3. $e_t(v)$: microclimatic and indoor thermal stimuli $(\text{UTCI}_t, T_{\text{op},t}, \Delta T_{\text{shock},t}, \text{CO}_{2,t})$;
4. $m_t(v, \mathcal{N}_i)$: permutation-invariant **Spatial Mean-Field token** summarizing local crowding $\rho_t(v) = N_t(v)/C_v$, neighbor inflow rate, and peer-group centroids;
5. $h_{<t}^{(i)}$: causal hidden history of agent $i$'s prior trajectory and energy interactions.

The micro-model $P_\theta(a_t^{(i)} \mid s_t^{(i)})$ factorizes across three physically grounded action heads:

$$a_t^{(i)} = \big(v_{t+1}^{(i)},\, a_{\text{met},t}^{(i)},\, a_{\text{eng},t}^{(i)}\big)$$

subject to topological reachability $v_{t+1}^{(i)} \in \mathcal{N}_{\mathcal{G}}(v_t^{(i)}) \cup \{v_t^{(i)}\}$.

---

## 2. Empirically Anchored Distillation & Two-Stage Pretraining

### 2.1 Empirical Prior Calibration (Preventing Hallucinated Distributions)
Let $P_{\text{emp}}^{\text{therm}}(\text{discomfort} \mid T_{\text{op}}, \text{UTCI}, \text{met})$ be fitted directly from the **ASHRAE Global Thermal Comfort Database II**, and let $P_{\text{emp}}^{\text{sched}}(v_{\text{type}} \mid t, c_i)$ be extracted from empirical diurnal building load/mobility profiles (**BDG2** & urban mobility schedules). Candidate behavioral sequences synthesized or enriched by a Teacher LLM are accepted via importance-weighted rejection sampling such that marginal Wasserstein/KL divergence satisfies:

$$D_{\text{KL}}\big(\hat{P}_{\text{corpus}}(a \mid e, t) \,\|\, P_{\text{emp}}(a \mid e, t)\big) \le \epsilon$$

### 2.2 Stage 1: Individual Behavioral & Thermodynamic Monotonicity Pretraining
$$\mathcal{L}_{\text{Stage1}}(\theta) = \mathbb{E}_{(s_t, a_t) \sim \mathcal{D}_{\text{cal}}} \Big[ -\log P_\theta(a_t \mid s_t) + \alpha D_{\text{KL}}\big(P_{\text{teacher}}(\cdot \mid s_t) \,\|\, P_\theta(\cdot \mid s_t)\big) + \beta \mathcal{L}_{\text{mono}}(\theta; s_t) \Big]$$

where $\mathcal{L}_{\text{mono}}$ enforces thermodynamic monotonicity on thermal-refuge and cooling-setpoint logits $z_{\text{cool}}$:

$$\mathcal{L}_{\text{mono}}(\theta; s_t) = \max\Big(0,\, -\frac{\partial z_{\text{cool}}(s_t)}{\partial \text{UTCI}_t}\Big) + \max\Big(0,\, -\frac{\partial z_{\text{setpoint}\downarrow}(s_t)}{\partial T_{\text{op},t}}\Big)$$

### 2.3 Stage 2: $O(N)$ Spatial Mean-Field & Potential-Game Equilibrium Pretraining
To prevent **Swarm Mode Collapse** without $O(N^2)$ agent-to-agent message passing, each transformer block $l$ computes a spatial graph pooling over co-located agents:

$$\bar{\mu}_t^{(l)}(v) = \frac{1}{|I_t(v)| + 1} \sum_{j \in I_t(v)} \phi^{(l)}\big(h_t^{(j, l)}\big), \quad \forall v \in \mathcal{V}$$

which scales strictly as $O(N + |\mathcal{E}|)$. Joint rollout training minimizes the Rosenthal congestion potential:

$$\mathcal{L}_{\text{Stage2}}(\theta) = \mathcal{L}_{\text{Stage1}}(\theta) + \lambda_1 \sum_{t=1}^{T} \sum_{v \in \mathcal{V}} \max\big(0,\, \rho_t(v) - \rho_{\text{crit}}(v)\big)^2 + \lambda_2 \sum_{(i,j) \in \mathcal{E}_{\text{peer}}} d_{\mathcal{G}}\big(v_{t+1}^{(i)}, v_{t+1}^{(j)}\big)$$

---

## 3. Meso-to-Macro Building Energy & Microclimate Coupling Equations

At every timestep $t$, aggregating the $N$ micro-agent action tokens across each conditioned building zone $v \in \mathcal{V}_{\text{bldg}}$ yields four dynamic internal & infiltration loads:

1. **Occupant Sensible & Latent Heat Gain**:
   $$Q_{\text{occ},v}(t) = \sum_{i \in I_t(v)} \Big(q_{\text{sens}}\big(a_{\text{met},t}^{(i)}\big) + q_{\text{lat}}\big(a_{\text{met},t}^{(i)}\big)\Big)$$
2. **Demand-Controlled Outdoor Air Ventilation Load**:
   $$\dot{V}_{\text{OA},v}(t) = V_{\text{base},v} + r_{\text{person}} \cdot |I_t(v)|, \quad Q_{\text{OA},v}(t) = \rho_{\text{air}} \dot{V}_{\text{OA},v}(t) \max\big(0,\, h_{\text{out}}(t) - h_{\text{in},v}(t)\big)$$
3. **Portal Entrance Infiltration Load (TOD Pedestrian Flux Coupling)**:
   $$\dot{V}_{\text{door},v}(t) = \kappa_{\text{door}} \sum_{i=1}^{N} \mathbb{I}\big[\text{portal\_crossing}(i, v, t)\big], \quad Q_{\text{inf},v}(t) = \rho_{\text{air}} \dot{V}_{\text{door},v}(t) \max\big(0,\, h_{\text{out}}(t) - h_{\text{in},v}(t)\big)$$
4. **Zone RC Thermal Balance & Anthropogenic Heat Rejection ($Q_{\text{AH}}$)**:
   $$C_{\text{th},v} \frac{dT_{\text{in},v}}{dt} = \frac{T_{\text{out}}(t) - T_{\text{in},v}(t)}{R_{\text{env},v}} + Q_{\text{solar},v}(t) + Q_{\text{occ,sens},v}(t) + Q_{\text{plug},v}(t) - Q_{\text{cooling},v}\big(t; T_{\text{set},v}(t)\big)$$
   $$Q_{\text{AH},v}(t) = Q_{\text{cooling},v}(t) \cdot \Big(1 + \frac{1}{\text{COP}\big(T_{\text{canyon}}(t)\big)}\Big)$$

The total rejected heat $\sum_v Q_{\text{AH},v}(t)$ feeds directly back into the street-canyon energy balance, updating $T_{\text{canyon}}(t+1)$ and $\text{UTCI}_{t+1}$ for the next swarm inference step.
