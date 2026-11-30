# G25 literature review: "A one-shot aversion term dampens the evolved rise of a learned illness-avoidance rate at short, but not long, illness delays"

## 0. The claim I was given doesn't match the paper

The task brief says the paper includes (i) a **costed one-shot control** showing "amplification rather than substitution", and (ii) a **cost-paid-at-bite control** for a delay/generation-time confound. Neither is in `paper.md`. A search for `costed|at bite|substitut|amplif|generation-time|confound` returns no matches.

The paper's own claims (Abstract, ┬º7) are different:
- K dampens the rise of ╬▒ at S and M delays, with no effect at L.
- A frozen-gain assay shows the gain is "weakened, not hidden".
- The effect splits into H rising and ╬╖ falling.
- Part of ╬╖'s fall is a mutation-scale effect.

I reviewed novelty against the claims **as written in the paper**. Either the brief describes a later draft, or those controls still need to be written up.

A smaller inconsistency: ┬º2 lists four delay ranges (S, M, **X = 10ΓÇô12**, L). The Abstract lists three.

## 1. Searches run (11)

1. `evolution of learning rate one-shot learning evolutionary model`
2. `conditioned taste aversion evolution model one-trial learning adaptive value simulation`
3. `evolution of learning under delayed reinforcement long-delay learning evolutionary model`
4. `Baldwin effect innate and learned components interaction evolution simulation hiding effect plasticity`
5. `artificial life evolved plasticity prepared learning preparedness simulation agents`
6. `Garcia effect evolutionary model why one-trial taste aversion evolved theory`
7. `evolution of learning rules Rescorla-Wagner learning rate evolutionary stable Dridi Lehmann`
8. `evolved learning rate food toxic aversion agent-based simulation single exposure versus gradual learning` (extended)
9. `coevolution of two learning mechanisms redundancy one mechanism reduces selection on the other evolution of learning model`
10. `Kawecki evolutionary ecology of learning insights from fruit flies review learning rate costs`
11. `evolutionary model single-trial learning versus incremental learning optimal when to learn from one experience poison lethality` (extended)

One more search, for the Noble et al. citation, confirmed its bibliographic details.

## 2. Most relevant prior works

How much of each I read is marked. "Abstract only" means I did not see the full text.

| # | Work | What it shows | Relation to this paper |
|---|---|---|---|
| 1 | **Kozielska, M. & Weissing, F. J. (2024).** A neural network model for the evolution of learning in changing environments. *PLoS Comput Biol* 20(1):e1011840. [doi:10.1371/journal.pcbi.1011840](https://doi.org/10.1371/journal.pcbi.1011840) (read in substantial part; later sections only via summary) | Individual-based model. A heritable **learning rate** (delta rule) and learning period evolve for cueΓÇôfood-quality learning. Learning evolves except in constant environments or short-lived organisms. Once it evolves, the rate is fairly insensitive to how often or how much the environment changes; lifespan and resource distribution matter more. | **Overlaps** with the K = 0 baseline: evolved graded rate in a cue-based foraging task. **Differs**: one graded learner, no one-trial component, no reinforcement delay. Its finding that lifespan matters is relevant to the delay/generation-time confound mentioned in the brief. **Not cited; should be.** |
| 2 | **Giannakakis, E., Khajehabdollahi, S. & Levina, A. (2024).** Network bottlenecks and task structure control the evolution of interpretable learning rules in a foraging agent. arXiv:2403.13649. [link](https://arxiv.org/abs/2403.13649) (read in full) | A GA evolves a learning rate ╬╖_p and the coefficients of a reward-modulated plasticity rule, together with a fixed motor network, in a foraging agent. Network structure (readout type, normalisation) changes the evolved rule. | **Overlaps**: an evolved learning rate co-evolving with innate structure in a foraging ALife agent. **Differs**: the reward is immediate (no delay manipulated), there is no one-shot term, and there is no analysis of how one component changes selection on the rate. **Not cited; should be**, next to the 2023 paper it already cites. |
| 3 | **Giannakakis et al. (2023).** Environmental variability and network structure determine the optimal plasticity mechanisms in embodied agents. arXiv:2303.06734 (abstract only) | Environmental fluctuation and uncertainty control how much agents rely on plasticity versus innate behaviour. Interacting plasticity mechanisms in separate sub-networks reshape the evolved rules. | **Already cited.** "Interacting plasticity mechanisms" is the closest conceptual neighbour to "a one-shot term interacting with a graded term", but the abstract shows no one-shot term and no delay. If the full text covers this interaction, ┬º7 should state more exactly how the paper differs. (Uncertain: I did not read the full text.) |
| 4 | **Noble, J., Todd, P. M. & Tuci, E. (2001).** Explaining social learning of food preferences without aversions: an evolutionary simulation model of Norway rats. *Proc. R. Soc. B* 268:141ΓÇô149. [doi:10.1098/rspb.2000.1342](https://doi.org/10.1098/rspb.2000.1342) (abstract only) | An evolutionary ALife model of rats foraging on edible and toxic food. Which learning mode evolves (individual, social with aversions, social without aversions) depends on toxin lethality. | **Overlaps**: the topic (evolved aversion learning about toxic food in ALife) and the idea that one learning channel changes selection on another. **Differs**: social vs individual learning rather than one-shot vs graded; no evolved rate; no delay. **Not cited; should be.** It is the most direct ALife precedent for evolving toxin-aversion learning modes. |
| 5 | **Fontanari, J. F. & Santos, M. (2017).** The revival of the Baldwin effect. *Eur. Phys. J. B* 90:186. [doi:10.1140/epjb/e2017-80409-8](https://doi.org/10.1140/epjb/e2017-80409-8) (abstract only) | Revisits Hinton & Nowlan. Learning ability is easily selected for, and learning can raise the fixation probability of a learned behaviour by orders of magnitude. | **Background** for the hiding/guiding framing in ┬º1. It does not address a one-shot term or delay. Optional citation. |

Seen in search results but **not opened**, so I am not relying on them:
- Trimmer et al. (2012), "Does natural selection favour the RescorlaΓÇôWagner rule?" The record page would not render. It is relevant because the paper's learner is RescorlaΓÇôWagner; worth checking and probably citing.
- Dridi & Lehmann (2014, 2015) on evolution of learning rules.
- Mery & Kawecki (2002, *PNAS*), experimental evolution of learning rate in *Drosophila*.
- Kawecki (2010, *Popul. Ecol.*), a review of learning costs and trade-offs.
- Paenke et al. (2007), already cited.
- Yaman et al. (GECCO 2019), evolved delayed synaptic plasticity. It evolves rules for delayed reward but has no one-shot term.

**Does any work already show the main result?** None that I found. No retrieved work evolves a graded learning rate under a *fixed* one-trial aversion gain, crosses it with reinforcement delay, or splits the response into gain and rate. The nearest neighbours either evolve a rate without a one-shot term or delay (1, 2), or evolve aversion-learning modes without a rate parameter (4).

## 3. Citation check against ┬º7

**Already cited:** Stephens 1991; Dunlap & Stephens 2009, 2014; Todd & Miller 1991; Giannakakis et al. 2023; Hinton & Nowlan 1987; Mayley 1996, 1997; Paenke et al. 2007; Garcia & Koelling 1966.

**Should be added:**
1. **Kozielska & Weissing 2024** (PLoS CB): the closest modern evolved-learning-rate model, and relevant to the lifespan/generation-time confound.
2. **Giannakakis, Khajehabdollahi & Levina 2024** (arXiv:2403.13649): evolved learning rate co-evolving with innate structure in a foraging agent.
3. **Noble, Todd & Tuci 2001** (*Proc. R. Soc. B*): ALife evolution of toxin-aversion learning modes.
4. **Trimmer et al. 2012** on whether selection favours the RescorlaΓÇôWagner rule (uncertain: not opened; verify before citing).
5. Optional: Mery & Kawecki 2002 (evolved learning rate, empirical); Fontanari & Santos 2017 (Baldwin/hiding); Yaman et al. 2019 (evolved learning under delayed reward).

**Also:**
- ┬º7 says the long delay acts "like unreliable reinforcement". A citation from the long-delay taste-aversion literature, or from evolved delayed-credit learning (Yaman et al.), would support this.
- ┬º7 says the aiXiv check is still pending. That remains open, and I could not do it either.

## 4. Verdict: **partially novel**

The ingredients are all established, and the paper says so for most of them:
- the evolution of learning rates under environmental change (Stephens; Dunlap & Stephens; Kozielska & Weissing);
- ALife food/poison learners (Todd & Miller; Noble et al.);
- learning hiding or guiding genetic evolution (Hinton & Nowlan; Mayley; Paenke et al.);
- one-trial aversion as a phenomenon (Garcia & Koelling).

The specific contribution is new as far as these 11 searches go. That contribution is the dose-response of an evolved graded RescorlaΓÇôWagner rate to a fixed one-shot aversion gain, the fact that it depends on illness delay (gone at long delays), and its split into a rising gain and a falling rate that is partly a mutation-scale artefact. No work I found tests one learning mechanism of the same animal against selection on another graded mechanism's rate across reinforcement delays.

The novelty is narrow, though. It is a single-model result whose mechanism the authors call a hypothesis. Part of the headline effect (╬╖ falling) is put down to an implementation choice, mutation scale. ┬º7 also leaves out the two or three closest modern evolved-learning-rate models.

Caveats:
- Several works were judged from abstracts only.
- aiXiv was not searched.
- The "amplification vs substitution" and "cost-paid-at-bite" claims in the brief could not be assessed because they are not in the paper.

Sources: [Kozielska & Weissing 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10857588/) ┬╖ [Giannakakis et al. 2024](https://arxiv.org/html/2403.13649) ┬╖ [Giannakakis et al. 2023](https://arxiv.org/abs/2303.06734) ┬╖ [Noble, Todd & Tuci 2001](https://pmc.ncbi.nlm.nih.gov/articles/PMC1088583) ┬╖ [Fontanari & Santos 2017](https://arxiv.org/abs/1702.08411) ┬╖ [Yaman et al. 2019](https://ar5iv.labs.arxiv.org/html/1903.09393) ┬╖ [Paenke et al. (KIT PDF)](https://www.aifb.kit.edu/images/archive/9/90/20090816103018%212007_1365_Paenke_On_the_Influenc_2.pdf) ┬╖ [Kawecki 2010 review](https://doc.rero.ch/record/316411) ┬╖ [Mery & Kawecki 2002](https://pmc.ncbi.nlm.nih.gov/articles/PMC137874) ┬╖ [Trimmer et al. record (did not render)](https://ngdc.cncb.ac.cn:443/openlb/publication/OLB-PM-22619751) ┬╖ [Dridi & Lehmann 2014](https://econpapers.repec.org/RePEc:eee:thpobi:v:91:y:2014:i:c:p:20-36) ┬╖ [CTA background (Wikipedia)](https://en.wikipedia.org/wiki/Conditioned_taste_aversion)
