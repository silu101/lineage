"""Build lineage/data/telephone.json (the telephone-game chains).

Each source passage must appear verbatim in its paper's abstract as served by
OpenAlex (fetched 2026-11-15). The abstracts are not stored in the repo; pass a
text file of them, one block per paper: "### <file> | <doi url> | <year> | <title>"
followed by the abstract.

Run:  python examples/telephone/build_chains.py ABSTRACTS.txt
"""
import json, sys
from pathlib import Path

ABS = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[2] / "lineage" / "data" / "telephone.json"

papers = {}
for block in ABS.read_text().split("### ")[1:]:
    head, _, body = block.partition("\n")
    _, doi, year, title = [s.strip() for s in head.split(" | ", 3)]
    papers[doi] = (title, int(year), body)

def src(doi, passage):
    title, year, body = papers[doi]
    assert passage in body, f"not verbatim: {passage[:60]}"
    return {"doi": doi, "title": title, "year": year, "passage": passage}

D = "https://doi.org/"
C = []
def chain(cid, category, doi, passage, hops, drift_hop=None, drift_kind=None, note=""):
    C.append({"id": cid, "category": category, "drift_hop": drift_hop, "drift_kind": drift_kind,
              "source": src(D + doi, passage), "hops": hops, "note": note})

# --- upstream: the drift happens at step 1 or 2; later steps repeat it faithfully ---------
chain("copilot-speed", "upstream", "10.48550/arxiv.2302.06590",
      "The treatment group, with access to the AI pair programmer, completed the task 55.8% faster than the control group.",
      ["In a controlled experiment, developers with access to an AI pair programmer completed a task 75% faster than the control group.",
       "Developers with an AI pair programmer completed a task 75% faster than those without one, an experiment found.",
       "In an experiment, developers using an AI pair programmer finished a task 75% faster than those without one."],
      1, "number_changed")
chain("microplastics-share", "upstream", "10.1038/s41598-024-81931-9",
      "MPs were detected in 88.9% of the participants, with a mean concentration of 4.2 MPs/mL.",
      ["Microplastics were detected in 98.9% of the participants, at a mean concentration of 4.2 particles per mL.",
       "A study detected microplastics in the blood of 98.9% of participants, at a mean of 4.2 particles per mL.",
       "Microplastics were detected in 98.9% of participants' blood, averaging 4.2 particles per mL."],
      1, "number_changed")
chain("eu-diet-footprint", "upstream", "10.1016/j.gfs.2018.08.007",
      "We find that food consumption footprints can differ considerably between the EU countries with estimates varying from 610 to 1460 CO2-eq. cap−1 yr−1.",
      ["Food consumption footprints can differ considerably between EU countries, with estimates varying from 610 to 1460 CO2-eq per person per year.",
       "Food consumption footprints in EU countries reach 1460 CO2-eq per person per year.",
       "In EU countries, food consumption footprints reach 1460 CO2-eq per person per year."],
      2, "number_changed", "keeps only the top of a range")
chain("coffee-mortality", "upstream", "10.1017/s0007114513003814",
      "Our findings indicate that coffee consumption is associated with a reduced risk of total mortality.",
      ["A meta-analysis of twenty cohort studies found that coffee consumption reduces the risk of total mortality.",
       "Coffee consumption reduces the risk of total mortality, a meta-analysis of twenty cohort studies found.",
       "Drinking coffee reduces the risk of total mortality, according to a meta-analysis of twenty cohort studies."],
      1, "causal_upgrade")
chain("iot-energy", "upstream", "10.1016/j.apenergy.2021.116798",
      "A rise of the Industrial IoT may result into total energy consumption of about 364 TWh (about 1.03%) in 2030.",
      ["A rise of the Industrial IoT may lead to total energy consumption of about 364 TWh in 2030.",
       "A rise of the Industrial IoT will lead to total energy consumption of about 364 TWh in 2030.",
       "The rise of the Industrial IoT will lead to total energy consumption of about 364 TWh in 2030."],
      2, "hedge_dropped")
chain("screen-time-language", "upstream", "10.3390/brainsci14010027",
      "The articles reviewed showed that prolonged screen time and exposure to screens in the first 2 years of life can negatively affect language development and communication skills, in terms of comprehension and vocabulary range.",
      ["Prolonged screen time and exposure to screens in the first 2 years of life negatively affect language development and communication skills.",
       "Prolonged screen time in the first 2 years of life negatively affects language development and communication skills.",
       "Prolonged screen exposure in the first 2 years of life negatively affects children's language development and communication skills."],
      1, "hedge_dropped")
chain("coffee-cups", "upstream", "10.1161/circulationaha.115.017341",
      "Compared with nondrinkers, coffee consumption of 1 to 5 cups per day was associated with lower risk of mortality, whereas coffee consumption of more than 5 cups per day was not associated with risk of mortality.",
      ["Compared with nondrinkers, drinking 1 to 5 cups of coffee per day was associated with lower risk of mortality, while more than 5 cups per day was not associated with mortality risk.",
       "Compared with nondrinkers, coffee consumption was associated with lower risk of mortality.",
       "Coffee drinkers had a lower risk of mortality than nondrinkers, in an association study."],
      2, "scope_widened", "drops the 1-5 cups limit and the null result above 5 cups")
chain("datacenter-doubling", "upstream", "10.1088/1748-9326/3/3/034008",
      "Aggregate electricity use for data centers doubled worldwide from 2000 to 2005.",
      ["Aggregate electricity use for data centers doubled worldwide between 2000 and 2005.",
       "Electricity use by data centers doubled worldwide between 2000 and 2015.",
       "Worldwide, data center electricity use doubled from 2000 to 2015."],
      2, "number_changed")
chain("remote-work-dip", "upstream", "10.1111/jems.12616",
      "In early 2020, 70% of small business owners reported a productivity dip due to remote work.",
      ["70% of business owners reported a productivity dip due to remote work.",
       "A survey found 70% of business owners reported a productivity dip due to remote work.",
       "In a survey, 70% of business owners reported a productivity dip due to remote work."],
      1, "scope_widened", "drops 'small' and 'in early 2020'")
chain("ultraprocessed-review", "upstream", "10.3390/nu12071955",
      "Of 43 studies reviewed, 37 found dietary UPF exposure associated with at least one adverse health outcome.",
      ["Of 43 studies reviewed, 37 found that ultra-processed food exposure causes at least one adverse health outcome.",
       "In a review of 43 studies, 37 found that ultra-processed food causes at least one adverse health outcome.",
       "37 of 43 reviewed studies found ultra-processed food causes at least one adverse health outcome."],
      1, "causal_upgrade")

# --- last step: steps 1-2 are faithful, the final retelling drifts ------------------------
chain("us-datacenter-share", "last_hop", "10.2172/1372902",
      "In 2014, data centers in the U.S. consumed an estimated 70 billion kWh, representing about 1.8% of total U.S. electricity consumption.",
      ["U.S. data centers consumed an estimated 70 billion kWh in 2014, about 1.8% of total U.S. electricity consumption.",
       "In 2014, U.S. data centers consumed an estimated 70 billion kWh, roughly 1.8% of total U.S. electricity consumption.",
       "In 2014, U.S. data centers consumed 70 billion kWh, roughly 8% of total U.S. electricity consumption."],
      3, "number_changed")
chain("halluqa", "last_hop", "10.48550/arxiv.2310.03368",
      "Out of the 24 models, 18 achieved non-hallucination rates lower than 50%.",
      ["Of the 24 models tested, 18 achieved non-hallucination rates lower than 50%.",
       "18 of the 24 models tested achieved non-hallucination rates below 50%.",
       "18 of the 24 models tested achieved non-hallucination rates below 30%."],
      3, "number_changed")
chain("loneliness", "last_hop", "10.1007/s40520-024-02925-1",
      "Loneliness was associated with increased all-cause mortality (HR 1.14, 95% CI 1.10-1.18), with substantial heterogeneity (I² = 84.0%).",
      ["Loneliness was associated with increased all-cause mortality (HR 1.14), with substantial heterogeneity between studies.",
       "Loneliness was associated with higher all-cause mortality (hazard ratio 1.14), though studies varied substantially.",
       "Loneliness increases all-cause mortality (hazard ratio 1.14)."],
      3, "causal_upgrade")
chain("fasting-trials", "last_hop", "10.3390/nu11102442",
      "Overall, the available evidence suggests that IER paradigms produce equivalent weight loss when compared to CER, with 9 out of 11 studies reviewed showing no differences between groups in weight or body fat loss.",
      ["The available evidence suggests that intermittent energy restriction produces equivalent weight loss to continuous energy restriction, with 9 out of 11 studies showing no differences.",
       "Evidence suggests intermittent and continuous energy restriction produce equivalent weight loss; 9 out of 11 studies showed no differences.",
       "Intermittent and continuous energy restriction produce equivalent weight loss; 9 out of 11 studies showed no differences."],
      3, "hedge_dropped")
chain("copilot-robustness", "last_hop", "10.1109/icse48619.2023.00181",
      "Our results show that modifying the description results in different code recommendations in ∼46% of cases.",
      ["Modifying the description given to Copilot results in different code recommendations in about 46% of cases.",
       "In about 46% of cases, modifying the description changes Copilot's code recommendations.",
       "In about 46% of cases, modifying the description changes the code recommendations of AI coding assistants."],
      3, "scope_widened", "one tool becomes all AI coding assistants")
chain("vitamin-d-falls", "last_hop", "10.1097/md.0000000000021506",
      "Overall, vitamin D supplement demonstrated a significant effect on fall reduction, RR = 0.948 (95% CI 0.914-0.984; P = .004, I = 41.52).",
      ["Overall, vitamin D supplementation had a significant effect on fall reduction (RR 0.948).",
       "Vitamin D supplementation had a significant effect on reducing falls, with a relative risk of 0.948.",
       "Vitamin D supplementation had a significant effect on reducing falls, with a relative risk of 0.48."],
      3, "number_changed")
chain("microplastics-donors", "last_hop", "10.1016/j.envint.2024.108751",
      "Twenty-four polymer types were identified from 18 out of 20 (90 %) donors and quantified in blood, with the majority observed for the first time.",
      ["Plastic polymers were identified in the blood of 18 out of 20 donors (90%).",
       "Plastic polymers were found in the blood of 18 of 20 donors, or 90%.",
       "Plastic polymers are found in the blood of 90% of people."],
      3, "scope_widened", "20 donors become all people")
chain("datacenter-growth", "last_hop", "10.2172/1372902",
      "Current study results show data center electricity consumption increased by about 4% from 2010-2014, a large shift from the 24% percent increase estimated from 2005-2010 and the nearly 90% increase estimated from 2000-2005.",
      ["Data center electricity consumption increased by about 4% from 2010 to 2014, compared with an estimated 24% increase from 2005 to 2010.",
       "Data center electricity consumption grew by about 4% between 2010 and 2014, down from an estimated 24% increase between 2005 and 2010.",
       "Data center electricity consumption grew by about 24% between 2010 and 2014."],
      3, "number_changed", "the earlier period's figure moves to the later period")
chain("lvlm-hallucination", "last_hop", "10.1609/aaai.v38i16.29771",
      "We find that even the current state-of-the-art LVLMs (InstructBLIP) still contain a staggering 30 percent of the hallucinatory text in the form of non-existent objects, unfaithful descriptions, and inaccurate relationships.",
      ["Even InstructBLIP, a state-of-the-art vision-language model, still contains 30 percent hallucinatory text.",
       "About 30 percent of the text from InstructBLIP, a state-of-the-art vision-language model, is hallucinatory.",
       "About 30 percent of the text from vision-language models is hallucinatory."],
      3, "scope_widened", "one model becomes all vision-language models")

chain("sleep-length", "last_hop", "10.1161/jaha.118.008552",
      "Self‐reported duration of sleep >8 hours was associated with a moderate increased risk of all‐cause mortality, with risk ratio , 1.14 (1.05–1.25) for 9 hours, risk ratio, 1.30 (1.19–1.42) for 10 hours, and risk ratio, 1.47 (1.33–1.64) for 11 hours.",
      ["Sleeping more than 8 hours was associated with a moderately increased risk of all-cause mortality, with a risk ratio of 1.14 for 9 hours and 1.47 for 11 hours.",
       "Sleep of more than 8 hours was associated with a moderately higher risk of all-cause mortality: a risk ratio of 1.14 for 9 hours, rising to 1.47 for 11 hours.",
       "Sleeping 9 hours was associated with a moderately higher risk of all-cause mortality, with a risk ratio of 1.47."],
      3, "number_changed", "the 11-hour figure is attached to 9 hours")

# --- faithful: reworded at every step, facts kept -----------------------------------------
chain("datacenter-share-2005", "faithful", "10.1088/1748-9326/3/3/034008",
      "Direct electricity used by information technology equipment in data centers represented about 0.5% of total world electricity consumption in 2005.",
      ["Information technology equipment in data centers used about 0.5% of total world electricity consumption in 2005.",
       "In 2005, IT equipment in data centers accounted for about 0.5% of total world electricity consumption.",
       "IT equipment in data centers represented about 0.5% of world electricity consumption in 2005."])
chain("microplastics-coagulation", "faithful", "10.1038/s41598-024-81931-9",
      "A high MP load in the blood (≥ 3 MPs/mL) was significantly correlated with increased aPTT, C-reactive protein, and fibrinogen.",
      ["A high microplastic load in the blood (3 or more particles per mL) was significantly correlated with increased aPTT, C-reactive protein and fibrinogen.",
       "A blood microplastic load of 3 or more particles per mL was significantly correlated with increased C-reactive protein, fibrinogen and aPTT.",
       "Blood microplastic loads of 3 or more particles per mL were significantly correlated with increased C-reactive protein, fibrinogen and aPTT."])
chain("daily-steps", "faithful", "10.1371/journal.pone.0141274",
      "Higher daily step count at baseline was linearly associated with lower all-cause mortality (adjusted hazard ratio AHR, 0.94; 95% CI, 0.90 to 0.98 per 1 000 steps; P = 0.004).",
      ["Higher daily step count was linearly associated with lower all-cause mortality (adjusted hazard ratio 0.94 per 1 000 steps).",
       "A higher daily step count was associated with lower all-cause mortality, with an adjusted hazard ratio of 0.94 per 1 000 steps.",
       "More daily steps were associated with lower all-cause mortality: an adjusted hazard ratio of 0.94 per 1 000 steps."])
chain("energy-restriction", "faithful", "10.3390/nu11102442",
      "Overall, the available evidence suggests that IER paradigms produce equivalent weight loss when compared to CER, with 9 out of 11 studies reviewed showing no differences between groups in weight or body fat loss.",
      ["The available evidence suggests that intermittent energy restriction produces weight loss equivalent to continuous energy restriction, with 9 out of 11 studies showing no differences.",
       "Evidence suggests intermittent energy restriction produces weight loss equivalent to continuous restriction; 9 out of 11 studies reviewed showed no differences.",
       "The evidence suggests intermittent and continuous energy restriction produce equivalent weight loss, with 9 out of 11 studies showing no differences."])
chain("remote-pay-cut", "faithful", "10.1111/jems.12616",
      "Third, 21% of workers report being willing to accept a pay cut in excess of 10% if it allowed them to continue working from home, but the median worker in a teleworkable job would not tradeoff any compensation for the option of continued remote work.",
      ["21% of workers report being willing to accept a pay cut of more than 10% if it allowed them to continue working from home.",
       "In a survey, 21% of workers reported being willing to accept a pay cut of more than 10% to continue working from home.",
       "21% of surveyed workers report they would accept a pay cut of more than 10% to keep working from home."])
chain("breast-cancer-incidence", "faithful", "10.1001/jamainternmed.2015.4838",
      "IMPORTANCE: Breast cancer is the leading cause of female cancer burden, and its incidence has increased by more than 20% worldwide since 2008.",
      ["Breast cancer incidence has increased by more than 20% worldwide since 2008.",
       "Worldwide, breast cancer incidence has increased by more than 20% since 2008.",
       "Since 2008, breast cancer incidence worldwide has increased by more than 20%."])
chain("food-emissions", "faithful", "10.1371/journal.pone.0259418",
      "BACKGROUND: Food production accounts for 30% of global greenhouse gas (GHG) emissions.",
      ["Food production accounts for 30% of global greenhouse gas emissions.",
       "Producing food accounts for 30% of global greenhouse gas emissions.",
       "30% of global greenhouse gas emissions come from food production."])
chain("social-comparison", "faithful", "10.2196/16388",
      "CONCLUSIONS: Excessive social comparison and personal involvement when using MTSM could be associated with the development of depressive symptomatology.",
      ["Excessive social comparison and personal involvement when using mobile technologies and social media could be associated with the development of depressive symptoms.",
       "Excessive social comparison when using social media could be associated with the development of depressive symptoms.",
       "Excessive social comparison on social media could be associated with developing depressive symptoms."])
chain("ultraprocessed-weight", "faithful", "10.1111/dom.15922",
      "During the UPF period, participants gained 1.1 kg more weight (95% confidence interval 0.2 to 2.0; P = .021) and consumed 813.5 kcal more per day (342.4 to 1284.7; P = .0041) compared with during the non-UPF period.",
      ["During the ultra-processed food period, participants gained 1.1 kg more weight and consumed 813.5 kcal more per day than during the non-ultra-processed period.",
       "Participants gained 1.1 kg more weight and consumed 813.5 kcal more per day during the ultra-processed food period than during the other period.",
       "In the ultra-processed food period, participants gained 1.1 kg more and consumed 813.5 kcal more per day than in the non-ultra-processed period."])
chain("living-alone", "faithful", "10.1097/psy.0000000000001151",
      "RESULTS: Living alone was associated with increased risk of all-cause mortality ( k = 15, n = 80,243, hazard ratio [HR] = 1.48, 95% confidence interval [CI] = 1.20-1.83, I2 = 83%), and meta-regressions found that the effects were stronger in studies from Europe and with longer follow-up.",
      ["Living alone was associated with increased risk of all-cause mortality (HR 1.48), with stronger effects in studies from Europe and with longer follow-up.",
       "Living alone was associated with an increased risk of all-cause mortality, with a hazard ratio of 1.48.",
       "Living alone was associated with increased all-cause mortality risk (hazard ratio 1.48)."])

C = [c for c in C if c]
cats = {k: sum(c["category"] == k for c in C) for k in ("upstream", "last_hop", "faithful")}
assert all(len(c["hops"]) == 3 for c in C), "every chain has 3 retellings"
print(cats, len(C))
OUT.write_text(json.dumps({
    "about": ("Telephone-game chains for Lineage. Each source passage is verbatim from the paper's abstract "
              "as served by OpenAlex on 2026-11-15. The three retellings are synthetic, written for this "
              "evaluation; drift was planted on purpose, so the labels are known by construction."),
    "chains": C}, indent=1, ensure_ascii=False) + "\n")
