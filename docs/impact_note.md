# Ethics and social impact note

**System:** real-time PPE compliance monitor (helmet and hi-vis vest) for mid-rise construction sites.
**Stakeholders:**

- the safety officer, who wants high recall
- workers, who need privacy and fair treatment
- the contractor, who wants low cost and fewer incidents
- the regulator, who sets occupational-safety rules

## 1. Purpose: protect, not punish

The system exists to prevent head and visibility injuries. It does not exist to score workers. The main risk is *function creep*: alert logs quietly becoming a disciplinary tool. That would turn a safety aid into workplace surveillance, and workers would respond by avoiding cameras rather than wearing PPE. We design against this as follows:

- **Alerts go to the safety officer only.** The officer's job is to fix the cause: a missing spare helmet at the zone entrance, a vest that is too hot in summer, or a new worker who was never issued PPE. Alerts do not go to payroll or HR (see `privacy_and_retention.md`).
- **The system records an event, not an identity.** Track IDs are anonymous and reset each run, and faces are blurred in every snapshot. The system cannot tell *who* a worker is, only that someone in zone A had no helmet for 4 seconds.
- **There is no automatic sanction.** Every alert needs a human review: *Confirm* or *False alarm*. Reports to management show counts per zone and per day, not per person.
- **Reviews should look at causes.** Monthly reviews should ask "which zones and shifts produce most alerts?", which points to equipment, training and layout problems. They should not ask "which worker had the most alerts?".

## 2. Worker consent and transparency

- **Before deployment:**
  - Brief workers in Urdu and English on what the cameras detect, what is stored (blurred snapshots, 30 days) and what is not stored (raw video, identity).
  - Put signs at each monitored zone.
  - Give the worker representative a copy of this note and the retention policy.
- **In our recreated campus scenes:** every participant must give consent, must be able to withdraw at any time, and must see the blurred output before it is used. *(Team: state here how you actually collected consent.)*
- **Recording consent:** consent for *employment* is not consent for *recording*. Workers should be able to ask to see snapshots of themselves and to raise a disputed alert.

## 3. Fairness across clothing and skin tone

The detector learns from data, so it can work worse for groups that are under-represented in that data. Specific risks:

| Risk | Why it happens | Effect | Mitigation and check |
|---|---|---|---|
| Orange, yellow or green everyday clothing (e.g. a shalwar kameez in bright colours) is taken for a vest | Vest look-alikes; the public data is mostly Western sites | Missed `no_vest`, so the worker is *unprotected but not flagged* | Add local frames with bright traditional clothing labelled `no_vest`; report vest precision on that subset |
| Caps, turbans, chadors or dupattas are taken for a helmet, or a helmet is missed when worn over a head covering | Few examples in the public data | Missed alerts, or false alerts | Collect and label examples with consent; test recall per head-covering type |
| Darker skin in low light | Low contrast for the face and head region; low-light recall is already the weakest condition (`results/robustness.md`) | `no_helmet` recall may be lower for some workers at night | Use low-light enhancement (CLAHE + gamma); report recall split by skin-tone group on the local test set before go-live |
| Small or far workers (people at 8 m+) | Small objects | Unequal protection by where people work | Place cameras so zones are within the range we validated |

**Commitment.** Before deployment, report recall per subgroup (clothing type, head covering, light level) on the local test set. If any subgroup's `no_helmet` recall is more than 5 points below the overall figure, do not deploy until that gap is fixed. A false alarm costs a worker a moment of embarrassment. A *miss* costs them protection. So both directions matter, and they are reported separately.

## 4. Error costs and our threshold

No code of practice sets an acceptable miss rate (WP5), so we set our own, with reasons:

- **Recall comes first.** `person` recall must be ≥ 0.90 and `no_helmet` recall ≥ 0.85, because a missed head injury is irreversible.
- **False alarms are capped.** We allow fewer than 2 false alarms per hour of footage. Above roughly 2 per hour, officers stop responding ("alarm fatigue"), and the system then protects no one.
- **Three seconds plus smoothing.** The 3-second persistence rule and the temporal smoothing exist to protect against false alarms without lowering detector recall.

## 5. Residual risks

- **Over-reliance.** The system covers only camera zones and only two PPE items. It does not cover harnesses, gloves or boots. It is not a substitute for supervision.
- **Repurposing.** The software could be repurposed later. This note and the retention defaults should travel with every copy of the code.
